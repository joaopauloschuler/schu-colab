"""Shared parts of the distillation scripts that ``schu-colab distill`` runs on a Colab VM.

This module imports only the standard library at the top: the argument parsers and the pure logic
(held-out split, ShareGPT rows to chat messages, the block choice from a distance table, the layer
count to remove, the per-layer config lists, parameter accounting, the training schedule, batches,
checkpoint names and the student-to-teacher hidden-state map) run without torch, so ``schu-colab`` can
check script arguments and print ``--help`` on a computer without torch. The functions that need
torch, transformers or datasets import them when called.

- **Held-out rows**: the last :func:`held_out_count` rows of the dataset (in the order
  ``datasets.load_dataset`` gives them). ``prune`` measures on rows before them and ``evaluate`` reads
  only them; ``train`` trains only on the rows before them (and scores a few held-out rows, without
  gradients, to log progress).
- **Rows**: ShareGPT, a ``conversations`` list of ``{from, value}`` (``human``/``user``,
  ``gpt``/``assistant``, ``system``), become ``{"role", "content"}`` lists (:func:`to_messages`)
  rendered with the model's own chat template. A row that does not fit is skipped and counted.
"""

from __future__ import annotations

import argparse
import contextlib
import math
import os
import random
import time
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import Any

#: Rows at the end of the dataset that measurement and training never read.
HELD_OUT_ROWS = 1000
#: The share of the dataset the held-out tail may take at most (a small dataset keeps most rows).
HELD_OUT_SHARE = 0.1
#: ShareGPT speaker names and the chat roles they become.
ROLES = {"human": "user", "user": "user", "gpt": "assistant", "assistant": "assistant",
         "system": "system", "chatgpt": "assistant", "bing": "assistant", "bard": "assistant"}
#: The chat prompts ``evaluate`` answers with every model (greedy decoding).
PROMPTS = (
    "What is the capital of France?",
    "Write a Python function that returns the factorial of n.",
    "Explain photosynthesis in two sentences.",
    "Give three tips for staying focused while studying.",
    "Translate into Spanish: Good morning, how are you?",
)
PRECISIONS = ("fp32", "bf16", "fp16")
#: How ``prune`` chooses the block.
CHOICES = ("loss", "distance")
#: Which hidden states ``train`` matches (:func:`hidden_pairs`).
HIDDEN_STATES = ("boundary", "final", "all")
#: Arguments a resumed training run must share with the run that wrote the checkpoint.
RESUME_FIXED = ("teacher", "student", "data", "max_seq", "batch_tokens", "accumulate", "seed", "template_arg",
                "precision")
#: The largest share of the budget the learning-rate warmup takes.
WARMUP_SHARE = 0.05
#: The largest share of the training time that periodic checkpoint writing takes (:func:`next_save_at`).
SAVE_SHARE = 0.1
#: Checkpoints ``train`` keeps.
KEEP_CHECKPOINTS = 2
#: Rows sorted by length together before they are packed into batches.
WINDOW_ROWS = 4096
#: End-of-turn tokens of common chat templates; with the tokenizer's eos token they close an assistant turn.
END_OF_TURN = ("<|im_end|>", "<|eot_id|>", "<end_of_turn>", "<|end|>", "<|end_of_text|>", "</s>")


def offline() -> None:
    """Make Hugging Face libraries read only local folders (no Hub calls, no token)."""
    for name in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE"):
        os.environ.setdefault(name, "1")


def say(text: str) -> None:
    """One progress line on stdout, flushed (the job log shows it at once)."""
    print(f"[{time.strftime('%H:%M:%S')}] {text}", flush=True)


# -- arguments --------------------------------------------------------------------------------------

def _template_arg(text: str) -> tuple[str, Any]:
    key, sep, value = text.partition("=")
    if not sep or not key:
        raise argparse.ArgumentTypeError(f"{text!r} is not KEY=VALUE")
    lowered = value.lower()
    if lowered in ("true", "false"):
        return key, lowered == "true"
    try:
        return key, int(value)
    except ValueError:
        return key, value


def template_kwargs(pairs: Iterable[tuple[str, Any]] | None) -> dict[str, Any]:
    """The ``--template-arg`` pairs as keyword arguments of ``apply_chat_template``."""
    return dict(pairs or ())


def _positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"{value} is not 1 or more")
    return value


def _not_negative(text: str) -> int:
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError(f"{value} is less than 0")
    return value


def _fraction(text: str) -> float:
    value = float(text)
    if not 0 < value < 1:
        raise argparse.ArgumentTypeError(f"{value} is not between 0 and 1")
    return value


def parse_layer_range(text: str) -> tuple[int, int]:
    """``A-B`` (0-based, both included) as ``(A, B)``; a single ``A`` is ``(A, A)``."""
    first, sep, last = text.partition("-")
    try:
        start, end = int(first), int(last) if sep else int(first)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a layer range like 12-19") from None
    if start < 0 or end < start:
        raise argparse.ArgumentTypeError(f"{text!r}: the range must be A-B with 0 <= A <= B")
    return start, end


def _positive_float(text: str) -> float:
    value = float(text)
    if not value > 0:
        raise argparse.ArgumentTypeError(f"{value} is not above 0")
    return value


def _not_negative_float(text: str) -> float:
    value = float(text)
    if value < 0:
        raise argparse.ArgumentTypeError(f"{value} is less than 0")
    return value


def _common(parser: argparse.ArgumentParser, precision: str = "fp32") -> None:
    parser.add_argument("--data", required=True, type=Path, metavar="DIR",
                        help="the dataset folder (datasets.load_dataset reads it) with a ShareGPT 'conversations' column: "
                             "a list of {from, value}")
    parser.add_argument("--max-seq", type=_positive, default=512, metavar="TOKENS",
                        help="cut each rendered conversation to this many tokens (default 512)")
    parser.add_argument("--precision", choices=PRECISIONS, default=precision,
                        help=f"compute in float32 or under 16-bit autocast (default {precision}); weights stay float32")
    parser.add_argument("--template-arg", type=_template_arg, action="append", metavar="KEY=VALUE",
                        help="a keyword for the tokenizer's apply_chat_template (true/false/integers are typed), "
                             "e.g. enable_thinking=false; repeatable")


def prune_parser() -> argparse.ArgumentParser:
    """The arguments of ``prune.py``."""
    parser = argparse.ArgumentParser(
        prog="prune.py",
        description="Remove one contiguous block of transformer layers from a causal language model and save the "
                    "shorter model and its tokenizer (save_pretrained, float32) with prune.json. Without --layers, "
                    "the block is chosen among those that spare the first --keep-first and the last --keep-last "
                    "layers: with --choose loss (default) the one whose removal gives the lowest mean token loss "
                    "on --choose-rows rows before the held-out tail; with --choose distance the one whose input and "
                    "output hidden states (last token, over --samples rows) have the smallest mean angular "
                    "distance, arccos(cos)/pi. Both tables go to prune.json.")
    parser.add_argument("--model", required=True, type=Path, metavar="DIR", help="the model folder (the teacher)")
    parser.add_argument("--out", required=True, type=Path, metavar="DIR", help="where the pruned model goes")
    how = parser.add_mutually_exclusive_group()
    how.add_argument("--fraction", type=_fraction, default=0.25,
                     help="the share of layers to remove, rounded to the nearest count, a half up (default 0.25)")
    how.add_argument("--remove", type=_positive, metavar="N", help="remove N layers")
    how.add_argument("--layers", type=parse_layer_range, metavar="A-B",
                     help="remove exactly layers A..B (0-based, both included); its loss and the distances are "
                          "still measured")
    parser.add_argument("--choose", choices=CHOICES, default="loss",
                        help="how the block is chosen: loss (default; every allowed block is skipped in turn and "
                             "scored) or distance")
    parser.add_argument("--choose-rows", type=_positive, default=64, metavar="ROWS",
                        help="rows the loss of each block is scored on (default 64)")
    parser.add_argument("--samples", type=_positive, default=256,
                        help="rows the angular distances are measured on (default 256)")
    parser.add_argument("--keep-first", type=_not_negative, default=1, metavar="K",
                        help="never remove the first K layers (default 1)")
    parser.add_argument("--keep-last", type=_positive, default=1, metavar="K",
                        help="never remove the last K layers (default 1, at least 1)")
    parser.add_argument("--seed", type=int, default=0, help="the seed of the row samples (default 0)")
    _common(parser)
    return parser


def evaluate_parser() -> argparse.ArgumentParser:
    """The arguments of ``evaluate.py``."""
    parser = argparse.ArgumentParser(
        prog="evaluate.py",
        description="Score one or more causal language models on the held-out tail of a chat dataset: mean token "
                    "cross-entropy and perplexity over every token of each rendered conversation and over the "
                    "tokens of its assistant messages, the token counts, seconds and parameter counts, and the "
                    "greedy answers to a fixed set of chat prompts. Writes --out (JSON) and prints a table.")
    parser.add_argument("--model", required=True, action="append", type=Path, metavar="DIR",
                        help="a model folder (repeat for several; the first is the reference in the table)")
    parser.add_argument("--out", required=True, type=Path, metavar="FILE.json", help="the report file")
    parser.add_argument("--rows", type=_positive, default=200,
                        help="score the first ROWS held-out rows (default 200)")
    parser.add_argument("--max-new-tokens", type=_positive, default=96, metavar="TOKENS",
                        help="the answer length cap of each prompt (default 96)")
    _common(parser)
    return parser


class _TrainParser(argparse.ArgumentParser):
    """Checks that argparse cannot express (a budget is given, a batch holds the longest row) and the
    ``--save-minutes`` default that depends on ``--minutes``."""

    def parse_known_args(self, args: Sequence[str] | None = None,  # type: ignore[override]
                         namespace: argparse.Namespace | None = None) -> tuple[argparse.Namespace, list[str]]:
        parsed, extra = super().parse_known_args(args, namespace)
        if parsed.minutes is None and parsed.steps is None:
            self.error("give the training budget: --minutes M, --steps N or both")
        if parsed.batch_tokens < parsed.max_seq:
            self.error(f"--batch-tokens {parsed.batch_tokens} is below --max-seq {parsed.max_seq}: a batch must hold "
                       "the longest row")
        if parsed.save_minutes is None:
            parsed.save_minutes = save_minutes_default(parsed.minutes)
        return parsed, extra


def train_parser() -> argparse.ArgumentParser:
    """The arguments of ``train.py``."""
    parser = _TrainParser(
        prog="train.py",
        description="Train every weight of a student (float32 weights and optimizer state, --precision autocast) to "
                    "reproduce a frozen teacher on the dataset rows before the held-out tail: KL(teacher || student) "
                    "of the next-token distributions over real tokens, the cosine distance between student and "
                    "teacher hidden states at the layers prune.json's 'keep' maps, and optionally cross-entropy on "
                    "the data. AdamW with warmup and a cosine decay over the budget (--minutes and/or --steps, "
                    "whichever ends first), checkpoints every --save-minutes in OUT/checkpoints (the last 2 kept), "
                    "--resume continues the newest. Ends with the student in OUT (save_pretrained, float32, with "
                    "the tokenizer) and OUT/train.json.")
    parser.add_argument("--teacher", required=True, type=Path, metavar="DIR", help="the teacher model folder")
    parser.add_argument("--student", required=True, type=Path, metavar="DIR",
                        help="the student model folder (prune's --out, with prune.json)")
    parser.add_argument("--out", required=True, type=Path, metavar="DIR",
                        help="where the trained student, train.json and checkpoints/ go")
    budget = parser.add_argument_group("budget (at least one; training ends at whichever comes first)")
    budget.add_argument("--minutes", type=_positive_float, metavar="M",
                        help="wall-clock minutes of the training loop, evaluations included, loading and checkpoint "
                             "writing excluded; a resumed run counts the minutes already trained")
    budget.add_argument("--steps", type=_positive, metavar="N", help="optimizer steps in all")
    batch = parser.add_argument_group("batches")
    batch.add_argument("--batch-tokens", type=_positive, default=4096, metavar="TOKENS",
                       help="padded tokens (rows x longest row) per micro-batch, rows of similar length together "
                            "(default 4096); lower it on an out-of-memory error")
    batch.add_argument("--accumulate", type=_positive, default=4, metavar="K",
                       help="micro-batches per optimizer step (default 4)")
    losses = parser.add_argument_group("losses")
    losses.add_argument("--kl-weight", type=_not_negative_float, default=1.0, metavar="W",
                        help="weight of KL(teacher || student), times temperature squared (default 1)")
    losses.add_argument("--temperature", type=_positive_float, default=1.0, metavar="T",
                        help="softmax temperature of both distributions in the KL term (default 1)")
    losses.add_argument("--hidden-weight", type=_not_negative_float, default=1.0, metavar="W",
                        help="weight of the hidden-state loss (default 1); 0 trains without it and without prune.json")
    losses.add_argument("--hidden-states", choices=HIDDEN_STATES, default="boundary",
                        help="which hidden states are matched: boundary (default: the state entering the first "
                             "layer after each removed block, and the last layer's output), final (the last layer's "
                             "output) or all (the state entering every student layer, and the last output)")
    losses.add_argument("--ce-weight", type=_not_negative_float, default=0.0, metavar="W",
                        help="weight of cross-entropy on the data (default 0: the teacher is the target; it is "
                             "logged anyway)")
    optimizer = parser.add_argument_group("optimizer")
    optimizer.add_argument("--lr", type=_positive_float, default=2e-4,
                           help="the peak learning rate (default 2e-4); the best rate differs between models: compare "
                                "short runs at a few rates (e.g. 1e-4, 2e-4, 5e-4) on the held-out loss")
    optimizer.add_argument("--min-lr-ratio", type=_not_negative_float, default=0.1, metavar="R",
                           help="the learning rate at the end of the budget, as a share of --lr (default 0.1)")
    optimizer.add_argument("--warmup-steps", type=_not_negative, default=100, metavar="N",
                           help="linear warmup to --lr over the first N steps (default 100) or the first "
                                f"{WARMUP_SHARE * 100:.0f} %% of the budget, whichever ends first; the cosine starts after it")
    optimizer.add_argument("--weight-decay", type=_not_negative_float, default=0.0, metavar="W",
                           help="AdamW weight decay (default 0)")
    optimizer.add_argument("--clip", type=_positive_float, default=1.0, metavar="NORM",
                           help="clip the gradient norm to NORM (default 1)")
    progress = parser.add_argument_group("logging, evaluation and checkpoints")
    progress.add_argument("--log-steps", type=_positive, default=25, metavar="N",
                          help="one progress line every N steps (default 25)")
    progress.add_argument("--eval-minutes", type=_positive_float, default=5.0, metavar="M",
                          help="score the student on --eval-rows held-out rows every M minutes and at the end "
                               "(default 5)")
    progress.add_argument("--eval-rows", type=_positive, default=64, metavar="ROWS",
                          help="the first ROWS held-out rows (default 64)")
    progress.add_argument("--save-minutes", type=_positive_float, metavar="M",
                          help="write a checkpoint every M minutes and at the end (default: a third of --minutes, "
                               "at most 10; 10 with --steps alone); after a slow write the next one waits longer, "
                               f"so writing takes at most about {SAVE_SHARE * 100:.0f} %% of the training time")
    progress.add_argument("--resume", action="store_true",
                          help="continue from the newest readable checkpoint in OUT/checkpoints, with the same data, "
                               "batch and precision arguments; a larger budget than before moves the learning rate "
                               "back up along the curve")
    parser.add_argument("--seed", type=int, default=0, help="the seed of the row order (default 0)")
    _common(parser, precision="bf16")
    return parser


#: The parser of each script, by the name ``schu-colab distill`` knows it under.
PARSERS = {"prune": prune_parser, "evaluate": evaluate_parser, "train": train_parser}


# -- pure logic -------------------------------------------------------------------------------------

def held_out_count(total: int) -> int:
    """How many rows at the end of a ``total``-row dataset are held out."""
    return min(HELD_OUT_ROWS, int(total * HELD_OUT_SHARE))


def split_rows(total: int) -> tuple[range, range]:
    """``(train, held_out)`` row index ranges of a ``total``-row dataset; held-out is the tail."""
    cut = total - held_out_count(total)
    return range(0, cut), range(cut, total)


def sample_rows(rows: range, count: int, seed: int) -> list[int]:
    """``count`` row indices drawn from ``rows`` with ``seed`` (all of them when there are fewer), sorted."""
    if count >= len(rows):
        return list(rows)
    return sorted(random.Random(seed).sample(rows, count))


def to_messages(row: dict[str, Any]) -> list[dict[str, str]]:
    """The chat messages of a ShareGPT row (a ``conversations`` list of ``{from, value}``) as ``{"role",
    "content"}``; turns with an unknown speaker or empty text are left out. A row without such a list, or
    with no message left, raises ``ValueError``."""
    value = row.get("conversations")
    if not isinstance(value, (list, tuple)) or not all(isinstance(turn, dict) and "from" in turn for turn in value):
        raise ValueError(f"the row has no 'conversations' list of {{from, value}} (its keys: {', '.join(map(str, row))})")
    messages = []
    for turn in value:
        role, text = ROLES.get(str(turn.get("from")).lower()), turn.get("value")
        if role and isinstance(text, str) and text.strip():
            messages.append({"role": role, "content": text})
    if not messages:
        raise ValueError("the row holds no message with text")
    return messages


def content_spans(text: str, messages: Sequence[dict[str, str]], ends: Sequence[str] = (),
                  role: str = "assistant") -> tuple[list[tuple[int, int]], int]:
    """``(spans, missing)``: the character spans in the rendered ``text`` of the ``role`` messages, found in
    order, each running on over the first of ``ends`` (end-of-turn markers) that follows it after optional
    whitespace, so the stop token is part of the turn; and how many ``role`` messages were not found (the
    template changed their text)."""
    spans: list[tuple[int, int]] = []
    missing = 0
    position = 0
    for message in messages:
        content = message["content"].strip()
        found = text.find(content, position) if content else -1
        if found < 0:
            missing += message["role"] == role
            continue
        position = found + len(content)
        rest = text[position:]
        gap = len(rest) - len(rest.lstrip())
        marker = next((end for end in ends if end and rest[gap:].startswith(end)), None)
        if marker:
            position += gap + len(marker)
        if message["role"] == role:
            spans.append((found, position))
    return spans, missing


def mask_from_offsets(offsets: Sequence[tuple[int, int]], spans: Sequence[tuple[int, int]]) -> list[bool]:
    """Per token (``(start, end)`` character offsets), whether it starts inside one of ``spans``."""
    return [any(start <= begin < end for start, end in spans) and finish > begin for begin, finish in offsets]


def remove_count(layers: int, fraction: float | None = None, remove: int | None = None) -> int:
    """How many of ``layers`` layers to remove: ``remove``, or ``fraction`` of them rounded to the nearest
    count (a half rounds up, so 25 % of 30 is 8)."""
    count = remove if remove is not None else math.floor(layers * (fraction or 0.0) + 0.5)
    if not 1 <= count < layers:
        raise ValueError(f"removing {count} of {layers} layers leaves no model; choose 1 to {layers - 1}")
    return count


def candidate_starts(layers: int, count: int, keep_first: int, keep_last: int) -> list[int]:
    """The first layer of every block of ``count`` layers that spares the first ``keep_first`` and the last
    ``keep_last`` layers."""
    return list(range(keep_first, layers - keep_last - count + 1))


def choose_block(scores: dict[int, float], layers: int, count: int, keep_first: int, keep_last: int) -> int:
    """The start of the allowed block (:func:`candidate_starts`) with the smallest score (loss or distance; the
    earliest on a tie)."""
    allowed = [start for start in candidate_starts(layers, count, keep_first, keep_last) if start in scores]
    if not allowed:
        raise ValueError(f"no block of {count} layers fits between the first {keep_first} and the last {keep_last} "
                         f"of {layers}; lower --keep-first or the count")
    return min(allowed, key=lambda start: (scores[start], start))


def shorten_config(values: dict[str, Any], layers: int, keep: Sequence[int]) -> dict[str, Any]:
    """The config entries to change when only the layers ``keep`` (indices) of ``layers`` remain: the layer
    count and every per-layer list, cut to the kept layers. A list is per-layer when its key names layers
    (holds ``layer``, as ``layer_types`` does) and it has one entry per layer."""
    changed: dict[str, Any] = {}
    for key, value in values.items():
        if ("layer" in key.lower() and key != "num_hidden_layers" and isinstance(value, (list, tuple))
                and len(value) == layers):
            changed[key] = type(value)(value[index] for index in keep)
    changed["num_hidden_layers"] = len(keep)
    return changed


def parameter_report(total: int, embedding: int) -> dict[str, Any]:
    """Parameter counts as the reports give them: total, embedding (input and, when not tied, output),
    the rest, and the embedding share."""
    return {"total": total, "embedding": embedding, "non_embedding": total - embedding,
            "embedding_share": round(embedding / total, 4) if total else 0.0}


def hidden_pairs(keep: Sequence[int], teacher_layers: int, which: str = "boundary") -> list[tuple[int, int]]:
    """``(student state, teacher state)`` pairs to match. State ``j`` of a model is the hidden state entering its
    layer ``j``; state ``layers`` is the last layer's output. Student layer ``i`` is teacher layer ``keep[i]``, so
    student state ``j`` corresponds to teacher state ``keep[j]``, and the last outputs correspond. ``boundary``:
    the states entering the first student layer after each removed block (where the layers before it must
    make up for the block) and the last outputs; ``final``: the last outputs; ``all``: every state but the
    embeddings (state 0), and the last outputs."""
    layers = len(keep)
    if not keep or list(keep) != sorted(set(keep)) or keep[0] < 0 or keep[-1] >= teacher_layers:
        raise ValueError(f"keep {list(keep)} is not an increasing list of layers of a {teacher_layers}-layer teacher")
    if which not in HIDDEN_STATES:
        raise ValueError(f"no hidden-state choice {which!r} (known: {', '.join(HIDDEN_STATES)})")
    if which == "all":
        inner = list(range(1, layers))
    elif which == "boundary":
        inner = [j for j in range(1, layers) if keep[j] != keep[j - 1] + 1]
    else:
        inner = []
    return [(j, keep[j]) for j in inner] + [(layers, teacher_layers)]


def save_minutes_default(minutes: float | None) -> float:
    """The ``--save-minutes`` default: a third of ``minutes`` (so a short run checkpoints mid-run), at most 10;
    10 without a time budget."""
    return 10.0 if minutes is None else min(10.0, minutes / 3)


class BudgetClock:
    """The seconds counted against ``--minutes``: ``prior`` (trained before a resume) plus the time since the clock
    was made, less the time spent in :meth:`excluded` blocks (checkpoint writing, whose speed is the disk's)."""

    def __init__(self, prior: float = 0.0, now: Any = time.monotonic) -> None:
        self.prior, self.now, self.began, self.left_out = prior, now, now(), 0.0

    def elapsed(self) -> float:
        """The counted seconds so far."""
        return self.prior + self.now() - self.began - self.left_out

    @contextlib.contextmanager
    def excluded(self) -> Iterator[None]:
        """Leave the ``with`` body's seconds out of :meth:`elapsed`."""
        began = self.now()
        try:
            yield
        finally:
            self.left_out += self.now() - began


def next_save_at(now: float, save_minutes: float, write_seconds: float, share: float = SAVE_SHARE) -> float:
    """When (budget seconds) the periodic checkpoint after one written at ``now`` in ``write_seconds`` is due:
    ``save_minutes`` later, or later still so writing takes at most ``share`` of the time."""
    return now + max(save_minutes * 60.0, write_seconds / share)


def warmup_factor(step: int, progress: float, warmup_steps: int) -> float:
    """The warmup's share of the peak learning rate at optimizer step ``step`` (0-based) and budget share
    ``progress``: linear to 1 over ``warmup_steps`` steps or over the first :data:`WARMUP_SHARE` of the budget,
    whichever ends first."""
    if not warmup_steps:
        return 1.0
    return min(1.0, max((step + 1) / warmup_steps, progress / WARMUP_SHARE))


def lr_factor(step: int, progress: float, warmup_steps: int, min_ratio: float, warmup_end: float | None) -> float:
    """The learning rate of optimizer step ``step`` (0-based) as a share of the peak. Until the warmup has ended
    (``warmup_end`` is None) it is :func:`warmup_factor`; after it, a cosine from 1 down to ``min_ratio`` over the
    rest of the budget, from ``warmup_end`` (the budget share at which the warmup reached 1) to 1. ``progress`` is
    the budget share used (:func:`budget_progress`), so with a time budget the decay follows the clock."""
    if warmup_end is None:
        return warmup_factor(step, progress, warmup_steps)
    share = 1.0 if warmup_end >= 1.0 else (progress - warmup_end) / (1.0 - warmup_end)
    share = min(max(share, 0.0), 1.0)
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * share))


def budget_progress(step: int, seconds: float, steps: int | None, minutes: float | None) -> float:
    """The share of the budget used after ``step`` optimizer steps and ``seconds`` of training: the larger of
    the step share and the time share (the budget ends at whichever comes first)."""
    shares = []
    if steps is not None:
        shares.append(step / steps)
    if minutes is not None:
        shares.append(seconds / (minutes * 60.0))
    if not shares:
        raise ValueError("no budget: give --minutes or --steps")
    return max(shares)


def pack_batches(lengths: Sequence[int], budget: int) -> list[list[int]]:
    """Positions in ``lengths`` grouped into batches, longest rows first, each batch as many rows as fit with
    rows x its longest row <= ``budget`` padded tokens (a row longer than ``budget`` gets a batch of its own)."""
    order = sorted(range(len(lengths)), key=lambda position: (-lengths[position], position))
    batches: list[list[int]] = []
    for position in order:
        if batches and (len(batches[-1]) + 1) * lengths[batches[-1][0]] <= budget:
            batches[-1].append(position)
        else:
            batches.append([position])
    return batches


def epoch_batches(lengths: Sequence[int], budget: int, seed: int, epoch: int,
                  window: int = WINDOW_ROWS) -> list[list[int]]:
    """The batches of one epoch over the rows ``0..len(lengths)-1``: the rows shuffled with ``(seed, epoch)``, cut
    into windows of ``window`` rows, each window packed by length (:func:`pack_batches`), and the batches of
    every window shuffled together. The same arguments give the same batches, so a position in the list
    marks where a resumed run goes on."""
    generator = random.Random(f"{seed}/{epoch}")
    order = list(range(len(lengths)))
    generator.shuffle(order)
    batches = []
    for begin in range(0, len(order), window):
        rows = order[begin:begin + window]
        batches.extend([rows[position] for position in batch]
                       for batch in pack_batches([lengths[row] for row in rows], budget))
    generator.shuffle(batches)
    return batches


def checkpoint_name(step: int) -> str:
    """The file name of the checkpoint after optimizer step ``step``."""
    return f"step-{step:08d}.pt"


def _checkpoint_step(name: str) -> int | None:
    stem, dot, suffix = name.partition(".")
    if dot and suffix == "pt" and stem.startswith("step-") and stem[5:].isdigit():
        return int(stem[5:])
    return None


def checkpoints_by_step(names: Iterable[str]) -> list[str]:
    """The complete checkpoint file names among ``names`` (partial ``.tmp`` files and others left out), oldest first."""
    found = [name for name in names if _checkpoint_step(name) is not None]
    return sorted(found, key=lambda name: _checkpoint_step(name) or 0)


def stale_checkpoints(names: Iterable[str], keep: int = KEEP_CHECKPOINTS) -> list[str]:
    """The checkpoint file names to delete so that the newest ``keep`` remain."""
    ordered = checkpoints_by_step(names)
    return ordered[:max(len(ordered) - keep, 0)]


def resume_order(names: Iterable[str]) -> list[str]:
    """The complete checkpoint file names among ``names``, newest first: the order ``--resume`` tries them in."""
    return checkpoints_by_step(names)[::-1]


def partial_checkpoints(names: Iterable[str]) -> list[str]:
    """The names among ``names`` of checkpoint files a killed save left behind (``step-N.pt.tmp``)."""
    return sorted(name for name in names if name.endswith(".tmp") and _checkpoint_step(name[:-4]) is not None)


def unreadable_name(name: str) -> str:
    """The name a checkpoint that does not load is renamed to, so rotation and ``--resume`` pass it by."""
    return f"{name}.unreadable"


def resume_conflicts(saved: dict[str, Any], now: dict[str, Any]) -> list[str]:
    """The :data:`RESUME_FIXED` arguments whose values differ between the checkpoint's run and this one."""
    return [key for key in RESUME_FIXED if saved.get(key) != now.get(key)]


def chunk_rows(vocabulary: int, elements: int = 1 << 25) -> int:
    """Token positions per chunk of the logit losses so one float32 ``[chunk, vocabulary]`` tensor holds about
    ``elements`` values (128 MiB by default), at least 16."""
    return max(16, elements // max(vocabulary, 1))


# -- torch, transformers, datasets (imported when called) -------------------------------------------

def device() -> str:
    """``cuda`` when a GPU is there, else ``cpu``."""
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def autocast(precision: str, where: str) -> Any:
    """The autocast context of ``precision`` (a no-op for ``fp32``)."""
    import contextlib

    import torch
    if precision == "fp32":
        return contextlib.nullcontext()
    return torch.autocast(where, dtype=torch.bfloat16 if precision == "bf16" else torch.float16)


def load_model(folder: Path, where: str) -> tuple[Any, Any]:
    """``(model, tokenizer)`` from ``folder``, the model in float32 on ``where``, in eval mode."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(folder)
    model = AutoModelForCausalLM.from_pretrained(folder, dtype=torch.float32).to(where)
    model.eval()
    return model, tokenizer


def open_dataset(folder: Path) -> Any:
    """The ``train`` split (or the first) of the dataset in ``folder`` (``datasets.load_dataset`` on the folder)."""
    import datasets
    found = datasets.load_dataset(str(folder))
    return found["train"] if "train" in found else found[next(iter(found))]


def tokenize_row(tokenizer: Any, row: dict[str, Any], max_seq: int, kwargs: dict[str, Any],
                 offsets: bool = False) -> tuple[dict[str, Any], str, list[dict[str, str]]]:
    """``(tokens, text, messages)`` of one row: its messages rendered with the chat template (which holds any
    special tokens) and cut to ``max_seq`` tokens. A row that does not fit raises ``ValueError`` (or the
    template's own error)."""
    messages = to_messages(row)
    text = tokenizer.apply_chat_template(messages, tokenize=False, **kwargs)
    tokens = tokenizer(text, add_special_tokens=False, truncation=True, max_length=max_seq,
                       return_offsets_mapping=offsets)
    return tokens, text, messages


def _tokenize_batch(batch: dict[str, list[Any]], tokenizer: Any, max_seq: int,
                    kwargs: dict[str, Any]) -> dict[str, list[Any]]:
    ids = []
    for values in zip(*batch.values()):
        try:
            ids.append(tokenize_row(tokenizer, dict(zip(batch, values)), max_seq, kwargs)[0]["input_ids"])
        except Exception:  # a row that is not ShareGPT, or a template that refuses its role order: length 0
            ids.append([])
    return {"input_ids": ids, "length": [len(found) for found in ids]}


def tokenize_rows(rows: Any, indices: range, tokenizer: Any, max_seq: int, kwargs: dict[str, Any]) -> Any:
    """The rows ``indices`` of the dataset ``rows`` as a dataset of ``input_ids`` and ``length`` (0 for a row
    :func:`tokenize_row` refuses), one row each in the same order, made in parallel processes
    (``datasets.map``, which caches the result for a later run)."""
    subset = rows.select(indices)
    return subset.map(_tokenize_batch, batched=True, batch_size=256, num_proc=min(8, os.cpu_count() or 1),
                      remove_columns=subset.column_names,
                      fn_kwargs={"tokenizer": tokenizer, "max_seq": max_seq, "kwargs": kwargs},
                      desc="tokenizing")


def decoder_layers(model: Any) -> tuple[str, Any]:
    """``(dotted name, module list)`` of the model's transformer layers: the ``nn.ModuleList`` with one entry
    per ``config.num_hidden_layers`` (the shortest name when there are several)."""
    import torch
    layers = model.config.num_hidden_layers
    found = [(name, module) for name, module in model.named_modules()
             if isinstance(module, torch.nn.ModuleList) and len(module) == layers]
    if not found:
        raise ValueError(f"no nn.ModuleList of {layers} layers (config.num_hidden_layers) in the model")
    return min(found, key=lambda pair: (pair[0].count("."), pair[0]))


def count_parameters(model: Any) -> dict[str, Any]:
    """:func:`parameter_report` of ``model`` (each tensor counted once, so tied embeddings count once)."""
    total = sum(parameter.numel() for parameter in model.parameters())
    tensors = {id(model.get_input_embeddings().weight): model.get_input_embeddings().weight.numel()}
    output = model.get_output_embeddings()
    if output is not None:
        tensors.setdefault(id(output.weight), output.weight.numel())
    return parameter_report(total, sum(tensors.values()))


def end_markers(tokenizer: Any) -> list[str]:
    """The tokenizer's eos token and the :data:`END_OF_TURN` tokens it knows, longest first."""
    vocabulary = tokenizer.get_vocab()
    found = {marker for marker in END_OF_TURN if marker in vocabulary}
    if tokenizer.eos_token:
        found.add(tokenizer.eos_token)
    return sorted(found, key=len, reverse=True)


def reload_check(model: Any, folder: Any, samples: list[list[int]], where: str) -> dict[str, Any]:
    """Load ``folder`` with AutoModelForCausalLM and compare it with ``model``: loading problems (missing,
    unexpected or mismatched keys), whether every tensor of the state dicts is equal, and the largest logit
    difference on ``samples``."""
    import torch
    from transformers import AutoModelForCausalLM
    reloaded, info = AutoModelForCausalLM.from_pretrained(folder, dtype=torch.float32, output_loading_info=True)
    reloaded.to(where).eval()
    problems = {key: [str(item) for item in value] for key, value in info.items() if value}
    ours, theirs = model.state_dict(), reloaded.state_dict()
    equal = ours.keys() == theirs.keys() and all(torch.equal(ours[key], theirs[key]) for key in ours)
    difference = 0.0
    with torch.no_grad():
        for ids in samples:
            batch = torch.tensor([ids], device=where)
            difference = max(difference, float((model(input_ids=batch, use_cache=False).logits
                                                - reloaded(input_ids=batch, use_cache=False).logits).abs().max()))
    return {"loading_problems": problems, "state_dict_equal": equal, "max_logit_difference": difference,
            "ok": not problems and equal}
