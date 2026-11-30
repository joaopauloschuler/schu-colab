"""Shared parts of the distillation scripts that ``schu-colab distill`` runs on a Colab VM.

This module imports only the standard library at the top: the argument parsers and the pure logic
(held-out split, the dataset layout, rows to chat messages, the block choice from a distance table, the layer
count to remove, the per-layer config lists, parameter accounting, the training schedule, batches,
checkpoint names and the student-to-teacher hidden-state map) run without torch, so ``schu-colab`` can
check script arguments and print ``--help`` on a computer without torch. The functions that need
torch, transformers or datasets import them when called.

- **Held-out rows**: the last :func:`held_out_count` rows of the dataset (in the order
  ``datasets.load_dataset`` gives them). ``prune`` measures on rows before them and ``evaluate`` reads
  only them; ``train`` trains only on the rows before them (and scores a few held-out rows, without
  gradients, to log progress).
- **Layouts** (:data:`FORMATS`, decided once by :func:`detect_layout` from the column names and the
  first rows, or given with ``--format`` and ``--column``): ``sharegpt``, a list of ``{from, value}``
  (``human``/``user``, ``gpt``/``assistant``, ``system``); ``messages``, a list of ``{role, content}``;
  ``text``, a string. Chat rows become ``{"role", "content"}`` lists (:func:`to_messages`) rendered with
  the model's own chat template; text rows are tokenized as the tokenizer does raw text. A row with no
  text, a chat row with a speaker outside :data:`ROLES` or a turn without text, and one the template
  refuses are skipped and counted (:class:`SkipRow`, :class:`Skips`; more than half stops the script); a
  row of another shape stops the script, naming it.
- **Row limit**: ``--max-rows N`` reads only the first N rows of the split; the held-out tail is taken
  from those.
- **Benchmarks** (``benchmark.py``): the task groups (:data:`TASK_GROUPS`), the walk from an lm-eval name to its
  tasks and their Hub dataset repos, the gated-dataset check (an injected fetcher), and the report from
  lm-eval's results documents and sample records: headline metric, chance levels, runs of different shot
  counts merged, paired differences between models, the table.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import random
import re
import time
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import Any, NamedTuple

#: Rows at the end of the dataset that measurement and training never read.
HELD_OUT_ROWS = 1000
#: The share of the dataset the held-out tail may take at most (a small dataset keeps most rows).
HELD_OUT_SHARE = 0.1
#: The dataset layouts the scripts read, and what each column holds.
FORMATS = {"sharegpt": "a list of {from, value}", "messages": "a list of {role, content}", "text": "a string"}
#: The column a layout is read from when several columns hold it and --column is not given.
DEFAULT_COLUMNS = {"sharegpt": "conversations", "messages": "messages", "text": "text"}
#: The first rows :func:`detect_layout` looks at.
DETECT_ROWS = 16
#: The first rows :func:`open_rows` reads with :func:`row_content` before any model loads.
CHECK_ROWS = 512
#: The largest share of rows a script may skip (:class:`Skips`).
MAX_SKIP_SHARE = 0.5
#: A dataset folder above this many bytes gets a hint to read it with ``--max-rows``.
LARGE_FOLDER_BYTES = 1 << 30
#: Why ``evaluate`` gives no assistant score for text rows.
NO_TURNS = "text rows have no assistant turns; only the loss over all tokens applies"
#: ShareGPT speaker names and ``messages`` roles, and the chat roles they become; a row with any other speaker is
#: skipped (:func:`to_messages`).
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
RESUME_FIXED = ("teacher", "student", "data", "format", "column", "max_rows", "max_seq", "batch_tokens", "accumulate",
                "seed", "template_arg", "precision")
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


#: The environment variables that carry a Hugging Face token.
TOKEN_VARIABLES = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HF_API_TOKEN")
#: Where :func:`no_token` points the stored-token files: a path that does not exist.
NO_TOKEN_FILE = "/nonexistent/schu-colab-no-token"


def no_token(environ: Any = None) -> None:
    """Let Hugging Face libraries download (``benchmark``'s task datasets) without any token: in ``environ`` (default
    ``os.environ``) the token variables and the offline switches removed, the stored token disabled
    (``HF_HUB_DISABLE_IMPLICIT_TOKEN=1``) and the stored-token files pointed at :data:`NO_TOKEN_FILE`
    (``HF_TOKEN_PATH``, ``HF_STORED_TOKENS_PATH``)."""
    environ = os.environ if environ is None else environ
    for name in (*TOKEN_VARIABLES, "HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE"):
        environ.pop(name, None)
    environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    environ["HF_TOKEN_PATH"] = environ["HF_STORED_TOKENS_PATH"] = NO_TOKEN_FILE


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
    data = parser.add_argument_group("dataset")
    data.add_argument("--data", required=True, type=Path, metavar="DIR",
                      help="the dataset folder: one datasets.load_dataset reads (a Hugging Face dataset repo), or "
                           "parquet, jsonl/json, csv, txt or zipped txt files (txt: one row per line)")
    data.add_argument("--format", choices=tuple(FORMATS),
                      help="the layout of the rows: sharegpt (a list of {from, value}), messages (a list of {role, "
                           "content}) or text (a string, tokenized as is: no chat template, no roles); default: "
                           "detected from the columns and the first rows")
    data.add_argument("--column", metavar="NAME",
                      help="the column the rows are read from (default: the one that holds the layout; "
                           "conversations, messages or text when several do)")
    data.add_argument("--max-rows", type=_positive, metavar="N",
                      help="read only the first N rows of the dataset; the held-out tail is taken from them, so give "
                           "prune, train and evaluate the same N (default: every row)")
    parser.add_argument("--max-seq", type=_positive, default=512, metavar="TOKENS",
                        help="cut each rendered conversation or text to this many tokens (default 512)")
    parser.add_argument("--precision", choices=PRECISIONS, default=precision,
                        help=f"compute in float32 or under 16-bit autocast (default {precision}); weights stay float32")
    parser.add_argument("--template-arg", type=_template_arg, action="append", metavar="KEY=VALUE",
                        help="a keyword for the tokenizer's apply_chat_template (true/false/integers are typed), "
                             "e.g. enable_thinking=false; repeatable; text rows use no template (evaluate's answers "
                             "still do)")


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
        description="Score one or more causal language models on the held-out tail of a dataset: mean token "
                    "cross-entropy and perplexity over every token of each rendered conversation or text and over "
                    "the tokens of its assistant messages (none for text rows), the token counts, seconds and "
                    "parameter counts, and the greedy answers to a fixed set of chat prompts. Writes --out (JSON) "
                    "and prints a table.")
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


class TaskGroup(NamedTuple):
    """A ``benchmark.py`` task group: lm-eval task names and the few-shot count they run with."""
    tasks: tuple[str, ...]
    shots: int


#: ``benchmark.py``'s task groups: shortcuts for lists of lm-eval task names (any other task can be named too).
TASK_GROUPS = {
    "quick": TaskGroup(("boolq", "piqa", "truthfulqa_mc2", "arc_easy", "winogrande", "hellaswag", "openbookqa",
                        "arc_challenge", "lambada_openai"), 0),
    "long": TaskGroup(("mmlu", "gsm8k"), 5),
}
#: ``benchmark``'s default batch size (fixed, so a model's scores do not depend on a batch-size probe).
BATCH_SIZE = 32
#: The default largest batch of lm-eval's automatic batch size (``--batch-size auto``).
MAX_BATCH_SIZE = 64
_TASK_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.\-]*")


def _task_list(text: str) -> list[str]:
    names = [name.strip() for name in text.split(",")]
    for name in names:
        if not _TASK_NAME.fullmatch(name):
            raise argparse.ArgumentTypeError(f"{name!r} is not a task or group name (a comma-separated list such as "
                                             "quick,mmlu)")
    return names


def _batch_size(text: str) -> int | str:
    return "auto" if text == "auto" else _positive(text)


def benchmark_parser() -> argparse.ArgumentParser:
    """The arguments of ``benchmark.py``."""
    groups = "; ".join(f"{name}: {', '.join(group.tasks)} ({group.shots}-shot)" for name, group in TASK_GROUPS.items())
    parser = argparse.ArgumentParser(
        prog="benchmark.py",
        description="Score causal language models on lm-evaluation-harness tasks (lm-eval, installed by "
                    "`schu-colab setup NAME --preset lm-eval`), every model with the same prompts (no chat template), "
                    "the same dtype and the same few-shot counts, each loaded from its folder once. Tasks whose "
                    "dataset is gated on the Hugging Face Hub are refused before any model loads (no token is used); "
                    "lm-eval downloads the task datasets. Writes --out (JSON: per task its metric, documents, chance "
                    "level; per model each score with its stderr and, for every model after the first, the "
                    "difference from the first with a paired stderr), lm-eval's results per model next to it, and "
                    f"prints a table. Task groups: {groups}.")
    parser.add_argument("--model", required=True, action="append", type=Path, metavar="DIR",
                        help="a model folder (repeat for several; the first is the reference the others are compared "
                             "with)")
    parser.add_argument("--tasks", required=True, type=_task_list, metavar="NAMES",
                        help="comma-separated task group names (" + ", ".join(TASK_GROUPS) + ") and lm-eval task or "
                             "group names, e.g. quick,mmlu (`python3 -m lm_eval ls tasks` on the VM lists them)")
    parser.add_argument("--out", required=True, type=Path, metavar="FILE.json", help="the report file")
    parser.add_argument("--num-fewshot", type=_not_negative, metavar="N",
                        help="few-shot examples for every task (default: the group's count; a task named by itself "
                             "takes lm-eval's default for it)")
    parser.add_argument("--limit", type=_positive, metavar="N",
                        help="a quick check only: score the first N documents of each task (of each subtask of a "
                             "group such as mmlu); default: every document")
    parser.add_argument("--precision", choices=PRECISIONS, default="fp32",
                        help="the dtype every model's weights are loaded in (default fp32; bf16 falls back to fp32 "
                             "when the GPU has no bfloat16). In bf16 or fp16 a score depends on which documents share "
                             "a batch, so it changes with the batch size")
    parser.add_argument("--batch-size", type=_batch_size, default=BATCH_SIZE, metavar="N|auto",
                        help=f"documents per batch, the same for every model (default {BATCH_SIZE}); auto lets "
                             "lm-eval probe the largest batch that fits, per model, which in bf16 or fp16 makes scores "
                             "depend on the batch composition")
    parser.add_argument("--max-batch-size", type=_positive, default=MAX_BATCH_SIZE, metavar="N",
                        help=f"the largest batch --batch-size auto may choose (default {MAX_BATCH_SIZE})")
    return parser


#: The parser of each script, by the name ``schu-colab distill`` knows it under.
PARSERS = {"prune": prune_parser, "evaluate": evaluate_parser, "train": train_parser, "benchmark": benchmark_parser}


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


def data_files(folder: Path) -> list[Path]:
    """The files under ``folder`` (links followed), ``.cache`` and ``.git`` left out, sorted."""
    return sorted(path for path in folder.rglob("*") if path.is_file()
                  and not {".cache", ".git"} & set(path.relative_to(folder).parts))


def folder_listing(folder: Path, shown: int = 12) -> str:
    """The files under ``folder`` (:func:`data_files`) with their sizes, for an error text: the first ``shown`` and
    how many more."""
    found = data_files(folder)
    if not found:
        return "no files"
    parts = [f"{path.relative_to(folder)} ({path.stat().st_size:,} bytes)" for path in found[:shown]]
    more = f" and {len(found) - shown} more" if len(found) > shown else ""
    return ", ".join(parts) + more


def folder_signature(folder: Path) -> str:
    """The names, sizes and modification times of the files under ``folder``: a cache key that changes when a
    file does."""
    return ";".join(f"{path.relative_to(folder)}:{path.stat().st_size}:{path.stat().st_mtime_ns}"
                    for path in data_files(folder))


class LayoutError(ValueError):
    """The dataset's layout cannot be told, or is not the one asked for."""


class SkipRow(ValueError):
    """A row of the right layout that is not used: no text, a speaker outside :data:`ROLES`, a turn without text,
    or one the chat template refuses; the message is the reason."""


class Layout(NamedTuple):
    """How rows are read: the :data:`FORMATS` key and the column, and whether they were ``detected`` (else given)."""
    format: str
    column: str
    detected: bool = True

    def as_dict(self) -> dict[str, Any]:
        """The layout as the reports give it."""
        return {"format": self.format, "column": self.column, "detected": self.detected}


def value_layout(value: Any) -> str | None:
    """The :data:`FORMATS` key whose shape ``value`` (one row's column) has, or None. A turn has a key when its value
    is not None (Arrow gives every turn of a column every key any turn has, the others None)."""
    if isinstance(value, str):
        return "text"
    if isinstance(value, (list, tuple)) and value and all(isinstance(turn, dict) for turn in value):
        if all(turn.get("from") is not None for turn in value):
            return "sharegpt"
        if all(turn.get("role") is not None for turn in value):
            return "messages"
    return None


def is_empty(value: Any) -> bool:
    """Whether one row's column holds nothing: None, an empty list or an empty string."""
    return value is None or (isinstance(value, (list, tuple, str)) and not value)


def describe_value(value: Any) -> str:
    """A short description of one row's column for error texts: ``a list of {from, value}``, ``a string``, ``int``..."""
    found = value_layout(value)
    if found:
        return FORMATS[found]
    if value is None:
        return "null"
    if isinstance(value, (list, tuple)):
        if not value:
            return "an empty list"
        if all(isinstance(item, dict) for item in value):
            keys = sorted({str(key) for item in value for key, held in item.items() if held is not None})
            return "a list of {" + ", ".join(keys) + "}"
        return f"a list of {type(value[0]).__name__}"
    return type(value).__name__


def column_layout(values: Sequence[Any]) -> str | None:
    """The layout every one of ``values`` (a column over the first rows) has, empty values left out; None when
    they differ or none is left."""
    found = {value_layout(value) for value in values if not is_empty(value)}
    return found.pop() if len(found) == 1 else None


def describe_column(values: Sequence[Any]) -> str:
    """What a column holds over the first rows: its layout, ``mixed: ...`` when the values differ in shape, or
    ``empty``."""
    kinds = list(dict.fromkeys(describe_value(value) for value in values if not is_empty(value)))
    if not kinds:
        return "empty"
    return kinds[0] if len(kinds) == 1 else "mixed: " + ", ".join(kinds)


def describe_columns(columns: Sequence[str], sample: Sequence[dict[str, Any]]) -> str:
    """``name (what it holds), ...`` of the dataset's columns over the first rows, for error texts."""
    return ", ".join(f"{name} ({describe_column([row.get(name) for row in sample])})" for name in columns) or "none"


def detect_layout(columns: Sequence[str], sample: Sequence[dict[str, Any]], format: str | None = None,
                  column: str | None = None) -> Layout:
    """The :class:`Layout` of a dataset with ``columns``, judged on ``sample`` (its first rows). ``format`` and
    ``column`` (``--format``, ``--column``) override the guess and are checked against the rows (both given are
    taken as they are when the sampled values are all empty). Without ``column``: the one column holding a chat
    layout (sharegpt or messages; with ``format``, that one) wins, the one named in :data:`DEFAULT_COLUMNS` when
    several do; text is read only from a column named ``text``. Anything else raises :class:`LayoutError` naming
    the columns found and the flags."""
    if not sample:
        raise LayoutError("the dataset has no rows")
    found = describe_columns(columns, sample)
    flags = f"give it with --format {'|'.join(FORMATS)} and --column NAME"
    layouts = {name: column_layout([row.get(name) for row in sample]) for name in columns}
    if column is not None:
        if column not in columns:
            raise LayoutError(f"--column {column} is not a column of the dataset; its columns: {found}")
        held = layouts[column]
        if format is not None and held is None and all(is_empty(row.get(column)) for row in sample):
            return Layout(format, column, detected=False)
        if format is not None and held != format:
            raise LayoutError(f"--column {column} does not hold the {format} layout ({FORMATS[format]}); "
                              f"its columns: {found}")
        if held is None:
            known = "; ".join(f"{key}: {text}" for key, text in FORMATS.items())
            raise LayoutError(f"--column {column} holds none of the layouts ({known}); its columns: {found}")
        return Layout(held, column, detected=False)
    if format == "text" or (format is None and not any(layouts[name] in ("sharegpt", "messages") for name in columns)):
        if layouts.get("text") == "text":
            return Layout("text", "text", detected=format is None)
        if format == "text":
            raise LayoutError(f"no column named text holds a string; its columns: {found}; name one with --column NAME")
        raise LayoutError("cannot tell the dataset's layout: no column holds a conversation (a list of {from, value} "
                          f"or {{role, content}}) and no string column is named text; its columns: {found}; {flags}")
    wanted = [format] if format is not None else ["sharegpt", "messages"]
    fits = [name for name in columns if layouts[name] in wanted]
    if len(fits) > 1:
        named = [name for name in fits if name == DEFAULT_COLUMNS[layouts[name]]]
        fits = named if len(named) == 1 else fits
    if len(fits) == 1:
        return Layout(layouts[fits[0]], fits[0], detected=format is None)
    what = "no column holds" if not fits else f"several columns ({', '.join(fits)}) hold"
    if format is not None:
        raise LayoutError(f"{what} the {format} layout ({FORMATS[format]}); its columns: {found}; "
                          "name one with --column NAME")
    raise LayoutError(f"cannot tell the dataset's layout: {what} a conversation; its columns: {found}; {flags}")


def to_messages(row: dict[str, Any], layout: Layout) -> list[dict[str, str]]:
    """The chat messages of a ``sharegpt`` or ``messages`` row as ``{"role", "content"}``. A row that is empty, has
    a turn whose speaker is not in :data:`ROLES` (such as ``tool``) or a turn without text raises
    :class:`SkipRow` naming it (the row is counted, not cut into another conversation); a column of another
    shape raises :class:`LayoutError`."""
    value = row.get(layout.column)
    if is_empty(value):
        raise SkipRow(f"the row's {layout.column!r} is empty")
    if layout.format not in ("sharegpt", "messages") or value_layout(value) != layout.format:
        raise LayoutError(f"{layout.column!r} holds {describe_value(value)}, not the {layout.format} layout "
                          f"({FORMATS.get(layout.format, '?')}); give the layout with --format and --column")
    speaker, words = ("from", "value") if layout.format == "sharegpt" else ("role", "content")
    messages = []
    for position, turn in enumerate(value):
        name, text = turn.get(speaker), turn.get(words)
        role = ROLES.get(str(name).lower())
        if role is None:
            raise SkipRow(f"turn {position} has the speaker {name!r}, not one of {', '.join(sorted(set(ROLES)))}")
        if not isinstance(text, str) or not text.strip():
            raise SkipRow(f"turn {position} ({name}) has no text ({describe_value(text) if not isinstance(text, str) else 'blank'})")
        messages.append({"role": role, "content": text})
    return messages


def row_text(row: dict[str, Any], layout: Layout) -> str:
    """The text of a ``text`` row; a null or blank one raises :class:`SkipRow`, another shape :class:`LayoutError`."""
    value = row.get(layout.column)
    if value is None or (isinstance(value, str) and not value.strip()):
        raise SkipRow(f"the row's {layout.column!r} is {'null' if value is None else 'blank'}")
    if not isinstance(value, str):
        raise LayoutError(f"{layout.column!r} holds {describe_value(value)}, not the text layout (a string); "
                          "give the layout with --format and --column")
    return value


def row_content(row: dict[str, Any], layout: Layout, index: int | None = None) -> list[dict[str, str]] | str:
    """The messages (chat layouts) or the text of one row; :class:`SkipRow` or :class:`LayoutError` as
    :func:`to_messages` and :func:`row_text` raise them, the latter naming the row ``index`` when given."""
    try:
        return row_text(row, layout) if layout.format == "text" else to_messages(row, layout)
    except LayoutError as error:
        if index is None:
            raise
        raise LayoutError(f"row {index}: {error}") from None


class Skips:
    """The rows a script skipped (:class:`SkipRow`, or under 2 tokens) among those it read, and the first reason."""

    def __init__(self, what: str) -> None:
        self.what, self.read, self.skipped, self.first = what, 0, 0, None

    def kept(self) -> None:
        """Count a row used."""
        self.read += 1

    def skip(self, reason: str, index: int | None = None) -> None:
        """Count a row skipped for ``reason``."""
        self.read += 1
        self.skipped += 1
        if self.first is None:
            self.first = reason if index is None else f"row {index}: {reason}"

    def share(self) -> float:
        """The skipped share of the rows read."""
        return self.skipped / self.read if self.read else 0.0

    def as_dict(self) -> dict[str, Any]:
        """The counts and the first reason, as the reports give them."""
        return {"read": self.read, "skipped": self.skipped, "share": round(self.share(), 4), "first_reason": self.first}

    def summary(self) -> str:
        """One line for the log."""
        line = f"{self.what}: {self.skipped:,} of {self.read:,} rows skipped ({self.share() * 100:.1f} %)"
        return line + (f"; the first: {self.first}" if self.first else "")

    def check(self, limit: float = MAX_SKIP_SHARE) -> None:
        """Stop the script when no row was read or more than ``limit`` of them were skipped."""
        if not self.read:
            raise SystemExit(f"{self.what}: no rows to read")
        if self.share() > limit:
            raise SystemExit(f"{self.summary()}; more than {limit * 100:.0f} % skipped: check the layout "
                             "(--format, --column) and the chat template (--template-arg)")


_MISSING = object()


def run_record(report: dict[str, Any]) -> dict[str, Any]:
    """The data arguments a ``prune.json`` or ``train.json`` records: ``data``, ``layout`` (``format/column``) and
    ``max_rows``, each only when the report holds it."""
    args = report.get("args", {})
    found: dict[str, Any] = {}
    data = report.get("data", args.get("data"))
    if data is not None:
        found["data"] = str(Path(data))
    if isinstance(report.get("layout"), dict):
        found["layout"] = f"{report['layout'].get('format')}/{report['layout'].get('column')}"
    rows = report.get("max_rows", args.get("max_rows", _MISSING))
    if rows is not _MISSING:
        found["max_rows"] = rows
    return found


def run_conflicts(report: dict[str, Any], data: Path, layout: Layout, max_rows: int | None) -> list[str]:
    """The flags to pass so that this run reads the rows the run of ``report`` read: one entry per difference in
    ``--data``, the resolved layout or ``--max-rows``, with this run's value."""
    found = run_record(report)
    conflicts = []
    if "data" in found and found["data"] != str(Path(data)):
        conflicts.append(f"--data {found['data']} (now {data})")
    if "layout" in found and found["layout"] != f"{layout.format}/{layout.column}":
        given_format, given_column = found["layout"].split("/", 1)
        conflicts.append(f"--format {given_format} --column {given_column} (now {layout.format}/{layout.column})")
    if "max_rows" in found and found["max_rows"] != max_rows:
        conflicts.append(f"--max-rows {found['max_rows'] if found['max_rows'] else 'left out'} "
                         f"(now {max_rows if max_rows else 'left out'})")
    return conflicts


def check_run(folder: Path, data: Path, layout: Layout, max_rows: int | None) -> Path | None:
    """Stop the script when the ``train.json`` (else ``prune.json``) in the model ``folder`` records other data
    arguments than these (:func:`run_conflicts`): the held-out tail depends on them. Returns the report checked,
    or None when the folder holds neither."""
    for name in ("train.json", "prune.json"):
        path = folder / name
        if path.is_file():
            conflicts = run_conflicts(json.loads(path.read_text(encoding="utf-8")), data, layout, max_rows)
            if conflicts:
                raise SystemExit(f"{path} comes from a run on other rows: pass {'; '.join(conflicts)}. The held-out "
                                 "tail is the end of the rows read, so other values would score or train on rows "
                                 "that run trained on or measured")
            return path
    return None


def load_hint(error: str, max_rows: int | None, folder_bytes: int) -> str:
    """Advice to add to ``datasets.load_dataset``'s error ``error`` for a folder of ``folder_bytes`` bytes."""
    hints = []
    if "Config name is missing" in error:
        hints.append("the folder's README.md declares several configs and no default: download only the data "
                     "files you want into a folder of their own (recipe hf items with file:), or give --data "
                     "the folder of one config inside it")
    if max_rows is None and folder_bytes > LARGE_FOLDER_BYTES:
        hints.append(f"the folder holds {folder_bytes / 2 ** 30:.1f} GiB: --max-rows N reads only the first N rows")
    return "".join(f"; {hint}" for hint in hints)


def describe_layout(layout: Layout) -> str:
    """The layout in words for logs and error texts."""
    return (f"layout {layout.format} ({FORMATS[layout.format]}) in column {layout.column!r}, "
            f"{'detected; --format and --column override it' if layout.detected else 'as given'}")


def part_scores(sums: dict[str, float], counts: dict[str, int], layout: Layout) -> dict[str, Any]:
    """``evaluate``'s scores per part (``all``, ``assistant``) from cross-entropy sums and token counts: loss,
    perplexity and tokens, None where no token was counted; text rows also get the reason the assistant
    part is None (``why``)."""
    result: dict[str, Any] = {}
    for part in sums:
        loss = sums[part] / counts[part] if counts[part] else None
        result[part] = {"loss": None if loss is None else round(loss, 5),
                        "perplexity": None if loss is None else round(math.exp(loss), 3), "tokens": counts[part]}
    if layout.format == "text" and "assistant" in result:
        result["assistant"]["why"] = NO_TURNS
    return result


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
    """The :data:`RESUME_FIXED` arguments whose values differ between the checkpoint's run and this one (an
    argument the checkpoint does not record, from a run before it existed, is not compared). ``train`` records
    the resolved layout under ``format`` and ``column``, so a detected layout and the same one given match."""
    return [key for key in RESUME_FIXED if key in saved and saved[key] != now.get(key)]


class ChosenTask(NamedTuple):
    """One task ``benchmark.py`` runs: the lm-eval task or group ``name``, the ``--tasks`` item it came from
    (``given``, a group name or the name itself), its :data:`TASK_GROUPS` group (None for a task named by
    itself) and its few-shot count (None: lm-eval's default for the task)."""
    name: str
    given: str
    group: str | None
    shots: int | None


def expand_tasks(items: Sequence[str], num_fewshot: int | None = None) -> list[ChosenTask]:
    """The ``--tasks`` items with the :data:`TASK_GROUPS` names expanded, each task once (its first mention wins),
    in order. The shots: ``num_fewshot`` when given, else the group's, else None."""
    chosen: dict[str, ChosenTask] = {}
    for item in items:
        group = TASK_GROUPS.get(item)
        for name in group.tasks if group else (item,):
            shots = num_fewshot if num_fewshot is not None else group.shots if group else None
            chosen.setdefault(name, ChosenTask(name, item, item if group else None, shots))
    return list(chosen.values())


def unknown_tasks(names: Iterable[str], known: Sequence[str]) -> list[str]:
    """One line for each of ``names`` that is not in ``known`` (lm-eval's task, group and tag names), with the
    closest known names."""
    import difflib
    present = set(known)
    lines = []
    for name in names:
        if name not in present:
            close = difflib.get_close_matches(name, known, n=3, cutoff=0.6)
            lines.append(f"{name!r} is not an lm-eval task, group or tag" + (f" (close: {', '.join(close)})" if close else ""))
    return lines


#: ``datasets`` builder names that read data files rather than a Hub dataset repo.
FILE_BUILDERS = ("json", "csv", "parquet", "text", "arrow")


class TaskEntry(NamedTuple):
    """What lm-eval's task index holds for a name: ``kind`` (``task``, ``group`` or ``tag``), the task's or
    group's resolved config (None for a tag) and, for a task, the tags it carries. Any other kind is read as a
    task."""
    kind: str
    config: dict[str, Any] | None
    tags: frozenset[str] = frozenset()


def leaf_tasks(name: str, index: dict[str, TaskEntry]) -> list[tuple[str, dict[str, Any]]]:
    """``(task, config)`` of every task ``name`` stands for: itself (a task), the members of a group (its config's
    ``task`` list: names, or inline configs), or every task carrying a tag; nested groups and tags expanded, each
    task once."""
    found: dict[str, dict[str, Any]] = {}

    def walk(item: str | dict[str, Any], seen: frozenset[str]) -> None:
        if isinstance(item, dict):
            inner = item.get("task")
            if isinstance(inner, str) and inner in index and not set(item) - {"task"}:
                walk(inner, seen)
            elif "group" in item:
                for member in _members(item):
                    walk(member, seen)
            elif isinstance(inner, str):
                found.setdefault(inner, item)
            return
        if item in seen:
            return
        entry = index.get(item)
        if entry is None:
            raise KeyError(item)
        if entry.kind == "group":
            for member in _members(entry.config or {}):
                walk(member, seen | {item})
        elif entry.kind == "tag":
            for other, held in index.items():
                if held.kind == "task" and item in held.tags:
                    walk(other, seen | {item})
        else:
            found.setdefault(item, entry.config or {})

    walk(name, frozenset())
    return list(found.items())


def _members(config: dict[str, Any]) -> list[str | dict[str, Any]]:
    members = config.get("task", [])
    return [members] if isinstance(members, (str, dict)) else list(members)


def dataset_repo(config: dict[str, Any]) -> str | None:
    """The Hub dataset repo a task config reads (``dataset_path``), or None when it names none or a ``datasets``
    file builder (:data:`FILE_BUILDERS`) or a local path."""
    path = config.get("dataset_path")
    if not isinstance(path, str) or not path or path in FILE_BUILDERS or path.startswith(("/", ".")):
        return None
    return path


HF_DATASET_API = "https://huggingface.co/api/datasets/"


def gated_problems(repos: dict[str, str | None], fetch: Any) -> dict[str, str]:
    """Per task of ``repos`` (task -> Hub dataset repo) whose dataset is not openly readable (gated, private,
    missing, unreachable, or not known), the reason. ``fetch(url)`` returns the Hub API's JSON for a URL (no
    token) and raises on an HTTP or network error. Each repo is asked once."""
    answers: dict[str, str | None] = {}
    problems = {}
    for task, repo in repos.items():
        if repo is None:
            problems[task] = "its lm-eval config names no Hub dataset repo, so it cannot be checked for gating"
            continue
        if repo not in answers:
            try:
                info = fetch(HF_DATASET_API + repo)
                gated = info.get("gated", False)
                answers[repo] = (f"is gated ({gated})" if gated else "is private" if info.get("private") else None)
            except Exception as error:  # an HTTP error (401/404: gated, private or missing) or no network
                answers[repo] = f"cannot be read without a token or is unreachable ({type(error).__name__}: {error})"
        if answers[repo]:
            problems[task] = f"the dataset {repo} {answers[repo]}"
    return problems


class PlanError(ValueError):
    """``--tasks`` that cannot be run as given; the message names the fix."""


class Plan(NamedTuple):
    """How ``benchmark.py`` runs ``--tasks``: the report ``rows`` (groups of :data:`TASK_GROUPS` and lm-eval tags
    expanded, each name once), each row's ``leaves`` (task -> config), the ``runs`` (few-shot count -> the names
    given to one ``simple_evaluate`` call; a row whose tasks all lie in another row is scored inside it, never
    twice) and, per row, whether its score is the mean over all its documents (``pooled``: a task, or a group
    weighted by size at every level)."""
    rows: list[ChosenTask]
    leaves: dict[str, dict[str, dict[str, Any]]]
    runs: dict[int | None, list[str]]
    pooled: dict[str, bool]


def size_weighted(name: str, index: dict[str, TaskEntry]) -> bool:
    """Whether the group ``name`` scores the mean over all its documents: every ``aggregate_metric_list`` entry
    of it and of each group inside it has ``weight_by_size`` true (lm-eval's default when the key is left out; a
    task or a tag is pooled; a group without the list reports no score)."""
    entry = index.get(name)
    if entry is None or entry.kind != "group":
        return True
    aggregates = (entry.config or {}).get("aggregate_metric_list") or []
    if not aggregates or not all(isinstance(item, dict) and item.get("weight_by_size", True) is True
                                for item in aggregates):
        return False
    return all(size_weighted(member, index) for member in _members(entry.config or {}) if isinstance(member, str))


def _shots(row: ChosenTask, config: dict[str, Any]) -> int:
    """The few-shot count lm-eval uses for a task of ``row``: the row's, else the task config's, else 0."""
    return row.shots if row.shots is not None else int(config.get("num_fewshot") or 0)


def plan_tasks(items: Sequence[str], num_fewshot: int | None, index: dict[str, TaskEntry]) -> Plan:
    """The :class:`Plan` of ``--tasks`` ``items`` over lm-eval's task ``index`` (every name known). A task that two
    items stand for is scored once; :class:`PlanError` when it would get two few-shot counts, or when two items
    share some tasks but neither holds all of the other's."""
    rows: list[ChosenTask] = []
    for chosen in expand_tasks(items, num_fewshot):
        if index[chosen.name].kind == "tag":
            rows.extend(chosen._replace(name=leaf) for leaf, _ in leaf_tasks(chosen.name, index))
        else:
            rows.append(chosen)
    leaves = {row.name: dict(leaf_tasks(row.name, index)) for row in rows}
    counts: dict[str, dict[int, str]] = {}
    for row in rows:
        for leaf, config in leaves[row.name].items():
            counts.setdefault(leaf, {}).setdefault(_shots(row, config), row.given)
    for leaf, found in counts.items():
        if len(found) > 1:
            (first, one), (second, other) = list(found.items())[:2]
            raise PlanError(f"{leaf} would be scored {first}-shot (from {one}) and {second}-shot (from {other}): "
                            f"give only one of {one}, {other}, or --num-fewshot N for all")
    first: dict[str, ChosenTask] = {}
    for row in rows:
        first.setdefault(row.name, row)
    unique = list(first.values())
    run_rows: list[ChosenTask] = []
    for row in sorted(unique, key=lambda row: -len(leaves[row.name])):
        mine = set(leaves[row.name])
        if any(mine <= set(leaves[other.name]) for other in run_rows):
            continue
        clash = next((other for other in run_rows if mine & set(leaves[other.name])), None)
        if clash is not None:
            shared = sorted(mine & set(leaves[clash.name]))
            raise PlanError(f"{row.given} and {clash.given} share the tasks {', '.join(shared[:5])}"
                            f"{' and more' if len(shared) > 5 else ''} but neither holds all of the other's: give "
                            "only one of them, or the tasks one by one")
        run_rows.append(row)
    runs: dict[int | None, list[str]] = {}
    for row in unique:
        if row in run_rows:
            runs.setdefault(row.shots, []).append(row.name)
    return Plan(unique, {row.name: leaves[row.name] for row in unique}, runs,
                {row.name: size_weighted(row.name, index) for row in unique})


def uncheckable(config: dict[str, Any]) -> str | None:
    """Why a task config's dataset cannot be checked for gating, or None when it names a Hub dataset repo."""
    if config.get("class") is not None:
        return "a Python-class task: its dataset is set in code, so it cannot be checked for gating"
    if dataset_repo(config) is None:
        return ("its lm-eval config names no Hub dataset repo (a datasets file builder or a local path), so it "
                "cannot be checked for gating")
    return None


def remaining_tasks(plan: Plan, refused: Iterable[str]) -> tuple[list[str], list[str]]:
    """``(items, notes)``: the ``--tasks`` that run everything of ``plan`` but the ``refused`` tasks (an item
    untouched stays; a group or tag that lost a task gives its other tasks one by one), and a note for each
    :data:`TASK_GROUPS` group taken apart (its few-shot count must then be given)."""
    gone = set(refused)
    items: list[str] = []
    notes: list[str] = []
    by_given: dict[str, list[ChosenTask]] = {}
    for row in plan.rows:
        by_given.setdefault(row.given, []).append(row)
    for given, rows in by_given.items():
        if not any(gone & set(plan.leaves[row.name]) for row in rows):
            items.append(given)
            continue
        for row in rows:
            kept = [leaf for leaf in plan.leaves[row.name] if leaf not in gone]
            items.extend([row.name] if len(kept) == len(plan.leaves[row.name]) else kept)
        group = TASK_GROUPS.get(given)
        if group is not None and rows[0].shots is not None:
            notes.append(f"add --num-fewshot {rows[0].shots} for {given}'s {rows[0].shots}-shot")
    return list(dict.fromkeys(items)), notes


def stderr_key(metric: str) -> str:
    """The stderr key lm-eval gives a ``metric,filter`` key (``acc,none`` -> ``acc_stderr,none``)."""
    name, comma, filtered = metric.partition(",")
    return f"{name}_stderr{comma}{filtered}"


#: The metrics :func:`headline_metric` prefers, best first, and the filters.
HEADLINE_METRICS = ("acc_norm", "acc", "exact_match", "f1", "mcc", "em", "bleu")
HEADLINE_FILTERS = ("none", "strict-match", "flexible-extract")


def headline_metric(values: dict[str, Any]) -> str | None:
    """The ``metric,filter`` key a task's results are summarised by: the first of :data:`HEADLINE_METRICS` that
    the task has, with the first of :data:`HEADLINE_FILTERS` (else any filter); else its first numeric metric."""
    metrics = [key for key in values if "," in key and "_stderr," not in key and isinstance(values[key], (int, float))]
    for name in HEADLINE_METRICS:
        mine = [key for key in metrics if key.split(",", 1)[0] == name]
        for filtered in HEADLINE_FILTERS:
            if f"{name},{filtered}" in mine:
                return f"{name},{filtered}"
        if mine:
            return mine[0]
    return metrics[0] if metrics else None


def score_of(values: dict[str, Any], metric: str) -> dict[str, float | None]:
    """``{"score", "stderr"}`` of ``metric`` in one task's results (a stderr lm-eval gives as ``N/A`` is None)."""
    def number(found: Any) -> float | None:
        return float(found) if isinstance(found, (int, float)) and not isinstance(found, bool) else None

    return {"score": number(values.get(metric)), "stderr": number(values.get(stderr_key(metric)))}


#: The per-task maps of an lm-eval results document (a group's scores are under ``groups``, not ``results``).
RUN_KEYS = ("results", "groups", "n-shot", "n-samples", "configs", "higher_is_better", "versions", "group_subtasks",
            "samples")


def task_values(merged: dict[str, Any], task: str) -> dict[str, Any]:
    """The scores lm-eval gives ``task``: its ``results`` entry, or for a group its ``groups`` entry."""
    return (merged.get("results") or {}).get(task) or (merged.get("groups") or {}).get(task) or {}


#: Metrics whose task score is not the mean of per-document values, so no paired stderr applies.
NOT_MEAN_METRICS = ("perplexity", "word_perplexity", "byte_perplexity", "bits_per_byte", "bleu", "chrf", "ter")


def merge_runs(runs: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """lm-eval results documents of runs with different few-shot counts, merged into one: the per-task maps
    (:data:`RUN_KEYS`) joined; a task in two runs raises ValueError."""
    keys = RUN_KEYS
    merged: dict[str, Any] = {key: {} for key in keys}
    for run in runs:
        for key in keys:
            for task, value in (run.get(key) or {}).items():
                if task in merged[key]:
                    raise ValueError(f"{task} is in two lm-eval runs ({key})")
                merged[key][task] = value
    return merged


def subtasks(task: str, group_subtasks: dict[str, Sequence[str]]) -> list[str]:
    """The tasks whose documents ``task`` is scored on: itself, or for a group its tasks (nested groups expanded)."""
    members = group_subtasks.get(task)
    if not members:
        return [task]
    return [leaf for member in members for leaf in subtasks(member, group_subtasks)]


def doc_values(samples: dict[str, Sequence[dict[str, Any]]], tasks: Sequence[str], metric: str) -> dict[str, float]:
    """Per document (``task/doc_id``) the value of ``metric`` (``name,filter``) in lm-eval's sample records of
    ``tasks``; records of other filters and non-numeric values are left out."""
    name, _, filtered = metric.partition(",")
    found = {}
    for task in tasks:
        for record in samples.get(task, ()):
            value = record.get(name)
            if record.get("filter", "none") == filtered and isinstance(value, (int, float)) and not isinstance(value, bool):
                found[f"{task}/{record['doc_id']}"] = float(value)
    return found


def paired_difference(base: dict[str, float], other: dict[str, float]) -> dict[str, Any]:
    """The mean per-document difference ``other - base`` over the documents both score, its paired stderr (the
    sample standard deviation of the differences over sqrt(n)) and n; None values below 2 documents."""
    shared = sorted(base.keys() & other.keys())
    differences = [other[key] - base[key] for key in shared]
    count = len(differences)
    if count < 2:
        return {"difference": None, "stderr": None, "documents": count}
    mean = sum(differences) / count
    spread = math.sqrt(sum((value - mean) ** 2 for value in differences) / (count - 1))
    return {"difference": mean, "stderr": spread / math.sqrt(count), "documents": count}


def choice_records(samples: dict[str, Sequence[dict[str, Any]]], tasks: Sequence[str]) -> list[dict[str, Any]]:
    """``{"target", "choices"}`` of each document of ``tasks`` (one record per document: the first filter's):
    the target index and the continuations of a multiple-choice request (``arguments``, as lm-eval logs them)."""
    found = []
    for task in tasks:
        seen = set()
        for record in samples.get(task, ()):
            if record["doc_id"] in seen:
                continue
            seen.add(record["doc_id"])
            arguments = record.get("arguments") or []
            if isinstance(arguments, dict):
                arguments = list(arguments.values())
            choices = [list(pair.values())[1] if isinstance(pair, dict) else pair[1] for pair in arguments
                       if (isinstance(pair, dict) and len(pair) >= 2) or (isinstance(pair, (list, tuple)) and len(pair) >= 2)]
            found.append({"target": record.get("target"), "choices": choices})
    return found


def chance_levels(records: Sequence[dict[str, Any]]) -> dict[str, float | None]:
    """``chance``: the expected accuracy of a uniform random choice (mean of 1/choices per document), None unless
    every document has choices; ``majority``: when every document offers the same choices and its target is an
    index, the share of the most common target (always giving that answer), else None."""
    if not records or not all(record["choices"] for record in records):
        return {"chance": None, "majority": None}
    chance = sum(1 / len(record["choices"]) for record in records) / len(records)
    majority = None
    indices = all(isinstance(record["target"], int) and not isinstance(record["target"], bool) for record in records)
    if indices and len({tuple(record["choices"]) for record in records}) == 1:
        counts: dict[int, int] = {}
        for record in records:
            counts[record["target"]] = counts.get(record["target"], 0) + 1
        majority = max(counts.values()) / len(records)
    return {"chance": chance, "majority": majority}


def mean_metric(metric: str, configs: Sequence[dict[str, Any]]) -> bool:
    """Whether ``metric`` (``name,filter``) is a mean of per-document values in every one of the task ``configs``:
    its ``metric_list`` entry aggregates with ``mean``, or names no aggregation and the metric is not one of
    :data:`NOT_MEAN_METRICS` (lm-eval then takes the metric's default aggregation)."""
    name = metric.split(",", 1)[0]
    if not configs:
        return False
    for config in configs:
        entry = next((item for item in config.get("metric_list") or [] if isinstance(item, dict)
                      and item.get("metric") == name), None)
        if entry is None:
            return False
        aggregation = entry.get("aggregation")
        if not (aggregation == "mean" or (aggregation is None and name not in NOT_MEAN_METRICS)):
            return False
    return True


#: Why a group that averages its subtasks equally gets no paired stderr or pooled chance level.
EQUAL_WEIGHTS = ("the group averages its subtasks equally (weight_by_size false), so the mean over its documents "
                 "is another quantity: no paired stderr, no pooled chance level")


def task_summary(chosen: ChosenTask, merged: dict[str, Any], repos: Sequence[str | None],
                 pooled: bool = True) -> dict[str, Any]:
    """The report's entry for one task, from the first model's merged lm-eval results: group, shots run (lm-eval's
    ``n-shot``), headline metric and whether higher is better, dataset repos, documents scored, subtask count,
    the chance and majority levels for a multiple-choice task with lm-eval's own scoring (None otherwise), and
    whether models are compared document by document (``paired``; else ``why_unpaired``). ``pooled``: the
    task's score is the mean over all its documents (:attr:`Plan.pooled`); when not, there is no chance level
    and no pairing (:data:`EQUAL_WEIGHTS`)."""
    metric = headline_metric(task_values(merged, chosen.name))
    leaves = subtasks(chosen.name, merged["group_subtasks"])
    documents = sum(int((merged["n-samples"].get(leaf) or {}).get("effective", 0)) for leaf in leaves)
    configs = [merged["configs"].get(leaf, {}) for leaf in leaves]
    plain_choice = pooled and all(config.get("output_type") == "multiple_choice" and not config.get("process_results")
                                  for config in configs)
    levels = chance_levels(choice_records(merged["samples"], leaves)) if plain_choice else {"chance": None, "majority": None}
    shots = sorted({merged["n-shot"].get(leaf) for leaf in leaves if merged["n-shot"].get(leaf) is not None})
    name = (metric or "").split(",", 1)[0]
    higher = merged["higher_is_better"].get(chosen.name, {}).get(name)
    if higher is None and leaves:
        higher = merged["higher_is_better"].get(leaves[0], {}).get(name)
    if metric is None:
        why = "lm-eval reports no metric for it"
    elif not pooled:
        why = EQUAL_WEIGHTS
    elif not mean_metric(metric, configs):
        why = f"{metric} is not a mean of per-document values in its lm-eval config: no paired stderr"
    else:
        why = None
    return {"task": chosen.name, "given": chosen.given, "group": chosen.group,
            "shots": shots[0] if len(shots) == 1 else shots, "metric": metric, "higher_is_better": higher,
            "datasets": sorted({repo for repo in repos if repo}), "documents": documents,
            "subtasks": len(leaves) if leaves != [chosen.name] else 0, **levels, "paired": why is None,
            **({"why_unpaired": why} if why else {})}


def model_scores(merged: dict[str, Any], summaries: Sequence[dict[str, Any]]) -> dict[str, dict[str, float | None]]:
    """Per task of ``summaries`` (:func:`task_summary`), one model's score and stderr of the task's headline metric."""
    return {summary["task"]: score_of(task_values(merged, summary["task"]), summary["metric"] or "")
            for summary in summaries}


def model_docs(merged: dict[str, Any], summaries: Sequence[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Per task, one model's per-document values of the headline metric (:func:`doc_values` over its subtasks);
    empty for a task its summary marks as not ``paired``."""
    return {summary["task"]: doc_values(merged["samples"], subtasks(summary["task"], merged["group_subtasks"]),
                                        summary["metric"]) if summary["paired"] else {}
            for summary in summaries}


def compare(base: dict[str, Any], other: dict[str, Any], summaries: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per task, ``other``'s score minus ``base``'s (each ``{"scores", "docs"}``: :func:`model_scores`,
    :func:`model_docs`), with each model's document count and the paired stderr (:func:`paired_difference`). No
    stderr, with the reason (``why``), for a task not ``paired`` or when the two models scored different
    documents."""
    found = {}
    for summary in summaries:
        task = summary["task"]
        first, second = base["scores"][task]["score"], other["scores"][task]["score"]
        mine, theirs = base["docs"].get(task, {}), other["docs"].get(task, {})
        entry: dict[str, Any] = {"difference": None if first is None or second is None else second - first,
                                 "stderr": None, "documents": {"first": len(mine), "this": len(theirs)}}
        if not summary["paired"]:
            entry["why"] = summary["why_unpaired"]
        elif mine.keys() != theirs.keys():
            entry["why"] = (f"the models scored different documents ({len(mine)} and {len(theirs)}, "
                            f"{len(mine.keys() & theirs.keys())} shared): no paired stderr")
        else:
            entry["stderr"] = paired_difference(mine, theirs)["stderr"]
        found[task] = entry
    return found


def _cell(value: float | None, stderr: float | None, scale: float = 100.0, sign: bool = False) -> str:
    if value is None:
        return "-"
    text = f"{value * scale:+.1f}" if sign else f"{value * scale:.1f}"
    return text + (f" ± {stderr * scale:.1f}" if stderr is not None else "")


def benchmark_table(report: dict[str, Any]) -> str:
    """The job log's table: one line per task (shots, metric, documents, chance), each model's score ± stderr and,
    for every model after the first, its difference from the first ± the paired stderr. Metrics on a 0-1 scale
    are shown in percent; others (such as perplexity) as they are."""
    models = report["models"]
    head = f"{'task':<16} {'shots':>5} {'metric':<22} {'docs':>7} {'chance':>7}"
    for position, model in enumerate(models):
        head += f" {model['label'][:22]:>22}" + (f" {'diff':>14}" if position else "")
    lines = [head]
    for task in report["tasks"]:
        name = task["task"]
        ratio = all(0 <= (model["scores"].get(name, {}).get("score") or 0) <= 1 for model in models)
        scale = 100.0 if ratio else 1.0
        chance = "-" if task["chance"] is None else f"{task['chance'] * 100:.1f}"
        line = f"{name[:16]:<16} {str(task['shots']):>5} {str(task['metric'])[:22]:<22} {task['documents']:>7} {chance:>7}"
        for position, model in enumerate(models):
            found = model["scores"].get(name, {})
            line += f" {_cell(found.get('score'), found.get('stderr'), scale):>22}"
            if position:
                change = model["differences"].get(name, {})
                line += f" {_cell(change.get('difference'), change.get('stderr'), scale, sign=True):>14}"
        lines.append(line)
    majority = [f"{task['task']} {task['majority'] * 100:.1f}" for task in report["tasks"] if task["majority"] is not None]
    lines.append("scores in percent where the metric is 0-1; diff: model minus the first model, ± the paired stderr")
    if majority:
        lines.append("majority-class rate (always the most common answer): " + ", ".join(majority))
    reasons = {f"{task}: {change['why']}" for model in models[1:] for task, change in model["differences"].items()
               if "why" in change}
    lines.extend(f"note: {reason}" for reason in sorted(reasons))
    return "\n".join(lines)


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


def _first_rows(folder: str, count: int, signature: str) -> Iterator[dict[str, Any]]:
    """The first ``count`` rows of the dataset in ``folder``, streamed (``signature`` only keys the cache)."""
    import datasets
    found = datasets.load_dataset(folder, streaming=True)
    yield from (found["train"] if "train" in found else found[next(iter(found))]).take(count)


def open_dataset(folder: Path, max_rows: int | None = None) -> Any:
    """The ``train`` split (or the first) of the dataset in ``folder``, read by ``datasets.load_dataset`` (a
    Hugging Face dataset repo, or parquet, json/jsonl, csv, txt or zipped txt files). With ``max_rows``, only its
    first ``max_rows`` rows, streamed into a cached dataset (``Dataset.from_generator``, keyed by the folder's
    files), so a large dataset is not converted in full. A folder it cannot read stops the script naming what
    the folder holds."""
    import datasets
    if not folder.is_dir():
        raise SystemExit(f"--data {folder} is not a folder; give the dataset folder (a recipe's hf dest)")
    size = sum(path.stat().st_size for path in data_files(folder))
    if max_rows is None and size > LARGE_FOLDER_BYTES:
        say(f"{folder} holds {size / 2 ** 30:.1f} GiB; reading every row (--max-rows N reads only the first N)")
    try:
        if max_rows is None:
            found = datasets.load_dataset(str(folder))
            return found["train"] if "train" in found else found[next(iter(found))]
        streamed = datasets.load_dataset(str(folder), streaming=True)
        features = (streamed["train"] if "train" in streamed else streamed[next(iter(streamed))]).features
        return datasets.Dataset.from_generator(_first_rows, features=features, gen_kwargs={
            "folder": str(folder), "count": max_rows, "signature": folder_signature(folder)})
    except Exception as error:  # whatever datasets raises for a folder it cannot read
        text = f"{type(error).__name__}: {error}"
        raise SystemExit(f"--data {folder}: datasets.load_dataset cannot read it ({text}); the folder holds "
                         f"{folder_listing(folder)}; it reads a Hugging Face dataset repo or parquet, json/jsonl, csv, "
                         f"txt or zipped txt files{load_hint(text, max_rows, size)}") from None


@contextlib.contextmanager
def data_errors(data: Path) -> Iterator[None]:
    """Turn a :class:`LayoutError` in the ``with`` body into the script's exit message, naming ``--data``."""
    try:
        yield
    except LayoutError as error:
        raise SystemExit(f"--data {data}: {error}") from None


def open_rows(args: argparse.Namespace) -> tuple[Any, Layout]:
    """``(rows, layout)`` of ``--data``: :func:`open_dataset` (``--max-rows``), :func:`detect_layout` on its first
    rows with ``--format`` and ``--column``, and :func:`row_content` over the first :data:`CHECK_ROWS` rows, so a
    layout it cannot tell or a row of another shape stops the script before any model loads."""
    rows = open_dataset(args.data, args.max_rows)
    first = rows.select(range(min(CHECK_ROWS, len(rows)))).to_list()
    with data_errors(args.data):
        layout = detect_layout(rows.column_names, first[:DETECT_ROWS], args.format, args.column)
        for index, row in enumerate(first):
            with contextlib.suppress(SkipRow):
                row_content(row, layout, index)
    limit = f" (the first --max-rows {args.max_rows})" if args.max_rows else ""
    say(f"{args.data}: {len(rows):,} rows{limit}; {describe_layout(layout)}")
    return rows, layout


def tokenize_row(tokenizer: Any, row: dict[str, Any], layout: Layout, max_seq: int, kwargs: dict[str, Any],
                 offsets: bool = False, index: int | None = None) -> tuple[dict[str, Any], str, list[dict[str, str]]]:
    """``(tokens, text, messages)`` of one row cut to ``max_seq`` tokens. A chat row: its messages rendered with
    the chat template (which holds any special tokens). A text row: the text as the tokenizer encodes raw
    text (its own special tokens, such as a BOS), no messages. A row with nothing to score raises
    :class:`SkipRow` (a template refusal with the template's own message), one of another shape
    :class:`LayoutError` (naming ``index`` when given)."""
    content = row_content(row, layout, index)
    if isinstance(content, str):
        return tokenizer(content, truncation=True, max_length=max_seq, return_offsets_mapping=offsets), content, []
    try:
        text = tokenizer.apply_chat_template(content, tokenize=False, **kwargs)
    except Exception as error:  # the template's own refusal (a role order it does not take, a jinja error)
        raise SkipRow(f"the chat template refuses the row: {type(error).__name__}: {error}") from None
    tokens = tokenizer(text, add_special_tokens=False, truncation=True, max_length=max_seq,
                       return_offsets_mapping=offsets)
    return tokens, text, content


def encode(tokenizer: Any, rows: Any, indices: Iterable[int], layout: Layout, max_seq: int, kwargs: dict[str, Any],
           skips: Skips, offsets: bool = False) -> Iterator[tuple[int, dict[str, Any], str, list[dict[str, str]]]]:
    """``(index, tokens, text, messages)`` of each row ``indices`` that gives 2 tokens or more
    (:func:`tokenize_row`); the others are counted in ``skips``."""
    for index in indices:
        try:
            tokens, text, messages = tokenize_row(tokenizer, rows[index], layout, max_seq, kwargs, offsets, index)
        except SkipRow as reason:
            skips.skip(str(reason), index)
            continue
        if len(tokens["input_ids"]) < 2:
            skips.skip("fewer than 2 tokens", index)
            continue
        skips.kept()
        yield index, tokens, text, messages


def _tokenize_batch(batch: dict[str, list[Any]], positions: list[int], tokenizer: Any, layout: Layout,
                    max_seq: int, kwargs: dict[str, Any], first: int) -> dict[str, list[Any]]:
    ids, reasons = [], []
    for position, values in zip(positions, zip(*batch.values())):
        try:
            found = tokenize_row(tokenizer, dict(zip(batch, values)), layout, max_seq, kwargs, index=first + position)
            ids.append(found[0]["input_ids"])
            reasons.append("" if len(ids[-1]) >= 2 else "fewer than 2 tokens")
        except SkipRow as reason:
            ids.append([])
            reasons.append(str(reason))
    return {"input_ids": ids, "length": [len(found) for found in ids], "skip": reasons}


def tokenize_rows(rows: Any, indices: range, tokenizer: Any, layout: Layout, max_seq: int,
                  kwargs: dict[str, Any]) -> Any:
    """The rows ``indices`` of the dataset ``rows`` as a dataset of ``input_ids``, ``length`` and ``skip`` (the
    reason :func:`tokenize_row` skipped the row, or "fewer than 2 tokens"; empty for a row used), one row each in
    the same order, made in parallel processes (``datasets.map``, which caches the result for a later run). A
    row of another shape raises :class:`LayoutError` naming it."""
    subset = rows.select(indices)
    return subset.map(_tokenize_batch, batched=True, with_indices=True, batch_size=256,
                      num_proc=min(8, os.cpu_count() or 1), remove_columns=subset.column_names,
                      fn_kwargs={"tokenizer": tokenizer, "layout": layout, "max_seq": max_seq, "kwargs": kwargs,
                                 "first": indices.start},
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
