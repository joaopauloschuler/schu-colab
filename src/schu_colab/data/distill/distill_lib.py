"""Shared parts of the distillation scripts that ``schu-colab distill`` runs on a Colab VM.

This module imports only the standard library at the top: the argument parsers and the pure logic
(held-out split, the dataset layout, rows to chat messages, the block choice from a distance table, the greedy
rounds of layer dropping, the layer count to remove, the per-layer config lists, parameter accounting, the
training schedule, batches, checkpoint names and the student-to-teacher hidden-state map) run without torch,
so ``schu-colab`` can check script arguments and print ``--help`` on a computer without torch. The functions
that need torch, transformers or datasets import them when called.

- **Held-out rows**: :func:`held_out_count` rows drawn by :func:`held_out_rows`, one at a seeded random
  position in each of that many equal stretches of the rows read, so they spread over every file of the
  dataset; the seed is fixed (:data:`HELD_OUT_SEED`), so the three scripts draw the same rows whatever their
  ``--seed``. ``prune`` measures only on the other rows and ``evaluate`` reads only them; ``train`` trains
  only on the other rows (and scores a few held-out rows, without gradients, to log progress). The reports
  record the dataset (:func:`dataset_record`) and :func:`check_run` refuses a model from a run on other rows.
- **Layouts** (:data:`FORMATS`, decided once by :func:`detect_layout` from the column names and the
  first rows, or given with ``--format`` and ``--column``): ``sharegpt``, a list of ``{from, value}``
  (``human``/``user``, ``gpt``/``assistant``, ``system``); ``messages``, a list of ``{role, content}``;
  ``text``, a string. Chat rows become ``{"role", "content"}`` lists (:func:`to_messages`) rendered with
  the model's own chat template; text rows are tokenized as the tokenizer does raw text. A row with no
  text, a chat row with a speaker outside :data:`ROLES` or a turn without text, and one the template
  refuses are skipped and counted (:class:`SkipRow`, :class:`Skips`; more than half stops the script); a
  row of another shape stops the script, naming it.
- **Row limit**: ``--max-rows N`` reads N rows of the split: from a split of several files, a quota from the
  start of each file, in proportion to the files' rows (from the parquet metadata when every file is parquet)
  or else to their sizes (:func:`row_quotas`); from one file, its first N rows. The held-out rows are drawn
  from those.
- **Hub datasets**: ``--data hf:OWNER/REPO[/SUBFOLDER]`` (:class:`HubAddress`, ``--max-rows`` required) reads the
  rows straight from the Hub at the commit the Hub API lists (or the one the model's report records), without a
  token: parquet files by row groups (row counts from their footers), JSON lines files line by line from their
  start (:func:`open_hub`). The rows read are kept in the datasets cache on the VM, one copy per address, commit
  and ``--max-rows`` (:func:`hub_cache_key`), and the record names the commit and the rows taken from each file.
"""

from __future__ import annotations

import argparse
import bisect
import contextlib
import dataclasses
import hashlib
import json
import math
import os
import random
import re
import shutil
import sys
import time
import urllib.error
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import Any, NamedTuple

#: The shared Hub module's folder (``hub_lib``), synced beside this one (``schu_colab.scripts.ScriptFolder.shared``).
HUB_FOLDER = Path(__file__).resolve().parent.parent / "hub"
if str(HUB_FOLDER) not in sys.path:
    sys.path.append(str(HUB_FOLDER))
import hub_lib  # noqa: E402

#: Rows of the dataset that measurement and training never read.
HELD_OUT_ROWS = 1000
#: The share of the dataset the held-out rows may take at most (a small dataset keeps most rows).
HELD_OUT_SHARE = 0.1
#: The seed of the held-out sample, the same for every script and every ``--seed``.
HELD_OUT_SEED = "held-out"
#: How the held-out rows are drawn, as the reports record it (:func:`held_out_rows`).
HELD_OUT_SCHEME = "stratified: one row at a seeded position in each of count equal stretches of the rows read"
#: Elements of one float32 ``[tokens, vocabulary]`` logit tensor a scoring batch of ``prune`` may make (1 GiB).
SCORE_ELEMENTS = 1 << 28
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
#: How ``prune`` chooses what to remove: one block by loss or distance, or layers one at a time (greedy).
CHOICES = ("loss", "distance", "greedy")
#: The share of layers a block removes when neither ``--fraction``, ``--remove`` nor ``--layers`` is given.
DEFAULT_FRACTION = 0.25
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


def offline() -> None:
    """Make Hugging Face libraries read only local folders (no Hub calls, no token)."""
    for name in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE"):
        os.environ.setdefault(name, "1")


def hub_access(data: Path | HubAddress) -> None:
    """Before anything Hugging Face is imported: a dataset folder is read :func:`offline`; a ``hf:`` address
    needs the Hub, without any token (:func:`hub_lib.no_token`). Models load from local folders either way
    (:func:`load_model` passes ``local_files_only``)."""
    if isinstance(data, HubAddress):
        hub_lib.no_token()
    else:
        offline()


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
    data.add_argument("--data", required=True, type=data_source, metavar="DIR|hf:OWNER/REPO[/SUBFOLDER]",
                      help="the dataset folder: one datasets.load_dataset reads (a Hugging Face dataset repo), or "
                           "parquet, jsonl/json, csv, txt or zipped txt files (txt: one row per line); or hf:OWNER/REPO "
                           "or hf:OWNER/REPO/SUBFOLDER, a public ungated Hugging Face dataset read without downloading "
                           "it (its parquet or JSON lines files, at the commit the Hub lists; needs --max-rows)")
    data.add_argument("--format", choices=tuple(FORMATS),
                      help="the layout of the rows: sharegpt (a list of {from, value}), messages (a list of {role, "
                           "content}) or text (a string, tokenized as is: no chat template, no roles); default: "
                           "detected from the columns and the first rows")
    data.add_argument("--column", metavar="NAME",
                      help="the column the rows are read from (default: the one that holds the layout; "
                           "conversations, messages or text when several do)")
    data.add_argument("--max-rows", type=_positive, metavar="N",
                      help="read only N rows: from a dataset of several files, a share from the start of each file, in "
                           "proportion to its rows (parquet) or else its size, a file with fewer rows passing the rest "
                           "on; from one file, its first N rows. The "
                           "held-out rows are drawn from them, so give prune, train and evaluate the same N "
                           "(default: every row; required with a hf: --data)")
    parser.add_argument("--max-seq", type=_positive, default=512, metavar="TOKENS",
                        help="cut each rendered conversation or text to this many tokens (default 512)")
    parser.add_argument("--precision", choices=PRECISIONS, default=precision,
                        help=f"compute in float32 or under 16-bit autocast (default {precision}); weights stay float32")
    parser.add_argument("--template-arg", type=_template_arg, action="append", metavar="KEY=VALUE",
                        help="a keyword for the tokenizer's apply_chat_template (true/false/integers are typed), "
                             "e.g. enable_thinking=false; repeatable; text rows use no template (evaluate's answers "
                             "still do)")


class _DataParser(argparse.ArgumentParser):
    """A script parser that refuses a ``hf:`` ``--data`` without ``--max-rows``."""

    def parse_known_args(self, args: Sequence[str] | None = None,  # type: ignore[override]
                         namespace: argparse.Namespace | None = None) -> tuple[argparse.Namespace, list[str]]:
        parsed, extra = super().parse_known_args(args, namespace)
        if isinstance(getattr(parsed, "data", None), HubAddress) and parsed.max_rows is None:
            self.error(f"--data {parsed.data} needs --max-rows N: a Hub dataset is read in part, a share of N rows "
                       "from the start of its files (give prune, train and evaluate the same N)")
        return parsed, extra


class _PruneParser(_DataParser):
    """The checks between ``--choose`` and the other flags that argparse cannot express, and the block size
    default (``--fraction`` :data:`DEFAULT_FRACTION` when no block size is given)."""

    def parse_known_args(self, args: Sequence[str] | None = None,  # type: ignore[override]
                         namespace: argparse.Namespace | None = None) -> tuple[argparse.Namespace, list[str]]:
        parsed, extra = super().parse_known_args(args, namespace)
        rules = {"--max-loss": parsed.max_loss, "--max-loss-ratio": parsed.max_loss_ratio,
                 "--max-drops": parsed.max_drops}
        sizes = {"--fraction": parsed.fraction, "--remove": parsed.remove, "--layers": parsed.layers}
        if parsed.choose == "greedy":
            if parsed.remove is not None:
                self.error(f"use --max-drops {parsed.remove} instead of --remove {parsed.remove}: --choose greedy drops "
                           "layers one at a time and stops at --max-drops N, --max-loss X or --max-loss-ratio R")
            if parsed.fraction is not None:
                self.error(f"use --max-drops N instead of --fraction {parsed.fraction} (N layers: {parsed.fraction} times "
                           "the layer count): --choose greedy drops layers one at a time and stops at --max-drops N, "
                           "--max-loss X or --max-loss-ratio R")
            if parsed.layers is not None:
                self.error("--layers names the block to remove; --choose greedy chooses the layers itself: leave out "
                           "one of the two")
            if all(value is None for value in rules.values()):
                self.error("--choose greedy needs a stop rule: --max-drops N, --max-loss X, --max-loss-ratio R "
                           "(one or more; the first reached ends it)")
            if parsed.max_loss_ratio is not None and parsed.max_loss_ratio < 1:
                self.error(f"--max-loss-ratio {parsed.max_loss_ratio} is below 1: it would ask for a loss under the "
                           "teacher's own; give 1 or more")
        else:
            given = [flag for flag, value in rules.items() if value is not None]
            if given:
                self.error(f"{given[0]} is a stop rule of --choose greedy; with --choose {parsed.choose} give the "
                           "block size (--fraction, --remove or --layers)")
            if all(value is None for value in sizes.values()):
                parsed.fraction = DEFAULT_FRACTION
        return parsed, extra


def prune_parser() -> argparse.ArgumentParser:
    """The arguments of ``prune.py``."""
    parser = _PruneParser(
        prog="prune.py",
        description="Remove transformer layers from a causal language model and save the shorter model and its "
                    "tokenizer (save_pretrained, float32) with prune.json. --choose loss, distance or an explicit "
                    "--layers remove one contiguous block, chosen among those that spare the first --keep-first and "
                    "the last --keep-last layers: with --choose loss (default) the one whose removal gives the "
                    "lowest mean token loss on --choose-rows rows outside the held-out rows; with --choose distance "
                    "the one whose input and output hidden states (last token, over --samples rows) have the "
                    "smallest mean angular distance, arccos(cos)/pi. --choose greedy drops one layer per round "
                    "instead: each round scores the loss with each remaining unprotected layer skipped and drops "
                    "the one with the lowest, until a stop rule (--max-drops, --max-loss, --max-loss-ratio) ends "
                    "it; the removed layers need not be contiguous. The tables go to prune.json.")
    parser.add_argument("--model", required=True, type=Path, metavar="DIR", help="the model folder (the teacher)")
    parser.add_argument("--out", required=True, type=Path, metavar="DIR", help="where the pruned model goes")
    how = parser.add_mutually_exclusive_group()
    how.add_argument("--fraction", type=_fraction,
                     help=f"the share of layers to remove, rounded to the nearest count, a half up (default "
                          f"{DEFAULT_FRACTION}; not with --choose greedy)")
    how.add_argument("--remove", type=_positive, metavar="N", help="remove a block of N layers")
    how.add_argument("--layers", type=parse_layer_range, metavar="A-B",
                     help="remove exactly layers A..B (0-based, both included); its loss and the distances are "
                          "still measured")
    parser.add_argument("--choose", choices=CHOICES, default="loss",
                        help="how the layers are chosen: loss (default; every allowed block is skipped in turn and "
                             "scored), distance, or greedy (one layer per round, see the stop rules)")
    greedy = parser.add_argument_group("stop rules of --choose greedy (at least one; the first reached ends it)")
    greedy.add_argument("--max-drops", type=_positive, metavar="N", help="drop at most N layers")
    greedy.add_argument("--max-loss", type=_positive_float, metavar="X",
                        help="stop before the drop that would put the loss above X")
    greedy.add_argument("--max-loss-ratio", type=_positive_float, metavar="R",
                        help="stop before the drop that would put the loss above R times the teacher's loss on the "
                             "same rows (R >= 1)")
    parser.add_argument("--choose-rows", type=_positive, default=64, metavar="ROWS",
                        help="rows the loss of each block or layer is scored on (default 64)")
    parser.add_argument("--samples", type=_positive, default=256,
                        help="rows the angular distances of the blocks are measured on (default 256; greedy "
                             "measures no distances)")
    parser.add_argument("--keep-first", type=_not_negative, default=1, metavar="K",
                        help="never remove the first K layers (default 1)")
    parser.add_argument("--keep-last", type=_positive, default=1, metavar="K",
                        help="never remove the last K layers (default 1, at least 1)")
    parser.add_argument("--seed", type=int, default=0, help="the seed of the row samples (default 0)")
    _common(parser)
    return parser


def evaluate_parser() -> argparse.ArgumentParser:
    """The arguments of ``evaluate.py``."""
    parser = _DataParser(
        prog="evaluate.py",
        description="Score one or more causal language models on the held-out rows of a dataset: mean token "
                    "cross-entropy and perplexity over every token of each rendered conversation or text and over "
                    "the tokens of its assistant messages (none for text rows), the token counts, seconds and "
                    "parameter counts, and the greedy answers to a fixed set of chat prompts. Writes --out (JSON) "
                    "and prints a table.")
    parser.add_argument("--model", required=True, action="append", type=Path, metavar="DIR",
                        help="a model folder (repeat for several; the first is the reference in the table)")
    parser.add_argument("--out", required=True, type=Path, metavar="FILE.json", help="the report file")
    parser.add_argument("--rows", type=_positive, default=200,
                        help="score ROWS of the held-out rows, evenly spaced among them (default 200)")
    parser.add_argument("--max-new-tokens", type=_positive, default=96, metavar="TOKENS",
                        help="the answer length cap of each prompt (default 96)")
    _common(parser)
    return parser


class _TrainParser(_DataParser):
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
                    "reproduce a frozen teacher on the dataset rows outside the held-out rows: KL(teacher || student) "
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
                          help="ROWS of the held-out rows, evenly spaced among them (default 64)")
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
    """How many rows of a ``total``-row dataset are held out: :data:`HELD_OUT_ROWS`, at most
    :data:`HELD_OUT_SHARE` of them."""
    return min(HELD_OUT_ROWS, int(total * HELD_OUT_SHARE))


def held_out_rows(total: int) -> list[int]:
    """The held-out row indices of a ``total``-row dataset, sorted: the rows split into :func:`held_out_count`
    stretches of equal length (to one row), and one row drawn from each with :data:`HELD_OUT_SEED`."""
    count = held_out_count(total)
    generator = random.Random(HELD_OUT_SEED)
    found = []
    for stretch in range(count):
        start, stop = stretch * total // count, (stretch + 1) * total // count
        found.append(start + generator.randrange(stop - start))
    return found


class OtherRows(Sequence[int]):
    """The indices ``0..total-1`` except the sorted ``excluded`` ones, in order, without listing them."""

    def __init__(self, total: int, excluded: Sequence[int]) -> None:
        self.total, self.excluded = total, list(excluded)
        self._keys = [index - position for position, index in enumerate(self.excluded)]

    def __len__(self) -> int:
        return self.total - len(self.excluded)

    def __getitem__(self, position: Any) -> Any:
        if isinstance(position, slice):
            return [self[index] for index in range(*position.indices(len(self)))]
        if position < 0:
            position += len(self)
        if not 0 <= position < len(self):
            raise IndexError(position)
        return position + bisect.bisect_right(self._keys, position)

    def __iter__(self) -> Iterator[int]:
        next_index = 0
        for skipped in [*self.excluded, self.total]:
            yield from range(next_index, skipped)
            next_index = skipped + 1


def split_rows(total: int) -> tuple[OtherRows, list[int]]:
    """``(train, held_out)`` row indices of a ``total``-row dataset: :func:`held_out_rows` and the others."""
    held_out = held_out_rows(total)
    return OtherRows(total, held_out), held_out


def sample_rows(rows: Sequence[int], count: int, seed: int) -> list[int]:
    """``count`` row indices drawn from ``rows`` with ``seed`` (all of them when there are fewer), sorted."""
    if count >= len(rows):
        return list(rows)
    return sorted(random.Random(seed).sample(rows, count))


def spread_rows(rows: Sequence[int], count: int) -> list[int]:
    """``count`` of ``rows``, evenly spaced among them from the first (all of them when there are fewer)."""
    if count >= len(rows):
        return list(rows)
    return [rows[position * len(rows) // count] for position in range(count)]


def row_quotas(weights: Sequence[float], total: int, caps: Sequence[int | None] | None = None) -> list[int]:
    """How many of ``total`` rows to take from each file: shares in proportion to ``weights``, rounded so they
    add up to ``total`` (the largest remainders round up, the earlier file on a tie), a file with a known row
    count in ``caps`` never above it, its excess shared among the others. Less than ``total`` in all only when
    the caps leave no more."""
    caps = list(caps) if caps is not None else [None] * len(weights)
    quotas = [0] * len(weights)
    open_files = [index for index, weight in enumerate(weights) if weight > 0 and caps[index] != 0]
    left = total
    while open_files and left > 0:
        weight = sum(weights[index] for index in open_files)
        shares = {index: left * weights[index] / weight for index in open_files}
        full = [index for index in open_files if caps[index] is not None and shares[index] >= caps[index]]
        if full:
            for index in full:
                quotas[index] = caps[index]
                left -= caps[index]
            open_files = [index for index in open_files if index not in full]
            continue
        for index in open_files:
            quotas[index] = int(shares[index])
        rest = left - sum(quotas[index] for index in open_files)
        for index in sorted(open_files, key=lambda index: (quotas[index] - shares[index], index))[:rest]:
            quotas[index] += 1
        break
    return quotas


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


#: ``scope`` of a :func:`dataset_record` made from the split's data files, and of one made from the whole folder.
SCOPES = ("data files read", "files in the folder")


def _file_name(path: Path, folder: Path) -> str:
    with contextlib.suppress(ValueError):
        return str(path.relative_to(folder))
    return str(path)


#: How ``--max-rows`` takes rows from several files; part of the cache key of the rows read, since
#: ``Dataset.from_generator`` keys an importable generator by its name, not its body.
QUOTA_SCHEME = ("a share from the start of each file; a file's shortfall goes to the next files, then the rest "
                "comes from the first files' continuation")


def plan_quotas(shards: int, counts: Sequence[int | None], sizes: Sequence[int],
                max_rows: int) -> tuple[list[int], str]:
    """``(quotas, how)``: the rows to take from each of ``shards`` shards and how they were shared out. One shard
    gives its first ``max_rows``; several, which must be the split's data files (``counts``, their row counts
    where known, and ``sizes``, one per file; a ValueError otherwise), get :func:`row_quotas` shares weighted by
    the row counts when every file has one, else by the sizes."""
    if shards == 1:
        return [max_rows], "from the start of its one file"
    if len(sizes) != shards:
        raise ValueError(f"the split streams as {shards} shards but has {len(sizes)} data files; --max-rows takes "
                         "rows from each file, so read it without --max-rows or give --data a folder of the files "
                         "wanted")
    if all(count is not None for count in counts):
        return row_quotas(counts, max_rows, counts), f"from the start of each of {shards} files, by their row counts"
    return row_quotas(sizes, max_rows), f"from the start of each of {shards} files, by their sizes"


def read_quotas(quotas: Sequence[int], read: Any) -> Iterator[Any]:
    """The rows :data:`QUOTA_SCHEME` takes, in order: ``quotas[i]`` rows from the start of shard ``i``, plus what
    the shards before it fell short by; then, while rows are still missing, the continuation of each shard
    that was not used up, first shard first. ``read(shard, skip, count)`` gives up to ``count`` rows of
    ``shard`` after its first ``skip``. Fewer rows than ``sum(quotas)`` only when the shards hold no more."""
    taken = [0] * len(quotas)
    used_up = [False] * len(quotas)
    missing = 0
    for shard, quota in enumerate(quotas):
        wanted = quota + missing
        if wanted:
            for row in read(shard, 0, wanted):
                taken[shard] += 1
                yield row
        used_up[shard] = taken[shard] < wanted
        missing = wanted - taken[shard]
    for shard in range(len(quotas)):
        if missing <= 0:
            break
        if used_up[shard]:
            continue
        for row in read(shard, taken[shard], missing):
            missing -= 1
            yield row


def max_rows_line(max_rows: int, read: int, quotas: Sequence[int], how: str) -> str:
    """The log line of a ``--max-rows`` read: the rows read, ``how`` the shares were made and the range of the shares
    above 0, and whether the dataset held fewer rows than asked for."""
    used = [quota for quota in quotas if quota]
    shares = f" (shares of {min(used):,} to {max(used):,})" if len(used) > 1 else ""
    short = f"; the dataset holds only {read:,} rows, all read" if read < max_rows else ""
    return f"--max-rows {max_rows}: {read:,} rows read {how}{shares}{short}"


def dataset_record(folder: Path, rows: int, read: Sequence[Path] | None = None) -> dict[str, Any]:
    """What the reports record of the dataset read: the ``rows`` read, the count and bytes of the data files
    ``read`` (the split's; without them, every file under ``folder``, :func:`data_files`, as ``scope`` says), a
    hash of their names (relative to ``folder``) and sizes (``signature``), and how the held-out rows were drawn
    (``held_out``: :data:`HELD_OUT_SCHEME` and the count). :func:`dataset_change` compares two."""
    files = sorted(read) if read is not None else data_files(folder)
    return _files_record([(_file_name(path, folder), path.stat().st_size) for path in files], rows,
                         SCOPES[0] if read is not None else SCOPES[1])


def _files_record(found: Sequence[tuple[str, int]], rows: int, scope: str) -> dict[str, Any]:
    listing = "\n".join(f"{name}:{size}" for name, size in found)
    return {"rows": rows, "files": len(found), "bytes": sum(size for _, size in found), "scope": scope,
            "signature": hashlib.sha256(listing.encode("utf-8")).hexdigest()[:16],
            "held_out": {"scheme": HELD_OUT_SCHEME, "count": held_out_count(rows)}}


def _dataset_text(record: dict[str, Any], scheme: bool) -> str:
    held = record.get("held_out") or {}
    files = record.get("files", 0)
    commit = f" of {record.get('source')} at commit {record['revision']}" if record.get("revision") else ""
    return (f"{record.get('rows', 0):,} rows from {files} {record.get('scope', SCOPES[0])}{commit} of "
            f"{record.get('bytes', 0):,} bytes (signature {record.get('signature')}), {held.get('count', 0):,} held out"
            + (f" ({held.get('scheme')})" if scheme else ""))


#: What :func:`dataset_change` compares. A Hub record (:func:`hub_record`) adds ``revision`` and ``taken``, which a
#: folder record lacks, so a folder and a Hub dataset never match.
DATASET_KEYS = ("rows", "files", "bytes", "signature", "held_out", "revision", "taken")


def dataset_change(recorded: dict[str, Any], now: dict[str, Any]) -> str | None:
    """What differs between the :func:`dataset_record` (or :func:`hub_record`) of an earlier run (``recorded``) and
    this one's, in words; None when they match."""
    if all(recorded.get(key) == now.get(key) for key in DATASET_KEYS):
        return None
    scheme = (recorded.get("held_out") or {}).get("scheme") != (now.get("held_out") or {}).get("scheme")
    before, after = recorded.get("taken") or {}, now.get("taken") or {}
    differ = [name for name in sorted({*before, *after}) if before.get(name) != after.get(name)]
    taken = "".join(f"; {name}: {before.get(name, 0):,} rows then, {after.get(name, 0):,} now" for name in differ[:3])
    return (f"the dataset is not the one that run read: {_dataset_text(recorded, scheme)} then, "
            f"{_dataset_text(now, scheme)} now{taken}; the held-out rows follow the rows read, so give the files that "
            "run read, or run prune (and train) again on the dataset as it is")


#: Why a report or checkpoint without a :func:`dataset_record` is refused (``{what}``: what its run did to rows).
NO_DATASET_RECORD = ("records no dataset (rows read, files, held-out rows), so the rows it was {what} on cannot be "
                     "told apart from the held-out rows")


# -- datasets read from the Hugging Face Hub (hf:) ------------------------------------------------------

#: The prefix of a ``--data`` read from the Hub.
HUB_PREFIX = "hf:"
#: The files a ``hf:`` read takes, by suffix, and how each is read (``.json`` as JSON lines, as the folder reader
#: reads it).
HUB_KINDS = {".parquet": "parquet", ".jsonl": "jsonl", ".json": "jsonl"}
#: Suffixes of data files a ``hf:`` read does not take: a recipe downloads them and the folder reader reads them.
DOWNLOAD_ONLY = (".zip", ".txt", ".csv", ".tsv", ".gz", ".bz2", ".xz", ".zst", ".tar", ".arrow", ".7z")
#: JSON files the datasets library writes beside parquet files (``save_to_disk``, ``push_to_hub``): not rows.
METADATA_JSON = ("dataset_info.json", "dataset_infos.json", "state.json")
#: The shipped recipe (``recipes/``) of each dataset repo one downloads, named when a ``hf:`` read is refused.
DATASET_RECIPES = {
    "HuggingFaceTB/smol-smoltalk": "dataset-smol-smoltalk.yaml",
    "HuggingFaceTB/smoltalk": "dataset-smoltalk.yaml",
    "HuggingFaceTB/smoltalk2": "dataset-smoltalk2.yaml",
    "arcee-ai/The-Tome": "dataset-the-tome.yaml",
    "schuler/cosmopedia-v2-textbook-and-howto-2.3m": "dataset-cosmopedia-v2-textbook-and-howto.yaml",
    "schuler/cosmopedia-v2-textbook-and-howto-4.5m": "dataset-cosmopedia-v2-textbook-and-howto-4.5m.yaml",
    "schuler/cosmopedia-v2-textbook-and-howto-8.3m": "dataset-cosmopedia-v2-textbook-and-howto-8.3m.yaml",
    "schuler/open-orca-slimorca-deduped-cleaned-corrected-for-pascal-txt": "dataset-slimorca-pascal-txt.yaml",
    "schuler/TinyStories4PascalTxt": "dataset-tinystories4pascaltxt.yaml",
}
#: The split names of the datasets library's file and folder name patterns and their keywords, in the order the
#: folder reader takes a split (``train``, else the first).
SPLIT_WORDS = {"train": ("train", "training"), "validation": ("validation", "valid", "dev", "val"),
               "test": ("test", "testing", "eval", "evaluation")}
#: How a ``hf:`` read takes its rows; part of :func:`hub_cache_key`.
HUB_SCHEME = ("parquet by row groups from as many files, spread evenly in name order, as a typical first row group "
              "asks for; JSON lines by lines from every file; each file from its start, at one commit")
#: Added to the ``--max-rows`` log line of JSON lines files, which record no row count.
JSONL_SHARES = " (JSON lines files record no row count: each file is read from its start)"
#: The folder under the datasets cache where the rows of ``hf:`` reads are kept.
HUB_CACHE = "schu-colab-hub"
#: Parquet footers read at once.
FOOTER_THREADS = 8


@dataclasses.dataclass(frozen=True)
class HubAddress:
    """A ``--data hf:OWNER/REPO[/SUBFOLDER]``: a dataset ``repo`` on the Hub and the folder in it to read (``""``: the
    whole repo). ``str()`` gives the address back."""
    repo: str
    subfolder: str = ""

    def __str__(self) -> str:
        return f"{HUB_PREFIX}{self.repo}" + (f"/{self.subfolder}" if self.subfolder else "")


def hub_address(text: str) -> HubAddress:
    """``hf:OWNER/REPO`` or ``hf:OWNER/REPO/SUBFOLDER`` (a trailing ``/`` allowed) as a :class:`HubAddress`; a
    ValueError naming the form for anything else, a revision (``@REV``) included."""
    form = "give hf:OWNER/REPO or hf:OWNER/REPO/SUBFOLDER"
    rest = text[len(HUB_PREFIX):]
    if "@" in rest:
        raise ValueError(f"{text}: a revision (@REV) is not supported; {form} (the commit the Hub lists is read and "
                         "recorded)")
    parts = rest.rstrip("/").split("/")
    part = re.compile(hub_lib.REPO_PART)
    if len(parts) < 2 or not all(part.fullmatch(name) for name in parts[:2]):
        raise ValueError(f"{text} is not a Hugging Face dataset address; {form}, such as hf:HuggingFaceTB/smoltalk2/SFT")
    if any(name in ("", ".", "..") for name in parts[2:]):
        raise ValueError(f"{text}: the subfolder has an empty, . or .. part; {form}")
    return HubAddress("/".join(parts[:2]), "/".join(parts[2:]))


def data_source(text: str) -> Path | HubAddress:
    """``--data``: a :class:`HubAddress` for text starting ``hf:``, else a folder path."""
    if text.startswith(HUB_PREFIX):
        try:
            return hub_address(text)
        except ValueError as error:
            raise argparse.ArgumentTypeError(str(error)) from None
    return Path(text)


def data_text(data: Path | HubAddress) -> str:
    """``--data`` as the reports record it."""
    return str(data) if isinstance(data, HubAddress) else str(Path(data))


class HubFile(NamedTuple):
    """A data file of a Hub dataset: its ``name`` (path in the repo), ``size`` in bytes and ``kind`` (``parquet`` or
    ``jsonl``, :data:`HUB_KINDS`)."""
    name: str
    size: int
    kind: str


def split_of(name: str) -> str | None:
    """The split (:data:`SPLIT_WORDS`) a file belongs to by its path ``name``, as the datasets library's patterns
    tell it: a keyword after the start, ``/`` or one of ``-._ 0-9`` and before ``/`` or one of them; None when the
    path names none."""
    lowered = name.lower()
    for split, words in SPLIT_WORDS.items():
        if any(re.search(rf"(?:^|[/\-._ 0-9]){word}[/\-._ 0-9]", lowered) for word in words):
            return split
    return None


def hub_download_advice(address: HubAddress, other: Sequence[str]) -> str:
    """Why ``address`` cannot be read from the Hub (no parquet or JSON lines file; ``other`` lists its zipped, text or
    other data files) and how to download it instead: its shipped recipe (:data:`DATASET_RECIPES`), else a recipe
    of one's own."""
    shown = ", ".join(other[:3]) + (f" and {len(other) - 3} more" if len(other) > 3 else "")
    held = f"it holds {shown}" if other else "it holds no data files"
    recipe = DATASET_RECIPES.get(address.repo)
    route = (f"download it with its dataset recipe, `schu-colab setup NAME recipes/{recipe}`, and give --data the "
             "folder the recipe's comment names" if recipe else
             f"download it with a recipe hf item {{repo: {address.repo}, type: dataset, dest: /content/data/}} "
             "(`schu-colab setup NAME RECIPE.yaml`, docs/recipes.md) and give --data that folder")
    return f"a hf: read takes parquet and JSON lines files (.parquet, .jsonl, .json) only, and {held}; {route}"


def hub_files(address: HubAddress, siblings: Sequence[dict[str, Any]]) -> tuple[list[HubFile], str | None]:
    """``(files, split)``: the data files of ``address`` among the repo's files (``siblings``, the Hub API's
    ``{rfilename, size}`` list; hidden files left out), sorted by name, and the split they come from. As the folder
    reader does, files whose paths name splits (:func:`split_of`) give the ``train`` split, else the first; files
    that name none are all read (split None); :data:`METADATA_JSON` files are left out. A ValueError says why there is nothing to read: no files under the
    subfolder, none of :data:`HUB_KINDS` (:func:`hub_download_advice`), parquet and JSON lines mixed, a file
    without a size."""
    prefix = f"{address.subfolder}/" if address.subfolder else ""
    under: list[tuple[str, Any]] = []
    for item in siblings:
        name = item.get("rfilename") if isinstance(item, dict) else None
        if isinstance(name, str) and name.startswith(prefix) and not any(part.startswith(".") for part in name.split("/")):
            under.append((name, item.get("size", (item.get("lfs") or {}).get("size"))))
    if not under:
        raise ValueError(f"the repo {address.repo} has no files" + (f" under {address.subfolder}/" if prefix else ""))
    data = [(name, size, HUB_KINDS[Path(name).suffix.lower()]) for name, size in under
            if Path(name).suffix.lower() in HUB_KINDS and Path(name).name not in METADATA_JSON]
    if not data:
        raise ValueError(hub_download_advice(address, [name for name, _ in under
                                                       if Path(name).suffix.lower() in DOWNLOAD_ONLY]))
    by_split: dict[str | None, list[tuple[str, Any, str]]] = {}
    for item in data:
        by_split.setdefault(split_of(item[0][len(prefix):]), []).append(item)
    split = next((name for name in SPLIT_WORDS if name in by_split), None)
    chosen = sorted(by_split[split] if split else data)
    kinds = list(dict.fromkeys(kind for _, _, kind in chosen))
    if len(kinds) > 1:
        examples = ", ".join(next(name for name, _, kind in chosen if kind == found) for found in kinds)
        raise ValueError(f"it holds both parquet and JSON lines files ({examples}); give hf:{address.repo}/SUBFOLDER, "
                         "a folder of files of one kind")
    missing = [name for name, size, _ in chosen if not isinstance(size, int)]
    if missing:
        raise ValueError(f"the Hub API lists no size for {missing[0]}; run the same command again")
    return [HubFile(name, size, kind) for name, size, kind in chosen], split


def hub_info_url(address: HubAddress, revision: str | None = None) -> str:
    """The Hub API URL of ``address``'s repo at ``revision`` (default: its latest commit), with file sizes."""
    return hub_lib.HF_DATASET_API + address.repo + (f"/revision/{revision}" if revision else "") + "?blobs=true"


def hub_commit(address: HubAddress, revision: str | None, fetch: Any) -> tuple[str, list[dict[str, Any]]]:
    """``(sha, siblings)`` of ``address``'s repo at ``revision`` (a commit a model's report records; None: the latest
    commit), asked once from the Hub API without a token (``fetch``, :func:`hub_lib.ask_hub`). A ValueError says
    why it is refused: unknown, private or gated (no token is ever used), no commit listed, a recorded commit the
    Hub no longer lists; :class:`hub_lib.HubUnreachable` when the API cannot be asked (never read as public)."""
    try:
        info = hub_lib.ask_hub(fetch, hub_info_url(address, revision))
    except urllib.error.HTTPError as error:  # 401/404: private, missing, or a commit that is gone
        if revision:
            raise ValueError(f"the Hub API does not list the commit {revision} of {address.repo} that the model's report "
                             f"records (HTTP {error.code}), so the rows that run read cannot be read again: prune the "
                             "teacher again on this address (and train the new student)") from None
        raise ValueError(f"the Hub API lists no public dataset repo {address.repo} (HTTP {error.code}); check the "
                         "spelling, or give a dataset folder on the VM") from None
    problem = hub_lib.access_problem(info)
    if problem:
        raise ValueError(f"the dataset repo {address.repo} {problem}; schu-colab never uses a Hugging Face token, so "
                         "only public ungated dataset repos are read: give another dataset, or a dataset folder on "
                         "the VM")
    sha = info.get("sha")
    if not sha or (revision and sha != revision):
        raise ValueError(f"the Hub API lists no commit{f' {revision}' if revision else ''} for the dataset repo "
                         f"{address.repo}; run the same command again")
    return sha, list(info.get("siblings") or ())


def hub_cache_key(address: HubAddress, revision: str, max_rows: int, files: Sequence[HubFile]) -> str:
    """The folder name under :data:`HUB_CACHE` of the rows ``address`` gives at ``revision`` with ``max_rows`` from
    ``files`` (:func:`hub_files`): the repo and a hash of everything that decides the rows (the files chosen and the
    read and quota schemes included)."""
    key = json.dumps([str(address), revision, max_rows, [list(file) for file in files], QUOTA_SCHEME, HUB_SCHEME])
    return f"{address.repo.replace('/', '--')}-{hashlib.sha256(key.encode('utf-8')).hexdigest()[:16]}"


def recorded_revision(folders: Iterable[Path], data: Path | HubAddress) -> tuple[str, Path] | None:
    """``(commit, report path)``: the commit the reports (:func:`run_report`) of the model ``folders`` that read the
    Hub dataset ``data`` record, so this run reads the same commit; None for a folder ``data`` or when no report
    records one. A ValueError naming each model and its commit when they record different commits."""
    if not isinstance(data, HubAddress):
        return None
    found: dict[Path, tuple[str, Path]] = {}
    for folder in folders:
        report = run_report(folder)
        record = report[1].get("dataset") if report else None
        if report and isinstance(record, dict) and record.get("source") == str(data) and record.get("revision"):
            found[folder] = (record["revision"], report[0])
    if len({commit for commit, _ in found.values()}) > 1:
        listed = "; ".join(f"{folder}: commit {commit}" for folder, (commit, _) in found.items())
        raise ValueError(f"the models read {data} at different commits ({listed}), so they have no held-out rows in "
                         "common: evaluate them in separate runs")
    return next(iter(found.values()), None)


def column_problem(names: Sequence[str], columns: Sequence[dict[str, str]]) -> str | None:
    """Why the parquet files ``names`` cannot be read as one dataset: their ``columns`` (name -> Arrow type, from the
    footers) differ in names or types; None when every file has the first file's columns."""
    differ = [index for index, found in enumerate(columns) if found != columns[0]]
    if not differ:
        return None
    other = differ[0]
    more = f" (and {len(differ) - 1} more files)" if len(differ) > 1 else ""
    first, then = columns[0], columns[other]
    if set(first) != set(then):
        what = f"{names[0]} has {', '.join(first)}, {names[other]} has {', '.join(then)}"
    else:
        column = next(name for name in first if first[name] != then[name])
        what = f"column {column} is {first[column]} in {names[0]}, {then[column]} in {names[other]}"
    return (f"the files do not share their columns: {what}{more}; give hf:OWNER/REPO/SUBFOLDER, a folder of files "
            "with the same columns")


#: The bytes of parquet row groups a ``hf:`` read may move (2 GiB): above it, downloading the dataset with a recipe
#: or reading fewer files is the better way.
MAX_READ_BYTES = 2 << 30


def read_size(groups: Sequence[Sequence[tuple[int, int]]], quotas: Sequence[int]) -> tuple[int, int]:
    """``(bytes, row groups)`` a parquet read moves: per file, the compressed bytes of the row groups
    (``groups[i]``: ``(rows, bytes)`` of each, from the footer) that hold its first ``quotas[i]`` rows."""
    total = count = 0
    for found, quota in zip(groups, quotas):
        for group, _, _ in row_group_slices([rows for rows, _ in found], 0, quota):
            total += found[group][1]
            count += 1
    return total, count


def parquet_quotas(groups: Sequence[Sequence[tuple[int, int]]], sizes: Sequence[int],
                   max_rows: int) -> tuple[list[int], str]:
    """``(quotas, how)`` of a parquet ``hf:`` read: each file's share comes in whole row groups (``groups[i]``:
    ``(rows, bytes)`` of each), so a share from every file of a folder of many files reads a row group of each. The
    rows come from as many files as ``max_rows`` over the typical (median) first row group's rows asks for, spread
    evenly over the files in name order (:func:`spread_rows`; every file when those hold fewer rows), shared out
    among them by :func:`plan_quotas`; the other files get 0."""
    counts = [sum(rows for rows, _ in found) for found in groups]
    firsts = sorted(found[0][0] for found in groups if found)
    typical = max(firsts[len(firsts) // 2] if firsts else 1, 1)
    chosen = spread_rows(range(len(groups)), max(1, math.ceil(max_rows / typical)))
    if sum(counts[index] for index in chosen) < max_rows:
        chosen = list(range(len(groups)))
    part, how = plan_quotas(len(chosen), [counts[index] for index in chosen], [sizes[index] for index in chosen],
                            max_rows)
    quotas = [0] * len(groups)
    for index, quota in zip(chosen, part):
        quotas[index] = quota
    if len(chosen) < len(groups):
        how += (f": {len(chosen)} of {len(groups)} files, spread evenly in name order (a typical first row group "
                f"holds {typical:,} rows, and each share is read in whole row groups)")
    return quotas, how


def size_problem(size: int, files: int, max_rows: int, limit: int = MAX_READ_BYTES) -> str | None:
    """Why a read of ``size`` bytes of row groups from ``files`` files is refused (above ``limit``); None when it is
    not."""
    if size <= limit:
        return None
    return (f"--max-rows {max_rows} would read {size:,} bytes of row groups from {files} files, more than "
            f"{limit:,} (each file's share comes in whole row groups): give a lower --max-rows, or "
            "hf:OWNER/REPO/SUBFOLDER with fewer files, or download the dataset with a recipe and give --data its "
            "folder")


def row_group_slices(sizes: Sequence[int], skip: int, count: int) -> list[tuple[int, int, int]]:
    """``(group, start, stop)`` of the parquet row groups (``sizes``: their row counts) that hold the ``count`` rows
    after the first ``skip``, with the rows to take from each; the groups after them are not read."""
    found = []
    first = 0
    for group, size in enumerate(sizes):
        start, stop = max(skip, first), min(skip + count, first + size)
        if start < stop:
            found.append((group, start - first, stop - first))
        first += size
        if first >= skip + count:
            break
    return found


class HubReadError(Exception):
    """A file of a Hub dataset could not be read; the message names the file. ``network``: the failure may pass
    (:func:`network_error`), so running again is the advice; else the file cannot be read as these scripts read
    it (a line that is not a JSON object, a JSON array)."""

    def __init__(self, message: str, network: bool = False) -> None:
        super().__init__(message)
        self.network = network


#: Modules whose exceptions are network failures (HTTP clients and remote file systems).
NETWORK_MODULES = ("requests", "urllib3", "httpx", "httpcore", "aiohttp", "fsspec", "huggingface_hub")


def network_error(error: BaseException) -> bool:
    """Whether ``error`` is a failure that may pass when run again: an OSError (connection, timeout) or an
    exception class from :data:`NETWORK_MODULES`."""
    return isinstance(error, OSError) or any(kind.__module__.split(".")[0] in NETWORK_MODULES
                                             for kind in type(error).__mro__)


def jsonl_rows(lines: Iterable[bytes | str], skip: int, count: int, name: str) -> Iterator[dict[str, Any]]:
    """Up to ``count`` rows of the JSON lines file ``name`` (its ``lines``) after its first ``skip``, blank lines not
    counted; nothing more is read once they are given. A line that is not a JSON object raises
    :class:`HubReadError` naming the file and the line."""
    if count <= 0:
        return
    seen = given = 0
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        if not seen and line.lstrip()[:1] in (b"[", "["):
            raise HubReadError(f"{name} is a JSON array, not JSON lines: a hf: read takes JSON lines files, one "
                               "object per line")
        seen += 1
        if seen <= skip:
            continue
        try:
            row = json.loads(line)
        except ValueError as error:
            raise HubReadError(f"{name} line {number} is not JSON ({error}): a hf: read takes JSON lines files, one "
                               "object per line") from None
        if not isinstance(row, dict):
            raise HubReadError(f"{name} line {number} holds {type(row).__name__}, not a JSON object: a hf: read takes "
                               "JSON lines files, one object per line")
        given += 1
        yield row
        if given >= count:
            return


def read_hub_rows(repo: str, revision: str, files: Sequence[HubFile], quotas: Sequence[int],
                  taken: list[int]) -> Iterator[dict[str, Any]]:
    """The rows :func:`read_quotas` takes with ``quotas`` from the Hub ``files`` of ``repo`` at ``revision``
    (:func:`read_hub_file`), counting in ``taken`` the rows given from each file. A failure while reading a file
    raises :class:`HubReadError` naming it, the rows it gave and the failure, and whether it may pass
    (:func:`network_error`)."""

    def read(shard: int, skip: int, count: int) -> Iterator[dict[str, Any]]:
        file = files[shard]
        try:
            for row in read_hub_file(repo, revision, file, skip, count):
                taken[shard] += 1
                yield row
        except HubReadError:
            raise
        except Exception as error:  # whatever the network, the file system or pyarrow raise mid-read
            raise HubReadError(f"reading {file.name} at commit {revision} failed after {taken[shard]:,} rows "
                               f"({type(error).__name__}: {error})", network_error(error)) from error

    yield from read_quotas(quotas, read)


#: What to do after a read that fails the same way every time.
DOWNLOAD_ADVICE = ("give hf:OWNER/REPO/SUBFOLDER, a folder of files these scripts read as one dataset, or download "
                   "the dataset with a recipe and give --data its folder")


def read_failure(error: BaseException) -> str:
    """What failed in a ``hf:`` read and what to do, from ``error`` (the datasets library wraps what a generator
    raises): the :class:`HubReadError` behind it (naming the file), else the innermost cause; "run the same command
    again" only for a failure that may pass (:func:`network_error`), else :data:`DOWNLOAD_ADVICE`."""
    chain: list[BaseException] = []
    found: BaseException | None = error
    while found is not None and found not in chain:
        chain.append(found)
        found = found.__cause__ or found.__context__
    read = next((item for item in chain if isinstance(item, HubReadError)), None)
    if read is not None:
        text, network = str(read), read.network
    else:
        text, network = f"{type(chain[-1]).__name__}: {chain[-1]}", network_error(chain[-1])
        text = text if network else f"the rows read cannot be stored as one dataset ({text})"
    return f"{text}; nothing was kept: " + ("run the same command again" if network else DOWNLOAD_ADVICE)


def hub_read(address: HubAddress, revision: str, max_rows: int, files: Sequence[HubFile],
             counts: Sequence[int | None], quotas: Sequence[int], taken: Sequence[int], how: str) -> dict[str, Any]:
    """What a ``hf:`` read keeps beside its rows (``read.json``): the address, commit, ``--max-rows``, how the shares
    were made, and per file its name, size, row count (parquet footer; None for JSON lines), share and rows taken."""
    return {"address": str(address), "revision": revision, "max_rows": max_rows, "how": how, "quotas": list(quotas),
            "files": [{"name": file.name, "size": file.size, "rows": count, "quota": quota, "taken": took}
                      for file, count, quota, took in zip(files, counts, quotas, taken)]}


def hub_record(read: dict[str, Any], rows: int) -> dict[str, Any]:
    """The dataset record of a ``hf:`` read (``read``, :func:`hub_read`): as :func:`dataset_record` gives it for the
    files rows were taken from (names in the repo, sizes), plus ``source`` (the address), ``revision`` (the commit)
    and ``taken`` (rows per file), which :func:`dataset_change` compares."""
    used = [item for item in read["files"] if item["taken"]]
    record = _files_record([(item["name"], item["size"]) for item in used], rows, SCOPES[0])
    record.update(source=read["address"], revision=read["revision"],
                  taken={item["name"]: item["taken"] for item in used})
    return record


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


def run_conflicts(report: dict[str, Any], data: Path | HubAddress, layout: Layout | None,
                  max_rows: int | None) -> list[str]:
    """The flags to pass so that this run reads the rows the run of ``report`` read: one entry per difference in
    ``--data``, the resolved layout (not compared when ``layout`` is None) or ``--max-rows``, with this run's value
    (:func:`check_run` also compares the dataset itself)."""
    found = run_record(report)
    conflicts = []
    if "data" in found and found["data"] != data_text(data):
        conflicts.append(f"--data {found['data']} (now {data})")
    if layout is not None and "layout" in found and found["layout"] != f"{layout.format}/{layout.column}":
        given_format, given_column = found["layout"].split("/", 1)
        conflicts.append(f"--format {given_format} --column {given_column} (now {layout.format}/{layout.column})")
    if "max_rows" in found and found["max_rows"] != max_rows:
        conflicts.append(f"--max-rows {found['max_rows'] if found['max_rows'] else 'left out'} "
                         f"(now {max_rows if max_rows else 'left out'})")
    return conflicts


def run_report(folder: Path) -> tuple[Path, dict[str, Any]] | None:
    """``(path, report)`` of the ``train.json`` (else ``prune.json``) in the model ``folder``; None when it holds
    neither."""
    for name in ("train.json", "prune.json"):
        path = folder / name
        if path.is_file():
            return path, json.loads(path.read_text(encoding="utf-8"))
    return None


def check_run(folder: Path, data: Path | HubAddress, layout: Layout | None, max_rows: int | None,
              dataset: dict[str, Any] | None) -> Path | None:
    """Stop the script when the ``train.json`` (else ``prune.json``) in the model ``folder`` comes from a run on
    other rows: it records no :func:`dataset_record`, other data arguments than these (:func:`run_conflicts`), or another dataset than ``dataset``
    (:func:`dataset_change`). The held-out rows depend on all of them. With ``layout`` and ``dataset`` None (before
    the rows are read) only the record's presence, ``--data`` and ``--max-rows`` are checked. Returns the report
    checked, or None when the folder holds neither."""
    found = run_report(folder)
    if found is None:
        return None
    path, report = found
    if not isinstance(report.get("dataset"), dict):
        raise SystemExit(f"{path} {NO_DATASET_RECORD.format(what='trained or measured')}: prune the teacher "
                         "again with these scripts (and train the new student)")
    conflicts = run_conflicts(report, data, layout, max_rows)
    if conflicts:
        raise SystemExit(f"{path} comes from a run on other rows: pass {'; '.join(conflicts)}. The held-out "
                         "rows are drawn from the rows read, so other values would score or train on rows "
                         "that run trained on or measured")
    change = None if dataset is None else dataset_change(report["dataset"], dataset)
    if change:
        raise SystemExit(f"{path}: {change}")
    return path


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


def greedy_candidates(layers: int, keep: Sequence[int], keep_first: int, keep_last: int) -> list[int]:
    """The layers a greedy round tries to drop: those still in ``keep`` that are neither among the first
    ``keep_first`` nor the last ``keep_last`` of the ``layers`` layers."""
    return [index for index in keep if keep_first <= index < layers - keep_last]


def greedy_pick(losses: dict[int, float]) -> int | None:
    """The layer whose loss is the smallest finite one (the lowest layer on a tie); None when no loss is finite."""
    finite = [layer for layer, loss in losses.items() if math.isfinite(loss)]
    return min(finite, key=lambda layer: (losses[layer], layer)) if finite else None


def loss_threshold(max_loss: float | None, max_loss_ratio: float | None,
                   teacher_loss: float) -> tuple[float | None, str | None]:
    """``(threshold, rule)``: the loss a greedy drop may not exceed, the lower of ``max_loss`` and ``max_loss_ratio``
    times ``teacher_loss`` (``max_loss`` on a tie), and the rule it comes from; ``(None, None)`` without either."""
    limits = []
    if max_loss is not None:
        limits.append((max_loss, "max_loss"))
    if max_loss_ratio is not None:
        limits.append((max_loss_ratio * teacher_loss, "max_loss_ratio"))
    if not limits:
        return None, None
    return min(limits, key=lambda item: item[0])


def threshold_problem(threshold: float | None, rule: str | None, teacher_loss: float) -> str | None:
    """Why a greedy run cannot start: the teacher's loss is not finite, or already above the threshold (no drop
    could be expected to stay under it). None when it can."""
    if not math.isfinite(teacher_loss):
        return f"the teacher's loss on the scoring rows is {teacher_loss}: nothing to compare drops with"
    if threshold is not None and teacher_loss > threshold:
        flag = "--max-loss" if rule == "max_loss" else "--max-loss-ratio"
        return (f"the teacher's own loss on the scoring rows, {teacher_loss:.5f}, is above the threshold "
                f"{threshold:.5f} ({flag}): give a threshold above it")
    return None


def _finite(value: float) -> float | None:
    return round(value, 5) if math.isfinite(value) else None


def greedy_rounds(score: Any, layers: int, keep_first: int, keep_last: int, max_drops: int | None,
                  threshold: float | None, rule: str | None, on_round: Any = None,
                  now: Any = time.monotonic) -> dict[str, Any]:
    """Drop layers one per round. Each round scores ``score(keep)`` (the loss with only the layers ``keep`` of the
    ``layers`` layers) once per :func:`greedy_candidates` layer left out and drops :func:`greedy_pick`'s, unless a
    stop rule ends it: ``max_drops`` layers dropped (checked before scoring), no candidate left, no finite loss, or
    the best loss above ``threshold`` (from the rule ``rule``, :func:`loss_threshold`). ``on_round(record,
    stopped)`` is called after each scored round (``stopped`` is ``{}`` when the round dropped a layer).

    Returns ``{"keep", "dropped" (in drop order), "loss" (after the last drop, None when nothing was dropped),
    "rounds", "stopped": {"rule", "why"}}``. A round record holds ``round`` (from 1), ``dropped`` (None in the
    round that stopped), ``loss``, ``candidates`` (``[{"layer", "loss"}]``, a non-finite loss as None) and
    ``seconds``; losses are rounded to 5 decimals."""
    keep = list(range(layers))
    dropped: list[int] = []
    rounds: list[dict[str, Any]] = []
    loss: float | None = None
    while True:
        if max_drops is not None and len(dropped) >= max_drops:
            stopped = {"rule": "max_drops", "why": f"{len(dropped)} layers dropped (--max-drops {max_drops})"}
            break
        candidates = greedy_candidates(layers, keep, keep_first, keep_last)
        if not candidates:
            stopped = {"rule": "no_candidates", "why": f"no layer left outside the first {keep_first} and the last "
                                                       f"{keep_last} (--keep-first, --keep-last)"}
            break
        began = now()
        losses = {layer: float(score([index for index in keep if index != layer])) for layer in candidates}
        best = greedy_pick(losses)
        record: dict[str, Any] = {
            "round": len(rounds) + 1, "dropped": None, "loss": None,
            "candidates": [{"layer": layer, "loss": _finite(value)} for layer, value in losses.items()],
            "seconds": round(now() - began, 1)}
        if best is None:
            stopped = {"rule": "no_finite_loss", "why": f"no candidate of round {record['round']} has a finite loss"}
        elif threshold is not None and losses[best] > threshold:
            flag = "--max-loss" if rule == "max_loss" else "--max-loss-ratio"
            stopped = {"rule": rule, "loss": losses[best],
                       "why": f"the best drop, layer {best}, would give loss {losses[best]:.5f}, above {threshold:.5f} "
                              f"({flag})"}
        else:
            stopped = {}
            record["dropped"], record["loss"] = best, _finite(losses[best])
            keep.remove(best)
            dropped.append(best)
            loss = losses[best]
        rounds.append(record)
        if on_round is not None:
            on_round(record, stopped)
        if stopped:
            break
    return {"keep": keep, "dropped": dropped, "loss": loss, "rounds": rounds, "stopped": stopped}


def no_drop_advice(stopped: dict[str, Any], teacher_loss: float, precision: str) -> str:
    """What to change when a greedy run dropped no layer, from its ``stopped`` record (:func:`greedy_rounds`): the
    loss rule's smallest value that allows the best drop, lower protection, or float32."""
    rule = stopped["rule"]
    if rule == "max_loss":
        return f"give --max-loss {math.ceil(stopped['loss'] * 1e5) / 1e5:.5f} or more to allow that drop"
    if rule == "max_loss_ratio":
        ratio = math.ceil(stopped["loss"] / teacher_loss * 1e4) / 1e4
        return f"give --max-loss-ratio {ratio:.4f} or more to allow that drop (its loss over the teacher's)"
    if rule == "no_candidates":
        return "lower --keep-first or --keep-last to leave layers that can be dropped"
    if precision != "fp32":
        return f"try --precision fp32 (now {precision})"
    return "the losses are not finite in fp32 either: check the scoring rows (--choose-rows, --seed, --max-seq)"


def removed_runs(keep: Sequence[int], layers: int) -> list[tuple[int, int]]:
    """The removed layers (those of ``range(layers)`` not in ``keep``) as ``(first, last)`` runs of adjacent ones."""
    runs: list[list[int]] = []
    kept = set(keep)
    for index in range(layers):
        if index in kept:
            continue
        if runs and runs[-1][1] == index - 1:
            runs[-1][1] = index
        else:
            runs.append([index, index])
    return [(first, last) for first, last in runs]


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
    """Why the checkpoint whose run recorded ``saved`` cannot be continued by a run of ``now``, one entry each:
    a :data:`RESUME_FIXED` argument that differs (``--name old (now new)``; an argument the checkpoint does not
    record, from a run before it existed, is not compared), and a ``dataset`` (:func:`dataset_record`) that is
    missing or differs (:func:`dataset_change`). ``train`` records the
    resolved layout under ``format`` and ``column``, so a detected layout and the same one given match."""
    found = [f"--{key.replace('_', '-')} {saved[key]!r} (now {now.get(key)!r})"
             for key in RESUME_FIXED if key in saved and saved[key] != now.get(key)]
    if not isinstance(saved.get("dataset"), dict):
        found.append(f"the checkpoint {NO_DATASET_RECORD.format(what='trained')}: start again without --resume, "
                     "with another --out")
    else:
        change = dataset_change(saved["dataset"], now["dataset"])
        if change:
            found.append(change)
    return found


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
    """``(model, tokenizer)`` from the local ``folder`` (never the Hub), the model in float32 on ``where``, in eval
    mode."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(folder, dtype=torch.float32, local_files_only=True).to(where)
    model.eval()
    return model, tokenizer


def _split(found: Any) -> Any:
    return found["train"] if "train" in found else found[next(iter(found))]


def _quota_rows(folder: str, quotas: tuple[int, ...], scheme: str, signature: str) -> Iterator[dict[str, Any]]:
    """The rows :func:`read_quotas` takes with ``quotas`` from the shards (files) of the dataset in ``folder``,
    streamed. ``quotas`` is a tuple because ``Dataset.from_generator`` would split a list into separate calls;
    ``scheme`` (:data:`QUOTA_SCHEME`) and ``signature`` only key the cache."""
    import datasets
    streamed = _split(datasets.load_dataset(folder, streaming=True))

    def read(shard: int, skip: int, count: int) -> Iterable[dict[str, Any]]:
        return streamed.shard(num_shards=streamed.num_shards, index=shard).skip(skip).take(count)

    yield from read_quotas(list(quotas), read)


def split_files(folder: Path) -> list[Path] | None:
    """The data files of the split :func:`open_dataset` reads, in the order it reads them; None when the builder
    names none."""
    import datasets
    found = datasets.load_dataset_builder(str(folder)).config.data_files
    return [Path(str(path)) for path in _split(found)] if found else None


def file_rows(path: Path) -> int | None:
    """The row count a parquet file's metadata records; None for another kind of file."""
    if path.suffix != ".parquet":
        return None
    import pyarrow.parquet
    return pyarrow.parquet.ParquetFile(path).metadata.num_rows


def shard_quotas(folder: Path, streamed: Any, max_rows: int) -> tuple[list[int], str]:
    """:func:`plan_quotas` for the streamed split of ``folder``: its shard count, data files, their parquet row
    counts (:func:`file_rows`) and sizes."""
    files = split_files(folder) or []
    try:
        return plan_quotas(streamed.num_shards, [file_rows(path) for path in files],
                           [path.stat().st_size for path in files], max_rows)
    except ValueError as error:
        raise SystemExit(f"--data {folder}: {error}") from None


def open_dataset(folder: Path, max_rows: int | None = None) -> Any:
    """The ``train`` split (or the first) of the dataset in ``folder``, read by ``datasets.load_dataset`` (a
    Hugging Face dataset repo, or parquet, json/jsonl, csv, txt or zipped txt files), its files in name order.
    With ``max_rows``, ``max_rows`` rows, or every row when there are fewer (:func:`shard_quotas` and
    :func:`read_quotas`: a share from the start of each file, or the first rows of one file), streamed into a
    cached dataset (``Dataset.from_generator``, keyed by the folder's files, the shares and
    :data:`QUOTA_SCHEME`), so a large dataset is not converted in full. A folder it cannot read stops the
    script naming what the folder holds."""
    import datasets
    if not folder.is_dir():
        raise SystemExit(f"--data {folder} is not a folder; give the dataset folder (a recipe's hf dest)")
    size = sum(path.stat().st_size for path in data_files(folder))
    if max_rows is None and size > LARGE_FOLDER_BYTES:
        say(f"{folder} holds {size / 2 ** 30:.1f} GiB; reading every row (--max-rows N reads only N)")
    try:
        if max_rows is None:
            return _split(datasets.load_dataset(str(folder)))
        streamed = _split(datasets.load_dataset(str(folder), streaming=True))
        quotas, how = shard_quotas(folder, streamed, max_rows)
        rows = datasets.Dataset.from_generator(_quota_rows, features=streamed.features, gen_kwargs={
            "folder": str(folder), "quotas": tuple(quotas), "scheme": QUOTA_SCHEME,
            "signature": folder_signature(folder)})
        say(max_rows_line(max_rows, len(rows), quotas, how))
        return rows
    except Exception as error:  # whatever datasets raises for a folder it cannot read
        text = f"{type(error).__name__}: {error}"
        raise SystemExit(f"--data {folder}: datasets.load_dataset cannot read it ({text}); the folder holds "
                         f"{folder_listing(folder)}; it reads a Hugging Face dataset repo or parquet, json/jsonl, csv, "
                         f"txt or zipped txt files{load_hint(text, max_rows, size)}") from None


class Footer(NamedTuple):
    """What a parquet file's footer says: its ``rows``, its ``columns`` (name -> Arrow type), its row ``groups``
    (``(rows, compressed bytes)`` of each) and the columns' datasets ``features``."""
    rows: int
    columns: dict[str, str]
    groups: tuple[tuple[int, int], ...]
    features: Any


def hub_file(repo: str, revision: str, name: str) -> Any:
    """The file ``name`` of the dataset ``repo`` at the commit ``revision``, opened for reading over HTTP ranges
    (``HfFileSystem``, no token)."""
    from huggingface_hub import HfFileSystem
    return HfFileSystem(token=False).open(f"datasets/{repo}@{revision}/{name}", "rb")


def parquet_footer(repo: str, revision: str, name: str) -> Footer:
    """The :class:`Footer` of the parquet file ``name`` of ``repo`` at ``revision`` (no row is read)."""
    import datasets
    import pyarrow.parquet
    with hub_file(repo, revision, name) as handle:
        found = pyarrow.parquet.ParquetFile(handle)
        schema, meta = found.schema_arrow, found.metadata
        groups = tuple((meta.row_group(group).num_rows,
                        sum(meta.row_group(group).column(column).total_compressed_size
                            for column in range(meta.row_group(group).num_columns)))
                       for group in range(meta.num_row_groups))
        return Footer(meta.num_rows, {field.name: str(field.type) for field in schema}, groups,
                      datasets.Features.from_arrow_schema(schema))


def read_hub_file(repo: str, revision: str, file: HubFile, skip: int, count: int) -> Iterator[dict[str, Any]]:
    """Up to ``count`` rows of ``file`` after its first ``skip``: a parquet file reads only the row groups that hold
    them (:func:`row_group_slices`), a JSON lines file its lines from the start (:func:`jsonl_rows`)."""
    with hub_file(repo, revision, file.name) as handle:
        if file.kind == "jsonl":
            yield from jsonl_rows(handle, skip, count, file.name)
            return
        import pyarrow.parquet
        found = pyarrow.parquet.ParquetFile(handle)
        sizes = [found.metadata.row_group(group).num_rows for group in range(found.num_row_groups)]
        for group, start, stop in row_group_slices(sizes, skip, count):
            yield from found.read_row_group(group).slice(start, stop - start).to_pylist()


def _hub_rows(repo: str, revision: str, names: tuple[str, ...], sizes: tuple[int, ...], kinds: tuple[str, ...],
              quotas: tuple[int, ...], tally: str) -> Iterator[dict[str, Any]]:
    """:func:`read_hub_rows` for ``Dataset.from_generator`` (tuples: it would split lists into separate calls),
    writing the rows taken from each file to the JSON file ``tally`` at the end."""
    taken = [0] * len(names)
    yield from read_hub_rows(repo, revision, [HubFile(*item) for item in zip(names, sizes, kinds)], quotas, taken)
    Path(tally).write_text(json.dumps(taken), encoding="utf-8")


def _footers(address: HubAddress, revision: str, files: Sequence[HubFile]) -> list[Footer]:
    from concurrent.futures import ThreadPoolExecutor

    def footer(file: HubFile) -> Footer:
        try:
            return parquet_footer(address.repo, revision, file.name)
        except Exception as error:  # whatever the network, the file system or pyarrow raise
            advice = "run the same command again" if network_error(error) else DOWNLOAD_ADVICE
            raise SystemExit(f"--data {address}: reading the footer of {file.name} at commit {revision} failed "
                             f"({type(error).__name__}: {error}); {advice}") from None

    with ThreadPoolExecutor(FOOTER_THREADS) as pool:
        return list(pool.map(footer, files))


def _keep_hub_rows(address: HubAddress, revision: str, files: Sequence[HubFile], max_rows: int,
                   folder: Path) -> None:
    """Read the rows of ``address`` at ``revision`` (:func:`plan_quotas` over the parquet footers' row counts, or the
    JSON lines files' sizes; a parquet read above :data:`MAX_READ_BYTES` refused) and keep them in ``folder``:
    ``rows/`` (``save_to_disk``) and ``read.json`` (:func:`hub_read`), made in a temporary folder and renamed, so
    ``folder`` is complete or absent; temporary folders a killed read left are removed first. A failure stops the
    script (:func:`read_failure`) and keeps nothing."""
    import datasets
    counts: list[int | None] = [None] * len(files)
    features = None
    if files[0].kind == "parquet":
        began = time.monotonic()
        say(f"{address}: reading the footers of {len(files)} parquet files (row counts and columns, no rows)")
        footers = _footers(address, revision, files)
        problem = column_problem([file.name for file in files], [footer.columns for footer in footers])
        if problem:
            raise SystemExit(f"--data {address}: {problem}")
        counts, features = [footer.rows for footer in footers], footers[0].features
        say(f"{address}: footers read in {time.monotonic() - began:.1f} s")
    if files[0].kind == "jsonl":
        quotas, how = plan_quotas(len(files), counts, [file.size for file in files], max_rows)
        how += JSONL_SHARES
    else:
        quotas, how = parquet_quotas([footer.groups for footer in footers], [file.size for file in files], max_rows)
        size, groups = read_size([footer.groups for footer in footers], quotas)
        used = sum(1 for quota in quotas if quota)
        say(f"{address}: reading {size:,} bytes: {groups} row groups of {used} files")
        problem = size_problem(size, used, max_rows)
        if problem:
            raise SystemExit(f"--data {address}: {problem}")
    for stale in folder.parent.glob(f"{folder.name}.tmp-*"):
        shutil.rmtree(stale, ignore_errors=True)
    temporary = folder.with_name(f"{folder.name}.tmp-{os.getpid()}")
    temporary.mkdir(parents=True)
    try:
        try:
            rows = datasets.Dataset.from_generator(_hub_rows, features=features, cache_dir=str(temporary / "build"),
                                                   gen_kwargs={
                "repo": address.repo, "revision": revision, "names": tuple(file.name for file in files),
                "sizes": tuple(file.size for file in files), "kinds": tuple(file.kind for file in files),
                "quotas": tuple(quotas), "tally": str(temporary / "taken.json")})
        except Exception as error:  # the datasets library wraps what the generator raised
            raise SystemExit(f"--data {address}: {read_failure(error)}") from None
        rows.save_to_disk(str(temporary / "rows"))
        taken = json.loads((temporary / "taken.json").read_text(encoding="utf-8"))
        read = hub_read(address, revision, max_rows, files, counts, quotas, taken, how)
        (temporary / "read.json").write_text(json.dumps(read, indent=2) + "\n", encoding="utf-8")
        shutil.rmtree(temporary / "build", ignore_errors=True)
        (temporary / "taken.json").unlink()
        with contextlib.suppress(OSError):  # another job kept the same rows first: theirs are used
            temporary.rename(folder)
    finally:
        shutil.rmtree(temporary, ignore_errors=True)


def open_hub(address: HubAddress, max_rows: int, pinned: tuple[str, Path] | None = None) -> tuple[Any, dict[str, Any]]:
    """``(rows, dataset record)`` of the Hub dataset ``address``: the repo asked once from the Hub API
    (:func:`hub_commit`, at the commit ``pinned`` names when a model's report records one, else the latest), its
    data files chosen (:func:`hub_files`), and ``max_rows`` rows read at that commit (:func:`_keep_hub_rows`) or
    taken from the copy an earlier read kept (:func:`hub_cache_key`; no other network then). Anything refused
    stops the script before any row or model loads; a kept folder without its rows or ``read.json`` stops it
    naming the folder to remove."""
    import datasets
    try:
        revision, siblings = hub_commit(address, pinned[0] if pinned else None, hub_lib.fetch_json)
        files, split = hub_files(address, siblings)
    except (ValueError, hub_lib.HubUnreachable) as error:
        raise SystemExit(f"--data {address}: {error}") from None
    kind = "parquet" if files[0].kind == "parquet" else "JSON lines"
    origin = f"recorded in {pinned[1]}" if pinned else "the repo's latest"
    which = f", the {split} split" if split else ""
    say(f"{address}: commit {revision} ({origin}); {len(files)} {kind} files{which}, "
        f"{sum(file.size for file in files):,} bytes")
    folder = Path(datasets.config.HF_DATASETS_CACHE) / HUB_CACHE / hub_cache_key(address, revision, max_rows, files)
    if not folder.exists():
        _keep_hub_rows(address, revision, files, max_rows, folder)
    elif (folder / "read.json").is_file() and (folder / "rows").is_dir():
        say(f"{address}: the rows of an earlier read with --max-rows {max_rows} at this commit, kept in {folder}")
    else:
        raise SystemExit(f"--data {address}: {folder} holds no complete read (rows/ and read.json): remove it "
                         f"(rm -rf {folder}) and run the same command again")
    read = json.loads((folder / "read.json").read_text(encoding="utf-8"))
    rows = datasets.load_from_disk(str(folder / "rows"))
    say(max_rows_line(max_rows, len(rows), read["quotas"], read["how"]))
    return rows, hub_record(read, len(rows))


@contextlib.contextmanager
def data_errors(data: Path | HubAddress) -> Iterator[None]:
    """Turn a :class:`LayoutError` in the ``with`` body into the script's exit message, naming ``--data``."""
    try:
        yield
    except LayoutError as error:
        raise SystemExit(f"--data {data}: {error}") from None


def open_rows(args: argparse.Namespace, models: Sequence[Path] = ()) -> tuple[Any, Layout, dict[str, Any]]:
    """``(rows, layout, dataset)`` of ``--data``: :func:`open_dataset` (``--max-rows``), or :func:`open_hub` for a
    ``hf:`` address (at the commit the reports of the model folders ``models`` record, :func:`recorded_revision`;
    those reports are first checked for ``--data`` and ``--max-rows``, :func:`check_run`), :func:`detect_layout` on its first rows with ``--format`` and ``--column``,
    :func:`row_content` over the first :data:`CHECK_ROWS` rows (so a layout it cannot tell or a row of another shape
    stops the script before any model loads), and the :func:`dataset_record` (:func:`hub_record`) the reports
    keep."""
    for folder in models:  # a model from a run on another --data or --max-rows is refused before any read
        check_run(folder, args.data, None, args.max_rows, None)
    hub = isinstance(args.data, HubAddress)
    if hub:
        try:
            pinned = recorded_revision(models, args.data)
        except ValueError as error:
            raise SystemExit(f"--data {args.data}: {error}") from None
        rows, dataset = open_hub(args.data, args.max_rows, pinned)
    else:
        rows = open_dataset(args.data, args.max_rows)
    first = rows.select(range(min(CHECK_ROWS, len(rows)))).to_list()
    with data_errors(args.data):
        layout = detect_layout(rows.column_names, first[:DETECT_ROWS], args.format, args.column)
        for index, row in enumerate(first):
            with contextlib.suppress(SkipRow):
                row_content(row, layout, index)
    if not hub:
        dataset = dataset_record(args.data, len(rows), split_files(args.data))
    limit = f" (--max-rows {args.max_rows})" if args.max_rows else ""
    say(f"{args.data}: {len(rows):,} rows{limit}, {dataset['held_out']['count']:,} held out across them; "
        f"{describe_layout(layout)}")
    return rows, layout, dataset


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


def padded_batch(id_lists: list[list[int]], pad: int, where: str) -> tuple[Any, Any, Any]:
    """``(ids, mask, labels)`` of a right-padded batch on ``where``; ``labels`` is the next token, -100 where
    there is none (padding and each row's last token)."""
    import torch
    longest = max(map(len, id_lists))
    ids = torch.full((len(id_lists), longest), pad, dtype=torch.long)
    mask = torch.zeros((len(id_lists), longest), dtype=torch.long)
    for row, found in enumerate(id_lists):
        ids[row, :len(found)] = torch.tensor(found, dtype=torch.long)
        mask[row, :len(found)] = 1
    labels = torch.full_like(ids, -100)
    labels[:, :-1] = torch.where(mask[:, 1:].bool(), ids[:, 1:], -100)
    return ids.to(where), mask.to(where), labels.to(where)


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
    reloaded, info = AutoModelForCausalLM.from_pretrained(folder, dtype=torch.float32, output_loading_info=True,
                                                          local_files_only=True)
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
