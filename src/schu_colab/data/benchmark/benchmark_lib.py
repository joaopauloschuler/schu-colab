"""The standard-library part of ``benchmark.py``, the script ``schu-colab benchmark`` runs on a Colab VM.

It imports only the standard library, so ``schu-colab`` checks the script's arguments and prints its ``--help`` on
the local computer: the argument parser, the task groups (:data:`TASK_GROUPS`), the walk from an lm-eval name to
its tasks and their Hub dataset repos, the gated-dataset and model-repo checks (an injected fetcher), the batch
size after an out-of-memory error, and the report from lm-eval's results documents and sample records (headline
metric, chance levels, runs of different shot counts merged, paired differences between models, the table).
"""

from __future__ import annotations

import argparse
import math
import re
import sys
import time
import urllib.error
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, NamedTuple

#: The shared Hub module's folder (``hub_lib``), synced beside this one (``schu_colab.scripts.ScriptFolder.shared``).
HUB_FOLDER = Path(__file__).resolve().parent.parent / "hub"
if str(HUB_FOLDER) not in sys.path:
    sys.path.append(str(HUB_FOLDER))
import hub_lib  # noqa: E402

#: The dtypes ``--precision`` offers.
PRECISIONS = ("fp32", "bf16", "fp16")


def say(text: str) -> None:
    """One progress line on stdout, flushed (the job log shows it at once)."""
    print(f"[{time.strftime('%H:%M:%S')}] {text}", flush=True)


def _positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"{value} is not 1 or more")
    return value


def _percent(text: str) -> float:
    value = float(text)
    if not 0 < value <= 100:
        raise argparse.ArgumentTypeError(f"{text} is not above 0 and at most 100")
    if lm_eval_limit(None, value) == 0:
        raise argparse.ArgumentTypeError(f"{text} is too small: lm-eval would score no document")
    return value


def _not_negative(text: str) -> int:
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError(f"{value} is less than 0")
    return value


# -- arguments --------------------------------------------------------------------------------------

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
                    "the same dtype and the same few-shot counts, each loaded once: from a folder on the VM, or from "
                    "the Hugging Face Hub at the commit the Hub lists for a repo id (public ungated repos only). "
                    "Tasks whose dataset is gated on the Hub are refused before any model loads (no token is used); "
                    "lm-eval downloads the task datasets. Writes --out (JSON: per task its metric, documents, chance "
                    "level; per model each score with its stderr and, when several models are given, for every "
                    "model after the first the difference from the first with a paired stderr), lm-eval's results "
                    f"per model next to it, and prints a table. Task groups: {groups}.")
    parser.add_argument("--model", required=True, action="append", metavar="DIR|REPO",
                        help="a model folder on the VM or a Hugging Face model repo id such as "
                             "HuggingFaceTB/SmolLM2-135M (a path that exists on the VM is a folder; no @REV suffix: "
                             "the commit the Hub lists is used; adapters are refused); repeat to score several, and "
                             "every model after the first is compared with the first")
    parser.add_argument("--tasks", required=True, type=_task_list, metavar="NAMES",
                        help="comma-separated task group names (" + ", ".join(TASK_GROUPS) + ") and lm-eval task or "
                             "group names, e.g. quick,mmlu (`python3 -m lm_eval ls tasks` on the VM lists them)")
    parser.add_argument("--out", required=True, type=Path, metavar="FILE.json", help="the report file")
    parser.add_argument("--num-fewshot", type=_not_negative, metavar="N",
                        help="few-shot examples for every task (default: the group's count; a task named by itself "
                             "takes lm-eval's default for it)")
    limits = parser.add_mutually_exclusive_group()
    limits.add_argument("--limit", type=_positive, metavar="N",
                        help="a quick check only: score the first N documents of each task (of each subtask of a "
                             "group such as mmlu); default: every document")
    limits.add_argument("--pct-limit", type=_percent, metavar="P",
                        help="a quick check only: score the first P percent of each task's documents (of each "
                             "subtask of a group such as mmlu), rounded up to a whole document; P above 0 and at "
                             "most 100, decimals allowed (12.5), and not so small that no document is left; 100 scores every document, as without it; not "
                             "with --limit")
    parser.add_argument("--precision", choices=PRECISIONS, default="fp32",
                        help="the dtype every model's weights are loaded in (default fp32; bf16 falls back to fp32 "
                             "when the GPU has no bfloat16). In bf16 or fp16 a score depends on which documents share "
                             "a batch, so it changes with the batch size")
    parser.add_argument("--batch-size", type=_batch_size, default=BATCH_SIZE, metavar="N|auto",
                        help=f"documents per batch, the same for every model (default {BATCH_SIZE}); a run out of GPU "
                             "memory is run again at half the batch size, down to 1, and the report records the "
                             "batch size each model was scored at; auto lets lm-eval probe the largest batch that "
                             "fits, per model, which in bf16 or fp16 makes scores depend on the batch composition")
    parser.add_argument("--max-batch-size", type=_positive, default=MAX_BATCH_SIZE, metavar="N",
                        help=f"the largest batch --batch-size auto may choose (default {MAX_BATCH_SIZE})")
    parser.add_argument("--trust-remote-code", action="store_true",
                        help="run the Python code a model's repository or folder ships (its config's auto_map) to "
                             "load a model architecture transformers does not have; that code runs on the VM. An "
                             "auto_map entry that takes code from another repository is refused. Default: off, and "
                             "such a model is refused")
    return parser


#: How much :func:`lm_eval_limit` shrinks the fraction P/100, so that lm-eval's ``ceil(documents * fraction)`` is
#: not pushed one document up by the float error of P/100 (0.07 * 100 is 7.000000000000001). The shrink takes at
#: most ``documents * 1e-12`` off the product: below 1e-4, the smallest fractional part a P with two decimals can
#: leave, for any task under 1e8 documents, so the true ceiling is never lowered either.
SHRINK = 1e-12


def lm_eval_limit(limit: int | None, pct_limit: float | None) -> int | float | None:
    """The ``limit`` of lm-eval's ``simple_evaluate`` for ``--limit`` or ``--pct-limit``: the count; the fraction
    ``pct_limit / 100`` less :data:`SHRINK` of itself (lm-eval reads a value below 1.0 as a fraction of each task's
    documents, rounded up, and 1.0 or more as a count); or None (every document) for neither or
    ``--pct-limit 100``."""
    if pct_limit is not None:
        return pct_limit / 100 * (1 - SHRINK) if pct_limit < 100 else None
    return limit


def limit_notice(limit: int | None, pct_limit: float | None) -> str:
    """The log's notice that a run scores only part of each task (``--limit N`` or ``--pct-limit P`` below 100):
    a quick check, not the full test sets; empty for a run of every document."""
    if lm_eval_limit(limit, pct_limit) is None:
        return ""
    given = f"--limit {limit}" if pct_limit is None else f"--pct-limit {str(pct_limit).removesuffix('.0')}"
    return f"{given}: a quick check, not the full test sets"


#: The parser of each script, by the name ``schu-colab benchmark`` knows it under.
PARSERS = {"benchmark": benchmark_parser}


# -- models -----------------------------------------------------------------------------------------

class ModelSource(NamedTuple):
    """Where one ``--model`` is read from: ``given`` (as typed), ``kind`` (``folder`` or ``hub``) and, for a Hub
    repo, the commit ``revision`` the Hub API lists (set by :func:`check_model_repos`)."""
    given: str
    kind: str
    revision: str | None = None

    @property
    def label(self) -> str:
        """The short name of the table and the raw file: the folder's or the repo's last part."""
        return Path(self.given).name or self.given


def model_source(given: str, exists: bool) -> ModelSource:
    """``given`` as a folder (``exists``: the path exists on the VM) or a Hub repo id (``owner/name`` or ``name``).
    ValueError, naming what to give, for a path that does not exist, a ``@REV`` suffix and text that is no repo id."""
    if exists:
        return ModelSource(given, "folder")
    if "@" in given:
        raise ValueError(f"--model {given}: a revision suffix (@REV) is not supported; give the repo id alone (the "
                         "commit the Hub lists is loaded and recorded) or a model folder on the VM")
    if given.startswith(("/", ".", "~")) or ".." in given or given.count("/") > 1:
        raise ValueError(f"--model {given}: no such folder on the VM (and not a Hugging Face repo id such as "
                         "HuggingFaceTB/SmolLM2-135M)")
    if not hub_lib.REPO_ID.fullmatch(given):
        raise ValueError(f"--model {given}: neither a folder on the VM nor a Hugging Face repo id such as "
                         "HuggingFaceTB/SmolLM2-135M")
    return ModelSource(given, "hub")


#: The file of a PEFT adapter repo: transformers then loads the base model it names instead.
ADAPTER_FILE = "adapter_config.json"


def check_model_repos(sources: Sequence[ModelSource], fetch: Any) -> tuple[list[ModelSource], list[str]]:
    """``(sources, problems)``: each Hub repo of ``sources`` asked once from the Hub API (``fetch(url)`` returns the
    API's JSON, no token, and raises on an HTTP or network error; :func:`hub_lib.ask_hub`), its ``revision`` set to the
    commit the API lists; one line per repo that is gated, private, unknown or an adapter, naming the model and
    what to do. :class:`hub_lib.HubUnreachable` when the API cannot be asked (never read as public)."""
    answers: dict[str, tuple[str | None, str | None]] = {}
    for source in sources:
        if source.kind != "hub" or source.given in answers:
            continue
        repo = source.given
        try:
            info = hub_lib.ask_hub(fetch, hub_lib.HF_MODEL_API + repo)
        except urllib.error.HTTPError as error:  # 401/404: private or missing
            answers[repo] = (None, f"--model {repo}: no folder of that name on the VM, and the Hub API lists no "
                                   f"public model repo {repo} (HTTP {error.code}); check the spelling, or give a "
                                   "model folder on the VM")
            continue
        files = {item.get("rfilename") for item in info.get("siblings") or () if isinstance(item, dict)}
        problem = hub_lib.access_problem(info)
        why = (f"the model repo {problem}" if problem
               else "the Hub API lists no commit for it" if not info.get("sha") else None)
        answer = None if why is None else (
            f"--model {repo}: {why}; schu-colab never uses a Hugging Face token, so only public ungated model "
            "repos are loaded: give another model, or a model folder on the VM")
        if answer is None and ADAPTER_FILE in files:
            answer = adapter_refusal(repo)
        answers[repo] = (info.get("sha"), answer)
    resolved = [source._replace(revision=answers[source.given][0]) if source.kind == "hub" else source
                for source in sources]
    problems = list(dict.fromkeys(answer[1] for answer in answers.values() if answer[1]))
    return resolved, problems


def adapter_refusal(given: str) -> str:
    """The message for a model given as a PEFT adapter (its :data:`ADAPTER_FILE`)."""
    return (f"--model {given}: an adapter ({ADAPTER_FILE}), not a full model: transformers would load the base model "
            "it names, which is not checked; merge the adapter into its base model and give that folder, or give "
            "the base model")


def load_options(source: ModelSource, trust_remote_code: bool) -> dict[str, Any]:
    """The ``from_pretrained`` options of ``source`` (config, model and tokenizer alike): a folder strictly from
    its files (``local_files_only``), a Hub repo at its recorded ``revision``; ``trust_remote_code`` as given."""
    where: dict[str, Any] = ({"local_files_only": True} if source.kind == "folder" else {"revision": source.revision})
    return {**where, "trust_remote_code": trust_remote_code}


def remote_code_refusal(given: str, error: BaseException) -> str | None:
    """The message for a model that transformers refuses to load without ``trust_remote_code`` (its error names
    ``trust_remote_code``), naming ``--trust-remote-code``; None for any other error."""
    if "trust_remote_code" not in str(error):
        return None
    return (f"--model {given}: its architecture is code shipped in the model's repository or folder (auto_map), "
            "which is not run by default; to run that code on the VM, run the same command with --trust-remote-code")


def remote_code_failure(given: str, error: BaseException, frames: Sequence[tuple[str, int]],
                        transformers: str | None) -> str | None:
    """The message for an error raised while the model's own code (a ``transformers_modules`` file, run with
    ``--trust-remote-code``) was running: the error, the deepest frame in that code and the installed
    ``transformers`` version; None when no frame of ``frames`` (``(filename, line)``, outermost first) is in it."""
    mine = [(name, line) for name, line in frames if "/transformers_modules/" in name.replace("\\", "/")]
    if not mine:
        return None
    name, line = mine[-1]
    return (f"--model {given}: the model's own code failed while loading ({type(error).__name__}: {error}, at "
            f"{Path(name).name} line {line}) with transformers {transformers or '(version unknown)'} on this VM; "
            "that code comes from the model's repository, so it may need another transformers version or a fix "
            "there")


def code_references(*configs: dict[str, Any]) -> list[str]:
    """The ``auto_map`` entries (``module.Class`` or ``repo--module.Class``) of a model's ``config.json`` and
    ``tokenizer_config.json`` contents, in order, each once."""
    found: list[str] = []
    for config in configs:
        for value in (config.get("auto_map") or {}).values() if isinstance(config.get("auto_map"), dict) else ():
            found.extend(item for item in (value if isinstance(value, (list, tuple)) else [value])
                         if isinstance(item, str) and item)
    return list(dict.fromkeys(found))


def foreign_code(source: ModelSource, references: Sequence[str]) -> list[str]:
    """The other repos ``references`` (:func:`code_references`) take code from: the ``repo`` of each
    ``repo--module.Class`` that is not ``source``'s own repo (a folder has none)."""
    repos = [item.split("--", 1)[0] for item in references if "--" in item]
    return list(dict.fromkeys(repo for repo in repos if source.kind == "folder" or repo != source.given))


def foreign_code_refusal(given: str, repos: Sequence[str]) -> str:
    """The message for a model whose ``auto_map`` takes code from other repos (unchecked and unpinned)."""
    return (f"--model {given}: its auto_map takes code from another repository ({', '.join(repos)}), which would run "
            "unchecked and at that repository's default branch; schu-colab runs only the code of the model's own "
            "repository or folder")


def remote_code_line(given: str, references: Sequence[str]) -> str:
    """The log line, under ``--trust-remote-code``, saying whether ``given`` runs code from its repository."""
    if references:
        return f"--trust-remote-code: {given} runs code from its repository or folder on this VM ({', '.join(references)})"
    return f"--trust-remote-code: {given} ships no code (no auto_map); transformers' own classes load it"


def out_of_memory_message(given: str, names: Sequence[str], size: int | str) -> str:
    """The message when ``given`` runs out of GPU memory at batch size 1 (or with ``--batch-size auto``)."""
    where = "with --batch-size auto" if size == "auto" else "even at batch size 1"
    return (f"--model {given}: out of GPU memory {where} on {', '.join(names)}; try --precision bf16, --limit N or "
            "--pct-limit P, or a session with a larger GPU")


def halved(batch_size: int) -> int | None:
    """The batch size to retry with after running out of GPU memory at ``batch_size``: half of it (rounded down),
    None at 1."""
    return batch_size // 2 if batch_size > 1 else None


def no_sdpa(error: BaseException) -> bool:
    """Whether ``error`` is transformers refusing ``attn_implementation="sdpa"`` for an architecture without it."""
    text = str(error)
    return "does not support" in text and "scaled_dot_product_attention" in text


def model_notes(models: Sequence[dict[str, Any]], asked: int | str, precision: str) -> list[str]:
    """The report's notes on how models were run: each model scored at a smaller batch size than ``asked`` after
    running out of GPU memory (in bf16 or fp16 its scores then depend on that batch size) and each model loaded
    with eager attention because its architecture has no sdpa."""
    notes = []
    for model in models:
        smaller = sorted({size for size in model["batch_sizes"].values() if isinstance(size, int) and size != asked})
        if asked != "auto" and smaller:
            note = (f"{model['model']}: out of GPU memory at batch size {asked}, scored at batch size "
                    f"{', '.join(map(str, smaller))}")
            if precision != "fp32":
                note += (f"; in {precision} a score depends on which documents share a batch, so its scores are not "
                         f"strictly comparable with those of a model scored at {asked}")
            notes.append(note)
        if model.get("attn_implementation") == "eager":
            notes.append(f"{model['model']}: loaded with eager attention (its architecture has no sdpa)")
    return notes


# -- tasks and the report ------------------------------------------------------------------------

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


def gated_problems(repos: dict[str, str | None], fetch: Any) -> dict[str, str]:
    """Per task of ``repos`` (task -> Hub dataset repo) whose dataset is not openly readable (gated, private,
    missing, or not known), the reason. ``fetch(url)`` returns the Hub API's JSON for a URL (no token) and raises
    on an HTTP or network error; :class:`hub_lib.HubUnreachable` when the API cannot be asked. Each repo is asked once."""
    answers: dict[str, str | None] = {}
    problems = {}
    for task, repo in repos.items():
        if repo is None:
            problems[task] = "its lm-eval config names no Hub dataset repo, so it cannot be checked for gating"
            continue
        if repo not in answers:
            try:
                info = hub_lib.ask_hub(fetch, hub_lib.HF_DATASET_API + repo)
                answers[repo] = hub_lib.access_problem(info)
            except urllib.error.HTTPError as error:  # 401/404: private or missing
                answers[repo] = f"cannot be read without a token or is missing (HTTP {error.code})"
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
    for every model after the first, its difference from the first ± the paired stderr; then the report's
    ``notes``. Metrics on a 0-1 scale are shown in percent; others (such as perplexity) as they are."""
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
    lines.append("scores in percent where the metric is 0-1" + ("; diff: model minus the first model, ± the paired "
                                                               "stderr" if len(models) > 1 else ""))
    if majority:
        lines.append("majority-class rate (always the most common answer): " + ", ".join(majority))
    reasons = {f"{task}: {change['why']}" for model in models[1:] for task, change in model["differences"].items()
               if "why" in change}
    lines.extend(f"note: {reason}" for reason in [*sorted(reasons), *report.get("notes", ())])
    return "\n".join(lines)
