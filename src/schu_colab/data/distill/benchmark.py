"""Score causal language models on lm-evaluation-harness tasks (run on the VM).

Before any model loads: lm_eval must import (else the script names ``schu-colab setup NAME --preset lm-eval``),
every ``--model`` must be a model folder, the ``--tasks`` (group names of :data:`distill_lib.TASK_GROUPS`
expanded) must be lm-eval task, group or tag names, and the Hub dataset repo of every task they stand for
(``dataset_path`` in lm-eval's task config) must be public and ungated by the Hub API, asked without a token;
a refused task is named with its repo and the ``--tasks`` left without it. The token variables are removed
and ``HF_HUB_DISABLE_IMPLICIT_TOKEN=1`` is set; models load from their folders only (``local_files_only``),
lm-eval downloads the task datasets.

Each model is loaded once in one dtype (``--precision``), with ``attn_implementation="sdpa"`` and no remote
code, wrapped in lm-eval's ``HFLM`` with ``batch_size="auto"`` (at most ``--max-batch-size``), scored with
``simple_evaluate`` (no chat template; one call per few-shot count), and freed before the next. Writes --out
(JSON) after each model, lm-eval's results of each model next to it (``OUT.N-NAME.lm-eval.json``, the sample
records reduced to the headline metric per document), and prints a table.
``python3 benchmark.py --help`` lists the arguments.
"""

from __future__ import annotations

import gc
import json
import os
import sys
import time
import urllib.request
from importlib import metadata
from pathlib import Path
from typing import Any

import distill_lib as lib

#: The packages whose versions the report records.
PACKAGES = ("lm_eval", "torch", "transformers", "datasets", "accelerate", "huggingface_hub")


def fetch_json(url: str) -> Any:
    """The JSON at ``url``, fetched without a token."""
    request = urllib.request.Request(url, headers={"User-Agent": "schu-colab-benchmark"})
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def task_index(manager: Any) -> dict[str, lib.TaskEntry]:
    """lm-eval's task index as :class:`distill_lib.TaskEntry` values; a Python-class task's config gets the class's
    ``DATASET_PATH``."""
    index = {}
    for name, entry in manager.task_index.items():
        kind = entry.kind.name.lower()
        config = dict(entry.cfg) if isinstance(entry.cfg, dict) else None
        if kind == "py_task" and config is not None:
            path = getattr(config.get("class"), "DATASET_PATH", None)
            if path and "dataset_path" not in config:
                config["dataset_path"] = path
        index[name] = lib.TaskEntry(kind, config, frozenset(entry.tags or ()))
    return index


def check_tasks(args: Any, manager: Any) -> tuple[list[lib.ChosenTask], dict[str, dict[str, str | None]]]:
    """``(chosen, repos)``: the tasks to run and, per task, the Hub dataset repo of each task it stands for; stops
    the script on an unknown name or a dataset that is not openly readable."""
    chosen = lib.expand_tasks(args.tasks, args.num_fewshot)
    index = task_index(manager)
    unknown = lib.unknown_tasks([task.name for task in chosen], sorted(index))
    if unknown:
        raise SystemExit("; ".join(unknown) + f"; the groups here: {', '.join(lib.TASK_GROUPS)}; "
                         "`python3 -m lm_eval ls tasks` on the VM lists lm-eval's names")
    repos = {task.name: {leaf: lib.dataset_repo(config) for leaf, config in lib.leaf_tasks(task.name, index)}
             for task in chosen}
    problems = lib.gated_problems({leaf: repo for found in repos.values() for leaf, repo in found.items()}, fetch_json)
    if problems:
        refused = {task.given for task in chosen if problems.keys() & repos[task.name].keys()}
        rest = lib.without(args.tasks, refused)
        shown = "; ".join(f"{task}: {why}" for task, why in list(problems.items())[:5])
        more = f" and {len(problems) - 5} more" if len(problems) > 5 else ""
        raise SystemExit(f"refused ({', '.join(sorted(refused))}): {shown}{more}. schu-colab never uses a Hugging Face "
                         "token, so only public ungated datasets are read; "
                         + (f"run the same command with --tasks {','.join(rest)}" if rest else "no task is left"))
    return chosen, repos


def check_models(folders: list[Path]) -> None:
    """Stop the script unless every folder holds a model (``config.json``)."""
    for folder in folders:
        if not (folder / "config.json").is_file():
            raise SystemExit(f"--model {folder}: no config.json; give a model folder (a recipe's hf dest or a "
                             "prune/train --out)")


def versions() -> dict[str, str | None]:
    """The installed version of each of :data:`PACKAGES`."""
    found: dict[str, str | None] = {}
    for name in PACKAGES:
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            found[name] = None
    return found


def shot_buckets(chosen: list[lib.ChosenTask]) -> dict[int | None, list[str]]:
    """The task names per few-shot count, in order of first use (one ``simple_evaluate`` call each)."""
    buckets: dict[int | None, list[str]] = {}
    for task in chosen:
        buckets.setdefault(task.shots, []).append(task.name)
    return buckets


def main(argv: list[str] | None = None) -> int:
    """Benchmark every --model; see the module docstring."""
    args = lib.benchmark_parser().parse_args(argv)
    lib.no_token()
    began = time.monotonic()
    try:
        import lm_eval  # noqa: F401
        from lm_eval import evaluator
        from lm_eval.models.huggingface import HFLM
        from lm_eval.tasks import TaskManager
    except ImportError as error:
        raise SystemExit(f"lm_eval does not import on this VM ({error}): install it with "
                         "`schu-colab setup NAME --preset lm-eval`") from None
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    check_models(args.model)
    manager = TaskManager()
    chosen, repos = check_tasks(args, manager)
    where = lib.device()
    precision = args.precision
    if precision == "bf16" and not (where == "cuda" and torch.cuda.is_bf16_supported()):
        precision = "fp32"
        lib.say("no bfloat16 on this device: every model is loaded in float32")
    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[precision]
    buckets = shot_buckets(chosen)
    lib.say(f"tasks: {', '.join(task.name for task in chosen)}; on {where} in {dtype}"
            + (f"; --limit {args.limit}: a quick check, not the full test sets" if args.limit else ""))
    summaries: list[dict[str, Any]] = []
    models: list[dict[str, Any]] = []
    report: dict[str, Any] = {
        "tasks": summaries, "models": models,
        "settings": {"tasks": args.tasks, "num_fewshot": args.num_fewshot, "limit": args.limit,
                     "precision": args.precision, "dtype": str(dtype).removeprefix("torch."), "batch_size": "auto",
                     "max_batch_size": args.max_batch_size, "attn_implementation": "sdpa",
                     "apply_chat_template": False, "trust_remote_code": False, "device": where},
        "versions": versions()}

    def write() -> None:
        report["seconds"] = round(time.monotonic() - began, 1)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    base: dict[str, Any] = {}
    for position, folder in enumerate(args.model):
        start = time.monotonic()
        if where == "cuda":
            torch.cuda.reset_peak_memory_stats()
        model = AutoModelForCausalLM.from_pretrained(folder, dtype=dtype, attn_implementation="sdpa",
                                                     local_files_only=True, trust_remote_code=False).to(where).eval()
        tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        lm = HFLM(pretrained=model, tokenizer=tokenizer, batch_size="auto", max_batch_size=args.max_batch_size,
                  device=where)
        loaded = time.monotonic()
        runs = [evaluator.simple_evaluate(model=lm, tasks=names, num_fewshot=shots, limit=args.limit,
                                          log_samples=True, apply_chat_template=False, task_manager=manager,
                                          verbosity="ERROR")
                for shots, names in buckets.items()]
        merged = lib.merge_runs(runs)
        if not summaries:
            summaries.extend(lib.task_summary(task, merged, list(repos[task.name].values())) for task in chosen)
        mine = {"scores": lib.model_scores(merged, summaries), "docs": lib.model_docs(merged, summaries)}
        raw = args.out.with_name(f"{args.out.stem}.{position}-{folder.name}.lm-eval.json")
        raw.parent.mkdir(parents=True, exist_ok=True)
        kept = [{key: value for key, value in run.items() if key != "samples"} for run in runs]
        raw.write_text(json.dumps({"runs": kept, "doc_values": mine["docs"]}, default=str, ensure_ascii=False) + "\n",
                       encoding="utf-8")
        if not base:
            base = mine
        found = {"model": str(folder), "label": folder.name, "parameters": runs[0]["config"].get("model_num_parameters"),
                 "scores": mine["scores"], "differences": {} if position == 0 else lib.compare(base, mine, summaries),
                 "batch_sizes": [run["config"].get("batch_sizes") for run in runs], "raw": str(raw),
                 "seconds": {"load": round(loaded - start, 1), "score": round(time.monotonic() - loaded, 1)},
                 "peak_gpu_memory_gib": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if where == "cuda" else None}
        models.append(found)
        write()
        lib.say(f"{folder}: scored in {found['seconds']['score']} s")
        del lm, model, runs, merged
        gc.collect()
        if where == "cuda":
            torch.cuda.empty_cache()
    print(lib.benchmark_table(report), flush=True)
    lib.say(f"report {args.out}; {report['seconds']} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
