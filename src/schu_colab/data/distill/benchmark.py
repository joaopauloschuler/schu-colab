"""Score causal language models on lm-evaluation-harness tasks (run on the VM).

Before any model loads: lm_eval must import (else the script names ``schu-colab setup NAME --preset lm-eval``),
every ``--model`` must be a model folder, the ``--tasks`` (groups of :data:`distill_lib.TASK_GROUPS` and lm-eval
tags expanded) must be lm-eval names that can run together (:func:`distill_lib.plan_tasks`: a task two names
stand for is scored once, with one few-shot count), and every task they stand for must read a Hub dataset
repo (``dataset_path``) the Hub API, asked without a token, lists as public and ungated; Python-class tasks
and tasks on file builders cannot be checked and are refused too. A refusal names the tasks and the
``--tasks`` that run everything else. The token variables are removed, ``HF_HUB_DISABLE_IMPLICIT_TOKEN=1`` is
set and the stored-token files point nowhere; models load from their folders only (``local_files_only``),
lm-eval downloads the task datasets.

Each model is loaded once in one dtype (``--precision``, default fp32), with ``attn_implementation="sdpa"``
and no remote code, wrapped in lm-eval's ``HFLM`` with one batch size for every model (``--batch-size``,
default 32; ``auto`` probes per model, at most ``--max-batch-size``), scored with ``simple_evaluate`` (no
chat template; one call per few-shot count), and freed before the next. Writes --out (JSON) after each model,
lm-eval's results of each model next to it (``OUT.N-NAME.lm-eval.json``, the sample records reduced to the
headline metric per document), and prints a table.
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
    """lm-eval's task index as :class:`distill_lib.TaskEntry` values (kind ``task``, ``py_task``, ``group``, ``tag``
    or ``unknown``)."""
    return {name: lib.TaskEntry(entry.kind.name.lower(), dict(entry.cfg) if isinstance(entry.cfg, dict) else None,
                                frozenset(entry.tags or ()))
            for name, entry in manager.task_index.items()}


def check_tasks(args: Any, manager: Any) -> lib.Plan:
    """The :class:`distill_lib.Plan` of ``--tasks``; stops the script on an unknown name, tasks that cannot be
    run as given, or a task whose dataset is not openly readable or cannot be checked."""
    index = task_index(manager)
    unknown = lib.unknown_tasks([task.name for task in lib.expand_tasks(args.tasks)], sorted(index))
    if unknown:
        raise SystemExit("; ".join(unknown) + f"; the groups here: {', '.join(lib.TASK_GROUPS)}; "
                         "`python3 -m lm_eval ls tasks` on the VM lists lm-eval's names")
    try:
        plan = lib.plan_tasks(args.tasks, args.num_fewshot, index)
    except lib.PlanError as error:
        raise SystemExit(f"--tasks {','.join(args.tasks)}: {error}") from None
    configs = {leaf: config for found in plan.leaves.values() for leaf, config in found.items()}
    problems = {leaf: why for leaf, config in configs.items() if (why := lib.uncheckable(config))}
    problems.update(lib.gated_problems({leaf: lib.dataset_repo(config) for leaf, config in configs.items()
                                        if leaf not in problems}, fetch_json))
    if problems:
        rest, notes = lib.remaining_tasks(plan, problems)
        shown = "; ".join(f"{task}: {why}" for task, why in list(problems.items())[:5])
        more = f" and {len(problems) - 5} more" if len(problems) > 5 else ""
        raise SystemExit(f"refused: {shown}{more}. schu-colab never uses a Hugging Face token, so only tasks on "
                         "public ungated Hub datasets are run; "
                         + (f"run the same command with --tasks {','.join(rest)}" if rest else "no task is left")
                         + "".join(f" ({note})" for note in notes))
    return plan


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
    plan = check_tasks(args, manager)
    where = lib.device()
    precision = args.precision
    if precision == "bf16" and not (where == "cuda" and torch.cuda.is_bf16_supported()):
        precision = "fp32"
        lib.say("no bfloat16 on this device: every model is loaded in float32")
    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[precision]
    lib.say(f"tasks: {', '.join(row.name for row in plan.rows)}; on {where} in {dtype}, batch size {args.batch_size}"
            + (f"; --limit {args.limit}: a quick check, not the full test sets" if args.limit else ""))
    summaries: list[dict[str, Any]] = []
    models: list[dict[str, Any]] = []
    report: dict[str, Any] = {
        "tasks": summaries, "models": models,
        "settings": {"tasks": args.tasks, "num_fewshot": args.num_fewshot, "limit": args.limit,
                     "precision_asked": args.precision, "precision": precision,
                     "dtype": str(dtype).removeprefix("torch."), "batch_size": args.batch_size,
                     "max_batch_size": args.max_batch_size if args.batch_size == "auto" else None,
                     "runs": {str(shots): names for shots, names in plan.runs.items()}, "attn_implementation": "sdpa",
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
        lm = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=args.batch_size,
                  max_batch_size=args.max_batch_size, device=where)
        loaded = time.monotonic()
        runs = [evaluator.simple_evaluate(model=lm, tasks=names, num_fewshot=shots, limit=args.limit,
                                          log_samples=True, apply_chat_template=False, task_manager=manager,
                                          verbosity="ERROR")
                for shots, names in plan.runs.items()]
        merged = lib.merge_runs(runs)
        if not summaries:
            summaries.extend(lib.task_summary(row, merged, [lib.dataset_repo(config)
                                                            for config in plan.leaves[row.name].values()],
                                              plan.pooled[row.name]) for row in plan.rows)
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
                 "batch_sizes": [args.batch_size if args.batch_size != "auto" else run["config"].get("batch_sizes")
                                 for run in runs], "raw": str(raw),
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
