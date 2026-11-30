"""Score causal language models on lm-evaluation-harness tasks (run on the VM by ``schu-colab benchmark``).

Before any model loads: lm_eval must import (else the script names ``schu-colab setup NAME --preset lm-eval``);
every ``--model`` must be a model folder on the VM (a path that exists, with ``config.json``) or a Hugging Face
model repo id that the Hub API, asked without a token, lists as public and ungated (its commit is recorded and
loaded); the ``--tasks`` (groups of :data:`benchmark_lib.TASK_GROUPS` and lm-eval tags expanded) must be lm-eval
names that can run together (:func:`benchmark_lib.plan_tasks`: a task two names stand for is scored once, with one
few-shot count), and every task they stand for must read a Hub dataset repo (``dataset_path``) the Hub API lists as
public and ungated; Python-class tasks and tasks on file builders cannot be checked and are refused too. A refusal
names the model or the tasks and what to run instead; a model that is an adapter (``adapter_config.json``) is
refused too, and the Hub API out of reach stops the script. Then each model's ``auto_map`` entries are read from
its ``config.json`` and ``tokenizer_config.json`` files (no code runs); under ``--trust-remote-code`` an entry that
takes code from another repo is refused and the log says, per model, whether it runs code from its repository.
Each model's config and tokenizer load next: a model whose config or tokenizer is code from its repository or
folder is refused unless ``--trust-remote-code`` is given. The token variables are
removed, ``HF_HUB_DISABLE_IMPLICIT_TOKEN=1`` is set and the stored-token files point nowhere; a folder loads
with ``local_files_only``, a repo id downloads into the Hugging Face cache on the VM, lm-eval downloads the task
datasets.

Each model is loaded once in one dtype (``--precision``, default fp32), with ``attn_implementation="sdpa"``
(``eager`` for an architecture without sdpa, noted in the report), wrapped in lm-eval's ``HFLM`` with one batch size for every model (``--batch-size``, default 32; ``auto`` probes
per model, at most ``--max-batch-size``), scored with ``simple_evaluate`` (no chat template; one call per few-shot
count), and freed before the next. A call that runs out of GPU memory at a fixed batch size is run again at half
the batch size (at batch size 1 the script stops, naming what to try); the report records the batch size of each
run and the peak memory of the runs that gave the scores. Writes --out (JSON) after each model,
lm-eval's results of each model next to it (``OUT.N-LABEL.lm-eval.json``, the sample records reduced to the
headline metric per document), and prints a table. ``python3 benchmark.py --help`` lists the arguments.
"""

from __future__ import annotations

import gc
import json
import sys
import time
import traceback
import urllib.request
from importlib import metadata
from pathlib import Path
from typing import Any

import benchmark_lib as lib

#: The packages whose versions the report records.
PACKAGES = ("lm_eval", "torch", "transformers", "datasets", "accelerate", "huggingface_hub")


def fetch_json(url: str) -> Any:
    """The JSON at ``url``, fetched without a token."""
    request = urllib.request.Request(url, headers={"User-Agent": "schu-colab-benchmark"})
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def task_index(manager: Any) -> dict[str, lib.TaskEntry]:
    """lm-eval's task index as :class:`benchmark_lib.TaskEntry` values (kind ``task``, ``py_task``, ``group``,
    ``tag`` or ``unknown``)."""
    return {name: lib.TaskEntry(entry.kind.name.lower(), dict(entry.cfg) if isinstance(entry.cfg, dict) else None,
                                frozenset(entry.tags or ()))
            for name, entry in manager.task_index.items()}


def check_tasks(args: Any, manager: Any) -> lib.Plan:
    """The :class:`benchmark_lib.Plan` of ``--tasks``; stops the script on an unknown name, tasks that cannot be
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
    try:
        problems.update(lib.gated_problems({leaf: lib.dataset_repo(config) for leaf, config in configs.items()
                                            if leaf not in problems}, fetch_json))
    except lib.HubUnreachable as error:
        raise SystemExit(f"--tasks {','.join(args.tasks)}: {error}") from None
    if problems:
        rest, notes = lib.remaining_tasks(plan, problems)
        shown = "; ".join(f"{task}: {why}" for task, why in list(problems.items())[:5])
        more = f" and {len(problems) - 5} more" if len(problems) > 5 else ""
        raise SystemExit(f"refused: {shown}{more}. schu-colab never uses a Hugging Face token, so only tasks on "
                         "public ungated Hub datasets are run; "
                         + (f"run the same command with --tasks {','.join(rest)}" if rest else "no task is left")
                         + "".join(f" ({note})" for note in notes))
    return plan


def check_models(given: list[str]) -> list[lib.ModelSource]:
    """Each ``--model`` as a :class:`benchmark_lib.ModelSource`; stops the script for a folder without
    ``config.json``, an adapter, a path that does not exist, and a repo id the Hub does not list as public and
    ungated (or when the Hub API cannot be reached)."""
    try:
        sources = [lib.model_source(text, Path(text).exists()) for text in given]
    except ValueError as error:
        raise SystemExit(str(error)) from None
    for source in sources:
        if source.kind == "folder" and (Path(source.given) / lib.ADAPTER_FILE).is_file():
            raise SystemExit(lib.adapter_refusal(source.given))
        if source.kind == "folder" and not (Path(source.given) / "config.json").is_file():
            raise SystemExit(f"--model {source.given}: no config.json; give a model folder (a recipe's hf dest or a "
                             "prune/train --out) or a Hugging Face model repo id")
    try:
        sources, problems = lib.check_model_repos(sources, fetch_json)
    except lib.HubUnreachable as error:
        raise SystemExit(f"--model: {error}") from None
    if problems:
        raise SystemExit("; ".join(problems))
    return sources


def download_file(repo: str, name: str, revision: str | None) -> Path | None:
    """The file ``name`` of the Hub model ``repo`` at ``revision`` (downloaded into the Hugging Face cache), or None
    when the repo has no such file."""
    from huggingface_hub import errors, hf_hub_download
    missing = (errors.EntryNotFoundError, getattr(errors, "RemoteEntryNotFoundError", errors.EntryNotFoundError))
    try:
        return Path(hf_hub_download(repo, name, revision=revision))
    except missing:
        return None


def code_references(source: lib.ModelSource) -> list[str]:
    """The ``auto_map`` entries of ``source``'s ``config.json`` and ``tokenizer_config.json``, read as files (no code
    runs): from the folder, or downloaded from the Hub repo at its revision."""
    configs = []
    for name in ("config.json", "tokenizer_config.json"):
        path = Path(source.given) / name if source.kind == "folder" else download_file(source.given, name,
                                                                                      source.revision)
        found = json.loads(path.read_text(encoding="utf-8")) if path is not None and path.is_file() else {}
        configs.append(found if isinstance(found, dict) else {})
    return lib.code_references(*configs)


def from_pretrained(loader: Any, source: lib.ModelSource, trust_remote_code: bool, **options: Any) -> Any:
    """``loader.from_pretrained`` for ``source`` (:func:`benchmark_lib.load_options`); a refusal to run the model's
    own code stops the script naming ``--trust-remote-code``, and an error inside that code (with the flag) stops it
    naming the file, the line and the transformers version. A refusal of sdpa attention is raised as it is."""
    try:
        return loader.from_pretrained(source.given, **lib.load_options(source, trust_remote_code), **options)
    except Exception as error:
        if lib.no_sdpa(error):
            raise
        frames = [(frame.filename, frame.lineno or 0) for frame in traceback.extract_tb(error.__traceback__)]
        message = (lib.remote_code_failure(source.given, error, frames, versions().get("transformers"))
                   if trust_remote_code else lib.remote_code_refusal(source.given, error))
        if message:
            raise SystemExit(message) from error
        raise


def load_model(loader: Any, source: lib.ModelSource, trust_remote_code: bool, dtype: Any) -> tuple[Any, str]:
    """``(model, attention)``: the model of ``source`` in ``dtype`` with sdpa attention, or with eager attention
    when its architecture has no sdpa."""
    try:
        return from_pretrained(loader, source, trust_remote_code, dtype=dtype, attn_implementation="sdpa"), "sdpa"
    except ValueError as error:
        if not lib.no_sdpa(error):
            raise
    lib.say(f"{source.given}: its architecture has no sdpa attention; loading it with eager attention")
    return from_pretrained(loader, source, trust_remote_code, dtype=dtype, attn_implementation="eager"), "eager"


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
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    sources = check_models(args.model)
    manager = TaskManager()
    plan = check_tasks(args, manager)
    trust = args.trust_remote_code
    remote: dict[str, bool] = {}
    tokenizers: dict[str, Any] = {}
    for source in sources:
        lib.say(f"{source.given}: " + ("a folder on the VM" if source.kind == "folder"
                                       else f"Hub model repo at commit {source.revision}"))
        references = code_references(source)
        if trust:
            foreign = lib.foreign_code(source, references)
            if foreign:
                raise SystemExit(lib.foreign_code_refusal(source.given, foreign))
            lib.say(lib.remote_code_line(source.given, references))
        remote[source.given] = trust and bool(references)
        from_pretrained(AutoConfig, source, trust)
        tokenizers[source.given] = from_pretrained(AutoTokenizer, source, trust)
    where = "cuda" if torch.cuda.is_available() else "cpu"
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
        "tasks": summaries, "models": models, "notes": [],
        "settings": {"tasks": args.tasks, "num_fewshot": args.num_fewshot, "limit": args.limit,
                     "precision_asked": args.precision, "precision": precision,
                     "dtype": str(dtype).removeprefix("torch."), "batch_size": args.batch_size,
                     "max_batch_size": args.max_batch_size if args.batch_size == "auto" else None,
                     "runs": {str(shots): names for shots, names in plan.runs.items()},
                     "apply_chat_template": False, "trust_remote_code": trust, "device": where},
        "versions": versions()}

    def write() -> None:
        report["seconds"] = round(time.monotonic() - began, 1)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    def evaluate(lm: Any, shots: int | None, names: list[str]) -> dict[str, Any]:
        return evaluator.simple_evaluate(model=lm, tasks=names, num_fewshot=shots, limit=args.limit, log_samples=True,
                                         apply_chat_template=False, task_manager=manager, verbosity="ERROR")

    base: dict[str, Any] = {}
    for position, source in enumerate(sources):
        start = time.monotonic()
        if where == "cuda":
            torch.cuda.reset_peak_memory_stats()
        model, attention = load_model(AutoModelForCausalLM, source, trust, dtype)
        model = model.to(where).eval()
        tokenizer = tokenizers[source.given]
        loaded = time.monotonic()
        runs: list[dict[str, Any]] = []
        sizes: dict[str, Any] = {}
        size = args.batch_size
        for shots, names in plan.runs.items():
            while True:
                lm = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=size, max_batch_size=args.max_batch_size,
                          device=where)
                try:
                    run = evaluate(lm, shots, names)
                    break
                except torch.cuda.OutOfMemoryError:
                    smaller = None if size == "auto" else lib.halved(size)
                    if smaller is None:
                        raise SystemExit(lib.out_of_memory_message(source.given, names, size)) from None
                # outside the except block, so the traceback no longer holds the failed batch's tensors
                del lm
                gc.collect()
                torch.cuda.empty_cache()
                if where == "cuda":  # the report's peak is that of the run that gives the scores
                    torch.cuda.reset_peak_memory_stats()
                lib.say(f"{source.given}: out of GPU memory at batch size {size}; {', '.join(names)} again at "
                        f"batch size {smaller}")
                size = smaller
            runs.append(run)
            sizes[str(shots)] = size if size != "auto" else run["config"].get("batch_sizes")
        merged = lib.merge_runs(runs)
        if not summaries:
            summaries.extend(lib.task_summary(row, merged, [lib.dataset_repo(config)
                                                            for config in plan.leaves[row.name].values()],
                                              plan.pooled[row.name]) for row in plan.rows)
        mine = {"scores": lib.model_scores(merged, summaries), "docs": lib.model_docs(merged, summaries)}
        raw = args.out.with_name(f"{args.out.stem}.{position}-{source.label}.lm-eval.json")
        raw.parent.mkdir(parents=True, exist_ok=True)
        kept = [{key: value for key, value in run.items() if key != "samples"} for run in runs]
        raw.write_text(json.dumps({"runs": kept, "doc_values": mine["docs"]}, default=str, ensure_ascii=False) + "\n",
                       encoding="utf-8")
        if not base:
            base = mine
        found = {"model": source.given, "source": source.kind, "revision": source.revision, "label": source.label,
                 "parameters": runs[0]["config"].get("model_num_parameters"), "scores": mine["scores"],
                 "differences": {} if position == 0 else lib.compare(base, mine, summaries),
                 "batch_sizes": sizes, "attn_implementation": attention, "remote_code": remote[source.given],
                 "raw": str(raw),
                 "seconds": {"load": round(loaded - start, 1), "score": round(time.monotonic() - loaded, 1)},
                 "peak_gpu_memory_gib": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if where == "cuda" else None}
        models.append(found)
        report["notes"] = lib.model_notes(models, args.batch_size, precision)
        write()
        lib.say(f"{source.given}: scored in {found['seconds']['score']} s at batch size "
                f"{', '.join(dict.fromkeys(map(str, sizes.values())))}")
        del lm, model, runs, merged
        gc.collect()
        if where == "cuda":
            torch.cuda.empty_cache()
    print(lib.benchmark_table(report), flush=True)
    lib.say(f"report {args.out}; {report['seconds']} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
