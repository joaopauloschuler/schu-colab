"""The command log: the schu-colab commands that changed each session, so an experiment can be saved and run again.

One JSON line per command in ``LOG_DIR/<NAME>.jsonl``, appended like the ledger (:func:`schu_colab.ledger.append`:
one ``write`` under ``flock`` on an ``O_APPEND`` file). Line kinds (``kind``):

- ``new``: ``schu-colab new`` (``machine``: the ``gpu`` and ``high_mem`` asked for);
- ``step``: a command that started or changed something on the session (:func:`kind_of`);
- ``stop``: ``schu-colab stop`` (it ends the run);
- ``result``: the optimizer steps a ``distill train`` job took, found after the step was written (``of``: its ``id``).

``new``, ``step`` and ``stop`` lines hold ``argv`` (the argument list as given), ``name_at`` (the index of the
session name in it), ``ok``, ``seconds``, ``error``, ``exit`` (``run``), ``command`` (such as ``distill train``),
``cwd``, and the schu-colab ``version``, ``commit`` and ``dirty`` (when it runs from a git checkout). A ``step`` also
holds what it read here and what Step 30's export needs (:func:`inputs`): ``files`` (argument word to digest, see
:mod:`schu_colab.snapshots`), ``contents`` (argument word to relative path to blob), ``vm`` (``setup_script``: the
blob of the compiled setup script; ``scripts``: the blobs of the shipped VM scripts by path under
``schu_colab/data/``), ``job`` and ``out`` (a started job and its ``--out``), ``train_steps``.

Runs: a session name can be created more than once. A line's ``run`` is the start time of the ledger's run
(:func:`schu_colab.ledger.runs`) open for that name when schu-colab created the session; for a session created
elsewhere, the time of its first logged command, kept until a ``stop`` (in this log or in the ledger).

Recording never makes a command fail: an error while recording is a warning on stderr.
"""

from __future__ import annotations

import argparse
import functools
import json
import posixpath
import secrets
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from schu_colab import __version__, ledger, snapshots
from schu_colab.errors import SchuColabError
from schu_colab.process import run_command

#: The folder of the per-session logs and their ``blobs`` (beside the ledger).
LOG_DIR = ledger.LEDGER.parent / "log"
#: The word that stands for the session name in a saved command.
PLACEHOLDER = "{name}"
#: The commands recorded as steps (``sync`` only towards the VM; ``job`` only ``start`` and ``kill``).
STEP_COMMANDS = ("setup", "run", "job", "serve", "push", "sync", "distill", "benchmark")
#: Prints a train.json's ``steps`` and its modification time.
TRAIN_STEPS = ("import json, os, sys\np = sys.argv[1]\n"
               "print(json.dumps({'steps': json.load(open(p))['steps'], 'mtime': os.path.getmtime(p)}))")
#: The time limit of the train.json read and of the git calls.
FETCH_SECONDS = 60.0
GIT_SECONDS = 5.0


def log_file(name: str) -> Path:
    """The log of session ``name``."""
    return LOG_DIR / f"{name}.jsonl"


def blobs_dir() -> Path:
    """Where file contents are kept by SHA-256."""
    return LOG_DIR / "blobs"


def kind_of(args: argparse.Namespace) -> str | None:
    """The line kind a parsed command is logged as (``new``, ``step``, ``stop``), or None when it is not logged."""
    command = getattr(args, "command", None)
    if command in ("new", "stop"):
        return command
    if command not in STEP_COMMANDS:
        return None
    if command == "sync" and args.back:
        return None
    if command == "job" and args.job_command not in ("start", "kill"):
        return None
    if command in ("distill", "benchmark") and ("-h" in args.passed or "--help" in args.passed):
        return None
    return "step"


def label(args: argparse.Namespace) -> str:
    """The command's name with its verb or script (``job start``, ``distill train``)."""
    if args.command == "job":
        return f"job {args.job_command}"
    if args.command == "distill":
        return f"distill {args.script}"
    return str(args.command)


@functools.lru_cache(maxsize=1)
def source() -> dict[str, Any]:
    """schu-colab's ``version``, and the ``commit`` and ``dirty`` (uncommitted changes) of the git checkout it runs
    from (None when it is not one)."""
    root = Path(__file__).resolve().parents[2]
    found: dict[str, Any] = {"version": __version__, "commit": None, "dirty": None}
    if (root / ".git").exists():
        head = run_command(["git", "-C", str(root), "rev-parse", "HEAD"], GIT_SECONDS)
        changed = run_command(["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"], GIT_SECONDS)
        if head.ok:
            found["commit"] = head.output.strip()
            found["dirty"] = bool(changed.output.strip()) if changed.ok else None
    return found


def name_index(argv: list[str], name: str) -> int | None:
    """The index of the session name in ``argv`` (the word the parser takes as NAME)."""
    from schu_colab import cli
    own, _ = cli.split_command(argv)
    for index, word in enumerate(own):
        if word != name:
            continue
        trial = list(argv)
        trial[index] = PLACEHOLDER
        try:
            if getattr(cli.parse(trial)[1], "name", None) == PLACEHOLDER:
                return index
        except SchuColabError:
            continue
    return None


def minutes_words(argv: list[str]) -> list[str] | None:
    """The ``--minutes M`` (or ``--minutes=M``) words after ``--`` of a ``distill train`` that has no ``--steps``."""
    from schu_colab.cli import split_command
    passed = split_command(argv)[1]
    if any(word == "--steps" or word.startswith("--steps=") for word in passed):
        return None
    for index, word in enumerate(passed):
        if word.startswith("--minutes="):
            return [word]
        if word == "--minutes" and index + 1 < len(passed):
            return passed[index:index + 2]
    return None


# -- runs -------------------------------------------------------------------------------------------

def read_lines(name: str) -> list[dict[str, Any]]:
    """Every line of ``name``'s log, oldest first."""
    return ledger.read(log_file(name))


def names() -> list[str]:
    """The session names that have a log."""
    return sorted(path.stem for path in LOG_DIR.glob("*.jsonl")) if LOG_DIR.is_dir() else []


def run_key(name: str, lines: list[dict[str, Any]], events: list[dict[str, Any]], now: datetime) -> str:
    """The run a command on ``name`` at ``now`` belongs to (see the module docstring)."""
    found = [run for run in ledger.runs(events) if run.name == name]
    if found and found[-1].stop is None:
        return ledger.stamp(found[-1].start)
    known = {ledger.stamp(run.start) for run in found}
    logged = [line for line in lines if line.get("kind") in ("new", "step", "stop") and line.get("run")]
    if logged:
        last = logged[-1]
        stopped = any(event.get("event") == "stop" and event["name"] == name
                      and ledger.parse_time(event["time"]) >= ledger.parse_time(last["time"]) for event in events)
        if last["run"] not in known and last["kind"] != "stop" and not stopped:
            return str(last["run"])
    return now.astimezone(timezone.utc).isoformat()  # microseconds: a new run right after a stop gets its own key


@dataclass
class LogRun:
    """One run of a session name in the log: its number (1 = oldest), key, created and ended times (ISO; ended None
    while it may still run), the machine (``hardware``, ``shape``; None when unknown) and its lines."""

    number: int
    key: str
    created: str
    ended: str | None
    machine: dict[str, str] | None
    lines: list[dict[str, Any]] = field(default_factory=list)

    @property
    def steps(self) -> list[dict[str, Any]]:
        return [line for line in self.lines if line.get("kind") == "step"]

    def summary(self) -> dict[str, Any]:
        return {"run": self.number, "key": self.key, "created": self.created, "ended": self.ended,
                "machine": self.machine, "steps": len(self.steps),
                "failed": sum(not step.get("ok") for step in self.steps)}


def _machine_of_new(line: dict[str, Any]) -> dict[str, str] | None:
    from schu_colab.sessions import SINGLE_SHAPE
    machine = line.get("machine") or {}
    gpu = str(machine.get("gpu") or "")
    if not gpu:
        return None
    return {"hardware": gpu, "shape": "High-RAM" if machine.get("high_mem") and gpu not in SINGLE_SHAPE else "Standard"}


def runs(name: str, events: list[dict[str, Any]] | None = None) -> list[LogRun]:
    """The runs of ``name`` in its log, oldest first, each with its lines (``result`` lines merged into their steps)."""
    events = ledger.read() if events is None else events
    lines = read_lines(name)
    by_id = {line["id"]: line for line in lines if line.get("kind") == "step" and line.get("id")}
    for line in lines:
        if line.get("kind") == "result" and line.get("of") in by_id and line.get("train_steps") is not None:
            by_id[line["of"]]["train_steps"] = line["train_steps"]
    ledger_runs = {ledger.stamp(run.start): run for run in ledger.runs(events) if run.name == name}
    stops = sorted(ledger.parse_time(event["time"]) for event in events
                   if event.get("event") == "stop" and event["name"] == name)
    grouped: dict[str, list[dict[str, Any]]] = {}
    for line in lines:
        if line.get("kind") in ("new", "step", "stop") and line.get("run"):
            grouped.setdefault(str(line["run"]), []).append(line)
    found = []
    for key, group in grouped.items():
        known = ledger_runs.get(key)
        if known is not None:
            created, machine = ledger.stamp(known.start), {"hardware": known.hardware, "shape": known.shape}
            ended = ledger.stamp(known.stop) if known.stop else None
        else:
            created = group[0]["time"]
            machine = next((_machine_of_new(line) for line in group if line["kind"] == "new"), None)
            last = ledger.parse_time(group[-1]["time"])
            ended = next((line["time"] for line in group if line["kind"] == "stop" and line.get("ok")),
                         next((ledger.stamp(moment) for moment in stops if moment >= last), None))
        found.append(LogRun(0, key, created, ended, machine, group))
    found.sort(key=lambda run: ledger.parse_time(run.created))
    for number, run in enumerate(found, 1):
        run.number = number
    return found


def pick_run(name: str, number: int | None = None) -> LogRun:
    """Run ``number`` of ``name`` (default the latest); :class:`SchuColabError` when there is none."""
    found = runs(name)
    if not found:
        raise SchuColabError(f"no commands are logged for {name!r}", "schu-colab log")
    if number is None:
        return found[-1]
    if not 1 <= number <= len(found):
        raise SchuColabError(f"{name} has runs 1 to {len(found)}, not {number}", f"schu-colab log {name}")
    return found[number - 1]


# -- recording --------------------------------------------------------------------------------------

@dataclass
class Pending:
    """A line begun before its command ran."""

    line: dict[str, Any]
    args: argparse.Namespace
    began: float


def _warn(error: BaseException) -> None:
    print(f"warning: cannot write the command log: {error}", file=sys.stderr, flush=True)


def _current_run(name: str) -> str:
    return run_key(name, read_lines(name), ledger.read(), ledger.utc_now())


def _script_folders(args: argparse.Namespace) -> tuple[str, ...]:
    from schu_colab import benchmark, distill
    folder = benchmark.FOLDER if args.command == "benchmark" else distill.folder_of(args.script)
    return (*folder.shared, folder.name)


def inputs(args: argparse.Namespace) -> dict[str, Any]:
    """What a step reads here: the digests and small contents of its local files and folders (recipes, ``push`` and
    ``sync`` sources) and the VM-side form that a later export cannot rebuild from the argument list (the compiled
    setup script, the shipped VM scripts)."""
    from schu_colab import files, machine_setup, scripts, setupscript
    words = {"setup": lambda: args.recipes, "push": lambda: [args.local], "sync": lambda: [args.local_dir]}
    found: dict[str, Any] = {}
    budget = [snapshots.STEP_BLOBS]
    for word in words.get(args.command, lambda: [])():
        digest, kept = snapshots.snapshot(word, blobs_dir(), budget)
        found.setdefault("files", {})[word] = digest
        found.setdefault("contents", {})[word] = kept
    if args.command == "setup":
        nodes = [word for group in args.nodes or [] for word in group.split(",") if word]
        try:
            recipes = machine_setup.gather(args.recipes, args.preset or [], nodes)
            script = setupscript.setup_script(recipes, args.only or (), args.force)
        except (OSError, SchuColabError) as error:  # the command itself reports a bad recipe
            found["inputs_error"] = str(getattr(error, "message", error))
        else:
            found["vm"] = {"setup_script": snapshots.keep(script.encode("utf-8"), blobs_dir())}
    if args.command in ("distill", "benchmark"):
        kept_scripts = {}
        for folder in _script_folders(args):
            local = scripts.data_folder(folder)
            for rel in files.local_hashes(local):
                if "__pycache__" not in rel.split("/"):
                    kept_scripts[f"{folder}/{rel}"] = snapshots.keep((local / rel).read_bytes(), blobs_dir())
        found["vm"] = {"scripts": kept_scripts}
    return found


def begin(args: argparse.Namespace, argv: list[str]) -> Pending | None:
    """The line of a command about to run, or None when it is not logged (or cannot be)."""
    try:
        kind = kind_of(args)
        if kind is None:
            return None
        from schu_colab.sessions import check_name
        check_name(args.name)
        line: dict[str, Any] = {"kind": kind, "name": args.name, "time": ledger.stamp(ledger.utc_now()),
                                "id": secrets.token_hex(6), "command": label(args), "argv": list(argv),
                                "name_at": name_index(list(argv), args.name), "cwd": str(Path.cwd()), **source()}
        if kind != "new":
            line["run"] = _current_run(args.name)
        if kind == "step":
            line.update(inputs(args))
        return Pending(line, args, time.monotonic())
    except Exception as error:  # noqa: BLE001 - recording must never fail the command
        _warn(error)
        return None


def finish(pending: Pending | None, result: dict[str, Any] | None, error: BaseException | None) -> None:
    """Complete and append the line of ``pending`` with the command's ``result`` or ``error``."""
    if pending is None:
        return
    try:
        line, args = pending.line, pending.args
        line["ok"] = error is None and bool(result and result.get("ok"))
        line["seconds"] = round(time.monotonic() - pending.began, 1)
        if error is not None:
            line["error"] = getattr(error, "message", None) or f"{type(error).__name__}: {error}"
        result = result or {}
        if "exit" in result:
            line["exit"] = result["exit"]
        if line["kind"] == "new":
            line["run"] = _current_run(args.name)
            line["machine"] = {"gpu": args.gpu, "high_mem": bool(args.high_mem)}
        if line["kind"] == "step" and args.command in ("job", "distill", "benchmark") and result.get("id"):
            line["job"] = result["id"]
            if "out" in result:
                line["out"] = result["out"]
        if (line["ok"] and line["command"] == "distill train" and getattr(args, "wait", False)
                and minutes_words(line["argv"]) and result.get("out")):
            steps = fetch_train_steps(args.name, result["out"], result.get("started"), result.get("ended"))
            if steps is not None:
                line["train_steps"] = steps
        ledger.append(line, log_file(args.name), "the command log")
    except Exception as failure:  # noqa: BLE001 - recording must never fail the command
        _warn(failure)


def fetch_train_steps(name: str, out: str, started: float | None, ended: float | None) -> int | None:
    """The ``steps`` of ``OUT/train.json`` on the session, when the file was written between ``started`` and
    ``ended`` (VM epoch seconds, a 2 s margin) — that is, by that job; None otherwise or when it cannot be read."""
    from schu_colab.ssh import Session
    result = Session(name).run(["python3", "-c", TRAIN_STEPS, posixpath.join(out, "train.json")],
                               timeout=FETCH_SECONDS)
    if not result.ok or not result.stdout.strip():
        return None
    try:
        data = json.loads(result.stdout.strip().splitlines()[-1])
        mtime, steps = float(data["mtime"]), int(data["steps"])
    except (ValueError, KeyError, TypeError):
        return None
    if started is not None and ended is not None and not started - 2 <= mtime <= ended + 2:
        return None
    return steps


def find_train_steps(name: str, run: LogRun) -> list[dict[str, Any]]:
    """For the time-budgeted ``distill train`` steps of ``run`` whose step count is not logged: when ``run`` is the
    session's current run and the job ended well, read the count from its train.json and log it (a ``result``
    line). Returns the steps it found a count for. Nothing is read when no step needs it."""
    from schu_colab import jobs
    from schu_colab.ssh import Session
    wanted = [step for step in run.steps if step.get("ok") and step.get("command") == "distill train"
              and step.get("train_steps") is None and step.get("job") and step.get("out")
              and minutes_words(step["argv"])]
    if not wanted or _current_run(name) != run.key:
        return []
    found = []
    for step in wanted:
        try:
            job = jobs.status(Session(name), step["job"])
            if job.state != "done" or job.exit_code != 0:
                continue
            steps = fetch_train_steps(name, step["out"], job.started, job.ended)
        except SchuColabError:
            return found  # the session is gone or does not answer: keep --minutes
        if steps is None:
            continue
        step["train_steps"] = steps
        ledger.append({"kind": "result", "name": name, "time": ledger.stamp(ledger.utc_now()), "run": run.key,
                       "of": step["id"], "train_steps": steps}, log_file(name), "the command log")
        found.append(step)
    return found
