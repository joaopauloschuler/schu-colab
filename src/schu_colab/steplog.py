"""The command log: the schu-colab commands that changed each session, so an experiment can be saved and run again.

One JSON line per event in ``LOG_DIR/<NAME>.jsonl`` (folder 0700, files 0600), append-only: each line is one
``write`` on an ``O_APPEND`` file under ``flock``. A command writes a line when it begins and another when it ends,
so a command that was killed still has its first line. Line kinds (``kind``):

- ``new``, ``step``, ``stop`` (begin): ``id``, ``time``, ``command`` (such as ``distill train``), ``argv`` (as given),
  ``name_at`` (the index of the session name in it), ``cwd``, ``run``, ``endpoint`` (the VM last seen under the
  name), the schu-colab ``version``, ``commit`` and ``dirty``; a ``step`` also what it read here (:func:`inputs`);
- ``job`` (``of``: a step's id): the job the step started, with the exact command line it runs on the VM
  (``vm_line``), written as soon as the job is started;
- ``end`` (``of``): ``ok`` (null: interrupted, with ``interrupted`` saying how), ``seconds``, ``error``, ``exit``,
  ``job``, ``out``, ``vm_line`` (``run``: the remote line), ``target`` (``push``, ``sync``: the path written on the
  VM), ``train_steps``, ``route`` (``ssh`` or ``kernel``: how a command with ``--route`` reached the VM); for ``new``,
  its ``run`` and ``machine``;
- ``result`` (``of``): what ``log --save`` found later: ``job_state`` and ``job_exit`` of a detached job,
  ``train_steps``.

:func:`merged` folds the later lines into their begin line. A ``step`` begun without an ``end`` was interrupted.

Runs: a session name can be created more than once. A line's ``run`` is the start time of the ledger's run
(:func:`schu_colab.ledger.runs`) open for the name, unless the VM last seen under the name is another one; for a
session created elsewhere, the time of its first logged command, kept until a ``stop`` or another VM. The key is
chosen under the log's lock, so commands that begin at once on a new session share one run.

Recording never makes a command fail: an error while recording is a warning on stderr.
"""

from __future__ import annotations

import argparse
import fcntl
import functools
import json
import os
import posixpath
import secrets
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from schu_colab import __version__, ledger, packing, snapshots
from schu_colab.errors import SchuColabError
from schu_colab.process import run_command

#: The folder of the per-session logs and their ``blobs`` (beside the ledger).
LOG_DIR = ledger.LEDGER.parent / "log"
#: The word that stands for the session name in a saved command.
PLACEHOLDER = "{name}"
#: The commands recorded as steps (``sync`` only towards the VM; ``job`` only ``start`` and ``kill``).
STEP_COMMANDS = ("setup", "run", "job", "serve", "push", "sync", "distill", "benchmark")
#: The steps that start a detached job a replay waits for.
JOB_COMMANDS = ("job start", "distill prune", "distill train", "distill evaluate", "distill benchmark", "benchmark")
#: How much of a log's end is read to choose a run.
TAIL_BYTES = 256 * 1024
#: Prints a train.json's ``steps`` and its modification time.
TRAIN_STEPS = ("import json, os, sys\np = sys.argv[1]\n"
               "print(json.dumps({'steps': json.load(open(p))['steps'], 'mtime': os.path.getmtime(p)}))")
#: The most names of files not kept that a step records (``contents_missing``; ``contents_skipped`` counts them all).
MISSING_NAMES = 1000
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


def name_index(argv: list[str], name: str, parser: argparse.ArgumentParser | None = None) -> int | None:
    """The index of the session name in ``argv`` (the word the parser takes as NAME); ``argv`` is parsed again only
    when the name occurs more than once before ``--``."""
    from schu_colab import cli
    own, _ = cli.split_command(argv)
    found = [index for index, word in enumerate(own) if word == name]
    if len(found) == 1:
        return found[0]
    for index in found:
        trial = list(argv)
        trial[index] = PLACEHOLDER
        try:
            if getattr(cli.parse(trial, parser)[1], "name", None) == PLACEHOLDER:
                return index
        except SchuColabError:
            continue
    return None


def _option(words: list[str], option: str) -> list[str] | None:
    """The words ``OPTION VALUE`` (or ``OPTION=VALUE``) in ``words``, or None."""
    for index, word in enumerate(words):
        if word.startswith(option + "="):
            return [word]
        if word == option and index + 1 < len(words):
            return words[index:index + 2]
    return None


def minutes_words(argv: list[str]) -> list[str] | None:
    """The ``--minutes M`` (or ``--minutes=M``) words after ``--`` of a ``distill train`` that has no ``--steps``."""
    from schu_colab.cli import split_command
    passed = split_command(argv)[1]
    if any(word == "--steps" or word.startswith("--steps=") for word in passed):
        return None
    return _option(passed, "--minutes")


def out_of(argv: list[str]) -> str | None:
    """The ``--out`` value after ``--`` (``distill``, ``benchmark``), or None."""
    from schu_colab.cli import split_command
    words = _option(split_command(argv)[1], "--out")
    if words is None:
        return None
    return words[1] if len(words) == 2 else words[0].split("=", 1)[1]


# -- reading ----------------------------------------------------------------------------------------

def read_lines(name: str) -> list[dict[str, Any]]:
    """Every line of ``name``'s log, oldest first."""
    return ledger.read(log_file(name))


def names() -> list[str]:
    """The session names that have a log."""
    return sorted(path.stem for path in LOG_DIR.glob("*.jsonl")) if LOG_DIR.is_dir() else []


def merged(lines: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The begin lines (``new``, ``step``, ``stop``) with their ``job``, ``end`` and ``result`` lines folded in."""
    begun: dict[str, dict[str, Any]] = {}
    order = []
    for line in lines:
        kind = line.get("kind")
        if kind in ("new", "step", "stop") and line.get("id"):
            begun[line["id"]] = dict(line)
            order.append(line["id"])
            if "ok" in line:  # a line written in one piece when the command ended
                begun[line["id"]]["ended"] = line["time"]
        elif kind in ("job", "end", "result") and line.get("of") in begun:
            target = begun[line["of"]]
            for key, value in line.items():
                if key not in ("kind", "of", "name", "time"):
                    target[key] = value
            if kind == "end":
                target["ended"] = line.get("time")
                target.setdefault("ok", None)
    return [begun[key] for key in order]


def state(step: dict[str, Any]) -> str:
    """``ok``, ``failed``, ``interrupted`` or ``running``: a step whose detached job has ended takes the job's
    outcome (``ok`` for exit 0, else ``failed``; a lost job ``failed``), even when the command was interrupted after
    starting it; otherwise the command's own, ``running`` while its job runs."""
    job_state = step.get("job_state")
    if job_state == "done":
        return "ok" if step.get("job_exit") == 0 else "failed"
    if job_state == "lost":
        return "failed"
    if "ended" not in step or step.get("ok") is None:
        return "interrupted"
    if not step.get("ok"):
        return "failed"
    return "running" if job_state == "running" else "ok"


def _endpoint(name: str, events: list[dict[str, Any]]) -> str:
    """The VM last seen under ``name`` in the ledger (``""`` when unknown)."""
    return next((str(event["endpoint"]) for event in reversed(events)
                 if event["name"] == name and event.get("event") in ("new", "seen") and event.get("endpoint")), "")


def run_key(name: str, lines: list[dict[str, Any]], events: list[dict[str, Any]], now: datetime) -> str:
    """The run a command on ``name`` at ``now`` belongs to (see the module docstring); ``lines``: the log's merged
    lines (its end is enough)."""
    endpoint = _endpoint(name, events)
    found = [run for run in ledger.runs(events) if run.name == name]
    if found and found[-1].stop is None and found[-1].same_vm(endpoint):
        return ledger.stamp(found[-1].start)
    known = {ledger.stamp(run.start) for run in found}
    logged = [line for line in lines if line.get("run")]
    if logged:
        last = logged[-1]
        stopped = last.get("kind") == "stop" or any(
            event.get("event") == "stop" and event["name"] == name
            and ledger.parse_time(event["time"]) >= ledger.parse_time(last["time"]) for event in events)
        same_vm = not endpoint or not last.get("endpoint") or last["endpoint"] == endpoint
        if last["run"] not in known and not stopped and same_vm:
            return str(last["run"])
    return now.astimezone(timezone.utc).isoformat()  # microseconds: a new run right after a stop gets its own key


def current_run(name: str) -> str:
    """The run a command on ``name`` would join now."""
    return run_key(name, merged(ledger.recent(log_file(name), TAIL_BYTES)), ledger.read(), ledger.utc_now())


@dataclass
class LogRun:
    """One run of a session name in the log: its number (1 = oldest run with a step), key, created and ended times
    (ISO; ended None while it may still run), the machine (``hardware``, ``shape``; None when unknown) and its
    merged lines."""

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
        states = [state(step) for step in self.steps]
        return {"run": self.number, "key": self.key, "created": self.created, "ended": self.ended,
                "machine": self.machine, "steps": len(states), "failed": states.count("failed"),
                "interrupted": states.count("interrupted")}


def _machine_of_new(line: dict[str, Any]) -> dict[str, str] | None:
    from schu_colab.sessions import SINGLE_SHAPE
    machine = line.get("machine") or {}
    gpu = str(machine.get("gpu") or "")
    if not gpu:
        return None
    return {"hardware": gpu, "shape": "High-RAM" if machine.get("high_mem") and gpu not in SINGLE_SHAPE else "Standard"}


def runs(name: str, events: list[dict[str, Any]] | None = None) -> list[LogRun]:
    """The runs of ``name`` that hold at least one step, oldest first (a run without steps, such as a session
    created and stopped, is left out and takes no number)."""
    events = ledger.read() if events is None else events
    ledger_runs = {ledger.stamp(run.start): run for run in ledger.runs(events) if run.name == name}
    stops = sorted(ledger.parse_time(event["time"]) for event in events
                   if event.get("event") == "stop" and event["name"] == name)
    grouped: dict[str, list[dict[str, Any]]] = {}
    for line in merged(read_lines(name)):
        if line.get("run"):
            grouped.setdefault(str(line["run"]), []).append(line)
    found = []
    for key, group in grouped.items():
        if not any(line["kind"] == "step" for line in group):
            continue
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
        raise SchuColabError(f"no steps are logged for {name!r}", "schu-colab log")
    if number is None:
        return found[-1]
    if not 1 <= number <= len(found):
        raise SchuColabError(f"{name} has runs 1 to {len(found)}, not {number}", f"schu-colab log {name}")
    return found[number - 1]


# -- writing ----------------------------------------------------------------------------------------

@functools.lru_cache(maxsize=None)
def _private_log_folder(folder: Path) -> None:
    """Make the log folder and give it, its files and ``blobs`` private modes (once per process and folder)."""
    snapshots.private_folder(folder)
    snapshots.tighten(folder)


def _append(name: str, line: dict[str, Any] | None = None,
            build: Callable[[list[dict[str, Any]]], dict[str, Any]] | None = None) -> None:
    """Append ``line`` (or ``build(merged end of the log)``, made under the lock) to ``name``'s log as one write."""
    _private_log_folder(LOG_DIR)
    path = log_file(name)
    descriptor = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, snapshots.PRIVATE_FILE)
    try:
        if os.fstat(descriptor).st_mode & 0o777 != snapshots.PRIVATE_FILE:
            os.fchmod(descriptor, snapshots.PRIVATE_FILE)
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        if build is not None:
            line = build(merged(ledger.recent(path, TAIL_BYTES)))
        os.write(descriptor, (json.dumps(line, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8"))
    finally:
        os.close(descriptor)  # closing releases the lock


def _now() -> str:
    return ledger.stamp(ledger.utc_now())


@dataclass
class Pending:
    """A command that began (its begin line is written)."""

    line: dict[str, Any]
    args: argparse.Namespace
    began: float


#: The logged command running now (set by :func:`begin`, cleared by :func:`finish`).
ACTIVE: Pending | None = None
#: The last job a command of this process started (so an interrupted replay can name it).
LAST_JOB: str | None = None


def _warn(error: BaseException) -> None:
    print(f"warning: cannot write the command log: {error}", file=sys.stderr, flush=True)


def _script_folders(args: argparse.Namespace) -> tuple[str, ...]:
    from schu_colab import benchmark, distill
    folder = benchmark.FOLDER if args.command == "benchmark" else distill.folder_of(args.script)
    return (*folder.shared, folder.name)


def inputs(args: argparse.Namespace) -> dict[str, Any]:
    """What a step reads here: the digests and small contents of its local files and folders (recipes, ``push`` and
    ``sync`` sources, without what ``sync`` excludes) and the VM-side form that a later export cannot rebuild from
    the argument list (the compiled setup script, the shipped VM scripts)."""
    from schu_colab import files, machine_setup, scripts
    words = {"setup": lambda: args.recipes, "push": lambda: [args.local], "sync": lambda: [args.local_dir]}
    exclude = [*args.exclude, *args.protect] if args.command == "sync" else []
    exact = all(packing.faithful(pattern) for pattern in exclude)
    found: dict[str, Any] = {}
    budget = [snapshots.STEP_BLOBS]
    for word in words.get(args.command, lambda: [])():
        taken = snapshots.snapshot(word, blobs_dir() if exact else None, budget, exclude)
        found.setdefault("files", {})[word] = taken.digest
        found.setdefault("contents", {})[word] = taken.kept
        if taken.skipped:
            found.setdefault("contents_skipped", {})[word] = len(taken.skipped)
            found.setdefault("contents_missing", {})[word] = taken.skipped[:MISSING_NAMES]
        if taken.executable:
            found.setdefault("contents_exec", {})[word] = taken.executable
    if not exact:
        found["contents_note"] = "no contents kept: an exclude pattern uses escapes or [[:class:]] not followed here"
    if args.command == "setup":
        try:
            script = machine_setup.compile_args(args)[1]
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


def begin(args: argparse.Namespace, argv: list[str], parser: argparse.ArgumentParser | None = None) -> Pending | None:
    """Write the begin line of a command about to run; None when it is not logged (or cannot be)."""
    global ACTIVE
    from schu_colab.sessions import check_name
    kind = kind_of(args)
    if kind is None:
        return None
    try:
        check_name(args.name)
    except SchuColabError:
        return None  # the command itself refuses the name
    try:
        line: dict[str, Any] = {"kind": kind, "name": args.name, "time": _now(), "id": secrets.token_hex(6),
                                "command": label(args), "argv": list(argv),
                                "name_at": name_index(list(argv), args.name, parser), "cwd": str(Path.cwd()),
                                **source()}
        if kind == "step":
            line.update(inputs(args))

        def build(tail: list[dict[str, Any]]) -> dict[str, Any]:
            events = ledger.read()
            endpoint = _endpoint(args.name, events)
            if endpoint:
                line["endpoint"] = endpoint
            if kind != "new":
                line["run"] = run_key(args.name, tail, events, ledger.utc_now())
            return line

        _append(args.name, build=build)
    except Exception as error:  # noqa: BLE001 - recording must never fail the command
        _warn(error)
        return None
    ACTIVE = Pending(line, args, time.monotonic())
    return ACTIVE


def job_started(job_id: str, vm_line: str) -> None:
    """Note that the running command started job ``job_id`` with ``vm_line`` (called by :func:`schu_colab.jobs.start`
    as soon as the job runs)."""
    global LAST_JOB
    LAST_JOB = job_id
    pending = ACTIVE
    if pending is None or pending.line["kind"] != "step" or pending.line["command"] == "setup":
        return  # setup keeps its compiled script as a blob
    try:
        _append(pending.line["name"], {"kind": "job", "name": pending.line["name"], "time": _now(),
                                       "of": pending.line["id"], "job": job_id, "vm_line": vm_line})
    except Exception as error:  # noqa: BLE001 - recording must never fail the command
        _warn(error)


def _interruption(error: BaseException) -> str | None:
    if isinstance(error, KeyboardInterrupt):
        return "Ctrl-C"
    return str(error) if type(error).__name__ == "Terminated" else None


def finish(pending: Pending | None, result: dict[str, Any] | None, error: BaseException | None) -> None:
    """Write the end line of ``pending`` with the command's ``result`` or ``error``."""
    global ACTIVE
    if pending is None:
        return
    ACTIVE = None
    try:
        line, args = pending.line, pending.args
        result = result or {}
        end: dict[str, Any] = {"kind": "end", "name": line["name"], "time": _now(), "of": line["id"],
                               "ok": error is None and bool(result.get("ok")),
                               "seconds": round(time.monotonic() - pending.began, 1)}
        if error is not None:
            reason = _interruption(error)
            if reason is not None:
                end.update(ok=None, interrupted=reason)
            else:
                end["error"] = getattr(error, "message", None) or f"{type(error).__name__}: {error}"
        if "exit" in result:
            end["exit"] = result["exit"]
        if result.get("route"):
            end["route"] = result["route"]
        if line["kind"] == "new" and end["ok"]:
            end["run"] = current_run(line["name"])
            end["machine"] = {"gpu": args.gpu, "high_mem": bool(args.high_mem)}
        if line["command"] in JOB_COMMANDS and result.get("id"):
            end["job"] = result["id"]
            if "out" in result:
                end["out"] = result["out"]
        if line["command"] in ("push", "sync") and result.get("target"):
            end["target"] = result["target"]
        if line["command"] == "run":
            from schu_colab.ssh import remote_command
            words = args.passed
            end["vm_line"] = remote_command(words[0] if len(words) == 1 else words, args.cwd)
        if (end["ok"] and line["command"] == "distill train" and getattr(args, "wait", False)
                and minutes_words(line["argv"]) and result.get("out")):
            steps = fetch_train_steps(line["name"], result["out"], result.get("started"), result.get("ended"))
            if steps is not None:
                end["train_steps"] = steps
        _append(line["name"], end)
    except Exception as failure:  # noqa: BLE001 - recording must never fail the command
        _warn(failure)


def fetch_train_steps(name: str, out: str, started: float | None, ended: float | None,
                      session: Any = None) -> int | None:
    """The ``steps`` of ``OUT/train.json`` on the session (``session``: an open one of either route, default SSH),
    when the file was written between ``started`` and ``ended`` (VM epoch seconds, a 2 s margin) — that is, by that
    job; None when either time is unknown, the file is from another time, or it cannot be read."""
    if started is None or ended is None:
        return None
    from schu_colab.ssh import Session
    result = (session or Session(name)).run(["python3", "-c", TRAIN_STEPS, posixpath.join(out, "train.json")],
                                            timeout=FETCH_SECONDS, repeatable=True)
    if not result.ok or not result.stdout.strip():
        return None
    try:
        data = json.loads(result.stdout.strip().splitlines()[-1])
        mtime, steps = float(data["mtime"]), int(data["steps"])
    except (ValueError, KeyError, TypeError):
        return None
    return steps if started - 2 <= mtime <= ended + 2 else None


def refresh(name: str, run: LogRun, numbers: set[int] | None = None) -> None:
    """Before a save, while ``run`` is the session's current run: read the states of its detached jobs whose end is
    not logged (one call lists them) and the step counts of its time-budgeted ``distill train`` jobs that ended
    well, of the log steps ``numbers`` only when given; log what is found (``result`` lines) and fold it into
    ``run``. Nothing is asked when nothing is missing or when the run has ended; a session that does not answer
    leaves things as they are. The session is reached as ``run`` reaches it by default (the kernel route after an
    SSH refusal with HTTP 403)."""
    from schu_colab import jobs
    from schu_colab.routes import open_session
    chosen = [step for number, step in enumerate(run.steps, 1) if numbers is None or number in numbers]
    open_jobs = [step for step in chosen if step.get("job") and step["command"] in JOB_COMMANDS
                 and "exit" not in step and step.get("job_state") not in ("done", "lost")]
    trains = [step for step in chosen if step["command"] == "distill train" and step.get("job")
              and step.get("train_steps") is None and minutes_words(step["argv"])]
    if not (open_jobs or trains) or current_run(name) != run.key:
        return
    try:
        session = open_session(name, None)
        listed = {job.id: job for job in jobs.jobs(session)}
        for step in {step["id"]: step for step in [*open_jobs, *trains]}.values():
            job = listed.get(step["job"])
            found: dict[str, Any] = {}
            if job is not None and job.state in ("done", "lost") and step.get("job_state") != job.state:
                found.update(job_state=job.state, job_exit=job.exit_code)
            if step in trains and job is not None and job.state == "done" and job.exit_code == 0:
                out = step.get("out") or out_of(step["argv"])
                steps = fetch_train_steps(name, out, job.started, job.ended, session) if out else None
                if steps is not None:
                    found["train_steps"] = steps
            if job is not None and job.state == "running":
                step["job_state"] = "running"
            if found:
                step.update(found)
                _append(name, {"kind": "result", "name": name, "time": _now(), "of": step["id"], **found})
    except SchuColabError:
        return  # the session is gone or does not answer: keep what is logged
