"""``schu-colab replay FILE NAME [--from N] [--dry-run]``: run the steps of a saved run on the session NAME.

Everything knowable is checked before the first step runs: the file, every step's command (it must be a logged kind
of step on NAME), NAME listed by ``colab sessions`` (a replay never creates a session), the local files the steps
read (a missing one refuses the replay; a changed one is a warning), the hardware (a different one is a warning),
and the job ids the steps name with ``--id`` (one the session already has refuses the replay).
Then the steps run in order through :func:`schu_colab.cli.execute`, so the command log records them as usual; a
``distill`` or ``benchmark`` gets ``--wait`` and a ``job start`` is waited for, so every job ends before the next
step. The first failing step stops the replay; its error names ``--from N`` to go on from it.
"""

from __future__ import annotations

import argparse
import shlex
import sys
import time
from typing import Any

from schu_colab import replayfile, snapshots, steplog
from schu_colab.errors import SchuColabError
from schu_colab.sessions import SessionInfo


def new_command(name: str, machine: dict[str, str] | None) -> str:
    """The ``schu-colab new`` line for the recorded machine."""
    if not machine or not machine.get("hardware"):
        return f"schu-colab new {name} --gpu L4|G4|T4|A100|H100|CPU   (the file records no machine)"
    line = f"schu-colab new {name} --gpu {machine['hardware'].upper()}"
    return line + " --high-mem" if machine.get("shape") == "High-RAM" else line


def hardware_warnings(machine: dict[str, str] | None, session: SessionInfo) -> list[str]:
    """Warnings when the session's hardware or shape differs from the recorded machine."""
    if not machine:
        return ["the file records no machine: the hardware is not compared"]
    recorded = f"{machine.get('hardware', '')} {machine.get('shape', '')}".strip()
    found = f"{session.hardware} {session.shape}".strip()
    if (machine.get("hardware", "").upper(), machine.get("shape", "")) != (session.hardware.upper(), session.shape):
        return [f"{session.name} is {found or 'of unknown hardware'}; the run was recorded on {recorded}"]
    return []


def plan_step(step: replayfile.Step, name: str, number: int, again: str) -> tuple[list[str], list[str]]:
    """The argument list step ``number`` runs on ``name`` and its file warnings; a step that cannot run raises
    :class:`SchuColabError` (``again``: the replay command to run after fixing it)."""
    from schu_colab import cli
    argv = replayfile.apply(step, name, number)
    try:
        args = cli.parse(argv)[1]
    except SchuColabError as error:
        raise SchuColabError(f"step {number} ({shlex.join(argv)}) does not parse: {error.message}", again) from None
    if steplog.kind_of(args) != "step" or steplog.label(args) == "job kill":
        raise SchuColabError(f"step {number} ({shlex.join(argv)}) is not a step a replay runs "
                             "(setup, run, job start, serve, push, sync, distill, benchmark)", again)
    if args.name != name:
        raise SchuColabError(f"step {number} names the session {args.name!r}, not {name!r}: write it as "
                             f"{steplog.PLACEHOLDER}", again)
    warnings = []
    for word, recorded in step.files.items():
        digest = snapshots.snapshot(word)[0]
        if digest is None:
            raise SchuColabError(f"step {number} reads {word}, which does not exist here", again)
        if recorded and digest != recorded:
            warnings.append(f"step {number}: {word} differs from the recorded one")
    return replayfile.with_wait(args, argv), warnings


def check_job_ids(path: str, name: str, planned: list[tuple[int, list[str]]]) -> None:
    """Refuse a step that starts a job under an ``--id`` the session already has (the start would fail there); asks
    the session for its jobs only when a step names an id."""
    from schu_colab import cli, jobs
    from schu_colab.ssh import Session
    named = [(number, getattr(cli.parse(argv)[1], "id", None)) for number, argv in planned]
    named = [(number, job_id) for number, job_id in named if job_id]
    if not named:
        return
    taken = {job.id for job in jobs.jobs(Session(name))}
    for number, job_id in named:
        if job_id in taken:
            raise SchuColabError(f"step {number} starts job {job_id!r}, which {name} already has: change or remove "
                                 f"its --id in {path}", f"schu-colab job list {name}")


def _say(text: str) -> None:
    print(text, flush=True)


def _failed(result: dict[str, Any]) -> str:
    if "exit" in result:
        return f"exit {result['exit']}"
    if "exit_code" in result:
        return f"exit {result['exit_code']}"
    return "it reported ok: false"


def replay(path: str, name: str, start: int = 1, dry_run: bool = False, json_output: bool = False) -> dict[str, Any]:
    """Check and run (or with ``dry_run`` only check) the steps of the replay file ``path`` from step ``start`` on
    the session ``name``."""
    from schu_colab import cli, jobs, sessions
    from schu_colab.ssh import Session
    sessions.check_name(name)
    document = replayfile.load(path)
    total = len(document.steps)
    if not 1 <= start <= total:
        raise SchuColabError(f"{path} has steps 1 to {total}, not {start}", f"schu-colab replay {path} {name} --dry-run")
    warnings: list[str] = []
    listed = next((session for session in sessions.list_sessions() if session.name == name), None)
    if listed is None:
        if not dry_run:
            raise SchuColabError(f"no session named {name!r}; a replay never creates one",
                                 new_command(name, document.machine))
        warnings.append(f"no session named {name!r}: create it first ({new_command(name, document.machine)})")
    else:
        warnings += hardware_warnings(document.machine, listed)
    planned = []
    for number in range(start, total + 1):
        again = f"schu-colab replay {shlex.quote(path)} {name} --from {number}"
        argv, found = plan_step(document.steps[number - 1], name, number, again)
        planned.append((number, argv))
        warnings += found
    if listed is not None:
        check_job_ids(path, name, planned)
    result: dict[str, Any] = {"command": "replay", "ok": True, "file": path, "session": name, "from": start,
                              "dry_run": dry_run, "warnings": warnings,
                              "steps": [{"step": number, "argv": argv} for number, argv in planned]}
    if dry_run:
        return result
    say = (lambda text: print(text, file=sys.stderr, flush=True)) if json_output else _say
    for line in warnings:
        say(f"warning: {line}")
    for entry, (number, argv) in zip(result["steps"], planned):
        again = f"schu-colab replay {shlex.quote(path)} {name} --from {number}"
        say(f"step {number}/{total}: schu-colab {shlex.join(argv)}")
        began = time.monotonic()
        args = cli.parse(argv)[1]
        args.json = json_output
        try:
            outcome = cli.execute(args, argv)
            if args.command == "job" and outcome.get("ok"):
                say(f"waiting for job {outcome['id']}")
                job = jobs.wait(Session(name), outcome["id"])
                outcome = {**outcome, **job.as_dict(), "ok": job.exit_code == 0, "exit": int(job.exit_code or 0)}
        except SchuColabError as error:
            raise SchuColabError(f"step {number} failed: {error.message}", again) from None
        entry.update(ok=bool(outcome.get("ok")), seconds=round(time.monotonic() - began, 1), result=outcome)
        if not json_output:
            text = args.render(outcome)
            if text:
                say(text)
        if not outcome.get("ok"):
            raise SchuColabError(f"step {number} ({steplog.label(args)}) failed: {_failed(outcome)}", again)
    return result


def _run_replay(args: argparse.Namespace) -> dict[str, Any]:
    return replay(args.file, args.name, args.start, args.dry_run, args.json)


def _render(result: dict[str, Any]) -> str:
    if not result["dry_run"]:
        return f"replayed {len(result['steps'])} step(s) of {result['file']} on {result['session']}"
    lines = [f"would run on {result['session']}:"]
    lines += [f"  {step['step']:>3}  schu-colab {shlex.join(step['argv'])}" for step in result["steps"]]
    lines += [f"warning: {line}" for line in result["warnings"]]
    return "\n".join(lines)


def add_parser(subparsers: argparse._SubParsersAction, parent: argparse.ArgumentParser) -> None:
    """Register ``schu-colab replay``."""
    parser = subparsers.add_parser(
        "replay", parents=[parent], help="run the steps of a saved run (`log NAME --save FILE.yaml`) on a session",
        usage="schu-colab replay FILE.yaml NAME [--from N] [--dry-run] [--json]",
        description="Run the steps of FILE (written by `schu-colab log NAME --save FILE.yaml`) in order on the session "
                    "NAME, which must exist: a replay never creates a session. Checked first: every step's command, "
                    "the local files the steps read (missing: refused; changed: a warning) and the hardware (different: "
                    "a warning). Every job runs to its end before the next step. The first failing step stops the "
                    "replay; --from N goes on from step N. --dry-run lists the steps and warnings and runs nothing.")
    parser.add_argument("file", metavar="FILE")
    parser.add_argument("name", metavar="NAME")
    parser.add_argument("--from", dest="start", type=int, default=1, metavar="N", help="start at step N (default 1)")
    parser.add_argument("--dry-run", action="store_true", help="list the steps and the warnings; run nothing")
    parser.set_defaults(handler=_run_replay, render=_render)
