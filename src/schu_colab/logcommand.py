"""``schu-colab log [NAME] [--run N] [--save FILE]``: the commands logged per session and run, saved for a replay.

The log itself is :mod:`schu_colab.steplog`; the saved formats are :mod:`schu_colab.replayfile`. Only ``--save``
of a time-budgeted ``distill train`` whose step count is not logged reaches the session (it reads the job's
train.json while the run is still the session's current one).
"""

from __future__ import annotations

import argparse
import shlex
from pathlib import Path
from typing import Any

from schu_colab import replayfile, steplog
from schu_colab.errors import SchuColabError


def _step(number: int, line: dict[str, Any]) -> dict[str, Any]:
    step = {"step": number, "time": line["time"], "command": line.get("command"), "argv": line.get("argv", []),
            "ok": bool(line.get("ok")), "seconds": line.get("seconds")}
    for key in ("exit", "error", "job", "train_steps"):
        if line.get(key) is not None:
            step[key] = line[key]
    return step


def check_target(name: str, run: steplog.LogRun, path: Path, force: bool) -> str:
    """The format of ``path``; a bad ending, or an existing file without ``force``, raises :class:`SchuColabError`."""
    kind = replayfile.format_of(path)
    if path.exists() and not force:
        raise SchuColabError(f"{path} exists",
                             f"schu-colab log {name} --run {run.number} --save {shlex.quote(str(path))} --force")
    return kind


def save(name: str, run: steplog.LogRun, path: Path, force: bool = False, failed: bool = False) -> dict[str, Any]:
    """Write ``run`` to ``path`` (YAML or shell, from its ending) and return what was saved (step counts found by
    :func:`schu_colab.steplog.find_train_steps` beforehand are used)."""
    kind = check_target(name, run, path, force)
    document, left_out = replayfile.from_run(name, run, failed)
    if not document.steps:
        raise SchuColabError(f"run {run.number} of {name} has no step to save", f"schu-colab log {name} --run {run.number}")
    text = replayfile.dump_yaml(document) if kind == "yaml" else replayfile.dump_shell(document)
    path.write_text(text, encoding="utf-8")
    if kind == "sh":
        path.chmod(0o755)
    return {"saved": str(path), "format": kind, "steps_saved": len(document.steps), "left_out": left_out,
            "replay_with": sum(bool(step.replay_with) for step in document.steps), "notice": replayfile.SECRETS_NOTICE}


def _run_log(args: argparse.Namespace) -> dict[str, Any]:
    if args.name is None:
        if args.run is not None or args.save:
            raise SchuColabError("--run and --save need a session NAME", "schu-colab log NAME --save run.yaml")
        return {"command": "log", "ok": True,
                "sessions": [{"name": name, "runs": [run.summary() for run in steplog.runs(name)]}
                             for name in steplog.names()]}
    run = steplog.pick_run(args.name, args.run)
    if args.save:
        check_target(args.name, run, Path(args.save), args.force)  # before the session is asked
        steplog.find_train_steps(args.name, run)
    result: dict[str, Any] = {"command": "log", "ok": True, "session": args.name, **run.summary(),
                              "runs": len(steplog.runs(args.name)),
                              "steps": [_step(number, line) for number, line in enumerate(run.steps, 1)]}
    if args.save:
        result.update(save(args.name, run, Path(args.save), args.force, args.failed))
    return result


def _machine(machine: dict[str, str] | None) -> str:
    return f"{machine['hardware']} {machine.get('shape', '')}".strip() if machine else "machine unknown"


def _render(result: dict[str, Any]) -> str:
    if "sessions" in result:
        lines = []
        for session in result["sessions"]:
            lines.append(session["name"])
            for run in session["runs"]:
                failed = f" ({run['failed']} failed)" if run["failed"] else ""
                lines.append(f"  run {run['run']}  created {run['created']}  ended {run['ended'] or '-'}  "
                             f"{_machine(run['machine'])}  {run['steps']} step(s){failed}")
        return "\n".join(lines) or "no commands logged"
    lines = [f"{result['session']} run {result['run']} of {result['runs']}: created {result['created']}, "
             f"{'ended ' + result['ended'] if result['ended'] else 'not ended'}, {_machine(result['machine'])}"]
    for step in result["steps"]:
        state = "ok" if step["ok"] else "FAILED"
        took = "" if step["seconds"] is None else f"{step['seconds']:g} s"
        extra = f"  (took {step['train_steps']} steps)" if "train_steps" in step else ""
        lines.append(f"  {step['step']:>3}  {state:<6} {took:>8}  schu-colab {shlex.join(step['argv'])}{extra}")
        if "error" in step:
            lines.append(f"       error: {step['error']}")
    if "saved" in result:
        lines.append(f"saved {result['steps_saved']} step(s) to {result['saved']} ({result['format']})")
        lines += [f"left out {item}" for item in result["left_out"]]
        lines.append(f"note: {result['notice']}")
    return "\n".join(lines)


def add_parser(subparsers: argparse._SubParsersAction, parent: argparse.ArgumentParser) -> None:
    """Register ``schu-colab log``."""
    parser = subparsers.add_parser(
        "log", parents=[parent], help="the commands run on each session; save a run for `replay`",
        usage="schu-colab log [NAME [--run N] [--save FILE.yaml|FILE.sh [--force] [--failed]]] [--json]",
        description="Without NAME: the session names in the command log with their runs (a run is one life of the "
                    "name: created, ended, steps). With NAME: the steps of its latest run (or --run N). --save writes "
                    "the run as a replay file (.yaml/.yml, for `schu-colab replay`) or a shell script (.sh); failed "
                    "steps are left out unless --failed. A time-budgeted `distill train` whose step count is known "
                    "is saved with --steps N in place of --minutes. Command lines may contain secrets: check the "
                    "file before sharing it.")
    parser.add_argument("name", metavar="NAME", nargs="?")
    parser.add_argument("--run", type=int, metavar="N", help="the run of NAME (1 = oldest; default the latest)")
    parser.add_argument("--save", metavar="FILE", help="write the run to FILE (.yaml, .yml or .sh)")
    parser.add_argument("--force", action="store_true", help="overwrite FILE")
    parser.add_argument("--failed", action="store_true", help="keep the failed steps in FILE")
    parser.set_defaults(handler=_run_log, render=_render)
