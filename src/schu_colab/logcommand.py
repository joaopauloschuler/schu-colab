"""``schu-colab log [NAME] [--run N] [--save FILE]``: the commands logged per session and run, saved for a replay.

The log itself is :mod:`schu_colab.steplog`; the saved formats are :mod:`schu_colab.replayfile` and
:mod:`schu_colab.pyexport`. Only ``--save``
reaches the session, and only while the run is still the session's current one and something is missing: the end
of a detached job, the step count of a time-budgeted ``distill train`` (:func:`schu_colab.steplog.refresh`).
Steps are numbered as ``log NAME`` lists them ("log step N"); ``--steps`` chooses some of them; a saved file numbers
its own steps from 1.
"""

from __future__ import annotations

import argparse
import re
import shlex
from pathlib import Path
from typing import Any

from schu_colab import pyexport, replayfile, snapshots, steplog
from schu_colab.errors import SchuColabError
from schu_colab.sessions import check_name


def _step(number: int, line: dict[str, Any]) -> dict[str, Any]:
    step = {"step": number, "time": line["time"], "command": line.get("command"), "argv": line.get("argv", []),
            "state": steplog.state(line), "ok": line.get("ok"), "seconds": line.get("seconds")}
    for key in ("exit", "error", "interrupted", "job", "job_state", "job_exit", "train_steps", "route"):
        if line.get(key) is not None:
            step[key] = line[key]
    return step


def step_numbers(name: str, run: steplog.LogRun, text: str) -> set[int]:
    """The log step numbers ``text`` names (``3,7-9``); a malformed list or a number that is not a step of ``run``
    raises :class:`SchuColabError`."""
    count, numbers = len(run.steps), set()
    shown = f"schu-colab log {name} --run {run.number}"
    for part in text.split(","):
        ends = part.strip().split("-")
        if len(ends) > 2 or not all(re.fullmatch(r"\d+", end.strip(), re.ASCII) for end in ends):
            raise SchuColabError(f"--steps {text!r}: {part.strip()!r} is not a step number or a range like 7-9", shown)
        first, last = int(ends[0]), int(ends[-1])
        if first > last:
            raise SchuColabError(f"--steps {text!r}: the range {part.strip()} runs backwards", shown)
        if first < 1 or last > count:
            raise SchuColabError(f"--steps {text!r}: run {run.number} of {name} has steps 1 to {count}", shown)
        numbers.update(range(first, last + 1))
    return numbers


def check_target(name: str, run: steplog.LogRun, path: Path, force: bool, skip_missing: bool = False) -> str:
    """The format of ``path``; a bad ending, an existing file without ``force`` or ``skip_missing`` for another format
    than ``.py`` raises :class:`SchuColabError`."""
    kind = replayfile.format_of(path)
    if skip_missing and kind != "py":
        raise SchuColabError("--skip-missing-files is for a .py file",
                             f"schu-colab log {name} --run {run.number} --save {shlex.quote(str(path.with_suffix('.py')))}")
    if path.exists() and not force:
        raise SchuColabError(f"{path} exists",
                             f"schu-colab log {name} --run {run.number} --save {shlex.quote(str(path))} --force")
    return kind


def save(name: str, run: steplog.LogRun, path: Path, force: bool = False, failed: bool = False,
         skip_missing: bool = False, steps: str | None = None) -> dict[str, Any]:
    """Write ``run`` (only the log steps ``steps`` names, such as ``3,7-9``, when given) to ``path`` (YAML or a Python
    script, mode 0600, or a shell script, mode 0700, from its ending) and return what was saved (call
    :func:`schu_colab.steplog.refresh` first to use the job states found on the session)."""
    kind = check_target(name, run, path, force, skip_missing)
    numbers = None if steps is None else step_numbers(name, run, steps)
    retry = (f"schu-colab log {name} --run {run.number} --save {shlex.quote(str(path))}"
             + (f" --steps {shlex.quote(steps)}" if steps is not None else "")
             + (" --force" if force else "") + (" --failed" if failed else ""))
    if kind == "py":
        text, left_out, notes, count, substituted = pyexport.build(name, run, retry, failed, skip_missing, numbers)
        if len(text.encode("utf-8")) > pyexport.LARGE_SCRIPT:
            notes = [*notes, f"the file is over {pyexport.LARGE_SCRIPT // (1024 * 1024)} MiB: copy it to the VM "
                             f"(schu-colab push NAME {shlex.quote(str(path))}, or the notebook's file panel) and run "
                             "`python FILE` there rather than pasting it into a cell"]
    else:
        document, left_out, notes = replayfile.from_run(name, run, failed, numbers)
        if not document.steps:
            raise replayfile.nothing_to_save(name, run, left_out, numbers, retry, failed)
        text = replayfile.dump_yaml(document) if kind == "yaml" else replayfile.dump_shell(document)
        count, substituted = len(document.steps), sum(bool(step.replay_with) for step in document.steps)
    data = text.encode("utf-8")
    snapshots.write_private(path, data, 0o700 if kind == "sh" else snapshots.PRIVATE_FILE)
    return {"saved": str(path), "format": kind, "steps_saved": count, "bytes": len(data), "left_out": left_out,
            "notes": notes, "replay_with": substituted, "notice": replayfile.SECRETS_NOTICE}


def _run_log(args: argparse.Namespace) -> dict[str, Any]:
    if args.name is None:
        if args.run is not None or args.save or args.skip_missing or args.steps is not None:
            raise SchuColabError("--run, --save and --steps need a session NAME", "schu-colab log NAME --save run.yaml")
        return {"command": "log", "ok": True,
                "sessions": [{"name": name, "runs": [run.summary() for run in steplog.runs(name)]}
                             for name in steplog.names()]}
    check_name(args.name)
    run = steplog.pick_run(args.name, args.run)
    if args.steps is not None and not args.save:
        raise SchuColabError("--steps chooses the steps --save writes", f"schu-colab log {args.name} --run "
                             f"{run.number} --save run.py --steps {shlex.quote(args.steps)}")
    if args.save:
        check_target(args.name, run, Path(args.save), args.force, args.skip_missing)  # before the session is asked
        numbers = None if args.steps is None else step_numbers(args.name, run, args.steps)
        steplog.refresh(args.name, run, numbers)
    result: dict[str, Any] = {"command": "log", "ok": True, "session": args.name, **run.summary(),
                              "runs": len(steplog.runs(args.name)),
                              "steps": [_step(number, line) for number, line in enumerate(run.steps, 1)]}
    if args.save:
        result.update(save(args.name, run, Path(args.save), args.force, args.failed, args.skip_missing, args.steps))
    return result


def _render(result: dict[str, Any]) -> str:
    if "sessions" in result:
        lines = []
        for session in result["sessions"]:
            lines.append(session["name"])
            for run in session["runs"]:
                odd = [f"{run[key]} {key}" for key in ("failed", "interrupted") if run[key]]
                lines.append(f"  run {run['run']}  created {run['created']}  ended {run['ended'] or '-'}  "
                             f"{replayfile.machine_text(run['machine'])}  {run['steps']} step(s)"
                             + (f" ({', '.join(odd)})" if odd else ""))
        return "\n".join(lines) or "no steps logged"
    lines = [f"{result['session']} run {result['run']} of {result['runs']}: created {result['created']}, "
             f"{'ended ' + result['ended'] if result['ended'] else 'not ended'}, {replayfile.machine_text(result['machine'])}"]
    for step in result["steps"]:
        took = "" if step["seconds"] is None else f"{step['seconds']:g} s"
        extra = ""
        if "job" in step:
            job = f"job {step['job']}" + (f" {step['job_state']}" if "job_state" in step else "")
            extra += f"  ({job}{', exit ' + str(step['job_exit']) if step.get('job_exit') is not None else ''})"
        if "train_steps" in step:
            extra += f"  (took {step['train_steps']} steps)"
        if step.get("route") == "kernel":
            extra += "  (kernel route)"
        lines.append(f"  {step['step']:>3}  {step['state'].upper() if step['state'] != 'ok' else 'ok':<11} {took:>8}  "
                     f"schu-colab {shlex.join(step['argv'])}{extra}")
        for key in ("error", "interrupted"):
            if key in step:
                lines.append(f"       {key}: {step[key]}")
    if "saved" in result:
        lines.append(f"saved {result['steps_saved']} step(s) to {result['saved']} ({result['format']}, "
                     f"{result['bytes']} bytes)")
        lines += [f"left out {item}" for item in result["left_out"]]
        lines += [f"note: {item}" for item in result["notes"]]
        lines.append(f"note: {result['notice']}")
    return "\n".join(lines)


def add_parser(subparsers: argparse._SubParsersAction, parent: argparse.ArgumentParser) -> None:
    """Register ``schu-colab log``."""
    parser = subparsers.add_parser(
        "log", parents=[parent], help="the commands run on each session; save a run for `replay`",
        usage="schu-colab log [NAME [--run N] [--save FILE.yaml|FILE.sh|FILE.py [--steps LIST] [--force] [--failed] "
              "[--skip-missing-files]]] [--json]",
        description="Without NAME: the session names in the command log with their runs (a run is one life of the "
                    "name; runs without steps are not listed or numbered). With NAME: the steps of its latest run (or "
                    "--run N, 1 = the oldest). --save writes the run as a replay file (.yaml/.yml, for `schu-colab "
                    "replay`), a shell script (.sh) or a Python script (.py) that runs the steps inside a Colab VM "
                    "without schu-colab (`python FILE.py` or a notebook cell); failed steps (a detached job that "
                    "failed too) and steps "
                    "interrupted before they started a job are left out unless --failed. A time-budgeted `distill "
                    "train` whose step count is known is saved with its own --steps N in place of --minutes. "
                    "Command lines may contain secrets: check the file before sharing it.")
    parser.add_argument("name", metavar="NAME", nargs="?")
    parser.add_argument("--run", type=int, metavar="N", help="the run of NAME (1 = oldest; default the latest)")
    parser.add_argument("--save", metavar="FILE", help="write the run to FILE (.yaml, .yml, .sh or .py)")
    parser.add_argument("--steps", metavar="LIST",
                        help="save only these steps, numbered as `log NAME` lists them (such as 3,7-9); the saved "
                             "file numbers them from 1, and the rule for failed steps still applies")
    parser.add_argument("--force", action="store_true", help="overwrite FILE")
    parser.add_argument("--failed", action="store_true", help="keep the failed and interrupted steps in FILE")
    parser.add_argument("--skip-missing-files", dest="skip_missing", action="store_true",
                        help="(.py) write the file even when a push/sync step has files the log did not keep (too "
                             "large); that step then stops the script unless the files are already on the VM")
    parser.set_defaults(handler=_run_log, render=_render)
