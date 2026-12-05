"""``schu-colab replay FILE NAME [--from N] [--dry-run] [--new-ids] [--route R]``: run the steps of a saved run on
the session NAME.

Everything knowable is checked before the first step runs: the file; every step's command (it must parse and be a
logged kind of step on NAME); the recipes of ``setup`` steps (they must load); NAME listed by ``colab sessions`` (a
replay never creates a session); the local files the steps read (missing: refused; changed: a warning); the hardware
(different: a warning); job ids given twice in the file; and, in one call to the session, job ids it already has,
``distill train --out`` folders that already hold checkpoints (without ``--resume``) and ``serve`` names taken by a
job that still runs (a warning). ``--new-ids`` drops the ``--id`` of every job step, so the
jobs get fresh ids; words inside remote commands that name a job id are not changed.

Then the steps run in order through :func:`schu_colab.cli.execute`, so the command log records them as usual; a
``distill`` or ``benchmark`` gets ``--wait`` and a ``job start`` is waited for, so each of those jobs ends before
the next step; a ``serve`` step's server goes on running. The first failing step stops the replay (``ok: false``, with the results so far and ``--from N`` to go on);
Ctrl-C stops it naming the job that goes on running.

The route (:mod:`schu_colab.routes`): the replay reaches NAME once, before its first step (``auto`` tries SSH and
takes the kernel route after an HTTP 403), and uses that session for its own checks and waits (a wait whose SSH
session Colab refuses with 403 later reaches NAME again, as its step did). Every step that takes
``--route`` gets ``--route kernel`` once the replay reaches NAME over the kernel route, else the replay's own
``--route`` (none for ``auto``); a ``--route`` recorded in the file is replaced. A step without a kernel route
(``serve``, ``distill``, ``benchmark``: they need SSH) is a warning before the first step and stops the replay when
it is reached, naming ``--from N``.
"""

from __future__ import annotations

import argparse
import posixpath
import shlex
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from schu_colab import replayfile, routes, snapshots, steplog
from schu_colab.errors import GONE, GONE_EXIT, SchuColabError
from schu_colab.sessions import SessionInfo
from schu_colab.ssh import DEFAULT_CWD, REFUSED_403

if TYPE_CHECKING:
    from schu_colab.jobs import JobStatus, VmSession

#: The steps whose ``--id`` names the job they start.
ID_STEPS = ("job start", "distill prune", "distill train", "distill evaluate", "distill benchmark", "benchmark")


class Reach:
    """The session ``name`` over the replay's ``route`` (``--route``, else :data:`schu_colab.routes.ROUTE_ENV`, else
    ``auto``), opened once, when first needed."""

    def __init__(self, name: str, route: str | None) -> None:
        self.name = name
        self.chosen = routes.chosen_route(route)
        self.session: VmSession | None = None

    def __call__(self) -> VmSession:
        if self.session is None:
            self.session = routes.open_session(self.name, self.chosen)
        return self.session

    def wait(self, job_id: str) -> JobStatus:
        """:func:`schu_colab.jobs.wait` for ``job_id``, on the route its step took: with ``auto``, when Colab
        refuses the held SSH session with HTTP 403, the session is reached again (the kernel route), as a step does."""
        from schu_colab import jobs
        try:
            return jobs.wait(self(), job_id)
        except SchuColabError as error:
            if error.kind != REFUSED_403 or self.chosen != "auto" or self().route != "ssh":
                raise
        self.session = routes.open_session(self.name, self.chosen)
        return jobs.wait(self.session, job_id)

    @property
    def kernel(self) -> bool:
        """Whether the replay is known to reach the session over the kernel route."""
        return self.chosen == "kernel" or (self.session is not None and self.session.route == "kernel")

    @property
    def step_route(self) -> str:
        """The route the steps that take ``--route`` get."""
        return "kernel" if self.kernel else self.chosen


def with_route(argv: list[str], route: str) -> list[str]:
    """``argv`` with its own ``--route`` replaced by ``--route ROUTE`` before ``--`` (left without one for ``auto``)."""
    argv = replayfile.without_route(argv)
    if route == "auto":
        return argv
    end = argv.index("--") if "--" in argv else len(argv)
    return [*argv[:end], "--route", route, *argv[end:]]


def needs_ssh(args: argparse.Namespace) -> bool:
    """Whether a step has no kernel route (its command takes no ``--route``: ``serve``, ``distill``, ``benchmark``)."""
    return not hasattr(args, "route")


def _ssh_only_text(item: Planned, name: str, reach: Reach) -> str:
    why = ("Colab refuses SSH with HTTP 403" if reach.chosen == "auto" else
           f"--route kernel or {routes.ROUTE_ENV}=kernel")
    what = "a port forward" if item.args.command == "serve" else "rsync of its shipped scripts"
    return (f"step {item.number} ({steplog.label(item.args)}) has no kernel route (it needs SSH for {what}), and this "
            f"replay reaches {name} over the kernel route ({why})")


@dataclass
class Planned:
    """One step as it will run: its number in the file, argument list, parsed arguments, the local files it reads and
    its warnings."""

    number: int
    argv: list[str]
    args: argparse.Namespace
    reads: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def hardware_warnings(machine: dict[str, str] | None, session: SessionInfo) -> list[str]:
    """Warnings when the session's hardware or shape differs from the recorded machine."""
    if not machine:
        return ["the file records no machine: the hardware is not compared"]
    if (machine.get("hardware", "").upper(), machine.get("shape", "")) != (session.hardware.upper(), session.shape):
        found = f"{session.hardware} {session.shape}".strip() or "of unknown hardware"
        return [f"{session.name} is {found}; the run was recorded on {replayfile.machine_text(machine)}"]
    return []


def without_id(argv: list[str]) -> list[str]:
    """``argv`` without its ``--id ID`` (or ``--id=ID``) before ``--``."""
    end = argv.index("--") if "--" in argv else len(argv)
    own, kept, index = argv[:end], [], 0
    while index < len(own):
        if own[index] == "--id":
            index += 2
            continue
        if not own[index].startswith("--id="):
            kept.append(own[index])
        index += 1
    return kept + argv[end:]


def plan_step(step: replayfile.Step, name: str, number: int, again: str, parser: argparse.ArgumentParser,
              new_ids: bool = False) -> Planned:
    """Step ``number`` as it runs on ``name``; a step that cannot run raises :class:`SchuColabError` (``again``: the
    replay command to run after fixing it)."""
    from schu_colab import cli, machine_setup
    argv = replayfile.apply(step, name, number)
    try:
        args = cli.parse(argv, parser)[1]
        if new_ids and steplog.label(args) in ID_STEPS and args.id:
            argv = without_id(argv)
            args = cli.parse(argv, parser)[1]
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
        exclude = [*args.exclude, *args.protect] if args.command == "sync" else []
        digest = snapshots.snapshot(word, exclude=exclude).digest
        if digest is None:
            raise SchuColabError(f"step {number} reads {word}, which does not exist here", again)
        if recorded and digest != recorded:
            warnings.append(f"step {number}: {word} differs from the recorded one")
    if args.command == "setup":
        try:
            machine_setup.compile_args(args)
        except SchuColabError as error:
            raise SchuColabError(f"step {number} ({shlex.join(argv)}): {error.message}", again) from None
    if args.command in ("distill", "benchmark"):
        argv = replayfile.with_wait(args, argv)
        args = cli.parse(argv, parser)[1]
    return Planned(number, argv, args, list(step.files), warnings)


def _job_id(planned: Planned) -> str | None:
    return planned.args.id if steplog.label(planned.args) in ID_STEPS else None


def _vm_path(path: str) -> str:
    return posixpath.join(DEFAULT_CWD, path)


def check_session(path: str, name: str, plan: list[Planned], reach: Reach) -> list[str]:
    """Refuse what would fail on the session, asking it once through ``reach`` (only when a step names a job id, a
    training ``--out`` or a service): a job id it already has, a ``distill train --out`` that holds checkpoints
    (without ``--resume``), a service that still runs under a ``serve`` step's name is a warning (``serve`` replaces
    an ended one)."""
    from schu_colab import jobs, scripts, services
    from schu_colab.distill import FOLDER
    named = [(item, _job_id(item)) for item in plan if _job_id(item)]
    outs = []
    for item in plan:
        if steplog.label(item.args) == "distill train":
            parsed = scripts.check_args(FOLDER, "train", item.args.passed, f"schu-colab replay {path} {name} --dry-run")
            if not parsed.resume:
                outs.append((item, _vm_path(str(parsed.out))))
    served = [(item, services.service_name(item.args.port, item.args.svc)) for item in plan if item.args.command == "serve"]
    if not (named or outs or served):
        return []
    checks = [f"[ -n \"$(ls {shlex.quote(out)}/checkpoints 2>/dev/null | grep '^step-')\" ] && "
              f"printf 'ckpt\\t%s\\n' {shlex.quote(out)}" for _, out in outs]
    output = jobs.run_script(reach(), "\n".join([*checks, "true", jobs.status_script((), jobs.JOBS_DIR)]),
                             "checking jobs and training folders")
    found = {job.id: job for job in jobs.parse_status(output)}
    holding = {line.split("\t", 1)[1] for line in output.splitlines() if line.startswith("ckpt\t")}
    for item, job_id in named:
        if job_id in found:
            raise SchuColabError(f"step {item.number} starts job {job_id!r}, which {name} already has: remove "
                                 f"`--id {job_id}` from step {item.number} in {path}, or replay with --new-ids",
                                 f"schu-colab replay {shlex.quote(path)} {name} --new-ids --dry-run")
    for item, out in outs:
        if out in holding:
            raise SchuColabError(f"step {item.number} trains into {out}, which holds checkpoints on {name}: change its "
                                 f"--out in {path} (or move the folder away on {name})",
                                 f"schu-colab run {name} -- ls {shlex.quote(out)}/checkpoints")
    warnings = []
    for item, service in served:
        job = found.get(service)
        if job is not None and job.running:
            warnings.append(f"step {item.number}: service {service} already runs on {name}; the step uses it when its "
                            "command is the same and fails otherwise")
    return warnings


def _say(text: str) -> None:
    print(text, flush=True)


def _failed(result: dict[str, Any]) -> str:
    if "exit" in result:
        return f"exit {result['exit']}"
    if "exit_code" in result:
        return f"exit {result['exit_code']}"
    return "it reported ok: false"


def plan(path: str, name: str, start: int, dry_run: bool, new_ids: bool, reach: Reach | None = None
         ) -> tuple[list[Planned], list[str], int]:
    """The steps from ``start`` as they will run on ``reach`` (default: ``auto``), the warnings and the number of
    steps in the file; anything that would make the replay fail midway raises :class:`SchuColabError`. Unless
    ``dry_run``, the session is reached here (which decides the route of ``auto``)."""
    reach = reach or Reach(name, None)
    from schu_colab import cli, sessions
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
                                 replayfile.new_command(name, document.machine))
        warnings.append(f"no session named {name!r}: create it first ({replayfile.new_command(name, document.machine)})")
    else:
        warnings += hardware_warnings(document.machine, listed)
    parser = cli.build_parser()
    planned = [plan_step(document.steps[number - 1], name, number,
                         f"schu-colab replay {shlex.quote(path)} {name} --from {number}", parser, new_ids)
               for number in range(start, total + 1)]
    twice = [job_id for job_id, count in Counter(filter(None, map(_job_id, planned))).items() if count > 1]
    if twice:
        raise SchuColabError(f"{path} starts job {twice[0]!r} more than once: remove `--id {twice[0]}` from those steps, "
                             "or replay with --new-ids", f"schu-colab replay {shlex.quote(path)} {name} --new-ids --dry-run")
    for item in planned:
        warnings += item.warnings
    if listed is not None:
        warnings += check_session(path, name, planned, reach)
        if not dry_run:
            reach()
    for item in planned:
        if not needs_ssh(item.args):
            item.argv = with_route(item.argv, reach.step_route)
            item.args = cli.parse(item.argv, parser)[1]
        elif reach.kernel:
            warnings.append(f"{_ssh_only_text(item, name, reach)}: the replay stops there")
    return planned, warnings, total


def replay(path: str, name: str, start: int = 1, dry_run: bool = False, json_output: bool = False,
           new_ids: bool = False, route: str | None = None) -> dict[str, Any]:
    """Check and run (or with ``dry_run`` only check) the steps of the replay file ``path`` from step ``start`` on
    the session ``name`` over ``route`` (see the module docstring)."""
    from schu_colab import cli
    reach = Reach(name, route)
    planned, warnings, total = plan(path, name, start, dry_run, new_ids, reach)
    known = reach.session.route if reach.session is not None else reach.chosen
    result: dict[str, Any] = {"command": "replay", "ok": True, "file": path, "session": name, "from": start,
                              "dry_run": dry_run, "route": known, "warnings": warnings,
                              "steps": [{"step": item.number, "argv": item.argv, "reads": item.reads}
                                        for item in planned]}
    if dry_run:
        return result
    say = (lambda text: print(text, file=sys.stderr, flush=True)) if json_output else _say
    for line in warnings:
        say(f"warning: {line}")
    for entry, item in zip(result["steps"], planned):
        again = f"schu-colab replay {shlex.quote(path)} {name} --from {item.number}" + (
            f" --route {route}" if route else "")
        if needs_ssh(item.args) and reach.kernel:
            done = result["steps"][:result["steps"].index(entry)]
            result.update(ok=False, steps=done, next=f"schu-colab replay {shlex.quote(path)} {name} --from "
                                                     f"{item.number} --route auto",
                          error=f"{_ssh_only_text(item, name, reach)}. Replay from step {item.number} on a day "
                                "Colab allows SSH" + (f", or skip it with --from {item.number + 1}"
                                                      if item.number < total else
                                                      "; it is the last step, so nothing remains after it"))
            return result
        say(f"step {item.number}/{total}: schu-colab {shlex.join(item.argv)}")
        began = time.monotonic()
        args = item.args
        args.json = json_output
        steplog.LAST_JOB = None
        try:
            outcome = cli.execute(args, item.argv)
            if args.command == "job" and outcome.get("ok"):
                say(f"waiting for job {outcome['id']}")
                job = reach.wait(outcome["id"])
                outcome = {**outcome, **job.as_dict(), "ok": job.exit_code == 0, "exit": int(job.exit_code or 0)}
        except SchuColabError as error:
            if error.kind == GONE:  # the session ended without `schu-colab stop`: no later step can run on it
                entry.update(ok=False, seconds=round(time.monotonic() - began, 1),
                             result={"ok": False, "error": error.message, "kind": GONE})
                result.update(ok=False, steps=result["steps"][:result["steps"].index(entry) + 1],
                              error=f"step {item.number} ({steplog.label(args)}) failed: {error.message}",
                              next=error.next_command, kind=GONE, exit=GONE_EXIT, **error.details)
                return result
            outcome = {"ok": False, "error": error.message}
        except (KeyboardInterrupt, cli.Terminated):
            job_id = steplog.LAST_JOB
            going = f"; job {job_id} goes on running on {name} (`schu-colab job kill {name} {job_id}` stops it)" \
                if job_id else ""
            raise SchuColabError(f"replay interrupted at step {item.number}{going}; go on with `{again}`",
                                 f"schu-colab job kill {name} {job_id}" if job_id else again) from None
        entry.update(ok=bool(outcome.get("ok")), seconds=round(time.monotonic() - began, 1), result=outcome)
        if not json_output and "error" not in outcome:
            text = args.render(outcome)
            if text:
                say(text)
        if not outcome.get("ok"):
            reason = outcome.get("error") or _failed(outcome)
            done = result["steps"][:result["steps"].index(entry) + 1]
            result.update(ok=False, steps=done, error=f"step {item.number} ({steplog.label(args)}) failed: {reason}",
                          next=again)
            return result
    return result


def _run_replay(args: argparse.Namespace) -> dict[str, Any]:
    return replay(args.file, args.name, args.start, args.dry_run, args.json, args.new_ids, args.route)


def _render(result: dict[str, Any]) -> str:
    if "error" in result:
        return f"error: {result['error']}\nnext: {result['next']}"
    route = "the kernel route (colab exec)" if result["route"] == "kernel" else result["route"]
    if not result["dry_run"]:
        return f"replayed {len(result['steps'])} step(s) of {result['file']} on {result['session']} over {route}"
    lines = [f"would run on {result['session']} (route {route}):"]
    for step in result["steps"]:
        lines.append(f"  {step['step']:>3}  schu-colab {shlex.join(step['argv'])}")
        if step["reads"]:
            lines.append(f"       reads here: {', '.join(step['reads'])}")
    lines += [f"warning: {line}" for line in result["warnings"]]
    return "\n".join(lines)


def add_parser(subparsers: argparse._SubParsersAction, parent: argparse.ArgumentParser) -> None:
    """Register ``schu-colab replay``."""
    parser = subparsers.add_parser(
        "replay", parents=[parent], help="run the steps of a saved run (`log NAME --save FILE.yaml`) on a session",
        usage="schu-colab replay FILE.yaml NAME [--from N] [--dry-run] [--new-ids] [--route auto|ssh|kernel] [--json]",
        description="Run the steps of FILE (written by `schu-colab log NAME --save FILE.yaml`) in order on the session "
                    "NAME, which must exist: a replay never creates a session. A replay file is code: it runs every "
                    "command in it, and push/sync read local files; replay only files you trust. Checked first: every "
                    "step's command, recipes, the local files the steps read (missing: refused; changed: a warning), "
                    "the hardware (different: a warning), job ids, training folders and service names on NAME. Each "
                    "job start, distill and benchmark job ends before the next step; a serve step's server goes on "
                    "running. The first failing step stops the replay; --from N goes "
                    "on from step N. --dry-run lists the steps, the local files they read and the warnings, and runs "
                    "nothing. The route: NAME is reached once before the first step (auto: SSH, and the kernel route "
                    "through colab exec when Colab refuses SSH with HTTP 403); the steps that have a kernel route "
                    "(setup, run, job, push, sync) then get --route kernel, else this --route, replacing any recorded "
                    "one. serve, distill and benchmark need SSH: over the kernel route they are warned about first "
                    "and stop the replay when reached, naming --from N.")
    parser.add_argument("file", metavar="FILE")
    parser.add_argument("name", metavar="NAME")
    parser.add_argument("--from", dest="start", type=int, default=1, metavar="N", help="start at step N (default 1)")
    parser.add_argument("--dry-run", action="store_true", help="list the steps, what they read and the warnings")
    parser.add_argument("--new-ids", action="store_true",
                        help="drop the --id of every job step, so its job gets a fresh id")
    routes.add_route_option(parser)
    parser.set_defaults(handler=_run_replay, render=_render)
