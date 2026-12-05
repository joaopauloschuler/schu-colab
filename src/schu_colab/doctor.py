"""``schu-colab doctor``: checks this computer can drive Colab. It never creates a session. It only reads, except
``doctor NAME --end-leftovers``, which ends this user's leftover ``colab`` calls for NAME on the local computer."""

from __future__ import annotations

import argparse
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from schu_colab import localprocs
from schu_colab.errors import SchuColabError
from schu_colab.process import find_program, last_line, run_command

#: The SSH key ``colab ssh`` uses; ``colab ssh`` sends its public half to the VM.
KEY = Path.home() / ".ssh" / "colab_ed25519"
#: The local programs later commands need, with the fix for a missing one.
PROGRAMS = (
    ("ssh", "sudo apt install openssh-client"),
    ("rsync", "sudo apt install rsync"),
    ("ssh-keygen", "sudo apt install openssh-client"),
)
COLAB_INSTALL_FIX = "pip install google-colab-cli   (then run `colab sessions` once to sign in)"
SIGN_IN_FIX = "colab sessions   (in a terminal; finish the Google sign-in it opens in the browser)"
VERSION_SECONDS = 30.0
SESSIONS_SECONDS = 90.0
#: A ``colab exec``/``upload``/``download`` call for a session older than this that no holder of the session's lock
#: awaits is a leftover (:func:`schu_colab.localprocs.classify_session_calls`): every such call schu-colab starts is
#: killed at its local time limit, at most :data:`schu_colab.localprocs.MAX_CALL_SECONDS`.
LEFTOVER_SECONDS = localprocs.MAX_CALL_SECONDS + 100.0
_VERSION = re.compile(r"Version:\s*(\S+)")


@dataclass(frozen=True)
class Check:
    """One doctor check: ``fix`` is the command that repairs a failed check (empty when it passed)."""

    name: str
    ok: bool
    detail: str
    fix: str = ""


def check_colab_cli() -> Check:
    """The ``colab`` CLI is on PATH and ``colab version`` answers."""
    path = find_program("colab")
    if path is None:
        return Check("colab CLI", False, "`colab` is not on PATH", COLAB_INSTALL_FIX)
    result = run_command([path, "version"], VERSION_SECONDS)
    match = _VERSION.search(result.output)
    if not result.ok or match is None:
        return Check("colab CLI", False, f"{path}: `colab version` failed: {last_line(result.output)}",
                     COLAB_INSTALL_FIX)
    return Check("colab CLI", True, f"{path} (version {match[1]})")


def check_signed_in() -> Check:
    """``colab sessions`` succeeds (it lists sessions and creates none)."""
    path = find_program("colab")
    if path is None:
        return Check("signed in", False, "not checked: `colab` is not on PATH", COLAB_INSTALL_FIX)
    result = run_command([path, "sessions"], SESSIONS_SECONDS)
    if not result.ok:
        return Check("signed in", False, f"`colab sessions` failed: {last_line(result.output)}", SIGN_IN_FIX)
    from schu_colab.sessions import EMPTY_LISTING, read_listing  # sessions imports this module

    found = read_listing(result.output)
    if found is None:
        return Check("signed in", False, "`colab sessions` exited 0 but printed neither a session line nor "
                     f"`{EMPTY_LISTING}`: {last_line(result.output) or 'no output'}", SIGN_IN_FIX)
    count = len(found)
    return Check("signed in", True, f"`colab sessions` works ({count} session{'' if count == 1 else 's'} listed)")


def check_key(key: Path | None = None) -> Check:
    """The SSH key and its public half exist (this check only reports; it creates no key)."""
    key = key or KEY
    fix = f'ssh-keygen -t ed25519 -N "" -f {key}'
    public = key.with_name(key.name + ".pub")
    if not key.is_file():
        return Check("ssh key", False, f"no key at {key}", fix)
    if not public.is_file():
        return Check("ssh key", False, f"{key} exists but {public} is missing", f"ssh-keygen -y -f {key} > {public}")
    return Check("ssh key", True, str(key))


def check_program(name: str, fix: str) -> Check:
    """``name`` is on PATH."""
    path = find_program(name)
    if path is None:
        return Check(name, False, f"`{name}` is not on PATH", fix)
    return Check(name, True, path)


def run_checks() -> list[Check]:
    """Every doctor check, in the order the report shows them."""
    checks = [check_colab_cli(), check_signed_in(), check_key()]
    checks += [check_program(name, fix) for name, fix in PROGRAMS]
    return checks


def _age_text(seconds: float) -> str:
    minutes, rest = divmod(int(seconds), 60)
    return f"{minutes // 60}h{minutes % 60:02d}m" if minutes >= 60 else f"{minutes}m{rest:02d}s"


def _holders_text(pids: list[int]) -> str:
    return "; ".join(f"pid {pid} {localprocs.command_line(pid)[:120]}".strip() for pid in pids)


def check_kernel_lock(name: str) -> Check:
    """Who holds the ``colab exec`` lock of session ``name`` now (``/proc/locks``), and the holder its lock file
    records (:func:`schu_colab.kernel.lock_holder`) when that process ended without releasing it; only reports.
    "cannot tell" when ``/proc/locks`` cannot be read or the lock changed hands while it was read."""
    from schu_colab import kernel  # kernel imports ssh, which imports this module

    path = kernel.lock_file(name)
    holders = localprocs.lock_holder_pids(path)
    if holders:
        return Check("colab exec lock", True, f"held by {_holders_text(holders)}")
    pid, command = kernel.lock_holder(path)
    unreadable = "cannot tell who holds it: /proc/locks cannot be read"
    if pid is None:
        return Check("colab exec lock", True, "free" if holders is not None else unreadable)
    again = localprocs.lock_holder_pids(path)
    if holders is None or again is None:
        return Check("colab exec lock", True, f"{unreadable}; {path} names pid {pid} ({command or 'no command line'})")
    if again:
        return Check("colab exec lock", True, f"cannot tell: it changed hands while doctor read it; now held by "
                                              f"{_holders_text(again)}")
    state = ("which no longer exists" if not localprocs.process_alive(pid)
             else "a process that exists but does not hold the lock (the pid was reused)")
    return Check("colab exec lock", True, f"free; {path} still names pid {pid} ({command or 'no command line'}), "
                                          f"{state}: it ended without releasing the lock (e.g. killed with "
                                          "SIGKILL); look for its leftover colab call below")


def check_leftover_calls(name: str, end: bool = False) -> Check:
    """This user's ``colab exec``/``upload``/``download`` calls for session ``name`` on the local computer older than
    :data:`LEFTOVER_SECONDS` that descend from no holder of its lock (pid, age, command line); with ``end``, they
    are ended first (:func:`schu_colab.localprocs.end_session_calls`). The other calls are counted as in use, never
    ended."""
    from schu_colab import kernel  # kernel imports ssh, which imports this module

    lock = kernel.lock_file(name)
    label = f"colab calls for {name} older than {LEFTOVER_SECONDS / 60:g} min"
    ended: dict[str, list] = {"ended": [], "needed_sigkill": [], "still_alive": []}
    if end:
        ended = localprocs.end_session_calls(name, LEFTOVER_SECONDS, lock)
    calls = localprocs.classify_session_calls(name, LEFTOVER_SECONDS, lock)
    old = calls.leftovers
    in_use = len(calls.in_use)
    if calls.holders is None:
        young_text = (f"; {in_use} call(s) left alone: /proc/locks cannot be read, so doctor cannot tell whether a "
                      "schu-colab command awaits them") if in_use else ""
    else:
        young_text = (f"; {in_use} call(s) in use (younger, or awaited by the holder of the colab exec lock), "
                      "left alone") if in_use else ""
    done = f"ended {len(ended['ended'])}: " + "; ".join(f"pid {item['pid']} ({_age_text(item['age_seconds'])})"
                                                   for item in ended["ended"]) if ended["ended"] else ""
    if not old:
        return Check(label, True, (done or "none") + young_text)
    listed = "; ".join(f"pid {process.pid}, {_age_text(process.age)} old: {' '.join(process.args)[:200]}"
                       for process in old)
    return Check(label, False, f"{done + '; still alive: ' if done else ''}{listed}{young_text}",
                 f"schu-colab doctor {name} --end-leftovers" if not end else
                 f"kill -9 {' '.join(str(process.pid) for process in old)}")


def doctor_result(checks: list[Check]) -> dict[str, Any]:
    """The doctor report as one JSON-ready document; ``next`` is the first failed check's fix."""
    failed = [check for check in checks if not check.ok]
    return {
        "command": "doctor",
        "ok": not failed,
        "checks": [asdict(check) for check in checks],
        "next": failed[0].fix if failed else None,
    }


def format_doctor(result: dict[str, Any]) -> str:
    """The doctor report as text: one line per check, a fix line under each failed one."""
    width = max(len(check["name"]) for check in result["checks"])
    lines = []
    for check in result["checks"]:
        lines.append(f"{'ok  ' if check['ok'] else 'FAIL'}  {check['name']:<{width}}  {check['detail']}")
        if not check["ok"]:
            lines.append(f"      {'':<{width}}  fix: {check['fix']}")
    lines.append("all checks passed" if result["ok"] else f"next: {result['next']}")
    return "\n".join(lines)


def run_doctor(args: argparse.Namespace) -> dict[str, Any]:
    """The ``doctor`` command; with a session NAME, also the SSH connection to it, the ``colab exec`` lock and the
    leftover ``colab`` calls for it on the local computer (ended first with ``--end-leftovers``)."""
    if args.end_leftovers and args.name is None:
        raise SchuColabError("--end-leftovers needs a session NAME", "schu-colab doctor NAME --end-leftovers")
    checks = run_checks()
    if args.name is not None:
        from schu_colab.ssh import check_connection  # ssh imports doctor (KEY, Check)

        checks.append(check_connection(args.name))
        checks.append(check_kernel_lock(args.name))
        checks.append(check_leftover_calls(args.name, args.end_leftovers))
    return doctor_result(checks)


def add_parser(subparsers: argparse._SubParsersAction, parent: argparse.ArgumentParser) -> None:
    """Register ``schu-colab doctor``."""
    parser = subparsers.add_parser(
        "doctor", parents=[parent], help="check the colab CLI, the sign-in, the SSH key and ssh/rsync",
        description="Check this computer can drive Colab. It lists sessions and creates none. With NAME (a listed "
                    "session), also connect to it over SSH and run `echo`, show the holder recorded in its colab exec "
                    "lock, and list this user's `colab exec`/`upload`/`download` processes for NAME on this computer "
                    f"older than {LEFTOVER_SECONDS / 60:g} min (longer than any time limit schu-colab puts on such a "
                    "call) that no holder of that lock awaits (a call a schu-colab command still waits for after "
                    "this computer was suspended is in use). Only reads, except --end-leftovers.")
    parser.add_argument("name", metavar="NAME", nargs="?", help="a session to check the SSH connection to")
    parser.add_argument("--end-leftovers", action="store_true",
                        help=f"end those leftover colab calls for NAME (older than {LEFTOVER_SECONDS / 60:g} min, "
                             "awaited by no lock holder; SIGTERM, then SIGKILL after 3 s); calls in use and other "
                             "processes are never signalled")
    parser.set_defaults(handler=run_doctor, render=format_doctor)
