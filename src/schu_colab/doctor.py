"""``schu-colab doctor``: checks this computer can drive Colab. It only reads; it never creates a session."""

from __future__ import annotations

import argparse
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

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
_SESSION_LINE = re.compile(r"\s*\[(?P<name>[^\]]+)\]\s")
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
    count = sum(1 for line in result.output.splitlines()
                if (match := _SESSION_LINE.match(line)) and match["name"] != "colab")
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
    """The ``doctor`` command; with a session NAME, also the SSH connection to it."""
    checks = run_checks()
    if args.name is not None:
        from schu_colab.ssh import check_connection  # ssh imports doctor (KEY, Check)

        checks.append(check_connection(args.name))
    return doctor_result(checks)


def add_parser(subparsers: argparse._SubParsersAction, parent: argparse.ArgumentParser) -> None:
    """Register ``schu-colab doctor``."""
    parser = subparsers.add_parser(
        "doctor", parents=[parent], help="check the colab CLI, the sign-in, the SSH key and ssh/rsync",
        description="Check this computer can drive Colab. Only reads: it lists sessions and creates none. "
                    "With NAME (a listed session), also connect to it over SSH and run `echo`.")
    parser.add_argument("name", metavar="NAME", nargs="?", help="a session to check the SSH connection to")
    parser.set_defaults(handler=run_doctor, render=format_doctor)
