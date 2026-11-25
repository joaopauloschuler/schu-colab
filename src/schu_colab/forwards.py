"""Local port forwards over a session's SSH master: ``ssh -O forward -L 127.0.0.1:L:127.0.0.1:P``.

- **Lifetime**: a forward lives as long as the master. ``stop`` ends the master and so the forward;
  the master also ends after :data:`schu_colab.ssh.PERSIST` with no ssh call and no open forwarded
  connection (a listening forward alone does not keep it up).
- **Local side**: always bound to ``127.0.0.1``. The local port defaults to the VM port, or the next
  free one (up to :data:`SEARCH` ports on) when that is taken here.
- **State**: ``forwards_file`` of the :class:`~schu_colab.ssh.Session` (next to its known_hosts file)
  lists ``{"local": L, "remote": P}``. ssh cannot list a master's forwards, so this file is the
  record; it is removed when no master is up, when a new master opens and when the master ends.
"""

from __future__ import annotations

import argparse
import json
import socket
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from schu_colab.errors import SchuColabError
from schu_colab.process import last_line, run_command
from schu_colab.ssh import CONTROL_SECONDS, LOGIN, PERSIST

if TYPE_CHECKING:
    from schu_colab.ssh import Session

#: How many ports after the asked one are tried when it is taken here.
SEARCH = 100
LOCALHOST = "127.0.0.1"


@dataclass(frozen=True)
class Forward:
    """``127.0.0.1:local`` on this computer reaches ``127.0.0.1:remote`` on the VM."""

    local: int
    remote: int

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def check_port(port: int, what: str = "port") -> int:
    """``port`` when it is 1 to 65535; otherwise a :class:`SchuColabError`."""
    if not 1 <= port <= 65535:
        raise SchuColabError(f"the {what} {port} is not between 1 and 65535", "schu-colab forward NAME 8188")
    return port


def port_free(port: int) -> bool:
    """Whether ``127.0.0.1:port`` can be bound here now."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        try:
            probe.bind((LOCALHOST, port))
        except OSError:
            return False
    return True


def pick_local(port: int, taken: set[int], free: Callable[[int], bool]) -> int:
    """The first port from ``port`` on (at most :data:`SEARCH` tried) not in ``taken`` and free here."""
    for candidate in range(port, min(port + SEARCH, 65536)):
        if candidate not in taken and free(candidate):
            return candidate
    raise SchuColabError(f"no free local port from {port} to {min(port + SEARCH, 65536) - 1}",
                         f"schu-colab forward NAME {port} --local PORT")


def forward_spec(forward: Forward) -> str:
    """The ``-L`` argument: ``127.0.0.1:LOCAL:127.0.0.1:REMOTE``."""
    return f"{LOCALHOST}:{forward.local}:{LOCALHOST}:{forward.remote}"


def control_args(session: Session, verb: str, forward: Forward) -> list[str]:
    """``ssh -O VERB -L SPEC root@colab`` on the session's master (``verb`` is ``forward`` or ``cancel``)."""
    return session.ssh_args("-O", verb, "-L", forward_spec(forward), LOGIN)


def read_state(path: Path) -> list[Forward]:
    """The forwards recorded in ``path`` (none when it is missing or unreadable)."""
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
        return [Forward(int(row["local"]), int(row["remote"])) for row in rows]
    except (OSError, ValueError, TypeError, KeyError):
        return []


def write_state(path: Path, found: list[Forward]) -> None:
    """Record ``found`` in ``path`` (replaced atomically; removed when empty)."""
    if not found:
        path.unlink(missing_ok=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps([item.as_dict() for item in found]), encoding="utf-8")
    temporary.replace(path)


def forwards(session: Session) -> list[Forward]:
    """The forwards on the session's current master (none, and the record removed, when no master is up)."""
    if not session.master_up():
        session.forwards_file.unlink(missing_ok=True)
        return []
    return read_state(session.forwards_file)


def forward(session: Session, port: int, local: int | None = None,
            free: Callable[[int], bool] | None = None) -> int:
    """Forward ``127.0.0.1:local`` here to ``127.0.0.1:port`` on the VM; return the local port.

    ``local`` defaults to ``port``, or the next free port when that is taken. A VM port already
    forwarded returns its local port.
    """
    check_port(port)
    free = free or port_free
    if local is not None:
        check_port(local, "local port")
    session.connect()
    found = read_state(session.forwards_file)
    existing = next((item for item in found if item.remote == port), None)
    if existing is not None:
        if local in (None, existing.local):
            return existing.local
        raise SchuColabError(f"port {port} of {session.name} is already forwarded to {existing.local} here",
                             f"schu-colab forward {session.name} {port} --cancel")
    if local is None:
        local = pick_local(port, {item.local for item in found}, free)
    elif not free(local):
        raise SchuColabError(f"the local port {local} is taken", f"schu-colab forward {session.name} {port}")
    new = Forward(local, port)
    result = run_command(control_args(session, "forward", new), CONTROL_SECONDS)
    if not result.ok:
        raise SchuColabError(f"cannot forward {forward_spec(new)} over the master of {session.name}: "
                             f"{last_line(result.output)}", f"schu-colab forward {session.name} --list")
    write_state(session.forwards_file, [*found, new])
    return local


def unforward(session: Session, port: int) -> int:
    """Remove the forward of VM port ``port``; return the local port it used."""
    found = forwards(session)
    existing = next((item for item in found if item.remote == check_port(port)), None)
    if existing is None:
        raise SchuColabError(f"port {port} of {session.name} is not forwarded", f"schu-colab forward {session.name} --list")
    result = run_command(control_args(session, "cancel", existing), CONTROL_SECONDS)
    if not result.ok:
        raise SchuColabError(f"cannot cancel {forward_spec(existing)} on {session.name}: {last_line(result.output)}",
                             f"schu-colab forward {session.name} --list")
    write_state(session.forwards_file, [item for item in found if item != existing])
    return existing.local


# -- command ----------------------------------------------------------------------------------------

def format_forward(item: Forward) -> str:
    """``127.0.0.1:L -> VM 127.0.0.1:P``."""
    return f"{LOCALHOST}:{item.local} -> VM {LOCALHOST}:{item.remote}"


def _run_forward(args: argparse.Namespace) -> dict[str, Any]:
    from schu_colab.ssh import Session
    session = Session(args.name)
    base = {"command": "forward", "ok": True, "session": args.name}
    if args.list:
        return {**base, "action": "list", "forwards": [item.as_dict() for item in forwards(session)]}
    if args.port is None:
        raise SchuColabError("forward needs a VM port (or --list)", f"schu-colab forward {args.name} 8188")
    if args.cancel:
        local = unforward(session, args.port)
        return {**base, "action": "cancel", "local": local, "remote": args.port}
    local = forward(session, args.port, args.local)
    return {**base, "action": "forward", "local": local, "remote": args.port, "url": f"http://{LOCALHOST}:{local}/"}


def _render(result: dict[str, Any]) -> str:
    if result["action"] == "list":
        return "\n".join(format_forward(Forward(**item)) for item in result["forwards"]) or "no forwards"
    line = format_forward(Forward(result["local"], result["remote"]))
    return f"cancelled {line}" if result["action"] == "cancel" else line


def add_parser(subparsers: argparse._SubParsersAction, parent: argparse.ArgumentParser) -> None:
    """Register ``schu-colab forward``."""
    parser = subparsers.add_parser(
        "forward", parents=[parent], help="forward a VM port to 127.0.0.1 here over the SSH master",
        usage="schu-colab forward NAME PORT [--local L] | NAME PORT --cancel | NAME --list [--json]",
        description="Make 127.0.0.1:L on this computer reach 127.0.0.1:PORT on the session NAME, over its held "
                    "SSH master (ssh -O forward). L defaults to PORT, or the next free port when PORT is taken "
                    "here. The forward lives as long as the master: `schu-colab stop NAME` ends it, and the "
                    f"master ends by itself after {PERSIST} with no ssh call and no open forwarded connection.")
    parser.add_argument("name", metavar="NAME")
    parser.add_argument("port", metavar="PORT", type=int, nargs="?", help="the port on the VM")
    parser.add_argument("--local", type=int, metavar="L", help="the local port (default PORT or the next free one)")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--cancel", action="store_true", help="remove the forward of PORT")
    group.add_argument("--list", action="store_true", help="show the forwards on the current master")
    parser.set_defaults(handler=_run_forward, render=_render)
