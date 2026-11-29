"""Local port forwards over a session's SSH master: ``ssh -O forward -L BIND:L:127.0.0.1:P``.

- **Lifetime**: a forward lives as long as the master. ``stop`` ends the master and so the forward;
  the master also ends after :data:`schu_colab.ssh.PERSIST` with no ssh call and no open forwarded
  connection (a listening forward alone does not keep it up).
- **Local side**: bound to ``BIND``, :data:`LOCALHOST` unless asked otherwise: an IPv4 address of
  this computer, or ``0.0.0.0`` for all of them (:func:`check_bind`). ssh honours an explicit bind
  address of ``-L`` without ``GatewayPorts``, so the master's options stay as they are. A bind that is
  not loopback opens the VM port to every computer that reaches that address (:func:`exposure`). The
  local port defaults to the VM port, or the next free one (up to :data:`SEARCH` ports on) when that
  is taken on ``BIND`` here.
- **State**: ``forwards_file`` of the :class:`~schu_colab.ssh.Session` (next to its known_hosts file)
  lists ``{"local": L, "remote": P, "bind": BIND}``, one per VM port. ssh cannot list a master's
  forwards, so this file is the record; it is removed when no master is up, when a new master opens
  and when the master ends. A record without ``bind`` reads as :data:`LOCALHOST`; a malformed row is
  left out when read, and so dropped from the file by the next ``forward`` or ``cancel``.
"""

from __future__ import annotations

import argparse
import errno
import fcntl
import ipaddress
import json
import socket
import struct
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from schu_colab.errors import SchuColabError
from schu_colab.process import last_line, run_command
from schu_colab.ssh import CONTROL_SECONDS, LOCALHOST, LOGIN, PERSIST

if TYPE_CHECKING:
    from schu_colab.ssh import Session

#: How many ports after the asked one are tried when it is taken here.
SEARCH = 100
#: The bind address of every IPv4 interface of this computer.
ANY = "0.0.0.0"
#: ``ioctl`` request that reads an interface's IPv4 address (Linux ``SIOCGIFADDR``).
SIOCGIFADDR = 0x8915


@dataclass(frozen=True)
class Forward:
    """``bind:local`` on this computer reaches ``127.0.0.1:remote`` on the VM."""

    local: int
    remote: int
    bind: str = LOCALHOST

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def check_port(port: int, what: str = "port") -> int:
    """``port`` when it is 1 to 65535; otherwise a :class:`SchuColabError`."""
    if not 1 <= port <= 65535:
        raise SchuColabError(f"the {what} {port} is not between 1 and 65535", "schu-colab forward NAME 8188")
    return port


def check_bind(address: str) -> str:
    """``address`` as an IPv4 address (``0.0.0.0`` included), the form ssh's ``-L`` takes; a host name, an
    IPv6 address, a multicast, broadcast or reserved (``240.0.0.0/4``) address or anything else is a
    :class:`SchuColabError` (only IPv4 unicast addresses are accepted)."""
    try:
        parsed = ipaddress.ip_address(address.strip())
    except ValueError:
        raise SchuColabError(f"--bind {address!r} is not an IPv4 address; give an IPv4 address of this computer "
                             f"or {ANY} (all of them), not a host name", "ip -4 addr") from None
    if parsed.version != 4:
        raise SchuColabError(f"--bind {address!r} is an IPv6 address; only IPv4 addresses (or {ANY}) are accepted",
                             "ip -4 addr")
    if parsed.is_multicast or parsed.is_reserved:
        kind = "a multicast" if parsed.is_multicast else "the broadcast" if str(parsed) == "255.255.255.255" \
            else "a reserved"
        raise SchuColabError(f"--bind {address!r} is {kind} address; give an IPv4 address of this computer or {ANY}",
                             "ip -4 addr")
    return str(parsed)


def is_loopback(bind: str) -> bool:
    """Whether ``bind`` is only reachable from this computer (``127.0.0.0/8``)."""
    return ipaddress.ip_address(bind).is_loopback


def port_free(port: int, bind: str = LOCALHOST) -> bool:
    """Whether ssh can listen on ``bind:port`` here now (``0.0.0.0`` is taken when any address listens on the
    port). Like ssh, the probe sets ``SO_REUSEADDR``, so a closed connection still in TIME-WAIT does not
    count as taken. ``port`` 0 only checks the address (the kernel picks a free port, released at once).
    A ``bind`` that is not an address of this computer, and a port below 1024 without root, raise
    :class:`SchuColabError`."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        try:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind((bind, port))
        except OSError as error:
            if error.errno == errno.EADDRNOTAVAIL:
                raise SchuColabError(f"{bind} is not an address of this computer", "ip -4 addr") from None
            if error.errno == errno.EACCES:
                raise SchuColabError(f"listening on port {port} here needs root (ports below 1024); give a --local "
                                     "port of 1024 or more", f"schu-colab forward NAME PORT --local {port + 8000}") from None
            return False
    return True


def check_address_here(bind: str) -> None:
    """Raise :class:`SchuColabError` when ``bind`` is not an address of this computer (no port is kept)."""
    port_free(0, bind)


def local_ipv4() -> list[tuple[str, str]]:
    """``(interface, address)`` for each interface of this computer with an IPv4 address, loopback left out;
    read from the kernel (``SIOCGIFADDR``, one address per interface), no network traffic. Empty when it
    cannot be read."""
    found = []
    try:
        names = [name for _, name in socket.if_nameindex()]
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as handle:
            for name in names:
                try:
                    answer = fcntl.ioctl(handle.fileno(), SIOCGIFADDR, struct.pack("256s", name.encode()[:15]))
                except OSError:
                    continue  # no IPv4 address on this interface
                address = socket.inet_ntoa(answer[20:24])
                if not ipaddress.ip_address(address).is_loopback:
                    found.append((name, address))
    except OSError:
        return []
    return found


def exposure(session_name: str, item: Forward,
             addresses: Callable[[], list[tuple[str, str]]] | None = None) -> dict[str, Any]:
    """What a forward opens: ``bind``, the ``url`` to open on this computer, the ``lan_urls`` other computers
    would open (``[{"url", "interface"}]``; for ``0.0.0.0`` one per address of this computer) and a
    ``warning`` (None for a loopback bind). ``addresses`` defaults to :func:`local_ipv4`."""
    if is_loopback(item.bind):
        return {"bind": item.bind, "url": f"http://{item.bind}:{item.local}/", "lan_urls": [], "warning": None}
    if item.bind == ANY:
        lan = [{"url": f"http://{address}:{item.local}/", "interface": name}
               for name, address in (addresses or local_ipv4)()]
        here = f"http://{LOCALHOST}:{item.local}/"
        reach = (f"Port {item.local} listens on every address of this computer: every computer that can reach this "
                 "computer can open it.")
    else:
        lan = [{"url": f"http://{item.bind}:{item.local}/", "interface": None}]
        here = lan[0]["url"]
        reach = f"{item.bind}:{item.local} is reachable by every computer that can reach {item.bind}."
    warning = (f"{reach} schu-colab does not "
               "protect the forwarded service: ComfyUI has no login, so anyone who reaches it can run workflows "
               "and code on the VM and spend your compute units. A local firewall may still block the port, and "
               "the other computer must be able to reach this computer at that address: a VM guest behind NAT "
               "(VirtualBox NAT, for example) or a container is not reachable without a port-forward rule or "
               "bridged networking; the addresses listed are this computer's, not proof that they can be reached. "
               f"Undo: schu-colab forward {session_name} {item.remote} --cancel")
    return {"bind": item.bind, "url": here, "lan_urls": lan, "warning": warning}


def format_exposure(found: dict[str, Any]) -> list[str]:
    """The text lines of :func:`exposure` for a bind that is not loopback (none for a loopback one)."""
    if found["warning"] is None:
        return []
    if found["bind"] == ANY:
        lines = ["bound to any address of this computer; another computer opens http://ADDRESS:PORT/ with one "
                 "of its addresses:"]
        lines += [f"  {lan['url']} ({lan['interface']})" for lan in found["lan_urls"]] or [
            "  (none found here: run `ip -4 addr` to see them)"]
        lines.append(f"this computer: {found['url']}")
    else:
        lines = [f"another computer on the network opens {found['lan_urls'][0]['url']}"]
    return [*lines, f"WARNING: {found['warning']}"]


def pick_local(port: int, taken: set[int], free: Callable[[int], bool]) -> int:
    """The first port from ``port`` on (at most :data:`SEARCH` tried) not in ``taken`` and free here."""
    for candidate in range(port, min(port + SEARCH, 65536)):
        if candidate not in taken and free(candidate):
            return candidate
    raise SchuColabError(f"no free local port from {port} to {min(port + SEARCH, 65536) - 1}",
                         f"schu-colab forward NAME {port} --local PORT")


def forward_spec(forward: Forward) -> str:
    """The ``-L`` argument: ``BIND:LOCAL:127.0.0.1:REMOTE``."""
    return f"{forward.bind}:{forward.local}:{LOCALHOST}:{forward.remote}"


def control_args(session: Session, verb: str, forward: Forward) -> list[str]:
    """``ssh -O VERB -L SPEC root@colab`` on the session's master (``verb`` is ``forward`` or ``cancel``)."""
    return session.ssh_args("-O", verb, "-L", forward_spec(forward), LOGIN)


def read_row(row: Any) -> Forward | None:
    """The forward of one state row, or None when the row is malformed (not an object, ``local`` or
    ``remote`` missing or not a port number, ``bind`` not an IPv4 address string)."""
    if not isinstance(row, dict):
        return None
    local, remote, bind = row.get("local"), row.get("remote"), row.get("bind", LOCALHOST)
    if not all(isinstance(port, int) and not isinstance(port, bool) for port in (local, remote)) \
            or not isinstance(bind, str):
        return None
    try:
        return Forward(check_port(local), check_port(remote), check_bind(bind))
    except SchuColabError:
        return None


def read_state(path: Path) -> list[Forward]:
    """The forwards recorded in ``path``: none when it is missing, unreadable, not JSON or not a JSON list;
    a malformed row is left out and the others are kept (:func:`read_row`)."""
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    if not isinstance(rows, list):
        return []
    return [item for item in map(read_row, rows) if item is not None]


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


def forward(session: Session, port: int, local: int | None = None, bind: str = LOCALHOST,
            free: Callable[[int], bool] | None = None) -> int:
    """Forward ``bind:local`` here (``bind`` an IPv4 address of this computer or ``0.0.0.0``) to
    ``127.0.0.1:port`` on the VM; return the local port.

    ``local`` defaults to ``port``, or the next free port on ``bind`` when that is taken (``free``, the
    probe, defaults to :func:`port_free` on ``bind``). A VM port already forwarded with the same ``bind``
    returns its local port; with another ``bind`` it is an error naming ``--cancel``.
    """
    check_port(port)
    bind = check_bind(bind)
    free = free or (lambda candidate: port_free(candidate, bind))
    if local is not None:
        check_port(local, "local port")
    session.connect()
    found = read_state(session.forwards_file)
    existing = next((item for item in found if item.remote == port), None)
    if existing is not None:
        if existing.bind == bind and local in (None, existing.local):
            return existing.local
        raise SchuColabError(f"port {port} of {session.name} is already forwarded to {existing.bind}:{existing.local} "
                             "here; cancel it first", f"schu-colab forward {session.name} {port} --cancel")
    if local is None:
        local = pick_local(port, {item.local for item in found}, free)
    elif not free(local):
        raise SchuColabError(f"the local port {local} is taken on {bind}", f"schu-colab forward {session.name} {port}")
    new = Forward(local, port, bind)
    result = run_command(control_args(session, "forward", new), CONTROL_SECONDS)
    if not result.ok:
        raise SchuColabError(f"cannot forward {forward_spec(new)} over the master of {session.name}: "
                             f"{last_line(result.output)}", f"schu-colab forward {session.name} --list")
    write_state(session.forwards_file, [*found, new])
    return local


def unforward(session: Session, port: int) -> int:
    """Remove the forward of VM port ``port``; return the local port it used."""
    return cancel(session, port).local


def cancel(session: Session, port: int) -> Forward:
    """Remove the forward of VM port ``port`` with the ``-L`` spec it was made with; return it."""
    found = forwards(session)
    existing = next((item for item in found if item.remote == check_port(port)), None)
    if existing is None:
        raise SchuColabError(f"port {port} of {session.name} is not forwarded", f"schu-colab forward {session.name} --list")
    result = run_command(control_args(session, "cancel", existing), CONTROL_SECONDS)
    if not result.ok:
        raise SchuColabError(f"cannot cancel {forward_spec(existing)} on {session.name}: {last_line(result.output)}",
                             f"schu-colab forward {session.name} --list")
    write_state(session.forwards_file, [item for item in found if item != existing])
    return existing


# -- command ----------------------------------------------------------------------------------------

def format_forward(item: Forward) -> str:
    """``BIND:L -> VM 127.0.0.1:P``."""
    return f"{item.bind}:{item.local} -> VM {LOCALHOST}:{item.remote}"


def _run_forward(args: argparse.Namespace) -> dict[str, Any]:
    from schu_colab.ssh import Session
    session = Session(args.name)
    base = {"command": "forward", "ok": True, "session": args.name}
    if args.bind is not None and (args.list or args.cancel):
        raise SchuColabError("--bind goes with a new forward; --cancel and --list use the recorded one",
                             f"schu-colab forward {args.name} --list")
    if args.list:
        return {**base, "action": "list", "forwards": [item.as_dict() for item in forwards(session)]}
    if args.port is None:
        raise SchuColabError("forward needs a VM port (or --list)", f"schu-colab forward {args.name} 8188")
    if args.cancel:
        return {**base, "action": "cancel", **cancel(session, args.port).as_dict()}
    bind = LOCALHOST if args.bind is None else check_bind(args.bind)
    made = Forward(forward(session, args.port, args.local, bind), args.port, bind)
    return {**base, "action": "forward", **made.as_dict(), **exposure(args.name, made)}


def _render(result: dict[str, Any]) -> str:
    if result["action"] == "list":
        return "\n".join(format_forward(Forward(**item)) for item in result["forwards"]) or "no forwards"
    line = format_forward(Forward(result["local"], result["remote"], result["bind"]))
    if result["action"] == "cancel":
        return f"cancelled {line}"
    return "\n".join([line, *format_exposure(result)])


def add_parser(subparsers: argparse._SubParsersAction, parent: argparse.ArgumentParser) -> None:
    """Register ``schu-colab forward``."""
    parser = subparsers.add_parser(
        "forward", parents=[parent], help="forward a VM port to 127.0.0.1 (or --bind ADDRESS) here over the SSH master",
        usage="schu-colab forward NAME PORT [--local L] [--bind ADDRESS] | NAME PORT --cancel | NAME --list [--json]",
        description="Make 127.0.0.1:L on this computer (ADDRESS:L with --bind) reach 127.0.0.1:PORT on the session "
                    "NAME, over its held SSH master (ssh -O forward). L defaults to PORT, or the next free port when "
                    "PORT is taken here. The forward lives as long as the master: `schu-colab stop NAME` ends it, "
                    f"and the master ends by itself after {PERSIST} with no ssh call and no open forwarded "
                    f"connection. --bind {ANY} or a LAN address of this computer lets other computers on the "
                    "network open the VM port, unprotected: ComfyUI has no login, so anyone who reaches it can run "
                    "code on the VM and spend compute units.")
    parser.add_argument("name", metavar="NAME")
    parser.add_argument("port", metavar="PORT", type=int, nargs="?", help="the port on the VM")
    parser.add_argument("--local", type=int, metavar="L", help="the local port (default PORT or the next free one)")
    parser.add_argument("--bind", metavar="ADDRESS",
                        help=f"the local address to listen on: an IPv4 address of this computer, or {ANY} for all "
                             f"of them (default {LOCALHOST}, this computer only). Anything but 127.x opens the port "
                             "to other computers that reach that address")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--cancel", action="store_true", help="remove the forward of PORT")
    group.add_argument("--list", action="store_true", help="show the forwards on the current master")
    parser.set_defaults(handler=_run_forward, render=_render)
