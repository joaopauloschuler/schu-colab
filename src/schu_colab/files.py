"""Files to and from a Colab VM: ``push``, ``pull`` and ``sync``, all ``rsync`` over the session's SSH master.

The commands choose the route as ``run`` does (:mod:`schu_colab.routes`); over the kernel route
:mod:`schu_colab.kernel_files` copies instead, keeping what this module promises where it can.

- **Transport**: rsync's ``-e`` is :meth:`schu_colab.ssh.Session.ssh_args` with ``ControlMaster=no``
  (so it only goes through the master, never opening a ``colab ssh`` of its own). ``-s``
  (``--protect-args``) sends the paths inside rsync's protocol, so a remote path with spaces or
  shell characters is never split or expanded by the VM's shell. ``--timeout`` stops rsync when no
  data moves for :data:`IO_TIMEOUT` seconds. A call that fails on the connection (exit 255, 12,
  30, 35) reconnects once when the master is gone and tries again.
- **Flags**: ``-rlptz`` (recursive, links, permissions, times, compressed). Times are kept, so an
  unchanged file is not sent again. No owner or group: the VM's login is root.
- **Paths**: a relative REMOTE is under ``/content``. A folder is copied onto the target folder
  (its contents, not a folder inside it); a file onto the target path, or into it when the target is
  a folder (a REMOTE ending in ``/``, or an existing folder). Missing parent folders are made.
- **sync** (local to remote): nothing is deleted unless ``delete``; ``protect`` patterns are both a
  ``P`` (protect) filter and an exclude, so rsync neither deletes nor overwrites them on the VM;
  ``exclude`` patterns are neither sent nor deleted there. ``back`` copies remote to local with
  ``--update`` (a newer local file is kept) and never deletes here.
- **SHA-256**: after the copy, every file of the transfer (``push``/``pull``) or every file moved
  (``sync``) is hashed on both sides (``python3`` on the VM) and compared.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import posixpath
import re
import shlex
import sys
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from schu_colab import ledger
from schu_colab.errors import SchuColabError
from schu_colab.process import CommandResult, find_program, last_line, run_command
from schu_colab.ssh import DEFAULT_CWD, LOGIN, SSH_FAILED, Session

#: rsync gives up when no data moves for this many seconds.
IO_TIMEOUT = 120
#: The whole rsync call is cut after this long (:data:`IO_TIMEOUT` catches a stalled one sooner).
CALL_SECONDS = 4 * 3600.0
#: The time limit of the remote SHA-256 pass and of the path probe.
HASH_SECONDS = 3600.0
PROBE_SECONDS = 60.0
#: rsync's exit codes when the connection broke (ssh's own 255, a stream error, a timeout).
CONNECTION_CODES = frozenset({SSH_FAILED, 12, 30, 35})
#: The line rsync prints per item it moves (``--out-format``): size and path.
OUT_FORMAT = ">> %l %n"
_MOVED = re.compile(r"^>> (\d+) (.+)$")
#: A list of files to hash longer than this (base64 characters) is not passed: the VM hashes all.
ARG_LIMIT = 100_000
#: The key of a single file (not a folder) in a hash table.
SINGLE = "."

# Hashes ROOT (a file: {".": hash}; a folder: {relative path: hash}); argv[2], when given, is a
# base64 JSON list of the relative paths to hash (a missing one is null).
HASH_SCRIPT = r"""import base64, hashlib, json, os, sys
root = sys.argv[1]
def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
if os.path.isfile(root):
    out = {".": digest(root)}
elif len(sys.argv) > 2:
    out = {}
    for rel in json.loads(base64.b64decode(sys.argv[2])):
        path = os.path.join(root, rel)
        out[rel] = digest(path) if os.path.isfile(path) else None
else:
    out = {}
    for top, dirs, names in os.walk(root):
        for name in names:
            path = os.path.join(top, name)
            if os.path.isfile(path) and not os.path.islink(path):
                out[os.path.relpath(path, root)] = digest(path)
print(json.dumps(out))
"""
PROBE_SCRIPT = 'if [ -d "$1" ]; then echo folder; elif [ -e "$1" ]; then echo file; else echo none; fi'


@dataclass(frozen=True)
class Checksum:
    """The SHA-256 comparison after a copy: how many files were compared and which differ (or are missing)."""

    checked: int
    mismatched: list[str]
    seconds: float

    @property
    def ok(self) -> bool:
        return not self.mismatched

    def as_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "checked": self.checked, "mismatched": self.mismatched, "seconds": self.seconds}


@dataclass
class Transfer:
    """One ``push``/``pull``/``sync``: ``direction`` (``up`` to the VM, ``down`` from it), what moved
    (path -> bytes), what was deleted there, how long, the SHA-256 check (None when not asked), the ``route``
    (``ssh``: rsync here; ``kernel``: :mod:`schu_colab.kernel_files`) and the source paths that ``vanished`` while
    they were copied (skipped; the kernel route only)."""

    command: str
    direction: str
    session: str
    source: str
    target: str
    kind: str
    files: dict[str, int] = field(default_factory=dict)
    deleted: list[str] = field(default_factory=list)
    seconds: float = 0.0
    checksum: Checksum | None = None
    route: str = "ssh"
    vanished: list[str] = field(default_factory=list)

    @property
    def bytes(self) -> int:
        return sum(self.files.values())

    @property
    def ok(self) -> bool:
        return self.checksum is None or self.checksum.ok

    @property
    def mb_per_s(self) -> float:
        return round(self.bytes / self.seconds / 1e6, 2) if self.seconds else 0.0

    def as_dict(self) -> dict[str, Any]:
        return {"command": self.command, "ok": self.ok, "direction": self.direction, "session": self.session,
                "source": self.source, "target": self.target, "kind": self.kind, "files": len(self.files),
                "bytes": self.bytes, "seconds": self.seconds, "mb_per_s": self.mb_per_s, "moved": sorted(self.files),
                "deleted": self.deleted, "sha256": self.checksum.as_dict() if self.checksum else None,
                "route": self.route, "vanished": self.vanished}


# -- command lines ----------------------------------------------------------------------------------

def rsh_word(word: str) -> str:
    """``word`` quoted for rsync's ``-e`` (rsync splits it itself: single quotes, ``''`` inside)."""
    return "'" + word.replace("'", "''") + "'"


def rsh(session: Session) -> str:
    """The ``-e`` value: ``session``'s ssh command line through its master (never opening one)."""
    return " ".join(rsh_word(word) for word in session.ssh_args("-o", "ControlMaster=no"))


def remote_path(path: str, one_spelling: bool = False) -> str:
    """``path`` on the VM: ``posixpath.normpath`` of ``path`` joined to :data:`schu_colab.ssh.DEFAULT_CWD` (a
    relative path is under it; ``.``, ``..`` and doubled slashes inside go, but a leading ``//`` stays, as
    normpath keeps it), plus ``/`` when ``path`` ends in one, which rsync reads (``/`` gives ``//``). With
    ``one_spelling`` it is one ``/`` and the normalised path without its leading slashes and with no ``/``
    added (``//x`` gives ``/x``, ``/`` gives ``/``), so two spellings of one path compare equal."""
    normal = posixpath.normpath(posixpath.join(DEFAULT_CWD, path))
    if one_spelling:
        return "/" + normal.lstrip("/")
    return normal + ("/" if path.endswith("/") else "")


def _rsync() -> str:
    program = find_program("rsync")
    if program is None:
        raise SchuColabError("`rsync` is not on PATH", "sudo apt install rsync")
    return program


def base_args(session: Session, make_folder: str | None = None) -> list[str]:
    """rsync with the flags every transfer uses; ``make_folder`` is made on the VM first (``mkdir -p``)."""
    args = [_rsync(), "-rlptz", "-s", f"--timeout={IO_TIMEOUT}", f"--out-format={OUT_FORMAT}", "-e", rsh(session)]
    if make_folder:
        args.append(f"--rsync-path=mkdir -p {shlex.quote(make_folder)} && rsync")
    return args


def sync_filters(protect: Iterable[str], exclude: Iterable[str]) -> list[str]:
    """The filter rules of a sync: each ``protect`` pattern as ``P`` (never deleted) and an exclude (never
    overwritten), then each ``exclude`` pattern."""
    rules: list[str] = []
    for pattern in dict.fromkeys(protect):
        rules += [f"--filter=P {pattern}", f"--exclude={pattern}"]
    rules += [f"--exclude={pattern}" for pattern in dict.fromkeys(exclude)]
    return rules


def sync_args(session: Session, local_dir: str, remote_dir: str, delete: bool = False,
              protect: Sequence[str] = (), exclude: Sequence[str] = (), back: bool = False) -> list[str]:
    """The rsync call of :func:`sync` (``remote_dir`` already absolute)."""
    local, remote = f"{local_dir.rstrip('/')}/", f"{LOGIN}:{remote_dir.rstrip('/')}/"
    if back:
        return [*base_args(session), "--update", *sync_filters((), exclude), remote, local]
    return [*base_args(session, remote_dir.rstrip("/") or "/"), *(["--delete"] if delete else []),
            *sync_filters(protect, exclude), local, remote]


# -- running ----------------------------------------------------------------------------------------

@dataclass
class Moved:
    """What one rsync call moved: files (path -> bytes) and the paths it deleted."""

    files: dict[str, int] = field(default_factory=dict)
    deleted: list[str] = field(default_factory=list)


def parse_moved(output: str) -> Moved:
    """The files (folders left out) and deletions in rsync's output (:data:`OUT_FORMAT` lines)."""
    moved = Moved()
    for line in output.splitlines():
        found = _MOVED.match(line)
        if found and not found.group(2).endswith("/"):
            moved.files[found.group(2)] = int(found.group(1))
        elif line.startswith("deleting "):
            moved.deleted.append(line[len("deleting "):])
    return moved


def run_rsync(session: Session, args: list[str], what: str) -> Moved:
    """Run rsync ``args`` over ``session``'s master (opened first); a broken connection with the master gone
    reconnects once and tries again."""
    session.connect()
    result: CommandResult = run_command(args, CALL_SECONDS)
    if result.returncode in CONNECTION_CODES and not session.master_up():
        session.say(f"rsync to {session.name} dropped ({last_line(result.output)}); reconnecting once")
        session.connect()
        result = run_command(args, CALL_SECONDS)
    if result.returncode != 0:
        raise SchuColabError(f"rsync could not {what} (exit code {result.returncode}): {last_line(result.output)}",
                             f"schu-colab doctor {session.name}")
    ledger.record_seen({session.name: ""})
    return parse_moved(result.output)


def remote_kind(session: Session, path: str) -> str:
    """``folder``, ``file`` or ``none``: what ``path`` is on the VM."""
    result = session.run(["sh", "-c", PROBE_SCRIPT, "probe", path], timeout=PROBE_SECONDS)
    kind = result.stdout.strip()
    if not result.ok or kind not in ("folder", "file", "none"):
        raise SchuColabError(f"cannot look at {path} on {session.name}: {last_line(result.stderr)}",
                             f"schu-colab doctor {session.name}")
    return kind


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def local_hashes(root: Path, rels: Iterable[str] | None = None) -> dict[str, str | None]:
    """SHA-256 of the file ``root`` (``{".": hash}``), of ``rels`` under the folder ``root`` (a missing one is
    None), or of every regular file under it."""
    if root.is_file():
        return {SINGLE: _digest(root)}
    if rels is not None:
        return {rel: _digest(root / rel) if (root / rel).is_file() else None for rel in rels}
    return {path.relative_to(root).as_posix(): _digest(path) for path in sorted(root.rglob("*"))
            if path.is_file() and not path.is_symlink()}


def remote_hashes(session: Session, root: str, rels: Sequence[str] | None = None) -> dict[str, str | None]:
    """The same table as :func:`local_hashes`, made on the VM with ``python3``."""
    words = ["python3", "-c", HASH_SCRIPT, root]
    if rels is not None:
        encoded = base64.b64encode(json.dumps(list(rels)).encode("utf-8")).decode("ascii")
        if len(encoded) <= ARG_LIMIT:
            words.append(encoded)
    result = session.run(words, timeout=HASH_SECONDS)
    try:
        table: dict[str, str | None] = json.loads(result.stdout)
    except json.JSONDecodeError:
        table = {}
    if not result.ok or not isinstance(table, dict):
        raise SchuColabError(f"cannot hash {root} on {session.name}: {last_line(result.stderr)}",
                             f"schu-colab run {session.name} -- python3 --version")
    return table


def compare(expected: Sequence[str], here: dict[str, str | None], there: dict[str, str | None],
            seconds: float) -> Checksum:
    """Compare the hashes of ``expected`` on both sides; a file missing on either side is a mismatch."""
    mismatched = [rel for rel in expected if here.get(rel) is None or here.get(rel) != there.get(rel)]
    return Checksum(len(expected), mismatched, round(seconds, 3))


def check_push(session: Session, local: Path, remote: str, rels: Sequence[str] | None) -> Checksum:
    """SHA-256 of ``rels`` (None: every local file) under ``local`` here and ``remote`` on the VM."""
    start = time.monotonic()
    here = local_hashes(local, rels)
    expected = sorted(here)
    there = remote_hashes(session, remote, None if local.is_file() else expected)
    return compare(expected, here, there, time.monotonic() - start)


def check_pull(session: Session, remote: str, local: Path, rels: Sequence[str] | None) -> Checksum:
    """SHA-256 of ``rels`` (None: every remote file) under ``remote`` on the VM and ``local`` here."""
    start = time.monotonic()
    there = remote_hashes(session, remote, rels)
    expected = sorted(there)
    here = local_hashes(local, None if local.is_file() else expected)
    return compare(expected, here, there, time.monotonic() - start)


def _single_rel(moved: Moved) -> Moved:
    """A single file's moved table keyed :data:`SINGLE` (rsync names it by its base name)."""
    return Moved({SINGLE: size for size in moved.files.values()}, moved.deleted)


# -- the three operations -----------------------------------------------------------------------------

def push(session: Session, local: str | Path, remote: str | None = None, sha256: bool | None = None) -> Transfer:
    """Copy the local file or folder ``local`` to ``remote`` on the VM (default ``/content/<basename>``).

    ``sha256`` (default: on for a file, off for a folder) compares every file by SHA-256 afterwards.
    """
    source = Path(local).expanduser().absolute()
    if not source.exists():
        raise SchuColabError(f"{source} does not exist", "ls -la")
    target = remote_path(remote or source.name)
    start = time.monotonic()
    session.connect()
    if source.is_dir():
        target = target.rstrip("/") or "/"
        args = [*base_args(session, target), f"{source}/", f"{LOGIN}:{target}/"]
        moved = run_rsync(session, args, f"push {source} to {target}")
        kind = "folder"
    else:
        if target.endswith("/") or remote_kind(session, target) == "folder":
            target = posixpath.join(target, source.name)
        args = [*base_args(session, posixpath.dirname(target) or "/"), str(source), f"{LOGIN}:{target}"]
        moved = _single_rel(run_rsync(session, args, f"push {source} to {target}"))
        kind = "file"
    transfer = Transfer("push", "up", session.name, str(source), target, kind, moved.files, moved.deleted)
    if sha256 if sha256 is not None else kind == "file":
        transfer.checksum = check_push(session, source, target, None)
    transfer.seconds = round(time.monotonic() - start, 3)
    return transfer


def pull(session: Session, remote: str, local: str | Path | None = None, sha256: bool | None = None) -> Transfer:
    """Copy the file or folder ``remote`` on the VM to ``local`` here (default ``./<basename>``).

    ``sha256`` (default: on for a file, off for a folder) compares every file by SHA-256 afterwards.
    """
    source = remote_path(remote).rstrip("/") or "/"
    start = time.monotonic()
    kind = remote_kind(session, source)
    if kind == "none":
        raise SchuColabError(f"{source} does not exist on {session.name}",
                             f"schu-colab run {session.name} -- ls -la {shlex.quote(posixpath.dirname(source))}")
    target = Path(local if local is not None else posixpath.basename(source)).expanduser().absolute()
    if kind == "folder":
        target.mkdir(parents=True, exist_ok=True)
        moved = run_rsync(session, [*base_args(session), f"{LOGIN}:{source}/", f"{target}/"],
                          f"pull {source} to {target}")
    else:
        if target.is_dir():
            target = target / posixpath.basename(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        moved = _single_rel(run_rsync(session, [*base_args(session), f"{LOGIN}:{source}", str(target)],
                                      f"pull {source} to {target}"))
    transfer = Transfer("pull", "down", session.name, source, str(target), kind, moved.files, moved.deleted)
    if sha256 if sha256 is not None else kind == "file":
        transfer.checksum = check_pull(session, source, target, None)
    transfer.seconds = round(time.monotonic() - start, 3)
    return transfer


def refuse_sync_options(back: bool, delete: bool, protect: Sequence[str]) -> None:
    """Raise :class:`SchuColabError` for ``--back`` with ``--delete`` or ``--protect`` (on every route)."""
    if back and delete:
        raise SchuColabError("--delete works only towards the VM; --back never deletes here",
                             "schu-colab sync NAME LOCAL_DIR REMOTE_DIR --back")
    if back and protect:
        raise SchuColabError("--protect guards files on the VM; --back writes only here (use --exclude)",
                             "schu-colab sync NAME LOCAL_DIR REMOTE_DIR --back --exclude PATTERN")


def sync(session: Session, local_dir: str | Path, remote_dir: str, delete: bool = False,
         protect: Sequence[str] = (), exclude: Sequence[str] = (), back: bool = False,
         sha256: bool = False) -> Transfer:
    """Make the VM folder ``remote_dir`` match the local folder ``local_dir`` (``back``: the other way).

    ``delete`` also removes there what is gone here. ``protect`` patterns (rsync patterns, e.g.
    ``keep/**``) are never deleted or overwritten on the VM; ``exclude`` patterns are not sent and
    not deleted. ``back`` copies the VM folder here with ``--update`` (a newer file here is kept) and
    deletes nothing here; it takes neither ``delete`` nor ``protect``. ``sha256`` compares the files
    moved by SHA-256 afterwards.
    """
    refuse_sync_options(back, delete, protect)
    local = Path(local_dir).expanduser().absolute()
    remote = remote_path(remote_dir).rstrip("/") or "/"
    if not back and not local.is_dir():
        raise SchuColabError(f"{local} is not a folder", "schu-colab push NAME LOCAL [REMOTE]")
    start = time.monotonic()
    if back:
        if remote_kind(session, remote) != "folder":
            raise SchuColabError(f"{remote} is not a folder on {session.name}",
                                 f"schu-colab run {session.name} -- ls -la {shlex.quote(posixpath.dirname(remote))}")
        local.mkdir(parents=True, exist_ok=True)
    args = sync_args(session, str(local), remote, delete, protect, exclude, back)
    moved = run_rsync(session, args, f"sync {remote} to {local}" if back else f"sync {local} to {remote}")
    source, target = (remote, str(local)) if back else (str(local), remote)
    transfer = Transfer("sync", "down" if back else "up", session.name, source, target, "folder", moved.files,
                        moved.deleted)
    if sha256:
        rels = sorted(moved.files)
        transfer.checksum = (check_pull(session, remote, local, rels) if back
                             else check_push(session, local, remote, rels))
    transfer.seconds = round(time.monotonic() - start, 3)
    return transfer


# -- commands ---------------------------------------------------------------------------------------

def render(result: dict[str, Any]) -> str:
    """One line: what moved, how fast, and the SHA-256 result."""
    verb = {"push": "pushed", "pull": "pulled", "sync": "synced"}[result["command"]]
    vm = f"{result['session']}:"
    source, target = (result["source"], vm + result["target"]) if result["direction"] == "up" else \
        (vm + result["source"], result["target"])
    line = (f"{verb} {result['files']} file(s), {result['bytes'] / 1e6:.1f} MB in {result['seconds']:.1f} s "
            f"({result['mb_per_s']:.2f} MB/s): {source} -> {target}"
            + (" (kernel route)" if result.get("route") == "kernel" else ""))
    if result["deleted"]:
        line += f"; deleted {len(result['deleted'])}: {', '.join(result['deleted'][:5])}"
    if result.get("vanished"):
        line += (f"; vanished during the copy (skipped) {len(result['vanished'])}: "
                 f"{', '.join(result['vanished'][:5])}")
    check = result["sha256"]
    if check is not None:
        line += (f"\nsha256 ok ({check['checked']} file(s), {check['seconds']:.1f} s)" if check["ok"] else
                 f"\nsha256 MISMATCH in {len(check['mismatched'])} of {check['checked']}: "
                 f"{', '.join(check['mismatched'][:10])}")
    return line


def _route(args: argparse.Namespace) -> tuple[Any, Any]:
    """The session over the chosen route and the module that copies over it: this one (rsync over SSH) or
    :mod:`schu_colab.kernel_files`."""
    from schu_colab import kernel_files  # it imports this module
    from schu_colab.routes import open_session  # routes imports ssh, which imports this module
    session = open_session(args.name, args.route)
    return session, kernel_files if session.route == "kernel" else sys.modules[__name__]


def _run_push(args: argparse.Namespace) -> dict[str, Any]:
    session, way = _route(args)
    return way.push(session, args.local, args.remote, args.sha256).as_dict()


def _run_pull(args: argparse.Namespace) -> dict[str, Any]:
    session, way = _route(args)
    return way.pull(session, args.remote, args.local, args.sha256).as_dict()


def _run_sync(args: argparse.Namespace) -> dict[str, Any]:
    session, way = _route(args)
    return way.sync(session, args.local_dir, args.remote_dir, args.delete, args.protect, args.exclude, args.back,
                    args.sha256).as_dict()


_SHA_HELP = "compare every file by SHA-256 after the copy (default: on for a file, off for a folder); a mismatch exits 1"


_KERNEL_HELP = (" When Colab refuses SSH with HTTP 403 (or with --route kernel), the copy goes through colab exec, "
                "colab upload and colab download instead (the kernel route, said on stderr; --json: route): files are "
                "compared by SHA-256 computed on both computers, and the new and changed ones travel in one "
                "gzip-compressed tar archive in parts of 32 MiB, checked by SHA-256 and unpacked by a detached "
                "command; no archive is left on either computer.")


def add_parser(subparsers: argparse._SubParsersAction, parent: argparse.ArgumentParser) -> None:
    """Register ``schu-colab push``, ``pull`` and ``sync``."""
    from schu_colab.routes import add_route_option  # routes imports ssh, which imports this module
    push_parser = subparsers.add_parser(
        "push", parents=[parent], help="copy a local file or folder to a session (rsync over SSH, or colab upload)",
        description="Copy LOCAL (a file or a folder) to REMOTE on the session NAME (default /content/<basename>; "
                    "a relative REMOTE is under /content). A folder's contents land in REMOTE; a file lands at "
                    "REMOTE, or inside it when REMOTE is a folder. Unchanged files are not sent again." + _KERNEL_HELP)
    push_parser.add_argument("name", metavar="NAME")
    add_route_option(push_parser)
    push_parser.add_argument("local", metavar="LOCAL")
    push_parser.add_argument("remote", metavar="REMOTE", nargs="?")
    push_parser.add_argument("--sha256", action=argparse.BooleanOptionalAction, default=None, help=_SHA_HELP)
    push_parser.set_defaults(handler=_run_push, render=render)
    pull_parser = subparsers.add_parser(
        "pull", parents=[parent], help="copy a file or folder from a session here (rsync over SSH, or colab download)",
        description="Copy REMOTE (a file or a folder on the session NAME; relative to /content) to LOCAL "
                    "(default ./<basename>). A folder's contents land in LOCAL; a file lands at LOCAL, or inside "
                    "it when LOCAL is a folder." + _KERNEL_HELP + " There a symlink that points outside REMOTE is "
                    "refused and nothing is unpacked.")
    pull_parser.add_argument("name", metavar="NAME")
    add_route_option(pull_parser)
    pull_parser.add_argument("remote", metavar="REMOTE")
    pull_parser.add_argument("local", metavar="LOCAL", nargs="?")
    pull_parser.add_argument("--sha256", action=argparse.BooleanOptionalAction, default=None, help=_SHA_HELP)
    pull_parser.set_defaults(handler=_run_pull, render=render)
    sync_parser = subparsers.add_parser(
        "sync", parents=[parent], help="make a folder on a session match a local folder (or back)",
        description="Make REMOTE_DIR on the session NAME match LOCAL_DIR: new and changed files are sent; "
                    "nothing is deleted there unless --delete. --protect PATTERN files are never deleted or "
                    "overwritten there. --back copies REMOTE_DIR here instead, keeping newer local files. "
                    "Patterns are rsync patterns ('keep/**', '*.ckpt', '/top-only')." + _KERNEL_HELP +
                    " There patterns with escapes (\\) or character classes ([[:digit:]]) are refused.")
    sync_parser.add_argument("name", metavar="NAME")
    add_route_option(sync_parser)
    sync_parser.add_argument("local_dir", metavar="LOCAL_DIR")
    sync_parser.add_argument("remote_dir", metavar="REMOTE_DIR")
    sync_parser.add_argument("--delete", action="store_true", help="delete there what is gone here")
    sync_parser.add_argument("--protect", action="append", default=[], metavar="PATTERN",
                             help="never delete or overwrite these paths on the VM (repeatable)")
    sync_parser.add_argument("--exclude", action="append", default=[], metavar="PATTERN",
                             help="neither send nor delete these paths (repeatable)")
    sync_parser.add_argument("--back", action="store_true",
                             help="copy REMOTE_DIR to LOCAL_DIR instead (--update: newer local files are kept)")
    sync_parser.add_argument("--sha256", action="store_true", help="compare the files moved by SHA-256 afterwards; a mismatch exits 1")
    sync_parser.set_defaults(handler=_run_sync, render=render)


__all__ = ["Checksum", "Transfer", "pull", "push", "sync"]
