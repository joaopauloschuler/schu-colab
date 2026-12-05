"""``push``, ``pull`` and ``sync`` over the kernel route: ``colab exec``, ``colab upload`` and ``colab download``
(:mod:`schu_colab.kernel`), for the days when Colab refuses SSH (:mod:`schu_colab.routes` chooses the route).

Each transfer, either way:

1. One cell on the VM (:func:`survey`; one more, once per VM and schu-colab version, writes :func:`vm_script`)
   resolves the VM path and writes its manifest (:func:`schu_colab.packing.manifest`) to a file of this transfer in
   :data:`XFER_DIR` and to the cache of that path in :data:`MANIFESTS_DIR` on the VM, reusing the SHA-256 of a file
   whose size and modification time did not change since the last manifest of that path; it answers what the path
   is and the free bytes there and in :data:`XFER_DIR`. ``colab download`` brings the manifest here. Nothing is
   compared with a record kept on the local computer, so a VM that changed, or a new session, is seen as it is.
2. The local computer makes its own manifest and compares the two (:func:`plan`): a path is sent when the other side
   lacks it or has another kind, SHA-256, symlink target or owner execute bit. A folder on one side where the other
   side has a file or a symlink is an error, and nothing is sent.
3. The paths to send go into one gzip-compressed tar archive, cut into parts of :data:`PART_BYTES` with a SHA-256
   each, in a temporary folder on the computer that packs.

   - To the VM: the local computer uploads each part as soon as it is written and deletes it (it never holds more
     than one part), then the plan (part hashes, paths to delete, files to check); a detached command on the VM
     (:func:`schu_colab.kernel.start_detached`, read by :func:`schu_colab.kernel.follow`) checks every part,
     unpacks, deletes, compares SHA-256, and deletes the parts and the plan, also when it fails.
   - From the VM: a detached command on the VM packs the parts into :data:`XFER_DIR`; the local computer downloads
     each part, checks its SHA-256, has a cell delete the parts on the VM, and unpacks after every member passed
     :func:`schu_colab.packing.refusal` (no symlink that points outside the destination).

   The temporary folder on the local computer goes at the end, also on failure. The transfer's files on the VM
   (manifest, parts, plan) go with its pack or unpack command, or by a cell when the transfer fails before it or
   after the pack ended. What a transfer that was cut off left (a local side killed, or stopped while the detached
   command started; a pack still running after its time limit or a Ctrl-C) waits for the next survey cell, which
   deletes the files in :data:`XFER_DIR` older than :data:`KEEP_SECONDS`, and the manifests of transfers that
   copied nothing older than :data:`OUTPUT_KEEP_SECONDS`.

A source path that vanishes while it is listed or packed is skipped and reported in ``Transfer.vanished``; any other
failed read or write names its path and ends the transfer (on the VM: an answer :func:`_answer` turns into the
error; here: :func:`_local`).

How this differs from rsync over SSH: the docstrings of :func:`push`, :func:`pull` and :func:`sync` say what is
their own; for all three (``AGENTS.md`` repeats what a caller acts on):

- The VM side reuses the SHA-256 of a file whose size and modification time did not change since its last
  survey, as rsync's quick check does: a VM file changed with the same size and time is not seen, unless
  ``--sha256`` on ``push`` or ``pull`` hashes every VM file again (``sync`` always reuses). The local side always
  hashes every file.
- A source path that vanishes while it is listed or packed is skipped and listed in ``vanished`` (text and
  ``--json``) and the command succeeds (rsync: "file has vanished", exit 24, which the SSH route reports as an
  error). A source path that cannot be read ends the command with an error that names it; nothing is unpacked
  (rsync copies the rest and exits 23).
- A member whose folder is a symlink of the same archive is refused on both computers (a folder replaced by a
  symlink while the source was packed): run the command again.
- Files and symlinks are written as ``.schu-colab-tmp-*`` in their folder and renamed (rsync: ``.NAME.XXXXXX``);
  one left by a killed unpack is deleted by the next unpack into that folder after 1 h, and no manifest lists it.
"""

from __future__ import annotations

import base64
import functools
import hashlib
import json
import os
import posixpath
import secrets
import shlex
import shutil
import tempfile
import time
import zlib
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from schu_colab import files, kernel, packing
from schu_colab.errors import GONE, SchuColabError, from_os_error
from schu_colab.files import Checksum, Transfer
from schu_colab.kernel import KernelSession
from schu_colab.process import last_line, redact
from schu_colab.ssh import Result

#: Where a transfer's parts and plan wait on the VM (``ID.part-NNNN``, ``ID.plan.json.gz``).
XFER_DIR = "/content/.schu-colab/xfer"
#: Where the VM keeps the last manifest of each path it surveyed (its SHA-256 cache).
MANIFESTS_DIR = "/content/.schu-colab/manifests"
#: Where the VM keeps its copy of :mod:`schu_colab.packing` (:func:`vm_script`).
BIN_DIR = "/content/.schu-colab/bin"
#: The exit code of a survey line that found no :func:`vm_script` on the VM.
NOT_INSTALLED = 79
#: The size of one part of an archive, one ``colab upload``/``colab download`` call each (the colab CLI holds the
#: part base64-encoded in memory, about 4 times its size).
PART_BYTES = 32 * 1024 * 1024
#: A survey cell deletes the files in :data:`XFER_DIR` older than this.
KEEP_SECONDS = 24 * 3600
#: A survey cell deletes the manifests in :data:`XFER_DIR` older than this (those of transfers that copied nothing:
#: the others go with their pack or unpack command).
OUTPUT_KEEP_SECONDS = 3600
#: The time limit of the survey cell (a first survey of a large folder hashes every file).
SURVEY_SECONDS = 1800.0
#: The time limit of the detached pack and unpack commands on the VM.
PACK_SECONDS = 4 * 3600.0
#: The free bytes a transfer leaves on either disk, over what it writes.
DISK_MARGIN = 64 * 1024 * 1024
#: The bytes an archive may take per member beyond its contents (tar and PAX headers, padding).
MEMBER_OVERHEAD = 2048

Manifest = dict[str, list[Any]]


# -- the VM side --------------------------------------------------------------------------------------

@functools.lru_cache(maxsize=1)
def _source() -> bytes:
    return Path(packing.__file__).read_bytes()


def vm_script() -> str:
    """Where :mod:`schu_colab.packing` lives on the VM: in :data:`BIN_DIR`, named by the SHA-256 of its source, so a
    new schu-colab version installs its own copy."""
    return f"{BIN_DIR}/packing-{hashlib.sha256(_source()).hexdigest()[:12]}.py"


def install_line() -> str:
    """The shell line that writes :func:`vm_script` on the VM (its source compressed in the line: every cell's code
    also lands in the colab CLI's history file on the local computer, so it is sent only when missing)."""
    packed = base64.b64encode(zlib.compress(_source(), 9)).decode("ascii")
    code = ("import base64,os,zlib\n"
            f"p={vm_script()!r}\n"
            "os.makedirs(os.path.dirname(p),exist_ok=True)\n"
            f"open(p+'.tmp','wb').write(zlib.decompress(base64.b64decode('{packed}')))\n"
            "os.replace(p+'.tmp',p)\n")
    return shlex.join(["python3", "-c", code])


def vm_line(verb: str, spec: dict[str, Any]) -> str:
    """The shell line that runs the :mod:`schu_colab.packing` verb ``verb`` with ``spec`` on the VM."""
    return shlex.join(["python3", vm_script(), verb, json.dumps(spec)])


def _answer(name: str, what: str, result: Result) -> dict[str, Any]:
    for line in result.stdout.splitlines():
        head, _, body = line.partition(" ")
        if head == packing.MARK:
            found: dict[str, Any] = json.loads(body)
            if "failed" in found:
                where = found["failed"]
                raise SchuColabError(f"{what} on {name} failed at {where or '?'}: {found['reason']}",
                                     f"schu-colab run {name} --route kernel -- "
                                     + (f"ls -la {shlex.quote(where)}" if where else "df -h /content"))
            return found
    reason = last_line(result.stderr) or last_line(result.stdout) or "no output"
    raise SchuColabError(f"{what} on {name} failed (exit {result.exit}): {reason}", f"schu-colab doctor {name}")


@dataclass
class Side:
    """What a survey found on the VM: the ``kind`` of ``path`` (``folder``, ``file``, ``none``, ``other``), the free
    bytes there (measured at ``free_at``) and in :data:`XFER_DIR` (``xfer_free``; ``same_disk``: one disk), its
    manifest and the paths that vanished while it was made."""

    kind: str
    path: str
    free: int
    entries: Manifest
    xfer_free: int = 0
    same_disk: bool = True
    free_at: str = "/content"
    vanished: list[str] = field(default_factory=list)


def survey(session: KernelSession, path: str, work: Path, transfer: str, patterns: Sequence[str] = (),
           inside: str | None = None, fresh: bool | None = None) -> Side:
    """Survey ``path`` on the VM (into it as ``inside`` when it ends in ``/`` or is a folder) with one cell, and
    download its manifest into ``work``. ``fresh`` hashes every file again (None: only a single file). The manifest
    stays on the VM as ``XFER_DIR/TRANSFER.manifest.json.gz`` until the transfer's files there go."""
    key = hashlib.sha256(f"{path}\n{inside or ''}".encode("utf-8")).hexdigest()[:16]
    out = f"{XFER_DIR}/{transfer}.manifest.json.gz"
    spec = {"path": path, "inside": inside, "patterns": list(patterns), "fresh": fresh, "out": out,
            "cache": f"{MANIFESTS_DIR}/{key}.json.gz", "xfer": XFER_DIR, "keep": KEEP_SECONDS,
            "outputs_keep": OUTPUT_KEEP_SECONDS}
    line = f"[ -f {shlex.quote(vm_script())} ] || exit {NOT_INSTALLED}; {vm_line('survey', spec)}"
    result = session.run(line, timeout=SURVEY_SECONDS, repeatable=True)
    if result.exit == NOT_INSTALLED and not result.stdout:
        installed = session.run(install_line(), timeout=kernel.SNIPPET_SECONDS, repeatable=True)
        if not installed.ok:
            raise SchuColabError(f"cannot write {vm_script()} on {session.name} (exit {installed.exit}): "
                                 f"{last_line(installed.stderr)}", f"schu-colab doctor {session.name}")
        result = session.run(line, timeout=SURVEY_SECONDS, repeatable=True)
    found = _answer(session.name, f"looking at {path}", result)
    entries: Manifest = {}
    if found["kind"] in ("folder", "file"):
        local = work / "manifest.json.gz"
        kernel.copy_file(session.name, "download", out, str(local), say=session.say, sleep=session.sleep)
        with _local("cannot read on the local computer: "):
            entries = packing.read_json(str(local))
            local.unlink()
    return Side(found["kind"], found["path"], int(found["free"]), entries, int(found["xfer_free"]),
                bool(found["same_disk"]), found["free_at"], list(found["vanished"]))


def _upload(session: KernelSession, path: str) -> None:
    kernel.copy_file(session.name, "upload", path, f"{XFER_DIR}/{os.path.basename(path)}", say=session.say,
                     sleep=session.sleep)
    os.remove(path)


def _remove_on_vm(session: KernelSession, transfer: str) -> None:
    """Delete the transfer's files in :data:`XFER_DIR` on the VM; a failure is said, not raised."""
    try:
        kernel.run_snippet(session.name, f"rm -f {XFER_DIR}/{transfer}.*", say=session.say, sleep=session.sleep)
    except SchuColabError as error:
        session.say(f"could not delete {XFER_DIR}/{transfer}.* on {session.name} ({error.message}); the next "
                    "push, pull or sync over the kernel route deletes it after 24 h")


@contextmanager
def _leftovers(session: KernelSession, transfer: str) -> Iterator[list[bool]]:
    """Delete the transfer's files on the VM (its manifest) when the block fails before it set ``handed[0]``
    (the pack or unpack step, which deletes them itself); not after Ctrl-C, nor for a session that is gone."""
    handed = [False]
    try:
        yield handed
    except SchuColabError as error:
        if not handed[0] and error.kind != GONE:
            _remove_on_vm(session, transfer)
        raise


# -- comparing ----------------------------------------------------------------------------------------

def same(one: list[Any], other: list[Any]) -> bool:
    """Whether two manifest entries need no copy: same kind, and same symlink target or same SHA-256 and owner
    execute bit."""
    if one[0] != other[0]:
        return False
    if one[0] == "link":
        return bool(one[1] == other[1])
    return one[0] == "dir" or (one[1] == other[1] and one[4] == other[4])


def plan(source: Manifest, dest: Manifest, update: bool = False) -> tuple[list[str], list[str]]:
    """The paths of ``source`` to copy onto ``dest`` (sorted, so a folder comes before its contents) and the paths
    that are a folder on one side and not on the other. ``update`` keeps a ``dest`` file whose modification time is
    later (rsync's ``--update``)."""
    send, conflicts = [], []
    for rel in sorted(source):
        have, old = source[rel], dest.get(rel)
        if old is None:
            send.append(rel)
        elif (have[0] == "dir") != (old[0] == "dir"):
            conflicts.append(rel)
        elif not same(have, old) and not (update and have[0] == old[0] == "file" and old[3] > have[3]):
            send.append(rel)
    return send, conflicts


def _size(item: list[Any]) -> int:
    return int(item[2]) if item[0] == "file" else len(str(item[1]).encode("utf-8"))


def _estimate(count: int, size: int) -> int:
    """The most bytes an archive of ``count`` members holding ``size`` bytes takes (gzip can grow random data)."""
    return size + size // 100 + MEMBER_OVERHEAD * (count + 2)


def _mb(size: int) -> str:
    return f"{size / 1e6:.1f}"


def _conflict(name: str, conflicts: Sequence[str], where: str, look: str) -> SchuColabError:
    shown = ", ".join(conflicts[:10]) + (f" and {len(conflicts) - 10} more" if len(conflicts) > 10 else "")
    return SchuColabError(f"{len(conflicts)} path(s) are a folder on one side and a file or symlink on the other "
                          f"(under {where}): {shown}. Nothing was copied; move or delete them first, then run the "
                          "command again", look)


def _local_room(folder: Path, need: int, what: str) -> None:
    free = shutil.disk_usage(folder).free
    if free < need + DISK_MARGIN:
        raise SchuColabError(f"{what} needs {_mb(need)} MB on the local disk at {folder}, plus {_mb(DISK_MARGIN)} MB "
                             f"to spare; {_mb(free)} MB are free there", f"df -h {shlex.quote(str(folder))}")


def _vm_room(session: KernelSession, side: Side, parts: int, written: int, what: str) -> None:
    """Refuse when the VM lacks room for ``parts`` bytes of archive in :data:`XFER_DIR` and ``written`` bytes of
    files at ``side.path`` (both on one disk when ``side.same_disk``)."""
    if side.same_disk:
        checks = [(side.path, side.free_at, parts + written, min(side.free, side.xfer_free))]
    else:
        checks = [(XFER_DIR, XFER_DIR, parts, side.xfer_free), (side.path, side.free_at, written, side.free)]
    for where, measured, need, free in checks:
        if need and free < need + DISK_MARGIN:
            raise SchuColabError(f"{what} needs {_mb(need)} MB on the disk of {session.name} at {where}, plus "
                                 f"{_mb(DISK_MARGIN)} MB to spare; {_mb(free)} MB are free there",
                                 f"schu-colab run {session.name} --route kernel -- df -h {shlex.quote(measured)}")


@contextmanager
def _local(doing: str) -> Iterator[None]:
    """Turn an ``OSError`` of a read or write on the local computer into a :class:`SchuColabError` that names the
    path (``doing`` starts the message)."""
    try:
        yield
    except OSError as error:
        raise from_os_error(error, doing) from error


@contextmanager
def _workspace() -> Iterator[Path]:
    with _local("cannot make a temporary folder on the local computer: "):
        holder = tempfile.TemporaryDirectory(prefix="schu-colab-xfer-")
    with holder as folder:
        yield Path(folder)


# -- to the VM ----------------------------------------------------------------------------------------

def _unpack_on_vm(session: KernelSession, transfer: str, work: Path, base: str, members: Sequence[tuple[str, str]],
                  dest: str, deletions: Sequence[str], check: dict[str, str]
                  ) -> tuple[dict[str, Any], float, list[str]]:
    """Pack ``members`` (``(REL, ARCNAME)`` under ``base``) here part by part, upload them and the plan, and run the
    unpack on the VM; its answer, the seconds it took and the RELs that vanished here before they were packed."""
    started = False
    try:
        packed: dict[str, Any] = {"parts": [], "sha256": "", "bytes": 0, "vanished": []}
        if members:
            writer = packing.PartWriter(str(work), f"{transfer}.part-", PART_BYTES,
                                        done=lambda path: _upload(session, path))
            with _local("cannot read on the local computer: "):
                packed = packing.pack(base, members, writer)
        gone = {arcname for rel, arcname in members if rel in packed["vanished"]}
        plan_path = work / f"{transfer}.plan.json.gz"
        with _local("cannot write on the local computer: "):
            packing.write_json(str(plan_path), {"parts": packed["parts"], "sha256": packed["sha256"],
                                                "delete": list(deletions),
                                                "check": {arc: sha for arc, sha in check.items() if arc not in gone}})
        _upload(session, str(plan_path))
        started = True
        begin = time.monotonic()
        result = session.run(vm_line("unpack", {"dest": dest, "xfer": XFER_DIR, "id": transfer}),
                             timeout=PACK_SECONDS)
    except BaseException:
        if not started:
            _remove_on_vm(session, transfer)
        raise
    answer = _answer(session.name, f"unpacking into {dest}", result)
    if "error" in answer:
        raise SchuColabError(f"the archive reached {session.name} damaged ({answer['error']}); nothing was unpacked "
                             "and its parts are deleted there", "run the same command again")
    if "refused" in answer:
        raise SchuColabError(f"{session.name} refused to unpack into {dest}: {'; '.join(answer['refused'][:10])}. "
                             "Nothing was unpacked", f"schu-colab run {session.name} --route kernel -- ls -la "
                             f"{shlex.quote(dest)}")
    return answer, time.monotonic() - begin, list(packed["vanished"])


def _send(session: KernelSession, command: str, source: Path, target: str, patterns: Sequence[str] = (),
          delete: bool = False, check: str | None = None) -> Transfer:
    """Copy the local file or folder ``source`` to ``target`` on the VM (see the module docstring). ``check``:
    ``all`` compares every local file by SHA-256 afterwards, ``moved`` only the files copied, None none."""
    start = time.monotonic()
    session.prepare()
    folder = source.is_dir()
    name = session.name
    xfer_id = secrets.token_hex(6)
    vanished: list[str] = []
    with _workspace() as work:
        _local_room(work, PART_BYTES, f"{command} over the kernel route (one part of the archive at a time)")
        with _leftovers(session, xfer_id) as handed:
            if folder:
                target = target.rstrip("/") or "/"
                there = survey(session, target, work, xfer_id, patterns, fresh=check == "all")
                if there.kind not in ("folder", "none"):
                    raise SchuColabError(f"{target} on {name} is a {there.kind}, not a folder",
                                         f"schu-colab run {name} --route kernel -- ls -la {shlex.quote(target)}")
                with _local("cannot read on the local computer: "):
                    here = packing.manifest(str(source), patterns, vanished=vanished)
                dest = target
            else:
                there = survey(session, target, work, xfer_id, inside=source.name, fresh=check == "all")
                target = there.path
                if there.kind == "folder":
                    raise _conflict(name, [files.SINGLE], f"{target} on {name}",
                                    f"schu-colab run {name} --route kernel -- ls -la {shlex.quote(target)}")
                with _local("cannot read on the local computer: "):
                    here = packing.manifest(str(source), vanished=vanished)
                dest = posixpath.dirname(target) or "/"
            send, conflicts = plan(here, there.entries)
            if conflicts:
                raise _conflict(name, conflicts, f"{target} on {name}",
                                f"schu-colab run {name} --route kernel -- ls -la {shlex.quote(target)}")

            def arc(rel: str) -> str:
                return rel if folder else posixpath.basename(target)

            moved = {rel: _size(here[rel]) for rel in send if here[rel][0] != "dir"}
            size = sum(moved.values())
            _vm_room(session, there, _estimate(len(send), size), size, command)
            deletions = sorted(rel for rel in there.entries
                               if rel not in here and rel not in vanished) if delete else []
            expected = [rel for rel, item in sorted(here.items()) if item[0] == "file" and
                        (check == "all" or (check == "moved" and rel in moved))]
            verify = {arc(rel): here[rel][1] for rel in expected if rel in moved}
            deleted: list[str] = []
            wrong: list[str] = []
            hashing = 0.0
            if send or deletions:
                handed[0] = True
                answer, hashing, gone = _unpack_on_vm(session, xfer_id, work, str(source),
                                                      [(rel, arc(rel)) for rel in send], dest, deletions, verify)
                vanished += gone
                for rel in gone:
                    moved.pop(rel, None)
                expected = [rel for rel in expected if rel not in gone]
                deleted = answer["deleted"]
                back = {arc(rel): rel for rel in moved}
                wrong = sorted(back.get(found, found) for found in answer["mismatched"])
    transfer = Transfer(command, "up", name, str(source), target, "folder" if folder else "file", moved,
                             deleted, route="kernel", vanished=sorted(vanished))
    if check:
        transfer.checksum = Checksum(len(expected), wrong, round(hashing, 3))
    transfer.seconds = round(time.monotonic() - start, 3)
    return transfer


# -- from the VM --------------------------------------------------------------------------------------

def _download(session: KernelSession, transfer: str, work: Path, base: str, members: Sequence[tuple[str, str]]
              ) -> tuple[list[str], list[str]]:
    """Pack ``members`` on the VM with a detached command, download the parts into ``work`` and check them; the
    paths of the parts here and the RELs that vanished on the VM before they were packed. The transfer's files on
    the VM are deleted at the end, also on failure, unless the pack is still running there."""
    plan_path = work / f"{transfer}.plan.json.gz"
    with _local("cannot write on the local computer: "):
        packing.write_json(str(plan_path), {"members": [list(member) for member in members]})
    running = False
    try:
        _upload(session, str(plan_path))
        result = session.run(vm_line("pack", {"base": base, "xfer": XFER_DIR, "id": transfer,
                                              "part_bytes": PART_BYTES}), timeout=PACK_SECONDS)
        if result.exit == 124:
            running = True
            raise SchuColabError(f"packing {base} on {session.name} did not end in {PACK_SECONDS:g} s; its parts "
                                 f"{XFER_DIR}/{transfer}.* stay there until it ends ({redact(result.stderr.strip())})",
                                 f"schu-colab run {session.name} --route kernel -- ls -la {XFER_DIR}")
        packed = _answer(session.name, f"packing {base}", result)
        paths = []
        for part, _, _ in packed["parts"]:
            local = work / part
            kernel.copy_file(session.name, "download", f"{XFER_DIR}/{part}", str(local), say=session.say,
                             sleep=session.sleep)
            paths.append(str(local))
    finally:
        if not running:
            _remove_on_vm(session, transfer)
    with _local("cannot read on the local computer: "):
        problem = packing.check_parts(str(work), packed["parts"], packed["sha256"])
    if problem:
        raise SchuColabError(f"the archive from {session.name} arrived damaged ({problem}); nothing was unpacked",
                             "run the same command again")
    return paths, list(packed["vanished"])


def _fetch(session: KernelSession, command: str, source: str, local: str | Path | None,
           patterns: Sequence[str] = (), update: bool = False, sha256: bool | None = None, folder_only: bool = False
           ) -> Transfer:
    """Copy the VM file or folder ``source`` to ``local`` here (see the module docstring). ``sha256``: True
    compares every file by SHA-256 afterwards (``sync``: the files copied), None does so for a single file."""
    start = time.monotonic()
    session.prepare()
    name = session.name
    look = f"schu-colab run {name} --route kernel -- ls -la {shlex.quote(posixpath.dirname(source) or '/')}"
    xfer_id = secrets.token_hex(6)
    with _workspace() as work, _leftovers(session, xfer_id) as handed:
        there = survey(session, source, work, xfer_id, patterns, fresh=False if folder_only else sha256)
        if there.kind == "none":
            raise SchuColabError(f"{source} does not exist on {name}", look)
        if there.kind == "other" or (folder_only and there.kind != "folder"):
            raise SchuColabError(f"{source} is not a {'folder' if folder_only else 'file or folder'} on {name}", look)
        folder = there.kind == "folder"
        vanished = list(there.vanished)
        check = ("moved" if sha256 else None) if folder_only else \
            ("all" if (sha256 if sha256 is not None else not folder) else None)
        target = Path(local if local is not None else posixpath.basename(source)).expanduser().absolute()
        with _local("on the local computer: "):
            if folder:
                if target.exists() and not target.is_dir():
                    raise SchuColabError(f"{target} is a file here, not a folder", f"ls -la {shlex.quote(str(target))}")
                target.mkdir(parents=True, exist_ok=True)
                here = packing.manifest(str(target), patterns)
                dest = target
            else:
                if target.is_dir():
                    target = target / posixpath.basename(source)
                found = packing.entry(str(target), target.lstat()) if os.path.lexists(target) else None
                here = {files.SINGLE: found} if found else {}
                dest = target.parent
                dest.mkdir(parents=True, exist_ok=True)
        send, conflicts = plan(there.entries, here, update)
        if conflicts:
            raise _conflict(name, conflicts, str(target), f"ls -la {shlex.quote(str(target))}")

        def arc(rel: str) -> str:
            return rel if folder else target.name

        moved = {rel: _size(there.entries[rel]) for rel in send if there.entries[rel][0] != "dir"}
        size = sum(moved.values())
        expected = [rel for rel, item in sorted(there.entries.items()) if item[0] == "file" and
                    (check == "all" or (check == "moved" and rel in moved))]
        if send:
            estimate = _estimate(len(send), size)
            _vm_room(session, there, estimate, 0, command)
            if dest.stat().st_dev == work.stat().st_dev:
                _local_room(work, estimate + size, f"{command} (the archive and the files it holds)")
            else:
                _local_room(work, estimate, f"{command} (the archive)")
                _local_room(dest, size, f"{command} (the files)")
            handed[0] = True
            paths, gone = _download(session, xfer_id, work, there.path, [(rel, arc(rel)) for rel in send])
            vanished += gone
            for rel in gone:
                moved.pop(rel, None)
            expected = [rel for rel in expected if rel not in gone]
            with _local("cannot write on the local computer: "):
                done = packing.unpack(str(dest), paths, outside_links=False)
            if "refused" in done:
                origin = {arc(rel): rel for rel in send}
                closed = [there.path if origin[found] == files.SINGLE else posixpath.join(there.path, origin[found])
                          for found in done.get("unreadable", [])]
                look_next = (f"chmod u+rX {' '.join(shlex.quote(path) for path in closed)}" if closed
                             else f"find {shlex.quote(there.path)} -type l -ls")
                raise SchuColabError(f"refused to unpack from {name} into {dest}: {'; '.join(done['refused'][:10])}. "
                                     "Nothing was unpacked", f"schu-colab run {name} --route kernel -- {look_next}")
        begin = time.monotonic()
        with _local("cannot read on the local computer: "):
            wrong = packing.mismatched(str(dest), {arc(rel): there.entries[rel][1] for rel in expected})
        back = {arc(rel): rel for rel in expected}
        hashing = time.monotonic() - begin
    transfer = Transfer(command, "down", name, there.path, str(target), there.kind, moved, route="kernel",
                             vanished=sorted(vanished))
    if check:
        transfer.checksum = Checksum(len(expected), sorted(back.get(found, found) for found in wrong),
                                          round(hashing, 3))
    transfer.seconds = round(time.monotonic() - start, 3)
    return transfer


# -- the three operations -----------------------------------------------------------------------------

def push(session: KernelSession, local: str | Path, remote: str | None = None, sha256: bool | None = None
         ) -> Transfer:
    """:func:`schu_colab.files.push` over the kernel route: same paths, same defaults. Differences from rsync: a
    file is sent when its SHA-256 or owner execute bit differs (rsync: size or modification time), so a file only
    touched keeps its old time on the VM; a folder's own time is not kept; group and other write bits are kept as
    rsync keeps them. More in the module docstring."""
    source = Path(local).expanduser().absolute()
    if not source.exists():
        raise SchuColabError(f"{source} does not exist", "ls -la")
    check = "all" if (sha256 if sha256 is not None else not source.is_dir()) else None
    return _send(session, "push", source, files.remote_path(remote or source.name), check=check)


def pull(session: KernelSession, remote: str, local: str | Path | None = None, sha256: bool | None = None
         ) -> Transfer:
    """:func:`schu_colab.files.pull` over the kernel route: same paths, same defaults. Differences from rsync: a
    file is copied when its SHA-256 or owner execute bit differs; a symlink that points outside the copied folder
    (or an absolute one), also through other symlinks of the copy, and a loop of symlinks are refused with an error
    and nothing is unpacked (rsync copies them as they are). More in the module docstring."""
    return _fetch(session, "pull", files.remote_path(remote).rstrip("/") or "/", local, sha256=sha256)


def sync(session: KernelSession, local_dir: str | Path, remote_dir: str, delete: bool = False,
         protect: Sequence[str] = (), exclude: Sequence[str] = (), back: bool = False, sha256: bool = False
         ) -> Transfer:
    """:func:`schu_colab.files.sync` over the kernel route: the same options and refusals. ``protect`` and
    ``exclude`` patterns are left out of both manifests, so they are neither sent, overwritten nor deleted, as rsync
    does with them. Differences from rsync: files are compared by SHA-256 (``--back`` still keeps a local file with a
    later modification time); a pattern with an escape (``\\``) or a character class (``[[:digit:]]``) is refused,
    as :func:`schu_colab.packing.excluded` does not follow them. More in the module
    docstring."""
    files.refuse_sync_options(back, delete, protect)
    patterns = [*protect, *exclude]
    unfollowed = [pattern for pattern in patterns if not packing.faithful(pattern)]
    if unfollowed:
        raise SchuColabError(f"the kernel route does not follow the rsync pattern(s) {', '.join(unfollowed)}: escapes "
                             "(\\) and character classes ([[:digit:]]) are not matched there; write them with *, ? "
                             "and [abc] instead", "schu-colab sync --help")
    local = Path(local_dir).expanduser().absolute()
    remote = files.remote_path(remote_dir).rstrip("/") or "/"
    if back:
        return _fetch(session, "sync", remote, local, exclude, update=True, sha256=sha256, folder_only=True)
    if not local.is_dir():
        raise SchuColabError(f"{local} is not a folder", "schu-colab push NAME LOCAL [REMOTE]")
    return _send(session, "sync", local, remote, patterns, delete, "moved" if sha256 else None)


__all__ = ["pull", "push", "sync"]
