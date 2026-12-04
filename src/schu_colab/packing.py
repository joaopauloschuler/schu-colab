"""Manifests, archives in parts and their unpacking: the part of the kernel-route transfers
(:mod:`schu_colab.kernel_files`) that runs on both computers.

:mod:`schu_colab.kernel_files` imports this module on the local computer and sends its source to the VM, where
``python3 -c SOURCE VERB SPEC`` runs :func:`main`. So it uses the standard library only and imports nothing of
schu_colab.

- **Patterns** are rsync's ``--exclude`` patterns (:func:`excluded`; :func:`faithful` says when one is followed
  exactly). :mod:`schu_colab.snapshots` uses the same matcher for the command log.
- A **manifest** (:func:`manifest`) maps each path under a root (relative, ``/``-separated; ``.`` for a single file)
  to ``["dir"]``, ``["link", TARGET]`` or ``["file", SHA256, SIZE, MTIME_NS, EXECUTABLE]``. A path a pattern matches
  is left out (a folder is not entered), and so are fifos, sockets and devices, as ``rsync -rlpt`` leaves them out.
  A cache (an older manifest) gives the SHA-256 of a file whose size and modification time are unchanged.
- An **archive** (:func:`pack`) is a gzip-compressed tar of members built here (regular files, folders, symlinks;
  never hard links), cut into parts of a fixed size as it is written (:class:`PartWriter`), each with its SHA-256.
- :func:`unpack` checks every member before it writes anything (a plain relative path, no folder on the way that is
  a symlink or a file, no folder replaced by a file or the other way, and, unless allowed, no symlink that points
  outside the destination), then extracts them, replacing a file or symlink in the way.
"""

from __future__ import annotations

import glob
import gzip
import hashlib
import json
import os
import posixpath
import re
import shutil
import stat
import sys
import tarfile
import time
from collections.abc import Callable, Sequence
from functools import lru_cache
from typing import Any

#: The first word of the line :func:`main` prints its answer on.
MARK = "schu-colab-packing"
#: The gzip level of an archive (6: most of level 9's gain on text at a fraction of its time).
GZIP_LEVEL = 6
#: How often a long manifest pass on the VM saves its cache, so a repeated cell does not hash again.
SAVE_SECONDS = 60.0
#: ``tarfile`` extraction without the safety filter: :func:`unpack` makes its own checks first.
EXTRACT: dict[str, Any] = {"filter": "fully_trusted"} if hasattr(tarfile, "fully_trusted_filter") else {}

Entry = list
Manifest = dict


# -- rsync patterns -----------------------------------------------------------------------------------

def faithful(pattern: str) -> bool:
    """Whether :func:`excluded` matches ``pattern`` as rsync does (escapes and character classes such as
    ``[[:digit:]]`` are not followed)."""
    return "\\" not in pattern and "[[:" not in pattern


@lru_cache(maxsize=256)
def _rule(pattern: str) -> tuple[re.Pattern[str], bool, bool, bool]:
    """``pattern`` as (regex, directories only, anchored at the top, matched against the whole path)."""
    if pattern.endswith("/***"):
        pattern = pattern[:-4]  # the folder and everything in it: leaving the folder out does that
    dir_only = pattern.endswith("/")
    pattern = pattern.rstrip("/") or "/"
    anchored = pattern.startswith("/")
    pattern = pattern.lstrip("/")
    whole = "/" in pattern or "**" in pattern
    regex, index = "", 0
    while index < len(pattern):
        char = pattern[index]
        if pattern.startswith("**", index):
            regex, index = regex + ".*", index + 2
        elif char == "*":
            regex, index = regex + "[^/]*", index + 1
        elif char == "?":
            regex, index = regex + "[^/]", index + 1
        elif char == "[" and "]" in pattern[index + 2:]:
            end = pattern.index("]", index + 2)
            body = pattern[index + 1:end].replace("[", "\\[")
            regex, index = regex + "[" + ("^" + body[1:] if body.startswith("!") else body) + "]", end + 1
        else:
            regex, index = regex + re.escape(char), index + 1
    return re.compile(regex), dir_only, anchored, whole


def matches(pattern: str, path: str, is_dir: bool) -> bool:
    """Whether the rsync pattern ``pattern`` matches ``path`` itself (not one of its folders)."""
    regex, dir_only, anchored, whole = _rule(pattern)
    if dir_only and not is_dir:
        return False
    if anchored:
        return regex.fullmatch(path) is not None
    if not whole:
        return regex.fullmatch(path.rsplit("/", 1)[-1]) is not None
    parts = path.split("/")
    return any(regex.fullmatch("/".join(parts[start:])) for start in range(len(parts)))


def excluded(rel: str, patterns: Sequence[str]) -> bool:
    """Whether the file ``rel`` (a path relative to the folder sent) is left out by the rsync exclude ``patterns``:
    the file itself or one of its folders matches."""
    parts = rel.split("/")
    for depth in range(1, len(parts) + 1):
        path = "/".join(parts[:depth])
        if any(matches(pattern, path, depth < len(parts)) for pattern in patterns):
            return True
    return False


# -- manifests ----------------------------------------------------------------------------------------

def digest(path: str) -> str:
    """The SHA-256 of the file ``path``."""
    found = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            found.update(chunk)
    return found.hexdigest()


def entry(path: str, info: os.stat_result, old: Entry | None = None) -> Entry | None:
    """The manifest entry of ``path`` (``info`` is its ``lstat``); ``old`` gives the SHA-256 of an unchanged file.
    None for a fifo, socket or device."""
    if stat.S_ISLNK(info.st_mode):
        return ["link", os.readlink(path)]
    if stat.S_ISDIR(info.st_mode):
        return ["dir"]
    if not stat.S_ISREG(info.st_mode):
        return None
    same = old is not None and old[0] == "file" and old[2] == info.st_size and old[3] == info.st_mtime_ns
    return ["file", old[1] if same else digest(path), info.st_size, info.st_mtime_ns,
            bool(info.st_mode & stat.S_IXUSR)]


def manifest(root: str, patterns: Sequence[str] = (), cache: Manifest | None = None,
             save: Callable[[Manifest], None] | None = None, clock: Callable[[], float] = time.monotonic) -> Manifest:
    """The manifest of the folder or file ``root`` (a symlink to a folder is followed; a missing root gives ``{}``).
    ``save`` gets the manifest so far, with ``cache``, every :data:`SAVE_SECONDS`."""
    cache = cache or {}
    if not os.path.isdir(root):
        found = entry(root, os.lstat(root), cache.get(".")) if os.path.lexists(root) else None
        return {".": found} if found else {}
    out: Manifest = {}
    saved = [clock()]

    def scan(rel: str) -> None:
        with os.scandir(os.path.join(root, rel) if rel else root) as listing:
            items = sorted(listing, key=lambda item: item.name)
        for item in items:
            path = f"{rel}/{item.name}" if rel else item.name
            is_dir = item.is_dir(follow_symlinks=False)
            if any(matches(pattern, path, is_dir) for pattern in patterns):
                continue
            found = entry(item.path, item.stat(follow_symlinks=False), cache.get(path))
            if found is None:
                continue
            out[path] = found
            if is_dir:
                scan(path)
            elif save is not None and clock() - saved[0] >= SAVE_SECONDS:
                save({**cache, **out})
                saved[0] = clock()

    scan("")
    return out


def read_json(path: str) -> Any:
    """The JSON document in the gzip file ``path``."""
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: str, document: Any) -> None:
    """Write ``document`` as JSON to the gzip file ``path`` (to a temporary name first, then renamed)."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    temporary = f"{path}.{os.getpid()}.tmp"
    with gzip.open(temporary, "wt", encoding="utf-8") as handle:
        json.dump(document, handle, separators=(",", ":"))
    os.replace(temporary, path)


# -- archives in parts --------------------------------------------------------------------------------

class PartWriter:
    """A write-only file that cuts what is written into the files ``folder/prefix0000``, ``prefix0001``, ... of
    ``size`` bytes. ``parts`` lists ``[name, bytes, sha256]`` of each complete part; ``done`` (optional) gets the
    path of each part as soon as it is complete. :meth:`close` completes the last part."""

    def __init__(self, folder: str, prefix: str, size: int, done: Callable[[str], None] | None = None) -> None:
        self.folder, self.prefix, self.size, self.done = folder, prefix, size, done
        self.parts: list[list[Any]] = []
        self.whole = hashlib.sha256()
        self.total = 0
        self._handle: Any = None
        self._sha = hashlib.sha256()
        self._count = 0

    def _path(self) -> str:
        return os.path.join(self.folder, f"{self.prefix}{len(self.parts):04d}")

    def write(self, data: bytes) -> int:
        view = memoryview(data)
        while len(view):
            if self._handle is None:
                self._handle, self._sha, self._count = open(self._path(), "wb"), hashlib.sha256(), 0
            piece = view[:self.size - self._count]
            self._handle.write(piece)
            self._sha.update(piece)
            self.whole.update(piece)
            self._count += len(piece)
            self.total += len(piece)
            view = view[len(piece):]
            if self._count == self.size:
                self._finish()
        return len(data)

    def _finish(self) -> None:
        path = self._path()
        self._handle.close()
        self._handle = None
        self.parts.append([os.path.basename(path), self._count, self._sha.hexdigest()])
        if self.done is not None:
            self.done(path)

    def flush(self) -> None:
        pass

    def close(self) -> None:
        if self._handle is not None:
            self._finish()


class PartReader:
    """A read-only file over the files ``paths`` one after another."""

    def __init__(self, paths: Sequence[str]) -> None:
        self.paths = list(paths)
        self._handle: Any = None

    def read(self, size: int = -1) -> bytes:
        chunks = []
        while size != 0 and (self._handle is not None or self.paths):
            if self._handle is None:
                self._handle = open(self.paths.pop(0), "rb")
            data = self._handle.read(size)
            if not data:
                self._handle.close()
                self._handle = None
                continue
            chunks.append(data)
            if size > 0:
                size -= len(data)
        return b"".join(chunks)


def add(tar: tarfile.TarFile, path: str, arcname: str) -> None:
    """Add the file, folder or symlink ``path`` as ``arcname``, with its mode and modification time (owner root)."""
    info = os.lstat(path)
    member = tarfile.TarInfo(arcname)
    member.mtime, member.mode = info.st_mtime, stat.S_IMODE(info.st_mode)
    if stat.S_ISLNK(info.st_mode):
        member.type, member.linkname = tarfile.SYMTYPE, os.readlink(path)
        tar.addfile(member)
    elif stat.S_ISDIR(info.st_mode):
        member.type = tarfile.DIRTYPE
        tar.addfile(member)
    else:
        member.size = info.st_size
        with open(path, "rb") as handle:
            tar.addfile(member, handle)


def pack(base: str, members: Sequence[Sequence[str]], writer: PartWriter) -> dict[str, Any]:
    """Write the archive of ``members`` (``[REL, ARCNAME]``: ``base/REL``, or ``base`` itself for ``.``) into
    ``writer`` and close it; return its ``parts``, ``sha256`` and ``bytes``."""
    with tarfile.open(fileobj=writer, mode="w:gz", compresslevel=GZIP_LEVEL,
                      format=tarfile.PAX_FORMAT) as tar:
        for rel, arcname in members:
            add(tar, base if rel == "." else os.path.join(base, rel), arcname)
    writer.close()
    return {"parts": writer.parts, "sha256": writer.whole.hexdigest(), "bytes": writer.total}


def check_parts(folder: str, parts: Sequence[Sequence[Any]], whole: str) -> str | None:
    """None when every part ``[name, bytes, sha256]`` in ``folder`` and the whole archive have their SHA-256 and
    size; otherwise what differs."""
    total = hashlib.sha256()
    for name, size, sha in parts:
        path = os.path.join(folder, name)
        if not os.path.isfile(path):
            return f"part {name} is missing"
        found = hashlib.sha256()
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                found.update(chunk)
                total.update(chunk)
        if os.path.getsize(path) != size or found.hexdigest() != sha:
            return f"part {name} has {os.path.getsize(path)} bytes and SHA-256 {found.hexdigest()}, not {size} and {sha}"
    if total.hexdigest() != whole:
        return f"the archive's SHA-256 is {total.hexdigest()}, not {whole}"
    return None


def _kind(path: str) -> int | None:
    try:
        return os.lstat(path).st_mode
    except FileNotFoundError:
        return None


def refusal(dest: str, member: tarfile.TarInfo, outside_links: bool) -> str | None:
    """Why ``member`` must not be extracted into ``dest`` (None when it may)."""
    name = member.name
    parts = name.split("/")
    if name.startswith("/") or any(part in ("", ".", "..") for part in parts):
        return f"{name}: not a plain relative path"
    if not (member.isreg() or member.isdir() or member.issym()):
        return f"{name}: not a file, folder or symlink"
    if member.issym() and not outside_links:
        target = posixpath.normpath(posixpath.join(posixpath.dirname(name), member.linkname))
        if member.linkname.startswith("/") or target == ".." or target.startswith("../"):
            return f"{name}: a symlink to {member.linkname}, outside {dest}"
    path = dest
    for part in parts[:-1]:
        path = os.path.join(path, part)
        mode = _kind(path)
        if mode is not None and not stat.S_ISDIR(mode):
            return f"{name}: {path} is a {'symlink' if stat.S_ISLNK(mode) else 'file'}, not a folder"
    mode = _kind(os.path.join(dest, name))
    if mode is not None and stat.S_ISDIR(mode) != member.isdir():
        return f"{name}: a folder on one side and not on the other"
    return None


def unpack(dest: str, paths: Sequence[str], outside_links: bool) -> dict[str, Any]:
    """Extract the archive in the files ``paths`` into ``dest`` (made when missing): ``{"refused": [...]}`` and
    nothing written when a member is refused (:func:`refusal`), else ``{"extracted": [names]}``."""
    os.makedirs(dest, exist_ok=True)
    with tarfile.open(fileobj=PartReader(paths), mode="r|gz") as tar:
        refused = [reason for reason in (refusal(dest, member, outside_links) for member in tar) if reason]
    if refused:
        return {"refused": refused}
    extracted = []
    with tarfile.open(fileobj=PartReader(paths), mode="r|gz") as tar:
        for member in tar:
            target = os.path.join(dest, member.name)
            mode = _kind(target)
            if mode is not None and not stat.S_ISDIR(mode):
                os.unlink(target)  # never write through a symlink in the way
            tar.extract(member, dest, **EXTRACT)
            extracted.append(member.name)
    return {"extracted": extracted}


def delete(dest: str, rels: Sequence[str]) -> list[str]:
    """Delete ``rels`` under ``dest`` (a folder only when it is empty then, as it may hold kept files); return what
    was deleted, folders with a ``/`` after them, as rsync prints them."""
    deleted = []
    for rel in sorted(rels, reverse=True):  # a folder's contents before the folder
        path = os.path.join(dest, rel)
        mode = _kind(path)
        if mode is None:
            continue
        if stat.S_ISDIR(mode):
            try:
                os.rmdir(path)
            except OSError:
                continue
            deleted.append(rel + "/")
        else:
            os.unlink(path)
            deleted.append(rel)
    return deleted


def mismatched(dest: str, expected: dict[str, str]) -> list[str]:
    """The paths of ``expected`` (relative to ``dest``, ``.`` for ``dest`` itself) whose file is missing or whose
    SHA-256 differs."""
    wrong = []
    for rel, sha in sorted(expected.items()):
        path = dest if rel == "." else os.path.join(dest, rel)
        if not os.path.isfile(path) or os.path.islink(path) or digest(path) != sha:
            wrong.append(rel)
    return wrong


def remove_transfer(folder: str, transfer: str) -> None:
    """Delete the files ``folder/transfer.*`` (one transfer's parts and plan)."""
    for path in glob.glob(os.path.join(glob.escape(folder), glob.escape(transfer) + ".*")):
        os.remove(path)


# -- the verbs run on the VM --------------------------------------------------------------------------

def _free(path: str) -> int:
    while not os.path.exists(path):
        path = os.path.dirname(path) or "/"
    return shutil.disk_usage(path).free


def _prune(folder: str, seconds: float) -> None:
    now = time.time()
    for path in glob.glob(os.path.join(glob.escape(folder), "*")):
        try:
            if now - os.path.getmtime(path) > seconds:
                os.remove(path)
        except OSError:
            pass


def survey(spec: dict[str, Any]) -> dict[str, Any]:
    """Verb ``survey``: make ``xfer`` and delete its files older than ``keep`` seconds; resolve ``path`` (into it,
    as ``inside``, when it ends in ``/`` or is a folder); write its manifest (with ``patterns``) to ``out``, reusing
    the one there unless ``fresh`` (None: fresh for a single file). Answers ``kind`` (``folder``, ``file``, ``none``,
    ``other``), ``path``, ``free`` bytes there and the manifest's ``count`` and ``bytes``."""
    os.makedirs(spec["xfer"], exist_ok=True)
    _prune(spec["xfer"], spec["keep"])
    path = spec["path"]
    if spec.get("inside") and (path.endswith("/") or os.path.isdir(path)):
        path = posixpath.join(path, spec["inside"])
    path = path.rstrip("/") or "/"
    kind = ("folder" if os.path.isdir(path) else "file" if os.path.isfile(path) or os.path.islink(path)
            else "none" if not os.path.lexists(path) else "other")
    fresh = spec["fresh"] if spec.get("fresh") is not None else kind == "file"
    out = spec["out"]
    cache = {}
    if not fresh and os.path.isfile(out):
        try:
            cache = read_json(out)
        except (OSError, ValueError, EOFError):
            cache = {}
    found = manifest(path, spec["patterns"], cache, lambda partial: write_json(out, partial)) \
        if kind in ("folder", "file") else {}
    write_json(out, found)
    return {"kind": kind, "path": path, "free": _free(path), "count": len(found),
            "bytes": sum(item[2] for item in found.values() if item[0] == "file")}


def pack_verb(spec: dict[str, Any]) -> dict[str, Any]:
    """Verb ``pack``: pack the members of the plan ``xfer/id.plan.json.gz`` under ``base`` into the parts
    ``xfer/id.part-NNNN`` of ``part_bytes``; on failure no part is left."""
    plan_path = os.path.join(spec["xfer"], spec["id"] + ".plan.json.gz")
    members = read_json(plan_path)["members"]
    os.remove(plan_path)
    try:
        return pack(spec["base"], members, PartWriter(spec["xfer"], spec["id"] + ".part-", spec["part_bytes"]))
    except BaseException:
        remove_transfer(spec["xfer"], spec["id"])
        raise


def unpack_verb(spec: dict[str, Any]) -> dict[str, Any]:
    """Verb ``unpack``: with the plan ``xfer/id.plan.json.gz`` (``parts``, ``sha256``, ``delete``, ``check``),
    check the parts, extract them into ``dest``, delete the plan's paths there and compare the SHA-256 of its
    ``check`` files. The transfer's files in ``xfer`` are deleted at the end, also on failure."""
    try:
        plan = read_json(os.path.join(spec["xfer"], spec["id"] + ".plan.json.gz"))
        answer: dict[str, Any] = {"extracted": [], "deleted": [], "mismatched": []}
        if plan["parts"]:
            problem = check_parts(spec["xfer"], plan["parts"], plan["sha256"])
            if problem:
                return {"error": problem}
            done = unpack(spec["dest"], [os.path.join(spec["xfer"], name) for name, _, _ in plan["parts"]],
                          outside_links=True)
            if "refused" in done:
                return done
            answer["extracted"] = done["extracted"]
        answer["deleted"] = delete(spec["dest"], plan["delete"])
        answer["mismatched"] = mismatched(spec["dest"], plan["check"])
        return answer
    finally:
        remove_transfer(spec["xfer"], spec["id"])


VERBS: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {"survey": survey, "pack": pack_verb,
                                                               "unpack": unpack_verb}


def main(argv: Sequence[str]) -> int:
    """Run the verb ``argv[0]`` with the JSON spec ``argv[1]`` and print :data:`MARK` and its JSON answer."""
    answer = VERBS[argv[0]](json.loads(argv[1]))
    print(MARK, json.dumps(answer, separators=(",", ":")), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
