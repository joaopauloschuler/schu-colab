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
  A cache (an older manifest) gives the SHA-256 of a file whose size and modification time are unchanged. A path
  that vanishes during the pass is left out and reported (rsync's "file has vanished"); any other ``OSError``, such
  as an unreadable file, ends the pass and names the path. Temporaries of :func:`unpack` (files and symlinks named
  exactly as :data:`TEMP_NAME`) are never listed.
- An **archive** (:func:`pack`) is a gzip-compressed tar of members built here (regular files, folders, symlinks;
  never hard links), cut into parts of a fixed size as it is written (:class:`PartWriter`), each with its SHA-256. A
  path that vanished since its manifest is left out and reported.
- :func:`unpack` checks every member before it writes anything (:func:`refusal`: a plain relative path, no folder on
  the way that is a symlink or a file, on the disk or earlier in the same archive, no folder replaced by a file or
  the other way, no symlink with an empty target, no file or symlink named like a temporary, no folder without the
  owner's read and search bits and no file without the owner's read bit (the local computer could neither check
  nor list them again), and, unless allowed, no symlink that points outside the destination, through more than 40
  symlinks, or up (``..``) from a part that is missing or not a folder, following the symlinks on the disk and all
  those of the archive; nor a symlink already under the destination that a symlink of the archive would lead
  outside, looked for in at most :data:`MAX_SCAN` entries), then writes each file or symlink under a temporary name
  (:func:`temporary_name`) in its folder and renames it over the old one (a cut write keeps the old one), and gives
  folders their modes after their contents (a read-only folder still receives its files), as rsync does.
- Names are compared case-sensitively: on a case-insensitive file system (vfat, ntfs) ``X`` and ``x`` are one path there
  but two here, so the outside-link check can be fooled into passing a symlink that leads outside.
"""

from __future__ import annotations

import contextlib
import errno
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
#: The start of the name of a file or symlink :func:`unpack` is writing (renamed over its target when complete);
#: the whole name is ``TEMP_PREFIX`` + PID + ``-`` + 8 lowercase hex digits (:func:`temporary_name`).
TEMP_PREFIX = ".schu-colab-tmp-"
TEMP_NAME = re.compile(re.escape(TEMP_PREFIX) + r"[0-9]+-[0-9a-f]{8}")
#: A temporary older than this was left by an unpack that was killed: the next unpack into its folder deletes it.
TEMP_KEEP_SECONDS = 3600.0
#: The most symlinks :func:`refusal` follows to resolve one symlink target (Linux's limit).
MAX_LINKS = 40
#: The most entries :func:`unpack` lists under the destination to find the symlinks there that a symlink of the
#: archive could redirect; a larger destination refuses an archive with new symlinks.
MAX_SCAN = 100_000
#: The errors of a path that was listed and is gone (or is no longer a folder) when it is read.
VANISHED = (FileNotFoundError, NotADirectoryError)

Entry = list
Manifest = dict


def temporary_name() -> str:
    """A new name for a file or symlink :func:`unpack` writes before it renames it (:data:`TEMP_NAME`)."""
    return f"{TEMP_PREFIX}{os.getpid()}-{os.urandom(4).hex()}"


def is_temporary(name: str, is_dir: bool) -> bool:
    """Whether the file or symlink called ``name`` has the shape of :func:`temporary_name` (a folder never has)."""
    return not is_dir and TEMP_NAME.fullmatch(name) is not None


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
             save: Callable[[Manifest], None] | None = None, clock: Callable[[], float] = time.monotonic,
             vanished: list[str] | None = None) -> Manifest:
    """The manifest of the folder or file ``root`` (a symlink to a folder is followed; a missing root gives ``{}``).
    ``save`` gets the manifest so far, with ``cache``, every :data:`SAVE_SECONDS`. A path that vanishes during the
    pass is left out and appended to ``vanished``; any other ``OSError`` is raised (it names the path)."""
    cache = cache or {}
    lost = vanished if vanished is not None else []
    if not os.path.isdir(root):
        try:
            found = entry(root, os.lstat(root), cache.get(".")) if os.path.lexists(root) else None
        except VANISHED:
            lost.append(".")
            found = None
        return {".": found} if found else {}
    out: Manifest = {}
    saved = [clock()]

    def scan(rel: str) -> None:
        try:
            with os.scandir(os.path.join(root, rel) if rel else root) as listing:
                items = sorted(listing, key=lambda item: item.name)
        except VANISHED:
            if not rel:
                raise
            del out[rel]
            lost.append(rel)
            return
        for item in items:
            path = f"{rel}/{item.name}" if rel else item.name
            try:
                is_dir = item.is_dir(follow_symlinks=False)
                if is_temporary(item.name, is_dir) or any(matches(pattern, path, is_dir) for pattern in patterns):
                    continue
                found = entry(item.path, item.stat(follow_symlinks=False), cache.get(path))
            except VANISHED:
                lost.append(path)
                continue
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


def add(tar: tarfile.TarFile, path: str, arcname: str) -> bool:
    """Add the file, folder or symlink ``path`` as ``arcname``, with its mode and modification time (owner root);
    False when ``path`` is gone (nothing added). A file read through a symlink that replaced it, or that changed size
    while it was read, raises ``OSError`` naming ``path``."""
    try:
        info = os.lstat(path)
        member = tarfile.TarInfo(arcname)
        member.mtime, member.mode = info.st_mtime, stat.S_IMODE(info.st_mode)
        if stat.S_ISLNK(info.st_mode):
            member.type, member.linkname = tarfile.SYMTYPE, os.readlink(path)
        elif stat.S_ISDIR(info.st_mode):
            member.type = tarfile.DIRTYPE
        else:
            handle = os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb")
    except VANISHED:
        return False
    except OSError as error:
        if error.errno == errno.ELOOP:  # a symlink took the file's place since its lstat
            raise OSError(errno.ELOOP, "became a symlink while it was packed; run the command again", path) from error
        raise
    if not member.isreg():
        tar.addfile(member)
        return True
    with handle:
        opened = os.fstat(handle.fileno())
        if not stat.S_ISREG(opened.st_mode):
            raise OSError(errno.EIO, "is no longer a file; run the command again", path)
        member.size, member.mtime, member.mode = opened.st_size, opened.st_mtime, stat.S_IMODE(opened.st_mode)
        try:
            tar.addfile(member, handle)
        except OSError as error:
            if error.filename is not None:
                raise
            raise OSError(errno.EIO, f"changed size while it was packed ({error}); run the command again",
                          path) from error
    return True


def pack(base: str, members: Sequence[Sequence[str]], writer: PartWriter) -> dict[str, Any]:
    """Write the archive of ``members`` (``[REL, ARCNAME]``: ``base/REL``, or ``base`` itself for ``.``) into
    ``writer`` and close it; return its ``parts``, ``sha256``, ``bytes`` and the RELs that ``vanished`` (left out)."""
    vanished = []
    with tarfile.open(fileobj=writer, mode="w:gz", compresslevel=GZIP_LEVEL,
                      format=tarfile.PAX_FORMAT) as tar:
        for rel, arcname in members:
            if not add(tar, base if rel == "." else os.path.join(base, rel), arcname):
                vanished.append(rel)
    writer.close()
    return {"parts": writer.parts, "sha256": writer.whole.hexdigest(), "bytes": writer.total, "vanished": vanished}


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
    except VANISHED:
        return None


class Seen:
    """The members of one archive :func:`refusal` has looked at: their kinds (``dir``, ``file``, ``link``), their
    symlink targets, the folders on their way, and those refused because their owner could not read them."""

    def __init__(self) -> None:
        self.kinds: dict[str, str] = {}
        self.links: dict[str, str] = {}
        self.on_way: set[str] = set()
        self.unreadable: list[str] = []

    def add(self, member: tarfile.TarInfo) -> None:
        """Note ``member``."""
        self.kinds[member.name] = "dir" if member.isdir() else "link" if member.issym() else "file"
        if member.issym():
            self.links[member.name] = member.linkname
        parts = member.name.split("/")
        self.on_way.update("/".join(parts[:depth]) for depth in range(1, len(parts)))


class _NotAFolder(Exception):
    """A symlink target goes up (``..``) from ``rel``, which is missing or not a folder."""

    def __init__(self, rel: str) -> None:
        super().__init__(rel)
        self.rel = rel


def _resolves_inside(dest: str, seen: Seen, name: str, target: str, complete: bool,
                     through: set[str] | None = None) -> bool:
    """Whether the symlink ``name`` -> ``target`` stays in ``dest`` once the archive (``seen``; its members replace
    what is on the disk) is written, as the kernel resolves it. ``complete``: ``seen`` holds the whole archive, so a
    ``..`` after a part that is missing or not a folder raises :class:`_NotAFolder` (the kernel would fail there
    now, and a later symlink in its place could take the path anywhere); before that, such a ``..`` is followed by
    its text. ``through`` gets the symlinks of the archive the resolution follows. More than :data:`MAX_LINKS`
    symlinks raise ``RecursionError``."""
    budget = [MAX_LINKS]

    def walk(start: list[str], text: str) -> tuple[list[str], bool] | None:
        """Where ``text`` leads from the folder ``start``, and whether that is a folder; None: outside."""
        if text.startswith("/"):
            return None
        stack, folder = list(start), True
        for part in text.split("/"):
            if part in ("", "."):
                continue
            if part == "..":
                if not folder and complete:
                    raise _NotAFolder("/".join(stack))
                if not stack:
                    return None
                stack.pop()
                folder = True
                continue
            stack.append(part)
            rel = "/".join(stack)
            link = None
            if rel in seen.kinds:
                link = seen.links.get(rel)
                folder = seen.kinds[rel] == "dir"
                if link is not None and through is not None:
                    through.add(rel)
            elif rel in seen.on_way:
                folder = True
            elif folder:
                mode = _kind(os.path.join(dest, rel))
                link = os.readlink(os.path.join(dest, rel)) if mode is not None and stat.S_ISLNK(mode) else None
                folder = mode is not None and stat.S_ISDIR(mode)
            if link is not None:
                budget[0] -= 1
                if budget[0] < 0:
                    raise RecursionError
                found = walk(stack[:-1], link)
                if found is None:
                    return None
                stack, folder = found
        return stack, folder

    return walk(name.split("/")[:-1], target) is not None


def _link_refusal(dest: str, seen: Seen, name: str, target: str, complete: bool = False) -> str | None:
    """Why the symlink ``name`` -> ``target`` must not be written into ``dest`` (None when it may): it leaves
    ``dest``, it goes through more than :data:`MAX_LINKS` symlinks (a loop), or, with the whole archive known
    (``complete``), it has a ``..`` after a part that is missing or not a folder (:func:`_resolves_inside`)."""
    try:
        inside = _resolves_inside(dest, seen, name, target, complete)
    except RecursionError:
        return f"{name}: a symlink to {target} that goes through more than {MAX_LINKS} symlinks"
    except _NotAFolder as up:
        return f"{name}: a symlink to {target} with .. after {up.rel or '.'}, which is not a folder"
    return None if inside else f"{name}: a symlink to {target}, outside {dest}"


def _disk_links(dest: str) -> list[str] | None:
    """The symlinks under ``dest`` (relative paths; not in folders this user cannot list, not temporaries); None
    when ``dest`` holds more than :data:`MAX_SCAN` entries."""
    found: list[str] = []
    count = 0
    folders = [""]
    while folders:
        rel = folders.pop()
        try:
            with os.scandir(os.path.join(dest, rel) if rel else dest) as listing:
                items = list(listing)
        except (PermissionError, *VANISHED):
            continue
        count += len(items)
        if count > MAX_SCAN:
            return None
        for item in items:
            path = f"{rel}/{item.name}" if rel else item.name
            with contextlib.suppress(OSError):
                if item.is_symlink():
                    if not is_temporary(item.name, False):
                        found.append(path)
                elif item.is_dir(follow_symlinks=False):
                    folders.append(path)
    return sorted(found)


def _disk_link_refusals(dest: str, seen: Seen) -> list[str]:
    """Why the symlinks already under ``dest`` forbid the archive (``seen``, whole): each one whose resolution goes
    through a symlink the archive adds or changes and then leaves ``dest`` (:func:`_resolves_inside`). The listing
    of ``dest`` happens only when the archive has such a symlink, and stops at :data:`MAX_SCAN` entries."""
    changed = set()
    for name, target in seen.links.items():
        path = os.path.join(dest, name)
        mode = _kind(path)
        if mode is None or not stat.S_ISLNK(mode) or os.readlink(path) != target:
            changed.add(name)
    if not changed:
        return []
    links = _disk_links(dest)
    if links is None:
        return [f"{', '.join(sorted(changed)[:3])}: new symlinks, and {dest} holds more than {MAX_SCAN} entries, too "
                "many to check that none of its own symlinks would then lead outside it; unpack into a smaller folder"]
    reasons = []
    for name in links:
        if name in seen.kinds:
            continue
        through: set[str] = set()
        target = os.readlink(os.path.join(dest, name))
        try:
            inside = _resolves_inside(dest, seen, name, target, True, through)
        except (RecursionError, _NotAFolder):
            inside = False
        if not inside and through & changed:
            reasons.append(f"{name}: a symlink on the disk to {target}, outside {dest} through "
                           f"{', '.join(sorted(through & changed))} of the archive")
    return reasons


def refusal(dest: str, member: tarfile.TarInfo, outside_links: bool, seen: Seen | None = None) -> str | None:
    """Why ``member`` must not be extracted into ``dest`` (None when it may). ``seen`` holds the members of the same
    archive before it, and gets ``member``."""
    seen = seen if seen is not None else Seen()
    try:
        return _refusal(dest, member, outside_links, seen)
    finally:
        seen.add(member)


def _refusal(dest: str, member: tarfile.TarInfo, outside_links: bool, seen: Seen) -> str | None:
    name = member.name
    parts = name.split("/")
    if name.startswith("/") or any(part in ("", ".", "..") for part in parts):
        return f"{name}: not a plain relative path"
    if not (member.isreg() or member.isdir() or member.issym()):
        return f"{name}: not a file, folder or symlink"
    if name in seen.kinds:
        return f"{name}: twice in the archive"
    if is_temporary(parts[-1], member.isdir()):
        return f"{name}: a name of the shape of an unpack's temporary"
    if member.issym() and not member.linkname:
        return f"{name}: a symlink with an empty target"
    path = dest
    for depth in range(1, len(parts)):
        rel = "/".join(parts[:depth])
        kind = seen.kinds.get(rel, "dir")
        if kind != "dir":
            return f"{name}: {rel} is a {'symlink' if kind == 'link' else 'file'} in the same archive, not a folder"
        path = os.path.join(path, parts[depth - 1])
        mode = _kind(path)
        if mode is not None and not stat.S_ISDIR(mode):
            return f"{name}: {path} is a {'symlink' if stat.S_ISLNK(mode) else 'file'}, not a folder"
    mode = _kind(os.path.join(dest, name))
    if (mode is not None and stat.S_ISDIR(mode) != member.isdir()) or (name in seen.on_way and not member.isdir()):
        return f"{name}: a folder on one side and not on the other"
    if (member.isdir() and member.mode & 0o500 != 0o500) or (member.isreg() and not member.mode & 0o400):
        seen.unreadable.append(name)
        if member.isdir():
            return f"{name}: a folder of mode {member.mode & 0o7777:03o}, without the owner's read and search bits"
        return f"{name}: a file of mode {member.mode & 0o7777:03o}, without the owner's read bit"
    if member.issym() and not outside_links:
        return _link_refusal(dest, seen, name, member.linkname)
    return None


def _writable(folder: str, modes: dict[str, int]) -> None:
    """Give the folder ``folder`` the owner's write and search bits while it is filled; ``modes`` keeps the mode it
    gets back (a folder an earlier, failed unpack left read-only)."""
    mode = stat.S_IMODE(os.stat(folder).st_mode)
    if mode & 0o300 != 0o300:
        modes.setdefault(folder, mode)
        os.chmod(folder, mode | 0o300)


def _clean(folder: str) -> None:
    """Delete the temporaries in ``folder`` older than :data:`TEMP_KEEP_SECONDS` (left by a killed unpack)."""
    now = time.time()
    for name in os.listdir(folder):
        if is_temporary(name, False):
            path = os.path.join(folder, name)
            with contextlib.suppress(OSError):
                info = os.lstat(path)
                if not stat.S_ISDIR(info.st_mode) and now - info.st_mtime > TEMP_KEEP_SECONDS:
                    os.unlink(path)


def _place(tar: tarfile.TarFile, member: tarfile.TarInfo, target: str) -> None:
    """Write the file or symlink ``member`` under a temporary name beside ``target`` and rename it over ``target``;
    the temporary goes when anything fails. An ``OSError`` of a write names ``target`` alone."""
    temporary = os.path.join(os.path.dirname(target), temporary_name())
    try:
        if member.issym():
            os.symlink(member.linkname, temporary)
        else:
            source = tar.extractfile(member)
            assert source is not None
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
            with os.fdopen(os.open(temporary, flags, 0o600), "wb") as handle:
                shutil.copyfileobj(source, handle, 1 << 20)
            os.chmod(temporary, member.mode & 0o7777)
            os.utime(temporary, (member.mtime, member.mtime))
        os.replace(temporary, target)
    except BaseException as error:
        with contextlib.suppress(OSError):
            os.unlink(temporary)
        if isinstance(error, OSError) and error.errno is not None and (
                error.filename in (None, temporary) or error.filename2 == temporary):
            raise OSError(error.errno, error.strerror, target) from error
        raise


def unpack(dest: str, paths: Sequence[str], outside_links: bool) -> dict[str, Any]:
    """Extract the archive in the files ``paths`` into ``dest`` (made when missing): ``{"refused": [...]}`` and
    nothing written when a member is refused (:func:`refusal`; with ``"unreadable"``, the members refused as their
    owner could not read them; without ``outside_links``, also a symlink already under ``dest`` that a symlink of the
    archive would lead outside, :func:`_disk_link_refusals`), else ``{"extracted": [names]}``. Each file and
    symlink replaces the old one by a rename; folders get their modes at the end, also on failure."""
    os.makedirs(dest, exist_ok=True)
    seen = Seen()
    refused: dict[str, str] = {}
    with tarfile.open(fileobj=PartReader(paths), mode="r|gz") as tar:
        for member in tar:
            reason = refusal(dest, member, outside_links, seen)
            if reason:
                refused.setdefault(member.name, reason)
    if not outside_links:  # again with every member known: a link may go through one that comes later
        for name, target in seen.links.items():
            reason = None if name in refused else _link_refusal(dest, seen, name, target, complete=True)
            if reason:
                refused[name] = reason
        if not refused:
            for reason in _disk_link_refusals(dest, seen):
                refused.setdefault(reason.split(":", 1)[0], reason)
    if refused:
        answer: dict[str, Any] = {"refused": list(refused.values())}
        if seen.unreadable:
            answer["unreadable"] = seen.unreadable
        return answer
    extracted = []
    modes: dict[str, int] = {}
    opened: set[str] = set()
    try:
        with tarfile.open(fileobj=PartReader(paths), mode="r|gz") as tar:
            for member in tar:
                target = os.path.join(dest, member.name)
                folder = os.path.dirname(target)
                if folder not in opened:
                    os.makedirs(folder, exist_ok=True)
                    _writable(folder, modes)
                    _clean(folder)
                    opened.add(folder)
                if member.isdir():
                    if _kind(target) is None:
                        os.mkdir(target, 0o700)
                    else:
                        _writable(target, modes)
                    modes[target] = member.mode & 0o7777
                else:
                    _place(tar, member, target)
                extracted.append(member.name)
    finally:
        for folder in sorted(modes, key=lambda path: path.count("/"), reverse=True):  # contents before folders
            with contextlib.suppress(FileNotFoundError):
                os.chmod(folder, modes[folder])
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

def _existing(path: str) -> str:
    while not os.path.exists(path):
        path = os.path.dirname(path) or "/"
    return path


def _prune(folder: str, seconds: float, pattern: str = "*") -> None:
    now = time.time()
    for path in glob.glob(os.path.join(glob.escape(folder), pattern)):
        try:
            if now - os.path.getmtime(path) > seconds:
                os.remove(path)
        except OSError:
            pass


def survey(spec: dict[str, Any]) -> dict[str, Any]:
    """Verb ``survey``: make ``xfer`` and delete its files older than ``keep`` seconds (manifest outputs
    ``*.manifest.json.gz`` older than ``outputs_keep``, default 3600); resolve ``path`` (into it, as ``inside``,
    when it ends in ``/`` or is a folder); write its manifest (with ``patterns``) to ``out``, this survey's own file,
    and to ``cache``, shared by the surveys of the same path, reusing the SHA-256 in ``out`` (a repeated cell) or
    else in ``cache`` unless ``fresh`` (None: fresh for a single file). Answers ``kind`` (``folder``, ``file``,
    ``none``, ``other``), ``path``, the ``free`` bytes there (measured at ``free_at``, the nearest folder that
    exists), the ``xfer_free`` bytes in ``xfer``, whether both are on one disk (``same_disk``), the manifest's
    ``count`` and ``bytes``, and the paths that ``vanished`` during the pass."""
    xfer = spec["xfer"]
    os.makedirs(xfer, exist_ok=True)
    _prune(xfer, spec["keep"])
    _prune(xfer, spec.get("outputs_keep", 3600), "*.manifest.json.gz")
    path = spec["path"]
    if spec.get("inside") and (path.endswith("/") or os.path.isdir(path)):
        path = posixpath.join(path, spec["inside"])
    path = path.rstrip("/") or "/"
    kind = ("folder" if os.path.isdir(path) else "file" if os.path.isfile(path) or os.path.islink(path)
            else "none" if not os.path.lexists(path) else "other")
    fresh = spec["fresh"] if spec.get("fresh") is not None else kind == "file"
    out, shared = spec["out"], spec["cache"]
    source = out if os.path.isfile(out) else None if fresh else shared
    cache = {}
    if source is not None and os.path.isfile(source):
        try:
            cache = read_json(source)
        except (OSError, ValueError, EOFError):
            cache = {}
    vanished: list[str] = []
    found = manifest(path, spec["patterns"], cache, lambda partial: write_json(out, partial),
                     vanished=vanished) if kind in ("folder", "file") else {}
    write_json(out, found)
    write_json(shared, found)
    free_at = _existing(path)
    return {"kind": kind, "path": path, "free": shutil.disk_usage(free_at).free, "free_at": free_at,
            "xfer_free": shutil.disk_usage(xfer).free, "same_disk": os.stat(free_at).st_dev == os.stat(xfer).st_dev,
            "count": len(found), "bytes": sum(item[2] for item in found.values() if item[0] == "file"),
            "vanished": vanished}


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
    """Run the verb ``argv[0]`` with the JSON spec ``argv[1]`` and print :data:`MARK` and its JSON answer; an
    ``OSError`` answers ``{"failed": PATH, "reason": TEXT}``."""
    try:
        answer = VERBS[argv[0]](json.loads(argv[1]))
    except OSError as error:
        answer = {"failed": error.filename or "", "reason": error.strerror or str(error)}
    print(MARK, json.dumps(answer, separators=(",", ":")), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
