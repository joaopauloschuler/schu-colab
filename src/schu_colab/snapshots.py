"""Digests of the local files and folders a command read, and small file contents kept by hash.

A digest is a string with its kind first:

- ``sha256:HEX``: a file of at most :data:`HASH_CAP` bytes, by its bytes;
- ``tree:HEX``: a folder whose regular files (symlinks left out, as the transfer checks do) total at most
  :data:`HASH_CAP` bytes: SHA-256 of the sorted JSON map of relative path to file SHA-256;
- ``sizes:HEX``: a larger file or folder: SHA-256 of the sorted JSON map of relative path to size (no content read).

The files of a folder that match an ``exclude`` pattern (rsync's ``--exclude`` rules, :func:`excluded`) are left out
of the digest and never kept. Contents (``blobs/<sha256>``, mode 0600 in a 0700 folder) are kept for files of at most
:data:`BLOB_CAP` bytes, up to :data:`STEP_BLOBS` bytes per command; a blob is written once (to a temporary name, then
renamed).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import stat
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

from schu_colab.files import SINGLE, local_hashes

#: Files and folders larger than this are digested by sizes only.
HASH_CAP = 256 * 1024 * 1024
#: The largest file kept as a blob.
BLOB_CAP = 1024 * 1024
#: The most blob bytes one command keeps.
STEP_BLOBS = 16 * 1024 * 1024
#: The modes of the private folders and files (blobs, command log, saved runs).
PRIVATE_DIR = 0o700
PRIVATE_FILE = 0o600


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _map_digest(kind: str, table: dict[str, object]) -> str:
    return f"{kind}:{_sha(json.dumps(table, sort_keys=True, separators=(',', ':')).encode('utf-8'))}"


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


def _matches(pattern: str, path: str, is_dir: bool) -> bool:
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
        if any(_matches(pattern, path, depth < len(parts)) for pattern in patterns):
            return True
    return False


def _files(path: Path, exclude: Sequence[str]) -> dict[str, int]:
    """Relative path to size of the regular files under the folder ``path`` not excluded (a file: ``{".": size}``)."""
    if path.is_file():
        return {SINGLE: path.stat().st_size}
    found = {}
    for item in sorted(path.rglob("*")):
        if item.is_file() and not item.is_symlink():
            rel = item.relative_to(path).as_posix()
            if not excluded(rel, exclude):
                found[rel] = item.stat().st_size
    return found


class Snapshot(NamedTuple):
    """What :func:`snapshot` found: the ``digest`` (None when the path does not exist), ``kept`` (relative path, ``.``
    for a file, to the blob kept for it), ``skipped`` (the relative paths not kept) and ``executable`` (the kept paths
    with an execute bit)."""

    digest: str | None
    kept: dict[str, str]
    skipped: list[str]
    executable: list[str]


def snapshot(word: str, blobs: Path | None = None, budget: list[int] | None = None, exclude: Sequence[str] = ()
             ) -> Snapshot:
    """The digest of the local file or folder ``word`` and, with ``blobs``, the contents kept there: files too large,
    over ``budget[0]`` bytes left, or under a ``sizes`` digest are skipped. ``exclude``: rsync patterns of files to
    leave out of both."""
    path = Path(word).expanduser()
    if not path.exists():
        return Snapshot(None, {}, [], [])
    sizes = _files(path, exclude)
    if sum(sizes.values()) > HASH_CAP:
        return Snapshot(_map_digest("sizes", sizes), {}, sorted(sizes), [])
    hashes = local_hashes(path, None if path.is_file() else list(sizes))
    digest = f"sha256:{hashes[SINGLE]}" if path.is_file() else _map_digest("tree", hashes)
    if blobs is None:
        return Snapshot(digest, {}, [], [])
    kept: dict[str, str] = {}
    executable: list[str] = []
    for rel, sha in hashes.items():
        size = sizes.get(rel, 0)
        if sha is None or size > BLOB_CAP or (budget is not None and size > budget[0]):
            continue
        source = path if rel == SINGLE else path / rel
        kept[rel] = keep(source.read_bytes(), blobs)
        if source.stat().st_mode & stat.S_IXUSR:
            executable.append(rel)
        if budget is not None:
            budget[0] -= size
    return Snapshot(digest, kept, [rel for rel in hashes if rel not in kept], executable)


def _set_mode(path: Path, mode: int) -> None:
    if path.stat().st_mode & 0o777 != mode:
        path.chmod(mode)


def private_folder(folder: Path) -> None:
    """Make ``folder`` (and its parents) and give it mode 0700."""
    folder.mkdir(parents=True, exist_ok=True, mode=PRIVATE_DIR)
    _set_mode(folder, PRIVATE_DIR)


def tighten(folder: Path) -> None:
    """Give ``folder`` mode 0700, its files 0600 and its subfolders the same, recursively (for files written with
    wider modes)."""
    _set_mode(folder, PRIVATE_DIR)
    for item in folder.iterdir():
        if item.is_dir() and not item.is_symlink():
            tighten(item)
        elif item.is_file() and not item.is_symlink():
            _set_mode(item, PRIVATE_FILE)


def write_private(path: Path, data: bytes, mode: int = PRIVATE_FILE) -> None:
    """Write ``data`` to ``path`` created with ``mode`` (an existing file gets ``mode`` too)."""
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
    with os.fdopen(descriptor, "wb") as handle:
        os.fchmod(descriptor, mode)
        handle.write(data)


def keep(data: bytes, blobs: Path) -> str:
    """Keep ``data`` as ``blobs/<sha256>`` (once; mode 0600) and return its SHA-256."""
    sha = _sha(data)
    target = blobs / sha
    private_folder(blobs)
    if target.exists():
        _set_mode(target, PRIVATE_FILE)
        return sha
    temporary = blobs / f".{sha}.{secrets.token_hex(4)}"
    write_private(temporary, data)
    os.replace(temporary, target)
    return sha
