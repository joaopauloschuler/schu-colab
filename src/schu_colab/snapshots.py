"""Digests of the local files and folders a command read, and small file contents kept by hash.

A digest is a string with its kind first:

- ``sha256:HEX``: a file of at most :data:`HASH_CAP` bytes, by its bytes;
- ``tree:HEX``: a folder whose regular files (symlinks left out, as rsync's checksum pass does) total at most
  :data:`HASH_CAP` bytes: SHA-256 of the sorted JSON map of relative path to file SHA-256;
- ``sizes:HEX``: a larger file or folder: SHA-256 of the sorted JSON map of relative path to size (no content read).

Contents (``blobs/<sha256>``, beside the command log) are kept for files of at most :data:`BLOB_CAP` bytes, up to
:data:`STEP_BLOBS` bytes per command; a blob is written once (to a temporary name, then renamed).
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
from pathlib import Path

from schu_colab.files import SINGLE, local_hashes

#: Files and folders larger than this are digested by sizes only.
HASH_CAP = 256 * 1024 * 1024
#: The largest file kept as a blob.
BLOB_CAP = 1024 * 1024
#: The most blob bytes one command keeps.
STEP_BLOBS = 16 * 1024 * 1024


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _map_digest(kind: str, table: dict[str, object]) -> str:
    return f"{kind}:{_sha(json.dumps(table, sort_keys=True, separators=(',', ':')).encode('utf-8'))}"


def _sizes(path: Path) -> dict[str, int]:
    """Relative path to size of the regular files under the folder ``path`` (the file itself: ``{".": size}``)."""
    if path.is_file():
        return {SINGLE: path.stat().st_size}
    return {item.relative_to(path).as_posix(): item.stat().st_size for item in sorted(path.rglob("*"))
            if item.is_file() and not item.is_symlink()}


def snapshot(word: str, blobs: Path | None = None, budget: list[int] | None = None
             ) -> tuple[str | None, dict[str, str | None]]:
    """The digest of the local file or folder ``word`` (None when it does not exist) and, with ``blobs``, the map of
    relative path (``.`` for a file) to the blob kept for it (None: too large, over ``budget[0]`` bytes left, or a
    ``sizes`` digest). ``budget`` is decreased by the bytes kept."""
    path = Path(word).expanduser()
    if not path.exists():
        return None, {}
    sizes = _sizes(path)
    if sum(sizes.values()) > HASH_CAP:
        return _map_digest("sizes", sizes), {}
    hashes = local_hashes(path)
    digest = f"sha256:{hashes[SINGLE]}" if path.is_file() else _map_digest("tree", hashes)
    if blobs is None:
        return digest, {}
    kept: dict[str, str | None] = {}
    for rel, sha in hashes.items():
        size = sizes.get(rel, 0)
        if sha is None or size > BLOB_CAP or (budget is not None and size > budget[0]):
            kept[rel] = None
            continue
        file = path if rel == SINGLE else path / rel
        kept[rel] = keep(file.read_bytes(), blobs)
        if budget is not None:
            budget[0] -= size
    return digest, kept


def keep(data: bytes, blobs: Path) -> str:
    """Keep ``data`` as ``blobs/<sha256>`` (once) and return its SHA-256."""
    sha = _sha(data)
    target = blobs / sha
    if not target.exists():
        blobs.mkdir(parents=True, exist_ok=True)
        temporary = blobs / f".{sha}.{secrets.token_hex(4)}"
        temporary.write_bytes(data)
        os.replace(temporary, target)
    return sha
