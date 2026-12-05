"""Copies of job logs on this computer, so that a session that ends does not take every log with it.

- **What is copied**: the bytes the commands that read a job's log read anyway (``job logs``, ``job logs --follow``,
  ``run`` over the kernel route, ``setup``, ``distill``/``benchmark --wait``) and the new bytes ``job wait`` fetches in
  the same call (over SSH) or cell (over the kernel route) as its status poll. Nothing else reads the log for it: no
  extra ``colab exec`` cell, no process in the background. A copy holds the log from byte 0 on, without gaps: a read
  that starts past the copy's end adds nothing.
- **Where**: :data:`COPY_DIR` (beside the cost ledger), ``NAME/START/ID.log`` with ``ID.json`` beside it (how far the
  copy reaches, the log's size on the Colab machine at the last read, its time, the job's exit code). ``START`` is the
  session's ``new`` time in the ledger, so a new session of the same name never mixes with an old one; a session
  schu-colab did not create gets no copy. Folders are mode 0700 and files 0600: logs can hold secrets.
- **Limits**: at most :data:`JOB_CAP` bytes per job (the log's start; the copy then says where it stops) and
  :data:`TOTAL_CAP` bytes in all, the copies changed longest ago removed first. On by default, because the local disk
  is the one place a log outlives its session and the caps keep the folder small; ``SCHU_COLAB_LOG_COPIES=off``
  (:data:`OFF_ENV`) turns copying off.
- A copy that cannot be written gives one warning on stderr, never an error: the command has done its work.
"""

from __future__ import annotations

import fcntl
import json
import os
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from schu_colab import ledger

#: The folder of the copies.
COPY_DIR = ledger.LEDGER.parent / "job-logs"
#: The most bytes kept of one job's log, and of all copies together (the local disk had about 3 GB free).
JOB_CAP = 32 * 1024 * 1024
TOTAL_CAP = 256 * 1024 * 1024
#: The environment variable that turns copying off (``off``, ``0``, ``no`` or ``false``).
OFF_ENV = "SCHU_COLAB_LOG_COPIES"
PRIVATE_DIR = 0o700
PRIVATE_FILE = 0o600

_warned: set[str] = set()


def enabled() -> bool:
    """Whether copies are made (:data:`OFF_ENV` does not turn them off)."""
    return os.environ.get(OFF_ENV, "").strip().lower() not in ("off", "0", "no", "false")


def _start_word(start: datetime) -> str:
    return start.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def folder(name: str) -> Path | None:
    """The folder of the copies of session ``name``'s latest run in the ledger, or None when schu-colab did not
    create a session of that name."""
    run = ledger.current().get(name)
    return None if run is None else COPY_DIR / name / _start_word(run.start)


def copy_path(name: str, job_id: str) -> Path | None:
    """The copy of job ``job_id``'s log of session ``name`` (it may not exist), or None (see :func:`folder`)."""
    found = folder(name)
    return None if found is None else found / f"{job_id}.log"


@dataclass(frozen=True)
class Copy:
    """A copy: its ``path``; ``size``, the bytes it holds (the log from byte 0); ``vm_size``, the log's size on the
    Colab machine at the last read that reached the copy's end, at ``read_at`` (ISO time, UTC); ``done`` and
    ``exit_code``, whether the job had ended then and how; ``capped``, the copy stopped at :data:`JOB_CAP`."""

    path: str
    size: int
    vm_size: int | None
    read_at: str | None
    done: bool
    exit_code: int | None
    capped: bool

    @property
    def complete(self) -> bool:
        """The job had ended and the copy holds its whole log."""
        return self.done and self.vm_size is not None and self.size >= self.vm_size

    def as_dict(self) -> dict[str, Any]:
        return {**asdict(self), "complete": self.complete}


def _meta_path(path: Path) -> Path:
    return path.with_suffix(".json")


def _private_dirs(path: Path) -> None:
    """Make :data:`COPY_DIR` and the folders down to ``path``'s parent, each mode 0700."""
    for target in (COPY_DIR, path.parent.parent, path.parent):
        target.mkdir(parents=True, exist_ok=True, mode=PRIVATE_DIR)
        if target.stat().st_mode & 0o777 != PRIVATE_DIR:
            target.chmod(PRIVATE_DIR)


def _warn(error: OSError) -> None:
    key = type(error).__name__
    if key not in _warned:
        _warned.add(key)
        print(f"warning: cannot keep the copy of a job log in {COPY_DIR}: {error}", file=sys.stderr, flush=True)


def _write_meta(path: Path, document: dict[str, Any]) -> None:
    meta = _meta_path(path)
    temporary = meta.with_name(f"{meta.name}.{os.getpid()}.tmp")
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, PRIVATE_FILE)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        json.dump(document, handle)
    os.replace(temporary, meta)


def keep(name: str, job_id: str, offset: int, data: bytes, vm_size: int, done: bool,
         exit_code: int | None) -> None:
    """Add what a read of job ``job_id``'s log on session ``name`` returned (``data``, the log's bytes from
    ``offset``; the log had ``vm_size`` bytes then, and the job had ended when ``done``) to its copy: the bytes past
    the copy's end, when the read starts at or before it, up to :data:`JOB_CAP`. Then the copies over
    :data:`TOTAL_CAP` are removed, oldest first. Never raises for a file that cannot be written (one warning)."""
    if not enabled():
        return
    try:
        path = copy_path(name, job_id)
        if path is None:
            return
        _private_dirs(path)
        descriptor = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, PRIVATE_FILE)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX)
            have = os.fstat(descriptor).st_size
            if offset > have:
                return  # a read past the copy's end: adding it would leave a gap
            new = data[have - offset:][:max(0, JOB_CAP - have)]
            if new:
                os.write(descriptor, new)
            if offset + len(data) >= have:  # this read reached the copy's end: what it says of the log is current
                size = have + len(new)
                _write_meta(path, {"session": name, "job": job_id, "vm_size": vm_size, "read_at":
                                   ledger.stamp(ledger.utc_now()), "done": done, "exit_code": exit_code,
                                   "capped": size >= JOB_CAP and vm_size > size})
        finally:
            os.close(descriptor)
        if new:
            _trim(path)
    except OSError as error:
        _warn(error)


def _trim(spare: Path) -> None:
    """Remove the copies changed longest ago (never ``spare``) while all copies hold more than :data:`TOTAL_CAP`."""
    found = []
    for item in COPY_DIR.rglob("*.log"):
        try:
            info = item.stat()
        except FileNotFoundError:
            continue
        found.append((info.st_mtime, info.st_size, item))
    total = sum(size for _, size, _ in found)
    for _, size, item in sorted(found):
        if total <= TOTAL_CAP:
            break
        if item == spare:
            continue
        item.unlink(missing_ok=True)
        _meta_path(item).unlink(missing_ok=True)
        total -= size


def wanted_from(name: str, job_id: str) -> int | None:
    """The offset ``job wait`` asks new log bytes from (the copy's size), or None when nothing more is wanted
    (copies off, no ledger run, the copy is capped or holds the whole log of an ended job)."""
    if not enabled():
        return None
    path = copy_path(name, job_id)
    if path is None:
        return None
    found = find_at(path)
    if found is None:
        return 0
    if found.capped or found.size >= JOB_CAP or found.complete:
        return None
    return found.size


def find_at(path: Path) -> Copy | None:
    """The :class:`Copy` at ``path``, or None when there is none."""
    try:
        size = path.stat().st_size
    except FileNotFoundError:
        return None
    try:
        meta = json.loads(_meta_path(path).read_text(encoding="utf-8"))
        if not isinstance(meta, dict):
            meta = {}
    except (OSError, ValueError):
        meta = {}
    vm_size = meta.get("vm_size")
    exit_code = meta.get("exit_code")
    return Copy(str(path), size, vm_size if isinstance(vm_size, int) else None,
                meta.get("read_at") if isinstance(meta.get("read_at"), str) else None, meta.get("done") is True,
                exit_code if isinstance(exit_code, int) else None, meta.get("capped") is True)


def find(name: str, job_id: str) -> Copy | None:
    """The copy of job ``job_id``'s log of session ``name``'s latest run, or None."""
    path = copy_path(name, job_id)
    return None if path is None else find_at(path)


def count(name: str) -> tuple[int, Path | None]:
    """How many job log copies session ``name``'s latest run has, and their folder (None: no ledger run)."""
    found = folder(name)
    if found is None:
        return 0, None
    try:
        return sum(1 for _ in found.glob("*.log")), found
    except OSError:
        return 0, found


def read(copy: Copy, offset: int = 0) -> bytes:
    """The copy's bytes from ``offset``."""
    with open(copy.path, "rb") as handle:
        handle.seek(offset)
        return handle.read()


def describe(copy: Copy) -> str:
    """How far ``copy`` reaches, in words (for the note of ``job logs`` on a session that has ended)."""
    when = ledger.parse_time(copy.read_at).astimezone().strftime("%Y-%m-%d %H:%M:%S %z") if copy.read_at else "?"
    if copy.complete:
        state = f"the job had ended (exit {copy.exit_code}) and this is its whole log"
    elif copy.done:
        state = (f"the job had ended (exit {copy.exit_code}); its log had {copy.vm_size} bytes, so bytes "
                 f"{copy.size} to {copy.vm_size} are lost")
    else:
        size = "?" if copy.vm_size is None else copy.vm_size
        state = f"the job was running, its log had {size} bytes; whatever it printed after byte {copy.size} is lost"
    capped = f" (it stops at the per-job cap of {JOB_CAP // (1024 * 1024)} MiB)" if copy.capped else ""
    return f"bytes 0 to {copy.size} of the log{capped}; at the last read, {when}, {state}"
