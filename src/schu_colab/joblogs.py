"""Copies of job logs on this computer, so that a session that ends does not take every log with it.

- **What is copied**: the bytes the commands that read a job's log read anyway (``job logs``, ``job logs --follow``,
  ``run`` over the kernel route, ``setup``, ``distill``/``benchmark --wait``) and the new bytes ``job wait`` fetches in
  the same call (over SSH) or cell (over the kernel route) as its status poll. Nothing else reads the log for it: no
  extra ``colab exec`` cell, no process in the background. A copy holds the log from byte 0 on, without gaps: a read
  that starts past the copy's end adds nothing.
- **One run per copy**: a job id can be used again on one session (``setup`` and ``serve`` reuse theirs). Every read
  carries the run's mark, the job's ``started`` file (written once per run by its runner); a read of another run, or
  (with no mark yet) of a log shorter than the copy, starts the copy again from byte 0: the copy of the earlier run is
  replaced, not kept. For one run, ``done`` never goes back to false and the log's size on the Colab machine never
  goes down (an older read that lands last adds its bytes but not its description).
- **Where**: :data:`COPY_DIR` (beside the cost ledger), ``NAME/START/ID.log`` with ``ID.json`` beside it (the run,
  the log's size on the Colab machine at the last read, its time, the job's exit code). ``START`` is the session's
  ``new`` time in the ledger, so a new session of the same name never mixes with an old one (:func:`earlier` finds
  the copies of its earlier sessions); a session schu-colab did not create gets no copy. Folders are mode 0700 and
  files 0600, never written through a symbolic link: logs can hold secrets.
- **Limits**: at most :data:`JOB_CAP` bytes per job (the log's start; the copy then says where it stops) and
  :data:`TOTAL_CAP` bytes in all, the copies changed longest ago removed first (never one changed within
  :data:`SPARE_SECONDS` or one another process holds). On by default, because the local disk is the one place a log
  outlives its session and the caps keep the folder small; ``SCHU_COLAB_LOG_COPIES=off`` (:data:`OFF_ENV`) turns
  copying off.
- **Never in the way**: every public function here catches the failures of the copy folder (a file that cannot be
  read or written, a broken folder) and gives one warning on stderr per kind of failure; it then answers as if there
  were no copy. No failure here changes a command's result.
"""

from __future__ import annotations

import fcntl
import functools
import json
import os
import re
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypeVar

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
#: The trim spares copies changed this recently, and removes temporary files of a description left this long ago.
SPARE_SECONDS = 300.0
#: The name of a ``START`` folder (:func:`start_word`).
START_PATTERN = re.compile(r"\d{8}T\d{6}Z")
#: The temporary file :func:`_write_meta` writes before it renames it (``ID.json.PID.tmp``).
_TEMPORARY = re.compile(r"[A-Za-z0-9._-]{1,64}\.json\.\d+\.tmp")

_warned: set[str] = set()
_Result = TypeVar("_Result")


def _warn(action: str, error: Exception) -> None:
    key = type(error).__name__
    if key not in _warned:
        _warned.add(key)
        print(f"warning: cannot {action} the copy of a job log in {COPY_DIR}: {error}", file=sys.stderr, flush=True)


def _guarded(action: str, default: Any) -> Callable[[Callable[..., _Result]], Callable[..., _Result]]:
    """The boundary of this module: the function's :class:`OSError` or :class:`ValueError` (a broken copy folder or
    description) becomes one warning (:func:`_warn`) and ``default`` (called when callable)."""
    def wrap(function: Callable[..., _Result]) -> Callable[..., _Result]:
        @functools.wraps(function)
        def guarded(*args: Any, **kwargs: Any) -> _Result:
            try:
                return function(*args, **kwargs)
            except (OSError, ValueError) as error:
                _warn(action, error)
                return default() if callable(default) else default
        return guarded
    return wrap


def enabled() -> bool:
    """Whether copies are made (:data:`OFF_ENV` does not turn them off)."""
    return os.environ.get(OFF_ENV, "").strip().lower() not in ("off", "0", "no", "false")


def start_word(start: datetime) -> str:
    """The ``START`` folder name of a session started at ``start`` (``20261205T031500Z``, UTC)."""
    return start.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def folder(name: str) -> Path | None:
    """The folder of the copies of session ``name``'s latest run in the ledger, or None when schu-colab did not
    create a session of that name."""
    run = ledger.current().get(name)
    return None if run is None else COPY_DIR / name / start_word(run.start)


def copy_path(name: str, job_id: str) -> Path | None:
    """The copy of job ``job_id``'s log of session ``name`` (it may not exist), or None (see :func:`folder`)."""
    found = folder(name)
    return None if found is None else found / f"{job_id}.log"


@dataclass(frozen=True)
class Copy:
    """A copy: its ``path``; ``size``, the bytes it holds (the log from byte 0); ``vm_size``, the log's size on the
    Colab machine at the last read that reached the copy's end, at ``read_at`` (ISO time, UTC); ``done`` and
    ``exit_code``, whether the job had ended then and how; ``capped``, the copy stopped at :data:`JOB_CAP`; ``run``,
    the mark of the run it holds (the job's ``started`` time on the Colab machine; None before the run started)."""

    path: str
    size: int
    vm_size: int | None
    read_at: str | None
    done: bool
    exit_code: int | None
    capped: bool
    run: str | None = None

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


def _read_meta(path: Path) -> dict[str, Any]:
    try:
        meta = json.loads(_meta_path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return meta if isinstance(meta, dict) else {}


def _write_meta(path: Path, document: dict[str, Any]) -> None:
    meta = _meta_path(path)
    temporary = meta.with_name(f"{meta.name}.{os.getpid()}.tmp")
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, PRIVATE_FILE)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        json.dump(document, handle)
    os.replace(temporary, meta)


def _open_locked(path: Path) -> int:
    """``path`` opened for appending (never through a symbolic link) and locked; it is the file the path names once
    the lock is held (a trim may have removed the one opened first)."""
    while True:
        descriptor = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW, PRIVATE_FILE)
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        try:
            if os.stat(path, follow_symlinks=False).st_ino == os.fstat(descriptor).st_ino:
                return descriptor
        except FileNotFoundError:
            pass
        os.close(descriptor)


def _number(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


@_guarded("keep", None)
def keep(name: str, job_id: str, offset: int, data: bytes, vm_size: int, done: bool,
         exit_code: int | None, run: str | None = None) -> None:
    """Add what a read of job ``job_id``'s log on session ``name`` returned (``data``, the log's bytes from
    ``offset``; the log had ``vm_size`` bytes then, and the job had ended when ``done``; ``run``, the run's mark) to
    its copy: the bytes past the copy's end, when the read starts at or before it, up to :data:`JOB_CAP`. A read of
    another run (or, without a mark, of a log shorter than the copy) first empties the copy. Then the copies over
    :data:`TOTAL_CAP` are removed, oldest first. Never raises for a file that cannot be written (one warning)."""
    if not enabled():
        return
    path = copy_path(name, job_id)
    if path is None:
        return
    _private_dirs(path)
    descriptor = _open_locked(path)
    new = b""
    try:
        have = os.fstat(descriptor).st_size
        meta = _read_meta(path)
        stored_run = meta.get("run") if isinstance(meta.get("run"), str) else None
        if (have or meta) and ((run is not None and stored_run != run) or (run is None and vm_size < have)):
            os.ftruncate(descriptor, 0)
            _meta_path(path).unlink(missing_ok=True)
            have, meta, stored_run = 0, {}, None
        if offset > have:
            return  # a read past the copy's end: adding it would leave a gap
        new = data[have - offset:][:max(0, JOB_CAP - have)]
        if new:
            os.write(descriptor, new)
        size = have + len(new)
        if offset + len(data) >= have:  # this read reached the copy's end: what it says of the log is current
            stored_vm = _number(meta.get("vm_size"))
            older = bool(meta) and stored_run == run and (meta.get("done") is True and not done
                                                          or stored_vm is not None and stored_vm > vm_size)
            document = dict(meta) if older else {
                "session": name, "job": job_id, "run": run, "vm_size": vm_size,
                "read_at": ledger.stamp(ledger.utc_now()), "done": done, "exit_code": exit_code}
            known = _number(document.get("vm_size"))
            document["capped"] = size >= JOB_CAP and known is not None and known > size
            _write_meta(path, document)
    finally:
        os.close(descriptor)
    if new:
        _trim(path)


def _trim(spare: Path) -> None:
    """Remove the copies changed longest ago (never ``spare``, one changed within :data:`SPARE_SECONDS` or one
    another process holds) while all copies hold more than :data:`TOTAL_CAP`; remove the temporary files of
    :func:`_write_meta` left more than :data:`SPARE_SECONDS` ago."""
    found = []
    now = time.time()
    for item in COPY_DIR.rglob("*"):
        try:
            info = item.lstat()
        except FileNotFoundError:
            continue
        if _TEMPORARY.fullmatch(item.name) and now - info.st_mtime > SPARE_SECONDS:
            item.unlink(missing_ok=True)
        elif item.suffix == ".log":
            found.append((info.st_mtime, info.st_size, item))
    total = sum(size for _, size, _ in found)
    for changed, size, item in sorted(found):
        if total <= TOTAL_CAP:
            break
        if item == spare or now - changed < SPARE_SECONDS:
            continue
        try:
            descriptor = os.open(item, os.O_RDONLY | os.O_NOFOLLOW)
        except FileNotFoundError:
            continue
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            item.unlink(missing_ok=True)
            _meta_path(item).unlink(missing_ok=True)
            total -= size
        except BlockingIOError:
            continue  # another process writes it
        finally:
            os.close(descriptor)


@_guarded("read", None)
def wanted(name: str, job_id: str) -> tuple[int, str | None] | None:
    """Where ``job wait`` asks the log from and the run its copy holds (the Colab machine reads from byte 0 when it
    has another run), or None when nothing is wanted (copies off, no ledger run)."""
    if not enabled():
        return None
    path = copy_path(name, job_id)
    if path is None:
        return None
    found = find_at(path)
    return (0, None) if found is None else (found.size, found.run)


def find_at(path: Path) -> Copy | None:
    """The :class:`Copy` at ``path``, or None when there is none (it raises :class:`OSError` for a folder that cannot
    be read: the public functions that call it catch that)."""
    try:
        size = path.stat().st_size
    except FileNotFoundError:
        return None
    meta = _read_meta(path)
    run = meta.get("run")
    return Copy(str(path), size, _number(meta.get("vm_size")),
                meta.get("read_at") if isinstance(meta.get("read_at"), str) else None, meta.get("done") is True,
                _number(meta.get("exit_code")), meta.get("capped") is True, run if isinstance(run, str) else None)


@_guarded("read", None)
def find(name: str, job_id: str) -> Copy | None:
    """The copy of job ``job_id``'s log of session ``name``'s latest run, or None."""
    path = copy_path(name, job_id)
    return None if path is None else find_at(path)


@_guarded("read", None)
def find_started(name: str, start: str, job_id: str) -> Copy | None:
    """The copy of job ``job_id``'s log of the session ``name`` that started at ``start`` (a ``START`` folder name,
    :func:`start_word`), or None."""
    if not START_PATTERN.fullmatch(start):
        return None
    return find_at(COPY_DIR / name / start / f"{job_id}.log")


@_guarded("read", list)
def earlier(name: str, job_id: str) -> list[str]:
    """The ``START`` folders of earlier sessions of ``name`` (not its latest run in the ledger) that hold a copy of
    job ``job_id``'s log, the latest first."""
    latest = folder(name)
    base = COPY_DIR / name
    if not base.is_dir():
        return []
    return sorted((item.name for item in base.iterdir()
                   if START_PATTERN.fullmatch(item.name) and item != latest and (item / f"{job_id}.log").is_file()),
                  reverse=True)


@_guarded("read", lambda: (0, None))
def count(name: str) -> tuple[int, Path | None]:
    """How many job log copies session ``name``'s latest run has, and their folder (None: no ledger run)."""
    found = folder(name)
    if found is None:
        return 0, None
    return sum(1 for _ in found.glob("*.log")), found


@_guarded("read", None)
def read(copy: Copy, offset: int = 0) -> bytes | None:
    """The copy's bytes from ``offset`` (0 or more), or None when it cannot be read."""
    descriptor = os.open(copy.path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(descriptor, "rb") as handle:
        handle.seek(offset)
        return handle.read()


@_guarded("read", "how far it reaches cannot be told")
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
