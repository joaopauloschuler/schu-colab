"""The local cost ledger: one JSON line per event in :data:`LEDGER`, append-only.

Events (``event`` key, every one with ``name`` and ``time``, an ISO 8601 UTC time):

- ``new``: schu-colab created the session (``hardware``, ``shape``, ``endpoint``);
- ``stopping``: ``schu-colab stop`` is about to run ``colab stop`` on it; followed by ``stop`` when Colab no longer
  lists it after that, or by ``stop-failed`` when it still does (or the stop was cut short);
- ``stop``: schu-colab stopped it;
- ``seen``: schu-colab saw it alive (``colab sessions`` listed it, or a command ran on it: a command through the SSH
  master, a kernel-route cell, ``colab upload``/``download``, an rsync); at most one per session per
  :data:`SEEN_EVERY` seconds, however often the commands poll;
- ``missing``: two listings of ``colab sessions`` :data:`schu_colab.sessions.CONFIRM_PAUSE` apart no longer listed a
  session schu-colab created and never stopped (nor was stopping), neither under its name on its machine nor its
  machine under another name (the colab CLI lists a session it has no record of as ``[?] ENDPOINT``); once per
  session until a later ``seen`` (``endpoint``: the machine it had);
- ``job``: schu-colab saw a job end (``id``, ``seconds``, ``started`` as VM epoch seconds).

A session that ended without ``schu-colab stop`` (by Colab, or by ``colab stop`` or the Colab web page) has no
``stop``: it ended between its last ``seen`` (or ``new``) and its ``missing``.

:func:`current` (each name's latest run, for the checks made on every listing) reads only the ledger's lines after
the ones an index file beside it (``ledger.jsonl.runs.json``) already sums up; the index is rebuilt from the whole
ledger when it is missing or does not match the ledger's start and the bytes before the offset it covers.

Each line is written with one ``write`` on a file opened with ``O_APPEND``, under an exclusive
``flock``, so parallel schu-colab processes never interleave lines. The ledger only records; it
never stops anything.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import sys
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

#: The ledger file (``$XDG_DATA_HOME/schu-colab/ledger.jsonl``, default under ``~/.local/share``).
LEDGER = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "schu-colab" / "ledger.jsonl"
#: A ``seen`` event is written at most this often per session.
SEEN_EVERY = 60.0
#: How much of the ledger's end the ``seen`` throttle and the job check read (bytes).
RECENT_BYTES = 1 << 20
#: The bytes at the ledger's start and before the index's offset that must match for :func:`current` to trust it.
CHECK_BYTES = 512


def utc_now() -> datetime:
    """The current time, in UTC."""
    return datetime.now(timezone.utc)


def stamp(moment: datetime) -> str:
    """``moment`` as the ledger writes it: ISO 8601 in UTC, whole seconds."""
    return moment.astimezone(timezone.utc).replace(microsecond=0).isoformat()


def parse_time(text: str) -> datetime:
    """An ISO 8601 time; a time without a zone is local time."""
    moment = datetime.fromisoformat(text.strip().replace("Z", "+00:00"))
    return moment.astimezone(timezone.utc)


def append(event: dict[str, Any], path: Path | None = None) -> None:
    """Append ``event`` as one line. A ledger that cannot be written gives a warning on stderr, not an error
    (the command that called this has already done its work)."""
    path = path or LEDGER
    line = (json.dumps(event, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX)
            os.write(descriptor, line)
        finally:
            os.close(descriptor)  # closing releases the lock
    except OSError as error:
        print(f"warning: cannot write the cost ledger {path}: {error}", file=sys.stderr, flush=True)


def _parse_lines(lines: Iterable[str]) -> list[dict[str, Any]]:
    events = []
    for line in lines:
        try:
            event = json.loads(line)
        except ValueError:
            continue  # a torn or foreign line
        if isinstance(event, dict) and isinstance(event.get("name"), str) and isinstance(event.get("time"), str):
            events.append(event)
    return events


def read(path: Path | None = None) -> list[dict[str, Any]]:
    """Every event in the ledger, oldest first (none when it does not exist)."""
    path = path or LEDGER
    try:
        return _parse_lines(path.read_text(encoding="utf-8", errors="replace").splitlines())
    except FileNotFoundError:
        return []


def recent(path: Path | None = None, size: int = RECENT_BYTES) -> list[dict[str, Any]]:
    """The events in the last ``size`` bytes of the ledger (the first, possibly cut, line is dropped)."""
    path = path or LEDGER
    try:
        with path.open("rb") as handle:
            end = handle.seek(0, os.SEEK_END)
            handle.seek(max(0, end - size))
            data = handle.read()
    except FileNotFoundError:
        return []
    lines = data.decode("utf-8", errors="replace").splitlines()
    return _parse_lines(lines[1:] if end > size else lines)


def record_new(name: str, hardware: str, shape: str, endpoint: str, now: datetime | None = None) -> None:
    """Record that schu-colab created the session ``name``."""
    append({"event": "new", "name": name, "hardware": hardware, "shape": shape, "endpoint": endpoint,
            "time": stamp(now or utc_now())})


def record_stop(name: str, now: datetime | None = None) -> None:
    """Record that schu-colab stopped the session ``name``."""
    append({"event": "stop", "name": name, "time": stamp(now or utc_now())})


def record_stopping(name: str, now: datetime | None = None) -> None:
    """Record that ``schu-colab stop`` is about to run ``colab stop`` on the session ``name``."""
    append({"event": "stopping", "name": name, "time": stamp(now or utc_now())})


def record_stop_failed(name: str, now: datetime | None = None) -> None:
    """Record that the ``schu-colab stop`` of the session ``name`` (its ``stopping``) did not stop it."""
    append({"event": "stop-failed", "name": name, "time": stamp(now or utc_now())})


def record_seen(names: dict[str, str], now: datetime | None = None) -> None:
    """Record that the sessions in ``names`` (name to endpoint, ``""`` when unknown) are alive; skips a
    session with a ``new`` or ``seen`` event in the last :data:`SEEN_EVERY` seconds, unless a ``missing`` event of it
    follows that one."""
    if not names:
        return
    now = now or utc_now()
    latest: dict[str, tuple[tuple[datetime, int], str]] = {}
    for index, event in enumerate(recent()):
        if event.get("event") in ("new", "seen", "missing") and event["name"] in names:
            key = (_time(event), index)
            if event["name"] not in latest or key >= latest[event["name"]][0]:
                latest[event["name"]] = (key, event["event"])
    for name, endpoint in names.items():
        found = latest.get(name)
        if found is None or found[1] == "missing" or (now - found[0][0]).total_seconds() >= SEEN_EVERY:
            event = {"event": "seen", "name": name, "time": stamp(now)}
            if endpoint:
                event["endpoint"] = endpoint
            append(event)


def unlisted(listed: dict[str, str], endpoints: Iterable[str], path: Path | None = None) -> list[Run]:
    """The sessions schu-colab created and has neither stopped nor is stopping, not yet recorded missing, that a
    listing of ``colab sessions`` does not show: ``listed`` (name to endpoint) lacks the name on a machine that can be
    theirs, and ``endpoints`` (every listed machine, ``[?]`` lines included) lacks their machine."""
    endpoints = set(endpoints)
    return [run for run in current(path).values()
            if run.stop is None and run.stopping is None and run.missing is None
            and not (run.name in listed and run.same_vm(listed[run.name]))
            and not (run.endpoint and run.endpoint in endpoints)]


def listed_without_name(listing: Iterable[tuple[str, str]], path: Path | None = None) -> dict[str, tuple[str, str]]:
    """The sessions schu-colab created and never stopped whose machine ``listing`` (``(name, endpoint)`` pairs of
    ``colab sessions``) shows under another name, mostly ``?`` (the colab CLI has dropped its record of the session):
    name to ``(endpoint, listed name)``."""
    by_endpoint = {endpoint: name for name, endpoint in listing}
    return {run.name: (run.endpoint, by_endpoint[run.endpoint]) for run in current(path).values()
            if run.stop is None and run.endpoint and by_endpoint.get(run.endpoint, run.name) != run.name}


def record_missing(missing: Iterable[Run], now: datetime | None = None) -> None:
    """Record a ``missing`` event for each run in ``missing`` (:func:`unlisted` in two listings)."""
    for run in missing:
        append({"event": "missing", "name": run.name, "endpoint": run.endpoint, "time": stamp(now or utc_now())})


def record_jobs(name: str, ended: Iterable[tuple[str, float | None, float | None]], now: datetime | None = None) -> None:
    """Record the ended jobs ``(id, seconds, started)`` of session ``name`` not recorded yet (checked
    against the ledger's last :data:`RECENT_BYTES`)."""
    ended = list(ended)
    if not ended:
        return
    known = {(event["name"], event.get("id"), event.get("started")) for event in recent() if event.get("event") == "job"}
    for job_id, seconds, started in ended:
        if (name, job_id, started) not in known:
            append({"event": "job", "name": name, "id": job_id, "seconds": seconds, "started": started,
                    "time": stamp(now or utc_now())})


def _time(event: dict[str, Any]) -> datetime:
    return parse_time(event["time"])


@dataclass
class Run:
    """One session schu-colab created: its ``new`` event, its ``stop`` (if any), the time a ``schu-colab stop`` of it
    began and has not ended (``stopping``), the last time it was seen alive, the first time it was seen missing after
    that (None while it was not, or when it answered again), and the jobs seen ending on it."""

    name: str
    hardware: str
    shape: str
    endpoint: str
    start: datetime
    stop: datetime | None = None
    last_seen: datetime | None = None
    missing: datetime | None = None
    jobs: list[dict[str, Any]] = field(default_factory=list)
    stopping: datetime | None = None

    @property
    def last_alive(self) -> datetime:
        """The last time schu-colab saw it alive: its last ``seen`` or ``job`` event, else its ``new``."""
        return self.last_seen or self.start

    def same_vm(self, endpoint: str) -> bool:
        """Whether a session with ``endpoint`` can be this run (an unknown endpoint on either side matches)."""
        return not endpoint or not self.endpoint or endpoint == self.endpoint


_TIMES = ("start", "stop", "last_seen", "missing", "stopping")


def _apply(latest: dict[str, Run], event: dict[str, Any]) -> Run | None:
    """Fold ``event`` into ``latest`` (each name's latest run); returns the new :class:`Run` of a ``new`` event.
    Events after a run's ``stop``, or seen on another VM, belong to a session schu-colab did not create."""
    kind, name, moment = event.get("event"), event["name"], _time(event)
    if kind == "new":
        run = Run(name, str(event.get("hardware", "")), str(event.get("shape", "")), str(event.get("endpoint", "")),
                  moment)
        latest[name] = run
        return run
    run = latest.get(name)
    if run is None or run.stop is not None:
        return None
    if kind == "stop":
        run.stop, run.stopping = moment, None
    elif kind == "stopping":
        run.stopping = moment
    elif kind == "stop-failed":
        run.stopping = None
    elif kind == "seen" and run.same_vm(str(event.get("endpoint", ""))):
        run.last_seen, run.missing = moment, None
    elif kind == "missing" and run.missing is None:
        run.missing = moment
    elif kind == "job":
        run.jobs.append(event)
        run.last_seen, run.missing = moment, None
    return None


def runs(events: Iterable[dict[str, Any]]) -> list[Run]:
    """The sessions schu-colab created, oldest first. Events of a name belong to its latest ``new``;
    those after its ``stop``, or seen on another VM, belong to a session schu-colab did not create."""
    found: list[Run] = []
    latest: dict[str, Run] = {}
    for event in sorted(events, key=_time):
        run = _apply(latest, event)
        if run is not None:
            found.append(run)
    return found


def latest_runs(events: Iterable[dict[str, Any]]) -> dict[str, Run]:
    """The latest :class:`Run` of each session name in ``events``."""
    return {run.name: run for run in runs(events)}


def _index_path(path: Path) -> Path:
    return path.with_name(path.name + ".runs.json")


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _checks(handle: Any, offset: int) -> tuple[str, str]:
    handle.seek(0)
    head = handle.read(min(CHECK_BYTES, offset))
    handle.seek(max(0, offset - CHECK_BYTES))
    return _digest(head), _digest(handle.read(offset - max(0, offset - CHECK_BYTES)))


def _load_index(index: Path, handle: Any, end: int) -> tuple[dict[str, Run], int]:
    try:
        document = json.loads(index.read_text(encoding="utf-8"))
        offset = int(document["offset"])
        if not 0 < offset <= end or _checks(handle, offset) != (document["head"], document["tail"]):
            return {}, 0
        latest = {}
        for name, fields in document["runs"].items():
            times = {key: parse_time(fields[key]) if fields.get(key) else None for key in _TIMES}
            latest[name] = Run(name, fields["hardware"], fields["shape"], fields["endpoint"], **times)  # type: ignore[arg-type]
        return latest, offset
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return {}, 0


def _save_index(index: Path, latest: dict[str, Run], offset: int, checks: tuple[str, str]) -> None:
    runs_document = {name: {"hardware": run.hardware, "shape": run.shape, "endpoint": run.endpoint,
                            **{key: stamp(getattr(run, key)) if getattr(run, key) else None for key in _TIMES}}
                     for name, run in latest.items()}
    temporary = index.with_name(f"{index.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(json.dumps({"offset": offset, "head": checks[0], "tail": checks[1], "runs": runs_document},
                                        separators=(",", ":")), encoding="utf-8")
        os.replace(temporary, index)
    except OSError:
        temporary.unlink(missing_ok=True)


def current(path: Path | None = None) -> dict[str, Run]:
    """Each session name's latest :class:`Run`, as :func:`latest_runs` of :func:`read` gives it but without
    ``jobs``: from the index beside the ledger and the ledger's lines after the offset the index covers (the index is
    then moved to the ledger's end; rebuilt from the whole ledger when missing or not matching it). Events appended
    out of time order across two reads are folded in the order they were appended."""
    path = path or LEDGER
    try:
        handle = path.open("rb")
    except FileNotFoundError:
        return {}
    index = _index_path(path)
    with handle:
        end = handle.seek(0, os.SEEK_END)
        latest, offset = _load_index(index, handle, end)
        handle.seek(offset)
        data = handle.read(end - offset)
        whole = data.rfind(b"\n") + 1
        if whole:
            events = _parse_lines(data[:whole].decode("utf-8", errors="replace").splitlines())
            for event in sorted(events, key=_time):
                _apply(latest, event)
            for run in latest.values():
                run.jobs = []
            _save_index(index, latest, offset + whole, _checks(handle, offset + whole))
    return latest
