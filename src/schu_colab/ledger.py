"""The local cost ledger: one JSON line per event in :data:`LEDGER`, append-only.

Events (``event`` key, every one with ``name`` and ``time``, an ISO 8601 UTC time):

- ``new``: schu-colab created the session (``hardware``, ``shape``, ``endpoint``);
- ``stop``: schu-colab stopped it;
- ``seen``: schu-colab saw it alive (``colab sessions`` listed it, or a command ran on it: a command through the SSH
  master, a kernel-route cell, ``colab upload``/``download``, an rsync); at most one per session per
  :data:`SEEN_EVERY` seconds, however often the commands poll;
- ``missing``: ``colab sessions`` no longer listed a session schu-colab created and never stopped (or listed another
  machine under its name); once per session (``endpoint``: the machine it had);
- ``job``: schu-colab saw a job end (``id``, ``seconds``, ``started`` as VM epoch seconds).

A session that Colab ended by itself has no ``stop``: it ended between its last ``seen`` (or ``new``) and its
``missing``.

Each line is written with one ``write`` on a file opened with ``O_APPEND``, under an exclusive
``flock``, so parallel schu-colab processes never interleave lines. The ledger only records; it
never stops anything.
"""

from __future__ import annotations

import fcntl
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


def record_seen(names: dict[str, str], now: datetime | None = None) -> None:
    """Record that the sessions in ``names`` (name to endpoint, ``""`` when unknown) are alive; skips a
    session with a ``new`` or ``seen`` event in the last :data:`SEEN_EVERY` seconds."""
    if not names:
        return
    now = now or utc_now()
    latest: dict[str, datetime] = {}
    for event in recent():
        if event.get("event") in ("new", "seen") and event["name"] in names:
            latest[event["name"]] = max(latest.get(event["name"], datetime.min.replace(tzinfo=timezone.utc)),
                                        _time(event))
    for name, endpoint in names.items():
        if name not in latest or (now - latest[name]).total_seconds() >= SEEN_EVERY:
            event = {"event": "seen", "name": name, "time": stamp(now)}
            if endpoint:
                event["endpoint"] = endpoint
            append(event)


def record_missing(listed: dict[str, str], now: datetime | None = None) -> None:
    """Record a ``missing`` event for each session schu-colab created and never stopped that is not in ``listed``
    (what ``colab sessions`` lists now: name to endpoint), or is listed on another machine, unless it already has
    one after its last ``seen``."""
    for run in latest_runs(read()).values():
        if run.stop is None and run.missing is None and (run.name not in listed or not run.same_vm(listed[run.name])):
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
    """One session schu-colab created: its ``new`` event, its ``stop`` (if any), the last time it was seen
    alive, the first time it was seen missing after that (None while it was not, or when it answered again), and the
    jobs seen ending on it."""

    name: str
    hardware: str
    shape: str
    endpoint: str
    start: datetime
    stop: datetime | None = None
    last_seen: datetime | None = None
    missing: datetime | None = None
    jobs: list[dict[str, Any]] = field(default_factory=list)

    @property
    def last_alive(self) -> datetime:
        """The last time schu-colab saw it alive: its last ``seen`` or ``job`` event, else its ``new``."""
        return self.last_seen or self.start

    def same_vm(self, endpoint: str) -> bool:
        """Whether a session with ``endpoint`` can be this run (an unknown endpoint on either side matches)."""
        return not endpoint or not self.endpoint or endpoint == self.endpoint


def runs(events: Iterable[dict[str, Any]]) -> list[Run]:
    """The sessions schu-colab created, oldest first. Events of a name belong to its latest ``new``;
    those after its ``stop``, or seen on another VM, belong to a session schu-colab did not create."""
    found: list[Run] = []
    open_runs: dict[str, Run] = {}
    for event in sorted(events, key=_time):
        kind, name, moment = event.get("event"), event["name"], _time(event)
        if kind == "new":
            run = Run(name, str(event.get("hardware", "")), str(event.get("shape", "")), str(event.get("endpoint", "")),
                      moment)
            found.append(run)
            open_runs[name] = run
            continue
        run = open_runs.get(name)
        if run is None:
            continue
        if kind == "stop":
            run.stop = moment
            del open_runs[name]
        elif kind == "seen" and run.same_vm(str(event.get("endpoint", ""))):
            run.last_seen, run.missing = moment, None
        elif kind == "missing" and run.missing is None:
            run.missing = moment
        elif kind == "job":
            run.jobs.append(event)
            run.last_seen, run.missing = moment, None
    return found


def latest_runs(events: Iterable[dict[str, Any]]) -> dict[str, Run]:
    """The latest :class:`Run` of each session name in ``events``."""
    return {run.name: run for run in runs(events)}
