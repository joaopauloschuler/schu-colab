"""``schu-colab cost``: hours and compute units per session, from the ledger and ``colab sessions``.

A session's hours run from its ``new`` event to its ``stop``, to now while ``colab sessions`` lists
it (also as ``[?]`` on its machine), or (when Colab no longer lists it and schu-colab never stopped it: "ended by
Colab between T1 and T2", which covers an end by ``colab stop`` or the Colab web page too) to T1, the last time schu-colab saw it alive; T2 is the first time schu-colab saw it missing
(the ledger's ``missing`` event), so the true end, and its bill, lie between the two. Units are
hours times the rate: for the one running session when ``colab usage`` counts one active session, the rate Colab
reports (:func:`reported_rate`); else :data:`schu_colab.sessions.COST_PER_HOUR`. The ledger records events, not
charges, so every past session is counted again at today's table rate. A listed session with no ``new`` in the
ledger has an unknown start; it gets no hours. The balance comes from ``colab usage``. This only
reads and reports; it stops nothing.
"""

from __future__ import annotations

import argparse
import re
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any

from schu_colab import ledger, runlimit, sessions
from schu_colab.errors import SchuColabError
from schu_colab.process import find_program, last_line, run_command

USAGE_SECONDS = 60.0
#: The time limit of the ``colab usage`` call that reads the rate for ``list``, ``status`` and ``new``.
RATE_SECONDS = 15.0
STOPPED = "stopped"
RUNNING = "running"
ENDED_BY_COLAB = "ended by Colab"
UNKNOWN_START = "unknown start"
_BALANCE = re.compile(r"balance:\s*(?P<value>-?[\d.,]+)", re.IGNORECASE)
_RATE = re.compile(r"usage rate:\s*(?P<value>-?[\d.,]+)", re.IGNORECASE)
_ACTIVE = re.compile(r"active assignments:\s*(?P<value>\d+)", re.IGNORECASE)


@dataclass(frozen=True)
class JobCost:
    """One job seen ending: its id and run time in seconds (None when not known)."""

    id: str
    seconds: float | None


@dataclass(frozen=True)
class SessionCost:
    """One session: ``state`` is stopped, running, ended by Colab or unknown start. ``hours`` and ``units`` are None
    when they cannot be known; ``approximate`` when the rate is; ``rate_source`` is ``table``
    (:data:`schu_colab.sessions.COST_PER_HOUR`) or :data:`schu_colab.sessions.REPORTED`. A running session has its
    age and the hours left before Colab's limit on continuous run (:func:`schu_colab.runlimit.fields`). For a session
    ended by Colab, ``end`` is ``last_seen`` (the last time seen alive, where its hours stop) and ``missing_since`` the
    first time seen missing (None in a ledger written before ``missing`` events existed)."""

    name: str
    hardware: str
    shape: str
    state: str
    start: str | None
    end: str | None
    hours: float | None
    units_per_hour: float | None
    units: float | None
    approximate: bool
    jobs: list[JobCost] = field(default_factory=list)
    last_seen: str | None = None
    missing_since: str | None = None
    rate_source: str = "table"
    age_hours: float | None = None
    limit_hours: float | None = None
    hours_left: float | None = None


@dataclass(frozen=True)
class Usage:
    """What ``colab usage`` reports for the account: balance and current rate in compute units."""

    balance: float | None
    rate_per_hour: float | None
    active: int | None


@dataclass(frozen=True)
class CostReport:
    """Every session matched by the query, their total hours and units (sessions with known hours
    only), and the account's :class:`Usage` (None when ``colab usage`` failed)."""

    sessions: list[SessionCost]
    total_hours: float
    total_units: float
    approximate: bool
    usage: Usage | None
    since: str | None
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def parse_usage(text: str) -> Usage | None:
    """``colab usage`` output (``Current balance: 1768.30 compute units`` ...) as :class:`Usage`."""
    def number(pattern: re.Pattern[str]) -> float | None:
        match = pattern.search(text)
        return float(match["value"].replace(",", "")) if match else None

    balance, rate = number(_BALANCE), number(_RATE)
    if balance is None and rate is None:
        return None
    active = _ACTIVE.search(text)
    return Usage(balance, rate, int(active["value"]) if active else None)


def account_usage(seconds: float = USAGE_SECONDS) -> tuple[Usage | None, str]:
    """The account's :class:`Usage` from ``colab usage`` (a time limit of ``seconds``), or None and the reason it is
    missing."""
    colab = find_program("colab")
    if colab is None:
        return None, "the colab CLI is not on PATH"
    result = run_command([colab, "usage"], seconds)
    usage = parse_usage(result.output) if result.ok else None
    if usage is None:
        return None, f"`colab usage` gave no balance: {last_line(result.output) or f'exit {result.returncode}'}"
    return usage, ""


def reported_rate() -> float | None:
    """The rate Colab reports for the one session running on the account: the ``Usage rate`` of ``colab usage`` when
    it counts one active assignment (the account's rate is then that session's); None otherwise or when ``colab
    usage`` fails (its time limit is :data:`RATE_SECONDS`, so that ``list``, ``status`` and ``new`` are not held up
    long when it hangs). One call of ``colab usage`` (it only reads)."""
    usage, _ = account_usage(RATE_SECONDS)
    return usage.rate_per_hour if usage is not None and usage.active == 1 else None


def rate(hardware: str, shape: str) -> tuple[float | None, bool]:
    """Units per hour for ``hardware``/``shape`` and whether that rate is approximate."""
    found = sessions.COST_PER_HOUR.get((hardware.upper(), shape))
    return (found[0], found[1] == "approximate") if found else (None, False)


def _round(value: float | None, digits: int) -> float | None:
    return None if value is None else round(value, digits)


def _session_cost(run: ledger.Run, state: str, end: datetime, since: datetime | None,
                  reported: float | None = None) -> SessionCost:
    start = max(run.start, since) if since else run.start
    hours = max(0.0, (end - start).total_seconds() / 3600)
    per_hour, approximate = rate(run.hardware, run.shape)
    source = "table"
    if reported is not None:
        per_hour, approximate, source = reported, False, sessions.REPORTED
    jobs = [JobCost(str(job.get("id", "")), job.get("seconds")) for job in run.jobs
            if since is None or ledger.parse_time(job["time"]) >= since]
    ended = state == ENDED_BY_COLAB
    age = runlimit.fields(run.hardware, runlimit.age_hours(run.start, end)) if state == RUNNING else {}
    return SessionCost(run.name, run.hardware, run.shape, state, ledger.stamp(run.start), ledger.stamp(end),
                       round(hours, 3), per_hour, _round(per_hour * hours if per_hour is not None else None, 3),
                       approximate, jobs, ledger.stamp(run.last_alive) if ended else None,
                       ledger.stamp(run.missing) if ended and run.missing else None, source, **age)


def match_listed(runs: Iterable[ledger.Run], listed: list[sessions.SessionInfo]) -> dict[str, ledger.Run]:
    """The open run (no ``stop``) of each listed session, by its endpoint: matched by name on a machine that can be
    the run's, or by the run's machine listed under another name (``[?]``: the colab CLI has dropped its record of
    the session). A listed session without one has an unknown start."""
    latest: dict[str, ledger.Run] = {}
    for run in runs:
        latest[run.name] = run
    by_endpoint = {run.endpoint: run for run in latest.values() if run.stop is None and run.endpoint}
    found = {}
    for info in listed:
        run = latest.get(info.name)
        if run is not None and run.stop is None and run.same_vm(info.endpoint):
            found[info.endpoint] = run
        elif info.endpoint in by_endpoint:
            found[info.endpoint] = by_endpoint[info.endpoint]
    return found


def build_report(events: list[dict[str, Any]], listed: list[sessions.SessionInfo], now: datetime,
                 name: str | None = None, since: datetime | None = None, usage: Usage | None = None,
                 notes: list[str] | None = None) -> CostReport:
    """The :class:`CostReport` for ledger ``events`` and the sessions Colab lists now (pure; no calls). When Colab
    lists one session and ``usage`` counts one active session, that session's rate is the one ``usage`` reports."""
    runs = ledger.runs(events)
    alive = match_listed(runs, listed)
    running = {id(run) for run in alive.values()}
    reported = (usage.rate_per_hour if usage is not None and usage.active == 1 and len(listed) == 1 else None)
    costs: list[SessionCost] = []
    for run in runs:
        if name is not None and run.name != name:
            continue
        if run.stop is not None:
            state, end = STOPPED, run.stop
        elif id(run) in running:
            state, end = RUNNING, now
        elif run.stopping is not None:  # a `schu-colab stop` that did not record its end, and Colab no longer lists it
            state, end = STOPPED, run.stopping
        else:
            state, end = ENDED_BY_COLAB, run.last_alive
        if since is not None and end < since:
            continue
        costs.append(_session_cost(run, state, end, since, reported if state == RUNNING else None))
    for info in listed:
        if info.endpoint not in alive and (name is None or info.name == name):
            per_hour, approximate = rate(info.hardware, info.shape)
            source = "table"
            if reported is not None:
                per_hour, approximate, source = reported, False, sessions.REPORTED
            costs.append(SessionCost(info.name, info.hardware, info.shape, UNKNOWN_START, None, None, None,
                                     per_hour, None, approximate, rate_source=source))
    known = [cost for cost in costs if cost.hours is not None]
    priced = [cost for cost in known if cost.units is not None]
    return CostReport(costs, round(sum(cost.hours or 0.0 for cost in known), 3),
                      round(sum(cost.units or 0.0 for cost in priced), 3),
                      any(cost.approximate for cost in priced), usage, ledger.stamp(since) if since else None,
                      list(notes or []))


def cost(name: str | None = None, since: str | datetime | None = None) -> CostReport:
    """The cost of the sessions schu-colab created (all, or the one called ``name``), counted from
    ``since`` (an ISO date or time, local time when no zone is given) when given. Reads the ledger,
    ``colab sessions`` and ``colab usage``; changes nothing but a ``seen`` line in the ledger."""
    if isinstance(since, str):
        try:
            since = ledger.parse_time(since)
        except ValueError:
            raise SchuColabError(f"bad --since {since!r}: use a date like 2026-11-25 or a time like 2026-11-25T14:00",
                                 "schu-colab cost --help") from None
    listed = sessions.list_sessions()
    usage, reason = account_usage()
    notes = [reason] if reason else []
    return build_report(ledger.read(), listed, ledger.utc_now(), name, since, usage, notes)


def recently_ended(listed: list[sessions.SessionInfo], now: datetime | None = None,
                   hours: float = sessions.ENDED_LIST_HOURS) -> list[SessionCost]:
    """The sessions schu-colab created and never stopped that Colab no longer lists (``listed``: what it lists now)
    and that were last seen alive within ``hours`` before ``now``."""
    now = now or ledger.utc_now()
    report = build_report(ledger.read(), listed, now)
    return [item for item in report.sessions if item.state == ENDED_BY_COLAB and item.last_seen is not None
            and (now - ledger.parse_time(item.last_seen)).total_seconds() <= hours * 3600]


def hours_so_far(listed: list[sessions.SessionInfo],
                 now: datetime | None = None) -> dict[str, tuple[str, float, float | None]]:
    """The name schu-colab created it under, hours and units so far of each listed session schu-colab created (by
    endpoint); others are left out."""
    now = now or ledger.utc_now()
    found = {}
    for endpoint, run in match_listed(ledger.current().values(), listed).items():
        hours = runlimit.age_hours(run.start, now)
        per_hour, _ = rate(run.hardware, run.shape)
        found[endpoint] = (run.name, round(hours, 3), _round(per_hour * hours if per_hour is not None else None, 3))
    return found


def _number(value: float | None, digits: int = 2) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def _when(text: str | None) -> str:
    return ledger.parse_time(text).astimezone().strftime("%Y-%m-%d %H:%M") if text else "?"


def ended_text(item: dict[str, Any]) -> str:
    """``ended by Colab between T1 and T2`` for a session that ended without ``schu-colab stop`` (a
    :class:`SessionCost` as JSON); the label keeps its short form, the help of ``cost`` says what it covers."""
    if item["missing_since"] is None:
        return f"ended by Colab after {_when(item['last_seen'])} (first seen missing: not recorded)"
    return f"ended by Colab between {_when(item['last_seen'])} and {_when(item['missing_since'])}"


def format_report(document: dict[str, Any]) -> str:
    """The report as text: one line per session (and its jobs), the total, and the account balance."""
    lines = []
    for item in document["sessions"]:
        approx = "~" if item["approximate"] else ""
        where = f"{item['hardware'] or '?'} {item['shape'] or '?'}"
        if item["state"] == UNKNOWN_START:
            span = "unknown start (not created by schu-colab), age unknown; still listed"
        elif item["state"] == ENDED_BY_COLAB:
            span = f"{_when(item['start'])} -> {_when(item['end'])} {ended_text(item)}, counted to the first"
        elif item["state"] == RUNNING:
            span = f"{_when(item['start'])} -> {_when(item['end'])} running, {runlimit.text(item)}"
        else:
            span = f"{_when(item['start'])} -> {_when(item['end'])} {item['state']}"
        rated = (f" at {item['units_per_hour']:g} units/h ({item['rate_source']})"
                 if item["rate_source"] == sessions.REPORTED else "")
        lines.append(f"{item['name']:<16} {where:<14} {span} | {_number(item['hours'])} h | "
                     f"{approx}{_number(item['units'])} units{rated}")
        lines += [f"    job {job['id']}: {_number(job['seconds'], 0)} s" for job in item["jobs"]]
    if not lines:
        lines.append("no sessions in the ledger" + (" since " + _when(document["since"]) if document["since"] else ""))
    approx = "~" if document["approximate"] else ""
    lines.append(f"total: {document['total_hours']:.2f} h, {approx}{document['total_units']:.2f} units"
                 + (f" (since {_when(document['since'])})" if document["since"] else "")
                 + ("; ~ = approximate rate" if document["approximate"] else ""))
    usage = document["usage"]
    if usage:
        active = "?" if usage["active"] is None else usage["active"]
        lines.append(f"account (colab usage): balance {_number(usage['balance'])} units, "
                     f"rate now {_number(usage['rate_per_hour'])} units/h, {active} active")
    lines += [f"note: {note}" for note in document["notes"]]
    return "\n".join(lines)


def _run_cost(args: argparse.Namespace) -> dict[str, Any]:
    if args.name is not None:
        sessions.check_name(args.name)
    return {"command": "cost", "ok": True, **cost(args.name, args.since).as_dict()}


def add_parser(subparsers: argparse._SubParsersAction, parent: argparse.ArgumentParser) -> None:
    """Register ``schu-colab cost``."""
    command = subparsers.add_parser("cost", parents=[parent], help="hours and compute units per session (only reads)",
                                    description="Hours and compute units per session, from schu-colab's ledger and "
                                                "`colab sessions`, plus the balance from `colab usage`. A "
                                                "listed session schu-colab did not create shows as 'unknown start', "
                                                "without hours. One it created and never stopped, which Colab no longer "
                                                "lists, shows as 'ended by Colab between T1 and T2' (T1: the last "
                                                "time schu-colab saw it alive; T2: the first time it saw it missing) "
                                                "and counts up to T1, so its true hours lie between the two. 'ended "
                                                "by Colab' means ended without `schu-colab stop`: by Colab, or by "
                                                "`colab stop` or the Colab web page. One whose machine Colab lists "
                                                "without its name ([?]) still runs and is counted to now. Units are "
                                                "hours times the rate: for the one running session when `colab usage` "
                                                "counts one active session, the rate Colab reports there (shown as "
                                                "'(colab usage)'); else schu-colab's table (~ = approximate). The "
                                                "ledger records events, not charges, so past sessions are counted "
                                                "again at today's table rate. A running session shows its age and, "
                                                f"for an L4, the hours left before {runlimit.LIMIT_SOURCE} "
                                                f"({runlimit.NOT_GUARANTEED}).")
    command.add_argument("name", metavar="NAME", nargs="?", help="only this session")
    command.add_argument("--since", metavar="DATE", help="count from this date or time (ISO; local time without a zone)")
    command.set_defaults(handler=_run_cost, render=format_report)
