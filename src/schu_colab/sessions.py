"""Colab sessions: ``new``, ``list``, ``status`` and ``stop``, on top of ``colab new/sessions/stop``.

Only :func:`new_session` creates a session, and only :func:`stop_session` stops one, each by an
explicit name. ``list`` and ``status`` only read ``colab sessions``.
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

from schu_colab import ledger, runlimit
from schu_colab.doctor import COLAB_INSTALL_FIX
from schu_colab.errors import GONE_EXIT, SchuColabError
from schu_colab.process import CommandResult, find_program, last_line, run_command

#: The ``--gpu`` choices; CPU means ``colab new`` without ``--gpu``.
HARDWARE_CHOICES = ("L4", "G4", "T4", "A100", "H100", "CPU")
#: Accelerators with one machine shape: ``colab new --help`` says ``--high-mem`` is ignored for them.
SINGLE_SHAPE = frozenset({"L4"})
#: ``colab new`` took from 8 s to 3 min in schu-video-generator; this cuts a hung call.
NEW_SECONDS = 600.0
SESSIONS_SECONDS = 90.0
STOP_SECONDS = 120.0
#: The tries of ``colab new`` and the pause before each retry (schu-video-generator saw four HTTP
#: 503s in a row for an L4).
NEW_ATTEMPTS = 4
RETRY_PAUSES = (30.0, 60.0, 120.0)
#: What ``colab new`` prints when Google has no machine of that kind free.
_NO_CAPACITY = re.compile(r"\b503\b|service unavailable|capacity", re.IGNORECASE)
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_SESSION_LINE = re.compile(r"\s*\[(?P<name>[^\]]+)\]\s+(?P<endpoint>[^\s|]+)\s*(?P<rest>.*)$")
_FIELD = re.compile(r"\|\s*(?P<key>[^:|]+?)\s*:\s*(?P<value>[^|]*?)\s*(?=\||$)")
#: The line ``colab sessions`` (colab 0.8.0, ``sessions_command``) prints when the account has no session.
EMPTY_LISTING = "[colab] No active sessions found on server."
#: The pause before ``colab sessions`` is read a second time to confirm that a session left the list.
CONFIRM_PAUSE = 5.0
#: The :class:`SchuColabError` kind of a ``colab sessions`` that failed or whose output cannot be read.
LISTING_FAILED = "colab-sessions-failed"

#: The ``cost_source`` of a rate that ``colab usage`` reported for the one running session.
REPORTED = "colab usage"
#: ``list`` shows a session Colab ended for this long after it was last seen.
ENDED_LIST_HOURS = 24.0
#: Colab compute units per hour, keyed by (hardware, shape): the estimate for a session whose rate Colab does not
#: report (:func:`schu_colab.costs.reported_rate` gives Colab's own for the one running session).
#: Measured: L4 2.73 (`colab usage` with an L4 session the only one, 2026-12-03 and 2026-12-04, and the balance
#: falling 6.35 units over the 2.33 h of the L4 session qg-l4c on 2026-12-04, 2.73 units/h); CPU Standard 0.08 and
#: CPU High-RAM 0.26 (`colab usage` with that session the only one, owner's account). The others are "approximate":
#: rates reported publicly for Colab Pro, not measured by this project.
COST_PER_HOUR: dict[tuple[str, str], tuple[float, str]] = {
    ("L4", "Standard"): (2.73, "measured"),
    ("CPU", "Standard"): (0.08, "measured"),
    ("CPU", "High-RAM"): (0.26, "measured"),
    ("T4", "Standard"): (1.8, "approximate"),
    ("T4", "High-RAM"): (1.9, "approximate"),
    ("A100", "Standard"): (11.8, "approximate"),
    ("A100", "High-RAM"): (12.0, "approximate"),
    ("H100", "Standard"): (18.0, "approximate"),
    ("H100", "High-RAM"): (18.3, "approximate"),
}

Say = Callable[[str], None]


@dataclass(frozen=True)
class SessionInfo:
    """One line of ``colab sessions``: ``fields`` holds every ``Key: Value`` pair after the endpoint."""

    name: str
    endpoint: str
    fields: dict[str, str] = field(default_factory=dict)

    @property
    def hardware(self) -> str:
        return self.fields.get("Hardware", "")

    @property
    def shape(self) -> str:
        return self.fields.get("Shape", "")

    @property
    def gpu(self) -> bool:
        """True for a GPU session (``Variant: GPU``, or a GPU name as the hardware)."""
        return self.fields.get("Variant", "").upper() == "GPU" or self.hardware.upper() in HARDWARE_CHOICES[:-1]

    def as_dict(self) -> dict[str, Any]:
        """The session as JSON: uptime only when Colab reports one; cost from :data:`COST_PER_HOUR`."""
        cost = COST_PER_HOUR.get((self.hardware.upper(), self.shape))
        document: dict[str, Any] = {
            "name": self.name, "endpoint": self.endpoint, "hardware": self.hardware, "shape": self.shape,
            "variant": self.fields.get("Variant", ""), "gpu": self.gpu,
            "units_per_hour": cost[0] if cost else None, "cost_source": cost[1] if cost else None,
        }
        if "Uptime" in self.fields:
            document["uptime"] = self.fields["Uptime"]
        return document


def parse_sessions(text: str) -> list[SessionInfo]:
    """The sessions in ``colab sessions`` output; lines like ``[ltx] gpu-l4-... | Hardware: L4 | ...``."""
    sessions = []
    for line in text.splitlines():
        match = _SESSION_LINE.match(line)
        if match and match["name"] != "colab":
            fields = {item["key"]: item["value"] for item in _FIELD.finditer(match["rest"])}
            sessions.append(SessionInfo(match["name"], match["endpoint"], fields))
    return sessions


def read_listing(text: str) -> list[SessionInfo] | None:
    """The sessions in the output of a ``colab sessions`` that exited 0, or None when it cannot tell: no session line
    and no :data:`EMPTY_LISTING` line."""
    found = parse_sessions(text)
    if found or EMPTY_LISTING in (line.strip() for line in text.splitlines()):
        return found
    return None


def colab_program() -> str:
    """The full path of the colab CLI; raises :class:`SchuColabError` when it is not on PATH."""
    path = find_program("colab")
    if path is None:
        raise SchuColabError("the colab CLI is not on PATH", COLAB_INSTALL_FIX)
    return path


def check_name(name: str) -> None:
    """Raise :class:`SchuColabError` unless ``name`` is a valid session name."""
    if not _NAME.fullmatch(name):
        raise SchuColabError(f"bad session name {name!r}: use letters, digits, '.', '_' and '-'",
                             "schu-colab list")


def _read_sessions() -> list[SessionInfo]:
    """One ``colab sessions``: its sessions; the ledger gets a ``seen`` line per listed session, also for a session
    schu-colab created whose machine is listed without its name. Raises :class:`SchuColabError` when it failed or
    printed neither sessions nor :data:`EMPTY_LISTING`."""
    result = run_command([colab_program(), "sessions"], SESSIONS_SECONDS)
    if not result.ok:
        raise SchuColabError(f"`colab sessions` failed: {last_line(result.output)}", "schu-colab doctor",
                             kind=LISTING_FAILED)
    found = read_listing(result.output)
    if found is None:
        raise SchuColabError("`colab sessions` exited 0 but printed neither a session line nor "
                             f"`{EMPTY_LISTING}`, so which sessions Colab lists cannot be told: "
                             f"{last_line(result.output) or 'no output'}", "schu-colab doctor", kind=LISTING_FAILED)
    alive = {session.name: session.endpoint for session in found}
    alive.update({name: endpoint for name, (endpoint, _) in
                  ledger.listed_without_name((session.name, session.endpoint) for session in found).items()})
    ledger.record_seen(alive)
    return found


def _unlisted(found: list[SessionInfo]) -> list[ledger.Run]:
    return ledger.unlisted({session.name: session.endpoint for session in found},
                           (session.endpoint for session in found))


def record_unlisted(first: list[SessionInfo], second: list[SessionInfo]) -> None:
    """Write a ``missing`` line for each session schu-colab created and never stopped that neither of two listings
    (``first``, then ``second`` :data:`CONFIRM_PAUSE` later) shows (:func:`schu_colab.ledger.unlisted`)."""
    still = {run.name for run in _unlisted(second)}
    ledger.record_missing(run for run in _unlisted(first) if run.name in still)


def list_sessions(note_missing: bool = True, sleep: Callable[[float], None] | None = None) -> list[SessionInfo]:
    """Every session ``colab sessions`` lists (this only reads Colab). The ledger gets a ``seen`` line per listed
    session and, with ``note_missing``, when a session schu-colab created and never stopped is not listed,
    ``colab sessions`` is read again :data:`CONFIRM_PAUSE` later and a ``missing`` line is written for each such session
    that second listing does not show either (:func:`record_unlisted`; nothing when it fails). Returns the last
    listing."""
    found = _read_sessions()
    if not note_missing or not _unlisted(found):
        return found
    (sleep or time.sleep)(CONFIRM_PAUSE)
    try:
        again = _read_sessions()
    except SchuColabError:
        return found
    record_unlisted(found, again)
    return again


def _find(name: str, note_missing: bool = True) -> SessionInfo | None:
    return next((session for session in list_sessions(note_missing) if session.name == name), None)


def session_status(name: str) -> SessionInfo:
    """The session called ``name`` (:func:`listed_status`)."""
    return listed_status(name)[0]


def listed_status(name: str) -> tuple[SessionInfo, int]:
    """The session called ``name``; raises :class:`SchuColabError` when Colab does not list it under that name: of
    kind :data:`schu_colab.watch.UNNAMED` when Colab lists the machine the ledger has for it under another name (it may
    still bill), else (:func:`schu_colab.watch.ended_error`) of kind :data:`schu_colab.errors.GONE` (ended without
    ``schu-colab stop``) or :data:`schu_colab.watch.STOPPED` when the ledger has it. With it, how many sessions
    ``colab sessions`` lists in all."""
    from schu_colab.watch import ended_error, unnamed_error  # watch imports this module

    check_name(name)
    found = list_sessions()
    session = next((session for session in found if session.name == name), None)
    if session is None:
        renamed = ledger.listed_without_name((session.name, session.endpoint) for session in found)
        if name in renamed:
            raise unnamed_error(name, *renamed[name])
        if name in ledger.current():
            raise ended_error(name)
        raise SchuColabError(f"no session named {name!r}", "schu-colab list")
    return session, len(found)


def new_args(colab: str, name: str, hardware: str, high_mem: bool) -> list[str]:
    """The ``colab new`` command line: CPU leaves ``--gpu`` out; ``--high-mem`` passes through."""
    args = [colab, "new", "-s", name]
    if hardware != "CPU":
        args += ["--gpu", hardware]
    return args + (["--high-mem"] if high_mem else [])


def _hardware_matches(hardware: str, session: SessionInfo) -> bool:
    return not session.gpu if hardware == "CPU" else session.hardware.upper() == hardware


def _say_on_stderr(line: str) -> None:
    print(line, file=sys.stderr, flush=True)


def new_session(name: str, hardware: str, high_mem: bool = False, reuse: bool = False,
                say: Say = _say_on_stderr, sleep: Callable[[float], None] = time.sleep,
                clock: Callable[[], float] = time.monotonic, another_machine: bool = False) -> dict[str, Any]:
    """Create the session ``name`` (``colab new``), retried on no capacity / HTTP 503.

    Refuses a name Colab already lists, unless ``reuse`` (then the existing session is returned
    when its hardware matches, with a warning when it is near Colab's limit on continuous run). Refuses (kind
    :data:`schu_colab.watch.UNNAMED`) when Colab lists the machine of the session schu-colab created as ``name``
    without its name (``[?]``): ``colab new`` would create a second billed machine, so only ``another_machine`` lets
    it. Progress lines go to ``say``. Returns the session as JSON with ``created``, ``wall_seconds`` and ``notes``.
    """
    check_name(name)
    hardware = hardware.upper()
    if hardware not in HARDWARE_CHOICES:
        raise SchuColabError(f"unknown hardware {hardware!r}; use one of {', '.join(HARDWARE_CHOICES)}",
                             "schu-colab new --help")
    notes = []
    if high_mem and hardware in SINGLE_SHAPE:
        notes.append(f"--high-mem is ignored for {hardware} (Colab offers it in one shape only)")
    for note in notes:
        say(f"note: {note}")
    start = clock()
    listed = list_sessions()
    existing = next((session for session in listed if session.name == name), None)
    if existing is not None:
        if not reuse:
            raise SchuColabError(f"a session named {name!r} already exists ({existing.hardware}, {existing.shape})",
                                 f"schu-colab new {name} --gpu {hardware} --reuse   (or pick another name)")
        if not _hardware_matches(hardware, existing):
            raise SchuColabError(f"session {name!r} exists with hardware {existing.hardware}, not {hardware}",
                                 f"schu-colab stop {name}   (or pick another name)")
        runlimit.warn_near_limit(name, say)
        return _new_result(existing, len(listed), created=False, wall=clock() - start, notes=notes)
    unnamed = ledger.listed_without_name((session.name, session.endpoint) for session in listed).get(name)
    if unnamed is not None and not another_machine:
        _refuse_second_machine(name, hardware, *unnamed)
    colab = colab_program()
    args = new_args(colab, name, hardware, high_mem)
    reason = ""
    for attempt in range(1, NEW_ATTEMPTS + 1):
        say(f"creating session {name} ({hardware}{', high-RAM' if high_mem else ''}), "
            f"try {attempt}/{NEW_ATTEMPTS} (8 s to 3 min)")
        result = run_command(args, NEW_SECONDS)
        try:
            listed = list_sessions()
        except SchuColabError as error:
            raise SchuColabError(f"`colab new` for {name!r} exited {result.returncode}, but whether it created the "
                                 f"session cannot be told ({error.message}); if it did, the session bills from now and "
                                 "the cost ledger has no record of its start", "schu-colab list") from error
        session = next((session for session in listed if session.name == name), None)
        if session is not None:
            ledger.record_new(name, session.hardware, session.shape, session.endpoint)
            say(f"session {name} created ({session.hardware}, {session.shape}); billing has started")
            return _new_result(session, len(listed), created=True, wall=clock() - start, notes=notes)
        reason = _failure_reason(result, hardware)
        if not _NO_CAPACITY.search(result.output):
            break
        if attempt < NEW_ATTEMPTS:
            pause = RETRY_PAUSES[min(attempt, len(RETRY_PAUSES)) - 1]
            say(f"  not created: {reason}; trying again in {pause:.0f} s")
            sleep(pause)
    raise SchuColabError(f"could not create session {name!r} after {attempt} tr{'y' if attempt == 1 else 'ies'}: "
                         f"{reason}", f"schu-colab new {name} --gpu {hardware}   (later, or with another --gpu)")


def _refuse_second_machine(name: str, hardware: str, endpoint: str, listed_as: str) -> None:
    """Raise the :func:`schu_colab.watch.unnamed_error` of ``name`` for ``new``: Colab still lists its machine."""
    from schu_colab.watch import unnamed_error  # watch imports this module

    error = unnamed_error(name, endpoint, listed_as)
    raise SchuColabError(f"{error.message}. `new {name}` would create a second machine, billed beside that one, so it "
                         f"refuses (also with --reuse, which cannot reach that machine); --another-machine creates "
                         f"the second one anyway, and `cost` then counts the first only up to the last time it was "
                         "seen", f"schu-colab new {name} --gpu {hardware} --another-machine   (a second billed "
                         "machine; or stop the first on the Colab web page and run `schu-colab list`)",
                         kind=error.kind, details=error.details)


def _failure_reason(result: CommandResult, hardware: str) -> str:
    if _NO_CAPACITY.search(result.output):
        return f"no {hardware} capacity right now (HTTP 503)"
    return last_line(result.output) or f"`colab new` exited {result.returncode} and the session is not listed"


def _new_result(session: SessionInfo, listed: int, created: bool, wall: float, notes: list[str]) -> dict[str, Any]:
    """The result of ``new``: the session as :func:`with_hours` gives it (Colab's own rate when ``colab sessions``
    lists ``listed`` = 1 session and ``colab usage`` counts one active)."""
    return {"command": "new", "ok": True, "created": created, "session": with_hours([session], listed)[0],
            "wall_seconds": round(wall, 1), "notes": notes}


def stop_session(name: str) -> dict[str, Any]:
    """Stop exactly the session ``name`` (``colab stop -s NAME``) and confirm ``colab sessions`` no longer lists it.

    Its keepalive and SSH master (if any) are ended first: they outlive the VM otherwise. The ledger gets
    ``stopping`` before ``colab stop`` (so a wait in another process that sees the session leave names this stop), then
    ``stop``, or ``stop-failed`` when the session is still listed or the stop is cut short.
    """
    from schu_colab.keepalive import stop_keepalive  # keepalive and ssh import this module
    from schu_colab.ssh import end_master

    check_name(name)
    try:
        keepalive_stopped = stop_keepalive(name)
    except OSError as error:  # e.g. the pid belongs to another user: never let it block `colab stop`
        print(f"warning: could not end the keepalive of {name}: {error}", file=sys.stderr)
        keepalive_stopped = False
    session = session_status(name)
    end_master(name)
    ledger.record_stopping(name)
    try:
        result = run_command([colab_program(), "stop", "-s", name], STOP_SECONDS)
        still = _find(name, note_missing=False)
    except SchuColabError as error:
        ledger.record_stop_failed(name)
        raise SchuColabError(f"`colab stop -s {name}` ran, but whether the session stopped cannot be told: "
                             f"{error.message}", f"schu-colab stop {name}") from error
    except BaseException:
        ledger.record_stop_failed(name)
        raise
    if still is not None:
        ledger.record_stop_failed(name)
        raise SchuColabError(f"session {name!r} is still listed after `colab stop`: {last_line(result.output)}",
                             f"schu-colab stop {name}")
    ledger.record_stop(name)
    return {"command": "stop", "ok": True, "stopped": session.as_dict(), "keepalive_stopped": keepalive_stopped}


def _cost(session: dict[str, Any]) -> str:
    if session["units_per_hour"] is None:
        return "cost unknown"
    approx = "~" if session["cost_source"] == "approximate" else ""
    source = f" ({REPORTED})" if session["cost_source"] == REPORTED else ""
    return f"{approx}{session['units_per_hour']:g} units/h{source}"


def format_session(session: dict[str, Any]) -> str:
    """One session as one text line; GPU sessions start with a warning sign."""
    parts = [session["hardware"] or "?", session["shape"] or "?", _cost(session)]
    if "uptime" in session:
        parts.append(f"up {session['uptime']}")
    if session.get("hours") is not None:
        approx = "~" if session["cost_source"] == "approximate" else ""
        words = [f"age {session['hours']:.2f} h"]
        if session["units"] is not None:
            words.append(f"{approx}{session['units']:.2f} units so far")
        if session.get("hours_left") is not None:
            words.append(runlimit.left_text(session["hours_left"], session["limit_hours"], session["hardware"]))
        parts.append(", ".join(words))
    elif "hours" in session:
        parts.append("unknown start, age unknown")
    if session.get("keepalive"):
        parts.append("keepalive on")
    if session.get("created_as"):
        parts.append(f"created as {session['created_as']}; listed without its name, schu-colab cannot reach it "
                     "(it may still bill)")
    return f"{'⚠ ' if session['gpu'] else '  '}{session['name']:<16} " + " | ".join(parts)


def format_ended(item: dict[str, Any]) -> str:
    """One session Colab ended (a :class:`schu_colab.costs.SessionCost` as JSON) as one text line."""
    from schu_colab.costs import ended_text  # cost imports this module

    approx = "~" if item["approximate"] else ""
    units = f", {approx}{item['units']:.2f} units" if item["units"] is not None else ""
    return (f"  {item['name']:<16} {item['hardware'] or '?'} | {item['shape'] or '?'} | {ended_text(item)} (no longer "
            f"listed) | {item['hours']:.2f} h{units}")


def _format_list(result: dict[str, Any]) -> str:
    ended = [format_ended(item) for item in result["ended"]]
    if not result["sessions"]:
        return "\n".join(["no sessions", *ended])
    lines = [format_session(session) for session in result["sessions"]] + ended
    if any(session["gpu"] for session in result["sessions"]):
        lines.append("⚠ = GPU session (bills by the hour until stopped); ~ = approximate rate")
    return "\n".join(lines)


def _format_new(result: dict[str, Any]) -> str:
    verb = "created" if result["created"] else "reused"
    return f"{verb} in {result['wall_seconds']:g} s:\n{format_session(result['session'])}"


def _run_new(args: argparse.Namespace) -> dict[str, Any]:
    return new_session(args.name, args.gpu, high_mem=args.high_mem, reuse=args.reuse,
                       another_machine=args.another_machine)


def with_hours(listed: list[SessionInfo], listed_total: int | None = None) -> list[dict[str, Any]]:
    """The sessions ``listed`` as JSON with ``hours`` and ``units`` so far from the ledger (None: not created by
    schu-colab), their age and the hours left before Colab's limit on continuous run
    (:func:`schu_colab.runlimit.fields`), ``keepalive`` (a keepalive process runs here for it) and, for a session
    listed under another name than the one schu-colab created it as (``?``), ``created_as``. When ``colab sessions``
    lists one session in all (``listed_total``, default ``len(listed)``: the caller passes the whole listing's count
    when it gives only some) and ``colab usage`` counts one active session on the account, that session gets the rate
    Colab reports (``cost_source`` :data:`REPORTED`, :func:`schu_colab.costs.reported_rate`)."""
    from schu_colab.costs import hours_so_far, reported_rate  # cost and keepalive import this module
    from schu_colab.keepalive import keepalive_running

    so_far = hours_so_far(listed)
    total = len(listed) if listed_total is None else listed_total
    reported = reported_rate() if total == 1 and len(listed) == 1 else None
    documents = []
    for session in listed:
        created_as, hours, units = so_far.get(session.endpoint, (session.name, None, None))
        document = {**session.as_dict(), "hours": hours, "units": units, "keepalive": keepalive_running(session.name)}
        if reported is not None:
            document["units_per_hour"], document["cost_source"] = reported, REPORTED
            document["units"] = None if hours is None else round(hours * reported, 3)
        document.update(runlimit.fields(session.hardware, hours))
        if created_as != session.name:
            document["created_as"] = created_as
        documents.append(document)
    return documents


def _run_list(args: argparse.Namespace) -> dict[str, Any]:
    from schu_colab.costs import recently_ended  # cost imports this module

    listed = list_sessions()
    return {"command": "list", "ok": True, "sessions": with_hours(listed),
            "ended": [asdict(item) for item in recently_ended(listed)]}


def _run_status(args: argparse.Namespace) -> dict[str, Any]:
    session, listed = listed_status(args.name)
    return {"command": "status", "ok": True, "session": with_hours([session], listed)[0]}


def _run_stop(args: argparse.Namespace) -> dict[str, Any]:
    return stop_session(args.name)


def _age_help() -> str:
    return (f"Each session shows its age (from schu-colab's `new`; 'age unknown' for a session it did not create) "
            f"and, where known, the hours left before {runlimit.LIMIT_SOURCE} ({runlimit.NOT_GUARANTEED}); for "
            "other accelerators the limit is not known and only the age is shown. `job start`, `setup` and `new "
            f"--reuse` warn on stderr, without refusing, when less than {runlimit.WARN_HOURS:g} h is left.")


AGE_HELP = _age_help()
RATE_HELP = ("The rate (units/h) is the one Colab reports (`colab usage`, shown as '(colab usage)', read with a limit of "
             "15 s) when `colab sessions` lists one session and `colab usage` counts one active; else schu-colab's "
             "table (~ = approximate).")


def add_parser(subparsers: argparse._SubParsersAction, parent: argparse.ArgumentParser) -> None:
    """Register ``schu-colab new``, ``list``, ``status`` and ``stop``."""
    new = subparsers.add_parser("new", parents=[parent], help="create a session (billed until stopped)",
                                description="Create the Colab session NAME, retried on no capacity (HTTP 503). "
                                            "Refused (exit 2, kind listed-without-name) while Colab lists the machine "
                                            "of the session schu-colab created as NAME without its name ([?]): it "
                                            "may still bill, and a new NAME would be a second billed machine. "
                                            f"{RATE_HELP}")
    new.add_argument("name", metavar="NAME")
    new.add_argument("--gpu", required=True, type=str.upper, choices=HARDWARE_CHOICES,
                     help="the accelerator; CPU means no GPU")
    new.add_argument("--high-mem", action="store_true", help="a High-RAM machine shape (ignored for L4)")
    new.add_argument("--reuse", action="store_true",
                     help="return NAME if it already exists with this hardware (with a warning on stderr when less "
                          "than the margin of `list --help` is left before Colab's limit on continuous run)")
    new.add_argument("--another-machine", action="store_true",
                     help="create NAME even while Colab lists the machine of an earlier NAME without its name ([?]): "
                          "two machines then bill")
    new.set_defaults(handler=_run_new, render=_format_new)
    listing = subparsers.add_parser("list", parents=[parent], help="list sessions with hardware, shape and cost",
                                    description="List every Colab session (only reads), then the sessions schu-colab "
                                                "created and never stopped that Colab no longer lists and that were "
                                                f"last seen within {ENDED_LIST_HOURS:g} h: 'ended by Colab between T1 "
                                                "and T2' (T1 last seen answering, T2 first seen missing; it covers an end by "
                                                f"`colab stop` or the Colab web page too). {AGE_HELP} {RATE_HELP}")
    listing.set_defaults(handler=_run_list, render=_format_list)
    status = subparsers.add_parser("status", parents=[parent], help="show one session",
                                   description="Show the session NAME (only reads). When Colab no longer lists a "
                                               "session schu-colab created, it says when the session ended (as "
                                               f"`list`) and exits {GONE_EXIT}; exit 2 when `schu-colab stop` "
                                               "stopped it, or when Colab lists its machine without its name ([?]). "
                                               f"{AGE_HELP} {RATE_HELP}")
    status.add_argument("name", metavar="NAME")
    status.set_defaults(handler=_run_status, render=lambda result: format_session(result["session"]))
    stop = subparsers.add_parser("stop", parents=[parent], help="stop the session NAME",
                                 description="Stop exactly the session NAME, after ending its keepalive and SSH master "
                                             "(with its forwards), and confirm Colab no longer lists it.")
    stop.add_argument("name", metavar="NAME")
    stop.set_defaults(handler=_run_stop, render=lambda result: f"stopped: {format_session(result['stopped'])}")
