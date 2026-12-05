"""A Colab session that ends while schu-colab waits on it: :class:`Presence` for the waiting loops, and ``watch NAME``.

- **Seen ending**: Colab no longer lists the session (``colab sessions``, read twice
  :data:`schu_colab.sessions.CONFIRM_PAUSE` apart before it counts; the ``missing`` ledger line is written then),
  lists another machine under its name, or ``colab exec`` says the session "appears to be lost" (HTTP 404/401 from
  its Jupyter server). Every such end raises :func:`ended_error`: kind :data:`schu_colab.errors.GONE`, exit
  :data:`schu_colab.errors.GONE_EXIT`, a message that says when the session was last seen answering and first seen
  missing (from the ledger and this process), that the files on the Colab machine (the job's log among them) are
  lost, and ``next: schu-colab cost NAME``; kind :data:`STOPPED` (exit 2) instead when ``schu-colab stop`` stopped it
  or is stopping it.
- **Listed without its name**: the colab CLI lists a session it has no record of as ``[?] ENDPOINT`` (it drops the
  record on "appears to be lost" and when a token refresh finds no assignment). When the machine the ledger has for
  NAME is listed so, NAME has not ended and may still bill: :func:`unnamed_error` (kind :data:`UNNAMED`, exit 2).
- **The waiting loops** (``job wait``, ``job logs --follow``, ``run`` over the kernel route, ``setup``, ``replay``,
  ``serve``, :func:`schu_colab.kernel.follow`) hold one :class:`Presence`: after each poll that answered,
  :meth:`Presence.answered` reads ``colab sessions`` once :data:`CHECK_EVERY` has passed since the last read; after
  each poll that failed, :meth:`Presence.failed` reads it at once. When ``colab sessions`` itself fails the session
  is not known to have ended: the loop goes on, says so once on stderr, and gives up with kind :data:`UNREACHABLE`
  after :data:`UNREACHABLE_SECONDS` without an answer from either.
- **watch NAME** reads only ``colab sessions``, every ``--every``: it runs no cell on the Colab machine, so it is no
  kernel activity and neither keeps the session from being ended nor extends its billing. It cannot see a session
  that Colab still lists while its kernel no longer answers; the next command that reaches it can.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import PurePosixPath
from typing import Any

from schu_colab import joblogs, ledger, sessions
from schu_colab.errors import GONE, GONE_EXIT, SchuColabError

#: How often a waiting loop reads ``colab sessions`` while its polls answer (one HTTP call to Colab, 8 to 12 s).
CHECK_EVERY = 60.0
#: How long a loop goes on while neither its polls nor ``colab sessions`` answer, and its pause between tries then.
UNREACHABLE_SECONDS = 1800.0
UNREACHABLE_PAUSE = 30.0
#: The :class:`SchuColabError` kind raised after :data:`UNREACHABLE_SECONDS` (the session's state is unknown).
UNREACHABLE = "colab-unreachable"
#: The kind of :func:`ended_error` for a session that ``schu-colab stop`` stopped, or is stopping (exit 2, not 69).
STOPPED = "stopped"
#: The kind of :func:`unnamed_error`: Colab lists the session's machine without its name.
UNNAMED = "listed-without-name"
#: ``watch``: the default and the shortest ``--every`` (``colab sessions`` itself takes 8 to 12 s).
WATCH_EVERY = 60.0
WATCH_MIN_EVERY = 10.0
#: Exit code of ``watch`` when ``--timeout`` passes while the session still runs (as ``job wait``).
WATCH_TIMED_OUT = 124

Say = Callable[[str], None]


def _say_on_stderr(line: str) -> None:
    print(line, file=sys.stderr, flush=True)


def lost_files(job_folder: str = "", session: str = "") -> str:
    """What is lost with the Colab machine of ``session``, and the copy on this computer (:mod:`schu_colab.joblogs`)
    when one exists: the log of the job in ``job_folder`` on the Colab machine, or every file there when no job is
    named."""
    if job_folder:
        job_id = PurePosixPath(job_folder).name
        copy = joblogs.find(session, job_id) if session else None
        lost = f"The log {job_folder}/log on the Colab machine is lost with it"
        if copy is None:
            return f"{lost}; schu-colab has no copy of it on this computer"
        return (f"{lost}; schu-colab keeps a copy of it on this computer, {copy.path}: {joblogs.describe(copy)} "
                f"(`schu-colab job logs {session} {job_id}` prints it)")
    lost = "Every file on the Colab machine is lost with it, job logs included"
    copies, folder = joblogs.count(session) if session else (0, None)
    if not copies:
        return f"{lost}; schu-colab has no copy of a job log of it on this computer"
    return (f"{lost}; schu-colab keeps copies of the {copies} job log{'s' if copies > 1 else ''} it read on this "
            f"computer, in {folder} (`schu-colab job logs {session} ID` prints one)")


def _when(moment: datetime | None) -> str:
    return moment.astimezone().strftime("%Y-%m-%d %H:%M:%S %z") if moment else "unknown"


def _stamp(moment: datetime | None) -> str | None:
    return ledger.stamp(moment) if moment else None


def ended_error(name: str, files: str = "", reason: str = "",
                last_answered: datetime | None = None, listed: bool = False) -> SchuColabError:
    """The error for the session ``name`` that has ended, from the ledger's record of it and ``last_answered`` (when
    this process last saw it answer): kind :data:`schu_colab.errors.GONE` (exit 69) when it ended without ``schu-colab
    stop``, :data:`STOPPED` (exit 2, ``next: schu-colab new NAME ...``) when ``schu-colab stop`` stopped it or is
    stopping it. ``reason`` replaces "Colab no longer lists it"; ``listed``: Colab still lists it (its kernel is
    lost); ``files``: :func:`lost_files` (default: every file). Reads the ledger (and the folder of log copies)
    only."""
    files = files or lost_files(session=name)
    reason = reason.rstrip(". ")
    run = ledger.current().get(name)
    now = ledger.utc_now()
    seen = [moment for moment in (run.last_alive if run else None, last_answered) if moment is not None]
    last_seen = max(seen) if seen else None
    stopped = run.stop if run else None
    stopping = run.stopping if run else None
    missing = (run.missing if run else None) or now
    again = f"schu-colab new {name} --gpu {run.hardware or 'GPU'}" if run else f"schu-colab new {name} --gpu ..."
    if stopped is not None or stopping is not None:
        how = (f"`schu-colab stop {name}` stopped it at {_when(stopped)}" if stopped is not None else
               f"`schu-colab stop {name}` began stopping it at {_when(stopping)} (in another process)")
        message = (f"the session {name} was stopped: {how}; it was last seen answering at {_when(last_seen)}. "
                   f"{files}. `{again}` creates a new session of that name")
        details = {"session": name, "last_seen": _stamp(last_seen), "missing_since": None,
                   "stopped": _stamp(stopped or stopping), "still_listed": False, "reason": reason}
        return SchuColabError(message, again, kind=STOPPED, details=details)
    if listed:
        how = (f"{reason}, although Colab still lists it; it was last seen answering at {_when(last_seen)}. The colab "
               "CLI on this computer drops its record of a session it calls lost, so neither schu-colab nor `colab "
               "stop` reaches it from here any more, and Colab may bill it until it ends")
    else:
        span = (f"between {_when(last_seen)} (last seen answering) and {_when(missing)} (first seen missing)"
                if last_seen else f"before {_when(missing)} (first seen missing; never seen answering by schu-colab)")
        how = (f"{reason or 'Colab no longer lists it'}; it ended without `schu-colab stop` (Colab ended it, or "
               f"`colab stop` or the Colab web page did) {span}")
    lead = "can no longer be reached from this computer" if listed else "has ended"
    message = (f"the session {name} {lead}: {how}. {files}. `schu-colab cost {name}` shows its hours "
               f"and units; `{again}` creates a new session of that name")
    details = {"session": name, "last_seen": _stamp(last_seen), "missing_since": None if listed else _stamp(missing),
               "stopped": None, "still_listed": listed, "reason": reason}
    return SchuColabError(message, f"schu-colab cost {name}", kind=GONE, details=details)


def unnamed_error(name: str, endpoint: str, listed_as: str) -> SchuColabError:
    """The error (kind :data:`UNNAMED`) for the session ``name`` whose machine ``endpoint`` Colab lists under
    ``listed_as`` (mostly ``?``): it has not ended and may still bill, but no ``colab`` command reaches it from here."""
    message = (f"the session {name} is still listed by Colab without its name (it may still bill): `colab sessions` "
               f"shows its machine as [{listed_as}] {endpoint}. The colab CLI on this computer has dropped its record "
               "of it (it does so when a session 'appears to be lost' and when a token refresh finds no assignment), "
               "and no colab command reaches a session by its machine: neither schu-colab nor `colab stop` can run "
               "anything on it or stop it from here. Stop it on the Colab web page (Runtime > Manage sessions) or let "
               f"Colab end it; `schu-colab list` shows when it is no longer listed, and `schu-colab cost {name}` counts "
               "its hours while it is")
    return SchuColabError(message, "schu-colab list", kind=UNNAMED,
                          details={"session": name, "endpoint": endpoint, "listed_as": listed_as})


def is_ended(error: SchuColabError) -> bool:
    """Whether ``error`` came from :func:`ended_error`."""
    return error.kind in (GONE, STOPPED) and "session" in error.details


def _known_endpoint(name: str) -> str:
    run = ledger.current().get(name)
    return run.endpoint if run is not None and run.stop is None else ""


def listing(name: str, endpoint: str = "", sleep: Callable[[float], None] = time.sleep) -> tuple[str, str]:
    """Whether Colab lists the session ``name`` now: ``("listed", ENDPOINT)``; ``("unnamed", "ENDPOINT NAME")``
    (its machine, ``endpoint`` or else the ledger's, listed under another name, mostly ``?``); ``("missing", "")``
    (in neither way in two listings :data:`schu_colab.sessions.CONFIRM_PAUSE` apart); ``("other", ENDPOINT)`` (listed
    in both on another machine than that one); ``("unknown", WHY)`` when ``colab sessions`` failed. After the second
    listing the ledger gets its ``missing`` lines (:func:`schu_colab.sessions.record_unlisted`)."""
    known = endpoint or _known_endpoint(name)
    first: list[sessions.SessionInfo] = []
    for attempt in range(2):
        if attempt:
            sleep(sessions.CONFIRM_PAUSE)
        try:
            found = sessions.list_sessions(note_missing=False)
        except SchuColabError as error:
            return "unknown", error.message
        named = {session.name: session.endpoint for session in found}
        by_endpoint = {session.endpoint: session.name for session in found}
        if name in named and (not known or named[name] == known):
            return "listed", named[name]
        if known and by_endpoint.get(known, name) != name:
            return "unnamed", f"{known} {by_endpoint[known]}"
        if not attempt:
            first = found
    sessions.record_unlisted(first, found)
    return ("other", named[name]) if name in named else ("missing", "")


def lost_or_unreachable(name: str, what: str, sleep: Callable[[float], None] = time.sleep) -> SchuColabError:
    """The :func:`ended_error` for a ``colab`` call ``what`` (its words) that says session ``name`` is lost or unknown
    (no ``colab`` call can reach it from this computer any more): worded by whether ``colab sessions`` still lists
    it (:func:`unnamed_error` when it lists its machine without its name); when that cannot be read, the call's words
    decide."""
    state, found = listing(name, sleep=sleep)
    if state == "unknown":
        return ended_error(name, reason=f"{what} (and `colab sessions` failed: {found})")
    if state == "unnamed":
        return unnamed_error(name, *found.split(" ", 1))
    return ended_error(name, reason=what, listed=state == "listed")


class Presence:
    """Whether the session ``name`` a loop waits on still runs (see the module docstring); ``files``
    (:func:`lost_files`, or a function that gives it when the error is raised) says in the error what is lost with the
    Colab machine."""

    def __init__(self, name: str, files: str | Callable[[], str] = "", say: Say = _say_on_stderr,
                 sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic,
                 every: float = CHECK_EVERY) -> None:
        self.name = name
        self.files = files
        self.say = say
        self.sleep = sleep
        self.clock = clock
        self.every = every
        self.endpoint = ""
        self.last_check = clock()
        self.last_answered: datetime | None = None
        self.unreachable_since: float | None = None
        self.told = False

    def ended(self, reason: str = "", listed: bool = False) -> SchuColabError:
        """:func:`ended_error` for this session."""
        files = self.files() if callable(self.files) else self.files
        return ended_error(self.name, files, reason, self.last_answered, listed)

    def check(self, answering: bool = False) -> bool:
        """Read ``colab sessions`` now: raise :meth:`ended` when the session left it (or another machine has its
        name), :func:`unnamed_error` when its machine is listed without its name (unless ``answering``: a poll of it
        has just answered, so it is still reached); True when listed; False when ``colab sessions`` failed (said once;
        raises kind :data:`UNREACHABLE` once that has lasted :data:`UNREACHABLE_SECONDS` since the first failure)."""
        self.last_check = self.clock()
        state, found = listing(self.name, self.endpoint, self.sleep)
        if state == "unnamed" and not answering:
            raise unnamed_error(self.name, *found.split(" ", 1))
        if state in ("listed", "unnamed"):
            self.endpoint = found.split(" ", 1)[0]
            self.unreachable_since = None
            if self.told:
                self.say(f"`colab sessions` answers again and lists {self.name}")
                self.told = False
            return True
        if state == "missing":
            raise self.ended()
        if state == "other":
            raise self.ended(f"Colab lists another machine under the name {self.name} ({found}, not "
                             f"{self.endpoint or _known_endpoint(self.name) or 'the one it had'})")
        self.unreachable(found)
        return False

    def unreachable(self, why: str) -> None:
        """``colab sessions`` failed (``why``): say so once; raise kind :data:`UNREACHABLE` once that has lasted
        :data:`UNREACHABLE_SECONDS` since the first failure."""
        now = self.clock()
        if not self.told:
            self.told = True
            self.say(f"cannot ask Colab whether {self.name} is still listed ({why}); it is not known to have ended, "
                     f"so this goes on waiting, for up to {UNREACHABLE_SECONDS / 60:g} min without an answer")
        if self.unreachable_since is None:
            self.unreachable_since = now
        elif now - self.unreachable_since >= UNREACHABLE_SECONDS:
            raise SchuColabError(f"for {(now - self.unreachable_since) / 60:.0f} min neither the session {self.name} "
                                 f"nor `colab sessions` answered (last: {why}); whether {self.name} still runs is "
                                 "not known (is this computer's network down?)", f"schu-colab status {self.name}",
                                 kind=UNREACHABLE)

    def answered(self) -> None:
        """A poll of the session answered: remember when (the session is reachable, so the limit on going without an
        answer starts again), and read ``colab sessions`` once :attr:`every` has passed."""
        self.last_answered = ledger.utc_now()
        self.unreachable_since = None
        if self.clock() - self.last_check >= self.every:
            self.check(answering=True)

    def failed(self, error: SchuColabError, retry: bool = True, answered: bool = False) -> None:
        """A poll of the session raised ``error``: read ``colab sessions`` at once and raise :meth:`ended` when the
        session has ended, ``error`` itself when Colab lists it. When ``colab sessions`` failed too, return after
        :data:`UNREACHABLE_PAUSE` so the caller polls again (``retry``; else raise ``error``). ``answered``: the poll
        did answer (with ``error``, such as "no job"), so only an end that ``colab sessions`` shows replaces
        ``error``, which is raised in every other case."""
        if is_ended(error):
            raise self.ended(error.details["reason"], error.details["still_listed"]) from error
        if answered:
            self.last_check = self.clock()
            state, found = listing(self.name, self.endpoint, self.sleep)
            if state == "missing":
                raise self.ended() from error
            if state == "other":
                raise self.ended(f"Colab lists another machine under the name {self.name} ({found})") from error
            raise error
        try:
            listed = self.check()
        except SchuColabError as ended:
            raise ended from error
        if listed:
            if error.kind == GONE:
                raise self.ended(error.message, listed=True) from error
            raise error
        if error.kind == GONE:
            raise self.ended(f"{error.message} (and `colab sessions` could not be read)") from error
        if not retry:
            raise error
        self.sleep(UNREACHABLE_PAUSE)


# -- the command ------------------------------------------------------------------------------------------------

def watch(name: str, every: float = WATCH_EVERY, timeout: float | None = None, say: Say = _say_on_stderr,
          sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic) -> dict[str, Any]:
    """Block while Colab lists the session ``name`` on the machine it had at the start, reading ``colab sessions``
    every ``every`` seconds; raise :func:`ended_error` when it is not. Returns (``timed_out``) when ``timeout``
    seconds pass first. Runs no cell."""
    presence = Presence(name, say=say, sleep=sleep, clock=clock, every=every)
    began = clock()
    deadline = None if timeout is None else began + timeout
    while True:
        try:
            first = sessions.session_status(name)
            break
        except SchuColabError as error:
            if error.kind != sessions.LISTING_FAILED or (deadline is not None and clock() >= deadline):
                raise
            presence.unreachable(error.message)
            sleep(UNREACHABLE_PAUSE)
    presence.endpoint = first.endpoint
    presence.unreachable_since = None
    checks = 1
    while True:
        pause = every if deadline is None else min(every, deadline - clock())
        if pause <= 0:
            return {"command": "watch", "ok": True, "session": name, "endpoint": first.endpoint, "timed_out": True,
                    "seconds": round(clock() - began, 1), "checks": checks, "exit": WATCH_TIMED_OUT}
        sleep(pause)
        presence.check()
        checks += 1


def _render(result: dict[str, Any]) -> str:
    return (f"{result['session']} is still listed after {result['seconds']:g} s ({result['checks']} reads of "
            "`colab sessions`); --timeout passed")


def _run_watch(args: argparse.Namespace) -> dict[str, Any]:
    from schu_colab.keepalive import parse_duration  # keepalive imports kernel, which imports this module
    every = parse_duration(args.every, "schu-colab watch --help", bare_minutes=False)
    if every < WATCH_MIN_EVERY:
        raise SchuColabError(f"--every {every:g} s is under {WATCH_MIN_EVERY:g} s", "schu-colab watch NAME --every 1m")
    timeout = None if args.timeout is None else parse_duration(args.timeout, "schu-colab watch --help",
                                                                 bare_minutes=False)
    return watch(args.name, every, timeout)


def add_parser(subparsers: argparse._SubParsersAction, parent: argparse.ArgumentParser) -> None:
    """Register ``schu-colab watch``."""
    parser = subparsers.add_parser(
        "watch", parents=[parent], help=f"block until a session ends; exit {GONE_EXIT} and say when it ended (runs no cell)",
        usage="schu-colab watch NAME [--every 1m] [--timeout DURATION] [--json]",
        description="Block while Colab lists the session NAME on the machine it had when the watch began, and exit "
                    f"{GONE_EXIT} when it does not: the message says when NAME was last seen answering and "
                    "first seen missing, that the files on its Colab machine are lost, and `next: schu-colab cost "
                    "NAME` (--json: one document at the end, with kind gone, last_seen, missing_since, stopped). "
                    f"Exit 2 instead (kind {STOPPED}) when `schu-colab stop NAME` stopped it, and (kind {UNNAMED}) "
                    "when Colab lists its machine without its name ([?]): it has not ended then and may still bill. "
                    "It reads `colab sessions` (one HTTP call to Colab, 8 to 12 s) every --every and runs no cell on "
                    "the Colab machine: it is no kernel activity, so it neither keeps the session from being ended "
                    "nor extends its billing. It cannot see a session Colab still lists while its kernel no longer "
                    "answers (the next command that reaches NAME ends with the same exit code then). When `colab "
                    f"sessions` fails, also at the start, it says so once and goes on, up to "
                    f"{UNREACHABLE_SECONDS / 60:g} min without an answer (then exit 2). Exit {WATCH_TIMED_OUT} when "
                    "--timeout passes while NAME still runs.")
    parser.add_argument("name", metavar="NAME")
    parser.add_argument("--every", default="1m", metavar="DURATION",
                        help="how often to read `colab sessions`: a number with its unit, 30s, 1m, 1h (a bare number "
                             f"is refused; default 1m, at least {WATCH_MIN_EVERY:g}s)")
    parser.add_argument("--timeout", metavar="DURATION",
                        help="stop watching after this long (exit 124): a number with its unit, 30m, 3h, 3600s (a "
                             "bare number is refused)")
    parser.set_defaults(handler=_run_watch, render=_render)

