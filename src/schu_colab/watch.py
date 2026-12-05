"""A Colab session that ends while schu-colab waits on it: :class:`Presence` for the waiting loops, and ``watch NAME``.

- **Seen ending**: Colab no longer lists the session (``colab sessions``, read twice :data:`CONFIRM_PAUSE` apart
  before it counts), lists another machine under its name, or ``colab exec`` says the session "appears to be lost"
  (HTTP 404/401 from its Jupyter server). Every such end raises :func:`ended_error`: kind
  :data:`schu_colab.errors.GONE`, exit :data:`schu_colab.errors.GONE_EXIT`, a message that says when the session
  was last seen answering and first seen missing (from the ledger and this process), that the files on the Colab
  machine (the job's log among them) are lost, and ``next: schu-colab cost NAME``.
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
from typing import Any

from schu_colab import ledger, sessions
from schu_colab.errors import GONE, GONE_EXIT, SchuColabError

#: How often a waiting loop reads ``colab sessions`` while its polls answer (one HTTP call to Colab, 8 to 12 s).
CHECK_EVERY = 60.0
#: The pause before ``colab sessions`` is read a second time to confirm that a session left the list.
CONFIRM_PAUSE = 5.0
#: How long a loop goes on while neither its polls nor ``colab sessions`` answer, and its pause between tries then.
UNREACHABLE_SECONDS = 1800.0
UNREACHABLE_PAUSE = 30.0
#: The :class:`SchuColabError` kind raised after :data:`UNREACHABLE_SECONDS` (the session's state is unknown).
UNREACHABLE = "colab-unreachable"
#: ``watch``: the default and the shortest ``--every`` (``colab sessions`` itself takes 8 to 12 s).
WATCH_EVERY = 60.0
WATCH_MIN_EVERY = 10.0
#: Exit code of ``watch`` when ``--timeout`` passes while the session still runs (as ``job wait``).
WATCH_TIMED_OUT = 124

Say = Callable[[str], None]


def _say_on_stderr(line: str) -> None:
    print(line, file=sys.stderr, flush=True)


def lost_files(job_folder: str = "") -> str:
    """What is lost with the Colab machine, and where a copy on this computer is (none is kept): the log of the job
    in ``job_folder`` on the Colab machine, or every file there when no job is named."""
    if job_folder:
        return f"The log {job_folder}/log on the Colab machine is lost with it; schu-colab keeps no copy of it on this computer"
    return "Every file on the Colab machine is lost with it, job logs included; schu-colab keeps no copy of them on this computer"


def _when(moment: datetime | None) -> str:
    return moment.astimezone().strftime("%Y-%m-%d %H:%M:%S %z") if moment else "unknown"


def _stamp(moment: datetime | None) -> str | None:
    return ledger.stamp(moment) if moment else None


def ended_error(name: str, files: str = "", reason: str = "",
                last_answered: datetime | None = None, listed: bool = False) -> SchuColabError:
    """The error (kind :data:`schu_colab.errors.GONE`) for the session ``name`` that has ended, from the ledger's
    record of it and ``last_answered`` (when this process last saw it answer). ``reason`` replaces "Colab no longer
    lists it"; ``listed``: Colab still lists it (its kernel is lost); ``files``: :func:`lost_files` (default: every
    file). Reads the ledger only."""
    files = files or lost_files()
    reason = reason.rstrip(". ")
    run = ledger.latest_runs(ledger.read()).get(name)
    now = ledger.utc_now()
    seen = [moment for moment in (run.last_alive if run else None, last_answered) if moment is not None]
    last_seen = max(seen) if seen else None
    stopped = run.stop if run else None
    missing = (run.missing if run else None) or now
    if stopped is not None:
        how = f"`schu-colab stop {name}` stopped it at {_when(stopped)}; it was last seen answering at {_when(last_seen)}"
    elif listed:
        how = (f"{reason}, although Colab still lists it; it was last seen answering at {_when(last_seen)}. The colab "
               "CLI on this computer drops its record of a session it calls lost, so neither schu-colab nor `colab "
               "stop` reaches it from here any more, and Colab may bill it until it ends")
    else:
        span = (f"between {_when(last_seen)} (last seen answering) and {_when(missing)} (first seen missing)"
                if last_seen else f"before {_when(missing)} (first seen missing; never seen answering by schu-colab)")
        how = f"{reason or 'Colab no longer lists it'}; Colab ended it {span}"
    again = f"`schu-colab new {name} --gpu {run.hardware or 'GPU'}`" if run else f"`schu-colab new {name} --gpu ...`"
    lead = "can no longer be reached from this computer" if listed else "has ended"
    message = (f"the session {name} {lead}: {how}. {files}. `schu-colab cost {name}` shows its hours "
               f"and units; {again} creates a new session of that name")
    details = {"session": name, "last_seen": _stamp(last_seen), "missing_since": None if stopped or listed else
               _stamp(missing), "stopped": _stamp(stopped), "still_listed": listed, "reason": reason}
    return SchuColabError(message, f"schu-colab cost {name}", kind=GONE, details=details)


def is_ended(error: SchuColabError) -> bool:
    """Whether ``error`` came from :func:`ended_error`."""
    return error.kind == GONE and "session" in error.details


def listing(name: str, endpoint: str = "", sleep: Callable[[float], None] = time.sleep) -> tuple[str, str]:
    """Whether Colab lists the session ``name`` now: ``("listed", ENDPOINT)``, ``("missing", "")`` (not in two
    listings :data:`CONFIRM_PAUSE` apart), ``("other", ENDPOINT)`` (listed on another machine than ``endpoint``) or
    ``("unknown", WHY)`` when ``colab sessions`` failed."""
    for attempt in range(2):
        if attempt:
            sleep(CONFIRM_PAUSE)
        try:
            found = {session.name: session.endpoint for session in sessions.list_sessions()}
        except SchuColabError as error:
            return "unknown", error.message
        if name in found:
            return ("other" if endpoint and found[name] != endpoint else "listed"), found[name]
    return "missing", ""


def lost_or_unreachable(name: str, what: str, sleep: Callable[[float], None] = time.sleep) -> SchuColabError:
    """The :func:`ended_error` for a ``colab`` call ``what`` (its words) that says session ``name`` is lost or unknown
    (no ``colab`` call can reach it from this computer any more): worded by whether ``colab sessions`` still lists
    it; when that cannot be read, the call's words decide."""
    state, found = listing(name, sleep=sleep)
    if state == "unknown":
        return ended_error(name, reason=f"{what} (and `colab sessions` failed: {found})")
    return ended_error(name, reason=what, listed=state == "listed")


class Presence:
    """Whether the session ``name`` a loop waits on still runs (see the module docstring); ``files``
    (:func:`lost_files`) says in the error what is lost with the Colab machine."""

    def __init__(self, name: str, files: str = "", say: Say = _say_on_stderr,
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
        return ended_error(self.name, self.files, reason, self.last_answered, listed)

    def check(self) -> bool:
        """Read ``colab sessions`` now: raise :meth:`ended` when the session left it (or another machine has its
        name); True when listed; False when ``colab sessions`` failed (said once; raises kind :data:`UNREACHABLE`
        once that has lasted :data:`UNREACHABLE_SECONDS` since the first failure)."""
        self.last_check = self.clock()
        state, found = listing(self.name, self.endpoint, self.sleep)
        if state == "listed":
            self.endpoint = found
            self.unreachable_since = None
            if self.told:
                self.say(f"`colab sessions` answers again and lists {self.name}")
                self.told = False
            return True
        if state == "missing":
            raise self.ended()
        if state == "other":
            raise self.ended(f"Colab lists another machine under the name {self.name} ({found}, not {self.endpoint})")
        now = self.clock()
        if not self.told:
            self.told = True
            self.say(f"cannot ask Colab whether {self.name} is still listed ({found}); it is not known to have ended, "
                     f"so this goes on waiting, for up to {UNREACHABLE_SECONDS / 60:g} min without an answer")
        if self.unreachable_since is None:
            self.unreachable_since = now
        elif now - self.unreachable_since >= UNREACHABLE_SECONDS:
            raise SchuColabError(f"for {(now - self.unreachable_since) / 60:.0f} min neither the session {self.name} "
                                 f"nor `colab sessions` answered (last: {found}); whether {self.name} still runs is "
                                 "not known (is this computer's network down?)", f"schu-colab status {self.name}",
                                 kind=UNREACHABLE)
        return False

    def answered(self) -> None:
        """A poll of the session answered: remember when (the session is reachable, so the limit on going without an
        answer starts again), and read ``colab sessions`` once :attr:`every` has passed."""
        self.last_answered = ledger.utc_now()
        self.unreachable_since = None
        if self.clock() - self.last_check >= self.every:
            self.check()

    def failed(self, error: SchuColabError, retry: bool = True) -> None:
        """A poll of the session raised ``error``: read ``colab sessions`` at once and raise :meth:`ended` when the
        session has ended, ``error`` itself when Colab lists it. When ``colab sessions`` failed too, return after
        :data:`UNREACHABLE_PAUSE` so the caller polls again (``retry``; else raise ``error``)."""
        if is_ended(error):
            raise self.ended(error.details["reason"], error.details["still_listed"]) from error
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
    first = sessions.session_status(name)
    presence = Presence(name, say=say, sleep=sleep, clock=clock, every=every)
    presence.endpoint = first.endpoint
    began = clock()
    deadline = None if timeout is None else began + timeout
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
    every = parse_duration(args.every, "schu-colab watch --help")
    if every < WATCH_MIN_EVERY:
        raise SchuColabError(f"--every {every:g} s is under {WATCH_MIN_EVERY:g} s", "schu-colab watch NAME --every 1m")
    timeout = None if args.timeout is None else parse_duration(args.timeout, "schu-colab watch --help")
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
                    "It reads `colab sessions` (one HTTP call to Colab, 8 to 12 s) every --every and runs no cell on "
                    "the Colab machine: it is no kernel activity, so it neither keeps the session from being ended "
                    "nor extends its billing. It cannot see a session Colab still lists while its kernel no longer "
                    "answers (the next command that reaches NAME ends with the same exit code then). When `colab "
                    f"sessions` fails it says so once and goes on, up to {UNREACHABLE_SECONDS / 60:g} min without an "
                    f"answer (then exit 2). Exit {WATCH_TIMED_OUT} when --timeout passes while NAME still runs.")
    parser.add_argument("name", metavar="NAME")
    parser.add_argument("--every", default="1m", metavar="DURATION",
                        help=f"how often to read `colab sessions`: 30s, 1m, 1h (a bare number is minutes; default 1m, "
                             f"at least {WATCH_MIN_EVERY:g}s)")
    parser.add_argument("--timeout", metavar="DURATION", help="stop watching after this long (exit 124)")
    parser.set_defaults(handler=_run_watch, render=_render)

