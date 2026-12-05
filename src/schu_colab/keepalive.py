"""Keepalive: one tiny ``colab exec`` per idle round, so Colab sees kernel activity on a session used over SSH.

- **Why**: Colab keeps a session while its kernel is active. Work over SSH does not touch the
  kernel, and schu-video-generator saw Colab end two L4 sessions used only over SSH. ``colab exec``
  runs code in the kernel.
- **Round** (every ``every`` seconds, on a fixed grid from the start): ``colab sessions`` (NAME not
  listed: ``gone``, the loop ends; its machine listed without its name, ``[?]``: ``skip-unnamed``, no ping, the loop
  goes on); ``skip-recent`` when the colab CLI's history file for NAME changed within
  ``every`` (another ``colab exec``/``repl`` finished in that time: the CLI writes its line when an execution ends,
  so an exec still running does not count; every cell of schu-colab's kernel route is such an exec, and a
  ``colab upload``/``download`` writes a line too); else one ``colab exec`` that prints ``A + 1`` for a random
  ``A``, under the session's ``colab exec`` lock (:func:`schu_colab.kernel.session_lock`) taken without waiting:
  when another schu-colab command holds it, the round is ``skip-busy``. Busy rounds in a row with one holder for
  at least :data:`HELD_SECONDS` (longer than any ``colab`` call schu-colab starts may last) are ``skip-held``: the
  holder may be stopped (Ctrl-Z) or hung while nothing talks to the kernel; ``--status`` then says so, with the
  holder's pid and ``schu-colab doctor NAME``. The keepalive never breaks the lock or signals the holder. One line
  per round goes to the log; ``--status`` counts the rounds since the last start by kind.
- **Lifetime**: ``start`` runs the loop as a detached process here. It ends after ``hours``, when the
  session is gone, on ``stop`` (also ``schu-colab stop NAME``) or SIGTERM. It never creates or
  stops a session. It keeps a billed session billing: that is its purpose.
- **State**: ``KEEPALIVE_DIR/<hash>.json`` (pid, settings, start time) and ``<hash>.log``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import signal
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import FrameType
from typing import Any

from schu_colab import doctor, kernel, ledger, sessions
from schu_colab.errors import SchuColabError
from schu_colab.process import last_line, start_detached
from schu_colab.ssh import short_hash

KEEPALIVE_DIR = Path.home() / ".cache" / "schu-colab" / "keepalive"
#: The colab CLI appends one line per kernel execution of NAME to ``HISTORY_DIR/NAME.jsonl``.
HISTORY_DIR = Path.home() / ".config" / "colab-cli" / "history"
#: schu-video-generator's round length and run length.
EVERY_SECONDS = 7 * 60.0
HOURS = 8.0
MIN_EVERY_SECONDS = 30.0
#: ``colab exec --timeout`` (seconds without output) and the local cut of one call; schu-video-generator
#: measured 13-25 s per exec and saw execs hang after "Starting the kernel client".
EXEC_IDLE_SECONDS = 30
EXEC_SECONDS = 60.0
#: A history file time up to this long after the keepalive's own exec ended is that exec's.
OWN_SLACK = 2.0
#: How long ``start`` watches the new process before it reports it running.
START_CHECK_SECONDS = 1.0
STOP_WAIT_SECONDS = 5.0
MARK = "schu-colab-keepalive"
#: The first word of a round's log line when it sends no ping, and what each means.
SKIP_RECENT = "skip-recent"
SKIP_BUSY = "skip-busy"
SKIP_HELD = "skip-held"
SKIP_UNNAMED = "skip-unnamed"
SKIP_REASONS = {SKIP_RECENT: "another colab exec of the session ended within --every",
                SKIP_BUSY: "another schu-colab command held the colab exec lock at ping time",
                SKIP_HELD: "one process has held the colab exec lock for longer than any colab call lasts",
                SKIP_UNNAMED: "Colab lists the session's machine without its name ([?]); no colab exec reaches it, and "
                              "without pings Colab may end the session as idle"}
#: Busy rounds in a row with the same holder for this long become :data:`SKIP_HELD`.
HELD_SECONDS = doctor.LEFTOVER_SECONDS
_DURATION = re.compile(r"(\d+(?:\.\d+)?(?:e[+-]?\d+)?)([smh]?)")


def parse_duration(text: str, help_command: str = "schu-colab keepalive --help", bare_minutes: bool = True) -> float:
    """Seconds of ``30s``, ``7m``, ``1h`` or (``bare_minutes``; else refused) a bare number of minutes
    (``help_command`` is the error's next command)."""
    match = _DURATION.fullmatch(text.strip())
    if not match or (not bare_minutes and not match[2]):
        unit = ", with its unit" if match else ""
        raise SchuColabError(f"not a duration: {text!r} (use e.g. 30s, 7m, 1h{unit})", help_command)
    return float(match[1]) * {"s": 1, "m": 60, "h": 3600, "": 60}[match[2]]


def state_file(name: str) -> Path:
    return KEEPALIVE_DIR / f"{short_hash(name)}.json"


def log_file(name: str) -> Path:
    return KEEPALIVE_DIR / f"{short_hash(name)}.log"


def _check_settings(every: float, hours: float) -> None:
    if not math.isfinite(every) or every < MIN_EVERY_SECONDS:
        raise SchuColabError(f"--every {every:g} s is under {MIN_EVERY_SECONDS:g} s", "schu-colab keepalive NAME --every 7m")
    if not math.isfinite(hours) or hours <= 0:
        raise SchuColabError(f"--hours must be a finite number above 0, not {hours:g}",
                             "schu-colab keepalive NAME --hours 8")


@dataclass(frozen=True)
class KeepaliveStatus:
    """The keepalive of ``session``: ``running`` is true only while its process is alive; ``last`` is its last log
    line; ``rounds`` counts the rounds since its last start by the first word of their line (``ok``,
    ``skip-recent``, ``skip-busy``, ``skip-held``, ``no-answer:``, ...), ``last_skip`` is the last skipped round's
    line and ``held`` the last round's line when that round was ``skip-held``."""

    session: str
    running: bool
    pid: int | None = None
    every_seconds: float | None = None
    hours: float | None = None
    started: float | None = None
    log: str | None = None
    last: str = ""
    rounds: dict[str, int] = field(default_factory=dict)
    last_skip: str = ""
    held: str = ""

    @property
    def ends(self) -> float | None:
        """The epoch time its ``hours`` run out."""
        return None if self.started is None or self.hours is None else self.started + self.hours * 3600

    def as_dict(self) -> dict[str, Any]:
        return {**asdict(self), "ends": self.ends}


def process_is_keepalive(pid: int, name: str) -> bool:
    """Whether ``pid`` is alive and runs ``schu-colab keepalive NAME --foreground`` (so a reused pid is never signalled)."""
    try:
        words = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    except OSError:
        return False
    text = [os.fsdecode(word) for word in words]
    if "keepalive" not in text:
        return False
    after = text[text.index("keepalive") + 1:]
    return bool(after) and after[0] == name and "--foreground" in after


def _read_state(name: str) -> dict[str, Any] | None:
    """The state file of ``name`` with ``pid`` an int and the settings finite floats; None when missing or malformed."""
    try:
        state = json.loads(state_file(name).read_text(encoding="utf-8"))
        if not isinstance(state, dict) or state.get("session") != name:
            return None
        pid = state["pid"]
        numbers = {key: float(state[key]) for key in ("every_seconds", "hours", "started")}
    except (OSError, ValueError, TypeError, KeyError):
        return None
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0 or not all(map(math.isfinite, numbers.values())):
        return None
    return {"session": name, "pid": pid, **numbers}


def _write_state(name: str, pid: int, every: float, hours: float, started: float) -> None:
    path = state_file(name)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")  # the parent and the child both write
    temporary.write_text(json.dumps({"session": name, "pid": pid, "every_seconds": every, "hours": hours,
                                     "started": started}), encoding="utf-8")
    temporary.replace(path)


def _read_log(path: Path) -> tuple[str, dict[str, int], str, str]:
    """The last line of the keepalive log ``path``, the rounds since its last ``start:`` line counted by their first
    word, the last skipped round's line, and the last round's line when it was ``skip-held``."""
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return "", {}, "", ""
    rounds: dict[str, int] = {}
    last_skip = held = ""
    for line in lines:
        words = line.split(" ", 3)
        if len(words) < 4:
            continue
        kind = words[3].split(" ", 1)[0]
        if kind == "start:":
            rounds, last_skip, held = {}, "", ""
        elif kind not in ("stop", "gone"):
            rounds[kind] = rounds.get(kind, 0) + 1
            if kind in SKIP_REASONS:
                last_skip = line
            held = line if kind == SKIP_HELD else ""
    return (lines[-1] if lines else ""), rounds, last_skip, held


def keepalive_status(name: str) -> KeepaliveStatus:
    """The keepalive of session ``name`` (only reads local files; ``running`` False when there is none)."""
    sessions.check_name(name)
    state = _read_state(name)
    if state is None:
        return KeepaliveStatus(name, False)
    pid = state["pid"]
    last, rounds, last_skip, held = _read_log(log_file(name))
    return KeepaliveStatus(name, process_is_keepalive(pid, name), pid, state["every_seconds"], state["hours"],
                           state["started"], str(log_file(name)), last, rounds, last_skip, held)


def start_keepalive(name: str, every: float = EVERY_SECONDS, hours: float = HOURS,
                    sleep: Callable[[float], None] = time.sleep) -> dict[str, Any]:
    """Start the keepalive of session ``name`` as a detached process here; returns it as JSON with the session's rate.

    Colab must list ``name``. A keepalive already running with the same settings is returned
    (``started`` False); with other settings it is an error.
    """
    _check_settings(every, hours)
    session = sessions.session_status(name)
    current = keepalive_status(name)
    if current.running:
        if (current.every_seconds, current.hours) != (every, hours):
            raise SchuColabError(f"a keepalive for {name!r} already runs (pid {current.pid}, every "
                                 f"{current.every_seconds:g} s, {current.hours:g} h)", f"schu-colab keepalive {name} --stop")
        return _start_result(session, current, started=False)
    args = [sys.executable, "-m", "schu_colab", "keepalive", name, "--foreground",
            "--every", f"{every!r}s", "--hours", repr(hours)]
    pid = start_detached(args, log_file(name))
    _write_state(name, pid, every, hours, time.time())
    sleep(START_CHECK_SECONDS)
    status = keepalive_status(name)
    if not status.running:
        raise SchuColabError(f"the keepalive process for {name!r} ended at once: {status.last or 'no output'}",
                             f"schu-colab keepalive {name} --foreground")
    return _start_result(session, status, started=True)


def _start_result(session: sessions.SessionInfo, status: KeepaliveStatus, started: bool) -> dict[str, Any]:
    rate = session.as_dict()["units_per_hour"]
    return {"command": "keepalive", "ok": True, "action": "start", "started": started, "keepalive": status.as_dict(),
            "units_per_hour": rate, "max_units": None if rate is None else round(rate * (status.hours or 0), 2)}


def stop_keepalive(name: str) -> bool:
    """End the keepalive of session ``name`` (SIGTERM, then SIGKILL of its process group after
    :data:`STOP_WAIT_SECONDS`); True when one ran. A process that ends meanwhile is not an error."""
    status = keepalive_status(name)
    if not status.running or status.pid is None:
        return False
    pid = status.pid
    try:
        os.kill(pid, signal.SIGTERM)
        deadline = time.monotonic() + STOP_WAIT_SECONDS
        while process_is_keepalive(pid, name) and time.monotonic() < deadline:
            time.sleep(0.1)
        if process_is_keepalive(pid, name):
            # A background keepalive leads its own process group, which holds an in-flight `colab exec`.
            if os.getpgid(pid) == pid:
                os.killpg(pid, signal.SIGKILL)
            else:
                os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    return True


def keepalive_running(name: str) -> bool:
    """Whether a keepalive process for session ``name`` is alive here (False for a name schu-colab cannot use, such as ``?``)."""
    try:
        return keepalive_status(name).running
    except SchuColabError:
        return False


class _Stopped(Exception):
    """SIGTERM reached the keepalive loop."""


def _raise_stopped(number: int, frame: FrameType | None) -> None:
    raise _Stopped()


def _mtime(path: Path) -> float | None:
    try:
        return path.stat().st_mtime
    except OSError:
        return None


@dataclass
class Keepalive:
    """The loop of one session's keepalive; ``wall`` is the clock, ``sleep`` the pause, ``out`` gets each log line too."""

    name: str
    every: float
    hours: float
    wall: Callable[[], float] = time.time
    sleep: Callable[[float], None] = time.sleep
    rand: Callable[[], int] = field(default=lambda: random.randint(1, 10**9))
    out: Callable[[str], None] = field(default=lambda line: print(line, flush=True))
    own_until: float = 0.0
    busy_pid: int | None = None
    busy_since: float | None = None

    def say(self, result: str) -> None:
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(self.wall()))} {self.name} {result}"
        self.out(line)
        path = log_file(self.name)
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    def last_kernel_call(self) -> float | None:
        """When another ``colab exec``/``repl`` last wrote NAME's colab CLI history file (wall time), if after our own."""
        moment = _mtime(HISTORY_DIR / f"{self.name}.jsonl")
        return moment if moment is not None and moment > self.own_until else None

    def ping(self) -> str:
        """One ``colab exec`` printing ``A + 1`` under the session's ``colab exec`` lock, taken without waiting:
        ``ok rtt=Ns``, ``wrong-answer``, ``no-answer: ...``, or ``skip-busy (...)`` when another schu-colab command
        holds the lock (it is talking to the kernel at that moment, which is kernel activity itself), ``skip-held
        (...)`` once the same holder held it at every busy round in a row for :data:`HELD_SECONDS`."""
        number = self.rand()
        script = KEEPALIVE_DIR / f"{short_hash(self.name)}.py"
        script.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        script.write_text(f"print({MARK!r}, {number} + 1)\n", encoding="utf-8")
        start = self.wall()
        try:
            with kernel.session_lock(self.name, 0):
                try:
                    result = kernel.run_session_call([sessions.colab_program(), "exec", "-s", self.name, "--timeout",
                                                      str(EXEC_IDLE_SECONDS), "-f", str(script)], EXEC_SECONDS)
                finally:
                    self.own_until = self.wall() + OWN_SLACK
        except SchuColabError as error:
            if error.kind != kernel.BUSY:
                raise
            pid, command = kernel.lock_holder(kernel.lock_file(self.name))
            holder = "holder not recorded" if pid is None else f"pid {pid}: {command or 'no command line'}"
            if self.busy_since is None or pid != self.busy_pid:
                self.busy_pid, self.busy_since = pid, start
            held = start - self.busy_since
            if held >= HELD_SECONDS:
                return (f"{SKIP_HELD} (the colab exec lock has been held for at least {held / 60:.0f} min, {holder}; "
                        f"it may be stopped or hung, nothing talks to the kernel; inspect with "
                        f"`schu-colab doctor {self.name}`)")
            return f"{SKIP_BUSY} (the colab exec lock is held, {holder})"
        self.busy_since = None
        if f"{MARK} {number + 1}" in result.output:
            return f"ok rtt={self.wall() - start:.1f}s"
        if MARK in result.output:
            return "wrong-answer"
        return f"no-answer: exit {result.returncode}, {last_line(result.output) or 'no output'}"

    def round(self) -> str:
        """One round's result line (``gone`` ends the loop). A session whose machine Colab lists without its name
        (``[?]``) has not ended: the round is :data:`SKIP_UNNAMED`, without a ping, which could not reach it (the
        colab CLI 0.8.0 finds a session for ``colab exec -s NAME`` only in its own record, which it has dropped)."""
        try:
            found = sessions.list_sessions()
        except SchuColabError as error:
            return f"sessions-failed: {error.message}"
        if self.name not in {session.name for session in found}:
            unnamed = ledger.listed_without_name((session.name, session.endpoint) for session in found).get(self.name)
            if unnamed is None:
                return "gone"
            self.busy_since = None
            endpoint, listed_as = unnamed
            return (f"{SKIP_UNNAMED} (Colab lists the machine {endpoint} of {self.name} as [{listed_as}]: the colab "
                    f"CLI here has dropped its record of {self.name}, so `colab exec -s {self.name}` answers 'not "
                    "found' and no ping reaches the kernel; without pings Colab may end the session as idle, and "
                    "until then it may still bill: stop it on the Colab web page, Runtime > Manage sessions)")
        last = self.last_kernel_call()
        if last is not None and self.wall() - last < self.every:
            self.busy_since = None
            return f"{SKIP_RECENT} ({max(self.wall() - last, 0):.0f}s ago)"
        return self.ping()

    def run(self) -> str:
        """Rounds every ``every`` until ``hours`` pass, the session is gone, SIGTERM or Ctrl-C; returns the last line."""
        previous = signal.signal(signal.SIGTERM, _raise_stopped)
        try:
            return self._loop()
        except _Stopped:
            return self._end("stop (SIGTERM)")
        except KeyboardInterrupt:
            return self._end("stop (Ctrl-C)")
        finally:
            signal.signal(signal.SIGTERM, previous)

    def _end(self, result: str) -> str:
        self.say(result)
        return result

    def _loop(self) -> str:
        start = self.wall()
        end = start + self.hours * 3600
        _write_state(self.name, os.getpid(), self.every, self.hours, start)
        self.say(f"start: every {self.every:g} s for {self.hours:g} h (pid {os.getpid()})")
        while self.wall() < end:
            result = self.round()
            self.say(result)
            if result == "gone":
                return result
            rounds = int((self.wall() - start) // self.every) + 1  # a round that overran skips the slots it missed
            pause = max(start + rounds * self.every - self.wall(), 0)
            if self.wall() + pause >= end:
                break
            self.sleep(pause)
        return self._end(f"stop after {self.hours:g} h")


# -- command ----------------------------------------------------------------------------------------

def _ends_text(status: dict[str, Any]) -> str:
    ends = status["ends"]
    return "" if ends is None else f", ends {time.strftime('%H:%M', time.localtime(ends))}"


def _rounds_text(status: dict[str, Any]) -> str:
    """The status lines under the first: rounds since start by kind, each skip kind's reason, the last skip and the
    last log line."""
    rounds = status["rounds"]
    lines = [f"warning: {status['held']}"] if status["held"] else []
    if rounds:
        lines.append("rounds since start: " + ", ".join(f"{kind.rstrip(':')} {count}" for kind, count in rounds.items()))
        lines += [f"  {kind}: {reason}" for kind, reason in SKIP_REASONS.items() if kind in rounds]
    if status["last_skip"]:
        lines.append(f"last skipped: {status['last_skip']}")
    if status["last"]:
        lines.append(f"last: {status['last']}")
    return "".join(f"\n{line}" for line in lines)


def _render(result: dict[str, Any]) -> str:
    action = result["action"]
    if action == "foreground":
        return ""
    if action == "stop":
        return f"keepalive for {result['session']} {'stopped' if result['stopped'] else 'was not running'}"
    status = result["keepalive"]
    if not status["running"]:
        last = f" (last: {status['last']})" if status["last"] else ""
        return f"no keepalive running for {status['session']}{last}"
    line = (f"keepalive for {status['session']} running (pid {status['pid']}): one colab exec every "
            f"{status['every_seconds']:g} s when idle{_ends_text(status)}; log {status['log']}")
    if action == "status":
        line += _rounds_text(status)
    if action == "start":
        rate = result["units_per_hour"]
        cost = "" if rate is None else f" at {rate:g} units/h (up to {result['max_units']:g} units)"
        line += f"\nthe session keeps billing{cost} until `schu-colab stop {status['session']}`"
    return line


def _run_keepalive(args: argparse.Namespace) -> dict[str, Any]:
    base = {"command": "keepalive", "ok": True, "session": args.name}
    if args.stop:
        return {**base, "action": "stop", "stopped": stop_keepalive(args.name)}
    if args.status:
        return {**base, "action": "status", "keepalive": keepalive_status(args.name).as_dict()}
    every = parse_duration(args.every)
    _check_settings(every, args.hours)
    if args.foreground:
        current = keepalive_status(args.name)
        if current.running and current.pid != os.getpid():
            raise SchuColabError(f"a keepalive for {args.name!r} already runs (pid {current.pid})",
                                 f"schu-colab keepalive {args.name} --stop")
        stream = sys.stderr if args.json else sys.stdout  # --json keeps stdout to one JSON document
        loop = Keepalive(args.name, every, args.hours, out=lambda line: print(line, file=stream, flush=True))
        return {**base, "action": "foreground", "last": loop.run()}
    return start_keepalive(args.name, every, args.hours)


def add_parser(subparsers: argparse._SubParsersAction, parent: argparse.ArgumentParser) -> None:
    """Register ``schu-colab keepalive``."""
    parser = subparsers.add_parser(
        "keepalive", parents=[parent], help="keep a session's kernel active while you work over SSH (it keeps billing)",
        usage="schu-colab keepalive NAME [--every 7m] [--hours 8] [--foreground] | NAME --status | NAME --stop [--json]",
        description="Start a background process here that runs one tiny `colab exec` on the session NAME every "
                    "--every when no other colab exec reached it, so Colab does not end a session used only over "
                    "SSH. It ends after --hours, when NAME is gone, or on `--stop` / `schu-colab stop NAME`. "
                    "It never creates or stops a session, and the session bills the whole time.")
    parser.add_argument("name", metavar="NAME")
    parser.add_argument("--every", default=f"{EVERY_SECONDS:g}s", metavar="DURATION",
                        help=f"round length: 30s, 7m, 1h (default {EVERY_SECONDS / 60:g}m)")
    parser.add_argument("--hours", type=float, default=HOURS, help=f"end the keepalive after this long (default {HOURS:g})")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--foreground", action="store_true", help="run the loop here instead (Ctrl-C ends it)")
    group.add_argument("--status", action="store_true", help="show the keepalive of NAME: pid, settings, end time, its rounds since start by kind (pings sent, pings skipped and why), a warning when one process has held NAME's colab exec lock for "
                       f"{HELD_SECONDS / 60:g} min, and its last log line")
    group.add_argument("--stop", action="store_true", help="end the keepalive of NAME (the session keeps running)")
    parser.set_defaults(handler=_run_keepalive, render=_render)
