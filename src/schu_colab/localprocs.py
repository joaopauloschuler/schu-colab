"""This user's processes on the local computer, read from ``/proc`` (standard library only), and the ``colab`` calls
among them.

Everything here reads :data:`PROC` (``tests/conftest.py`` points it at a fake tree in ``tmp_path`` and refuses
:func:`signal_process`). :func:`colab_call` names a ``colab`` call by its words, exactly: the program (``colab``, or
an interpreter whose name starts with ``python`` or ``pypy`` running a file called ``colab``, interpreter options
such as ``-u`` before it), its subcommand, and the session given with ``-s NAME``, ``-sNAME``, ``--session NAME`` or
``--session=NAME``; a word that merely contains ``colab`` or the name never matches.

A call's age counts from boot time, which includes time this computer was suspended, while schu-colab's time limits
on its calls run on a monotonic clock that does not: age alone does not prove a call abandoned.
:func:`classify_session_calls` therefore spares every call that descends (by parent pid) from a process holding the
session's ``colab exec`` lock in ``/proc/locks``: schu-colab holds that lock for the whole of each call it starts and
waits for it, so such a call is still awaited. A call whose parent is gone (it was reparented to pid 1 or a
subreaper) or does not descend from the holder is a leftover once it is old enough.
"""

from __future__ import annotations

import os
import signal
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

#: The ``colab`` subcommands that reach a session's Jupyter server: ``exec`` runs a cell in its kernel, ``upload`` and
#: ``download`` use its contents API. schu-colab puts a local time limit on each such call it starts.
SESSION_CALLS = ("exec", "upload", "download")
#: The longest local time limit schu-colab puts on one such call (:func:`schu_colab.kernel.run_session_call` refuses a
#: longer one); :data:`schu_colab.doctor.LEFTOVER_SECONDS` is derived from it.
MAX_CALL_SECONDS = 2000.0
#: The process file system; tests point it at a fake tree.
PROC = Path("/proc")
_INTERPRETERS = ("python", "pypy")
#: Interpreter options whose value is the next word.
_OPTIONS_WITH_VALUE = frozenset({"-W", "-X", "--check-hash-based-pycs"})
#: How long a process gets to end after SIGTERM before it gets SIGKILL, and after SIGKILL before it is listed again.
SIGNAL_WAIT = 3.0
KILL_WAIT = 2.0


@dataclass(frozen=True)
class LocalProcess:
    """One process here: its pid, argument list, age in seconds (from boot time, so it includes time suspended) and
    parent pid (0 when unknown)."""

    pid: int
    args: list[str]
    age: float
    ppid: int = 0


def _uptime() -> float:
    return float((PROC / "uptime").read_text(encoding="utf-8").split()[0])


def list_processes() -> list[LocalProcess]:
    """This user's processes, this process left out."""
    uptime, ticks = _uptime(), os.sysconf("SC_CLK_TCK")
    found = []
    for entry in PROC.iterdir():
        if not entry.name.isdigit() or int(entry.name) == os.getpid():
            continue
        try:
            if entry.stat().st_uid != os.getuid():
                continue
            words = (entry / "cmdline").read_bytes().split(b"\0")
            fields = (entry / "stat").read_bytes().rsplit(b")", 1)[1].split()
            parent = int(fields[1])  # field 4, ppid
            started = int(fields[19])  # field 22, starttime, in clock ticks after boot
        except (OSError, IndexError, ValueError):
            continue
        found.append(LocalProcess(int(entry.name), [os.fsdecode(word) for word in words if word],
                                  round(max(uptime - started / ticks, 0.0), 1), parent))
    return found


def command_line(pid: int) -> str:
    """The command line of ``pid`` as one line ("" when it cannot be read)."""
    try:
        words = (PROC / str(pid) / "cmdline").read_bytes().split(b"\0")
    except OSError:
        return ""
    return " ".join(os.fsdecode(word) for word in words if word)


def lock_holder_pids(path: Path) -> list[int] | None:
    """The pids holding a lock on the file ``path``, from ``/proc/locks`` matched on its device and inode (processes
    waiting for the lock are not holders); [] when ``path`` does not exist, None when ``/proc/locks`` cannot be read."""
    try:
        status = path.stat()
    except OSError:
        return []
    try:
        lines = (PROC / "locks").read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    device = (os.major(status.st_dev), os.minor(status.st_dev))
    holders = []
    for line in lines:
        fields = line.split()  # "1: FLOCK ADVISORY WRITE PID MAJ:MIN:INODE START END"; a waiter has "->" after "1:"
        if len(fields) < 6 or not fields[4].isdigit():
            continue
        major, minor, inode = (fields[5].split(":") + ["", ""])[:3]
        try:
            if (int(major, 16), int(minor, 16)) == device and int(inode) == status.st_ino:
                holders.append(int(fields[4]))
        except ValueError:
            continue
    return holders


def signal_process(pid: int, number: int) -> bool:
    """Send signal ``number`` to ``pid``; False when it no longer exists or is not this user's."""
    try:
        os.kill(pid, number)
    except (ProcessLookupError, PermissionError):
        return False
    return True


def process_alive(pid: int) -> bool:
    """Whether ``pid`` exists and is not a zombie."""
    try:
        return (PROC / str(pid) / "stat").read_bytes().rsplit(b")", 1)[1].split()[0] != b"Z"
    except (OSError, IndexError):
        return False


def wait_gone(pids: Sequence[int], sleep: Callable[[float], None] = time.sleep,
              clock: Callable[[], float] = time.monotonic, seconds: float = SIGNAL_WAIT) -> list[int]:
    """Wait up to ``seconds`` for ``pids`` to end; the pids still alive."""
    deadline = clock() + seconds
    while clock() < deadline and any(process_alive(pid) for pid in pids):
        sleep(0.2)
    return [pid for pid in pids if process_alive(pid)]


def _script_index(words: Sequence[str]) -> int | None:
    """Where the script stands in ``words`` run by a ``python*``/``pypy*`` interpreter (after its options); None for
    another program, ``-c``/``-m`` or no script."""
    if not Path(words[0]).name.startswith(_INTERPRETERS):
        return None
    index = 1
    while index < len(words) and words[index].startswith("-"):
        word = words[index]
        if word == "--":
            return index + 1
        if word[:2] in ("-c", "-m"):
            return None
        index += 2 if word in _OPTIONS_WITH_VALUE else 1
    return index


def colab_call(words: Sequence[str]) -> tuple[str, list[str]] | None:
    """The subcommand and the words after it when ``words`` run the ``colab`` program, else None."""
    if not words:
        return None
    if Path(words[0]).name == "colab":
        start = 0
    else:
        start = _script_index(words)  # the script's interpreter, as /proc shows a program started through its #! line
        if start is None or start >= len(words) or Path(words[start]).name != "colab":
            return None
    if len(words) < start + 2:
        return None
    return words[start + 1], list(words[start + 2:])


def names_session(rest: Sequence[str], name: str) -> bool:
    """Whether the words ``rest`` give the session ``name``: ``-s NAME``, ``-sNAME``, ``--session NAME`` or
    ``--session=NAME``."""
    pairs = zip(rest, rest[1:])
    return (f"--session={name}" in rest or f"-s{name}" in rest
            or any(flag in ("-s", "--session") and value == name for flag, value in pairs))


def is_session_call(words: Sequence[str], name: str) -> bool:
    """Whether ``words`` run ``colab exec``, ``colab upload`` or ``colab download`` for session ``name``."""
    call = colab_call(words)
    return call is not None and call[0] in SESSION_CALLS and names_session(call[1], name)


def descends_from(process: LocalProcess, ancestors: set[int], table: dict[int, LocalProcess]) -> bool:
    """Whether one of ``ancestors`` is the parent of ``process``, or its parent's parent and so on through ``table``."""
    pid, seen = process.ppid, set()
    while pid > 1 and pid not in seen:
        if pid in ancestors:
            return True
        seen.add(pid)
        parent = table.get(pid)
        if parent is None:
            return False
        pid = parent.ppid
    return False


@dataclass(frozen=True)
class SessionCalls:
    """The ``colab`` calls for one session: ``leftovers`` are at least the given age and descend from no holder of the
    session's lock; ``in_use`` are the others. ``holders`` are the lock's holders (None: ``/proc/locks`` could not be
    read, so no call is proved a leftover and every call is in ``in_use``)."""

    leftovers: list[LocalProcess]
    in_use: list[LocalProcess]
    holders: list[int] | None


def classify_session_calls(name: str, older_than: float, lock: Path) -> SessionCalls:
    """This user's ``colab`` calls for session ``name``, split by the rule of the module docstring: a call at least
    ``older_than`` s old is a leftover unless it descends from a process holding the lock file ``lock``."""
    table = {process.pid: process for process in list_processes()}
    calls = [process for process in table.values() if is_session_call(process.args, name)]
    holders = lock_holder_pids(lock)
    if holders is None:
        return SessionCalls([], calls, None)
    leftovers = [process for process in calls
                 if process.age >= older_than and not descends_from(process, set(holders), table)]
    return SessionCalls(leftovers, [process for process in calls if process not in leftovers], holders)


def end_session_calls(name: str, older_than: float, lock: Path, sleep: Callable[[float], None] = time.sleep,
                      clock: Callable[[], float] = time.monotonic) -> dict[str, list]:
    """End the leftover ``colab`` calls for session ``name`` (:func:`classify_session_calls`): SIGTERM (and SIGCONT,
    as a stopped process acts on SIGTERM only once it runs), then SIGKILL for those alive after :data:`SIGNAL_WAIT`
    that are still leftovers (a pid reused meanwhile, or a call a lock holder now awaits, is left alone), then a
    wait of up to :data:`KILL_WAIT` for them to go."""
    found = classify_session_calls(name, older_than, lock).leftovers
    for process in found:
        signal_process(process.pid, signal.SIGTERM)
        signal_process(process.pid, signal.SIGCONT)
    stubborn = wait_gone([process.pid for process in found], sleep, clock)
    again = {process.pid for process in classify_session_calls(name, older_than, lock).leftovers}
    killed = [pid for pid in stubborn if pid in again]
    for pid in killed:
        signal_process(pid, signal.SIGKILL)
    wait_gone(killed, sleep, clock, KILL_WAIT)
    return {"ended": [describe(process) for process in found], "needed_sigkill": killed,
            "still_alive": [process.pid for process in found if process_alive(process.pid)]}


def describe(process: LocalProcess) -> dict[str, object]:
    """``{"pid", "age_seconds", "args"}`` of ``process`` (the command line cut at 200 characters)."""
    return {"pid": process.pid, "age_seconds": process.age, "args": " ".join(process.args)[:200]}
