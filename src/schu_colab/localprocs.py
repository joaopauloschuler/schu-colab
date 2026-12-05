"""This user's processes on the local computer, read from ``/proc`` (standard library only), and the ``colab`` calls
among them.

The seams tests fake (``tests/conftest.py`` refuses the real ones): :func:`list_processes`, :func:`signal_process`,
:func:`process_alive`. :func:`colab_call` names a ``colab`` call by its words, exactly: the program (``colab``, or a
Python interpreter running a file called ``colab``), its subcommand, and the session given with ``-s NAME``,
``-sNAME``, ``--session NAME`` or ``--session=NAME``; a word that merely contains ``colab`` or the name never matches.
"""

from __future__ import annotations

import os
import re
import signal
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

#: The ``colab`` subcommands that reach a session's Jupyter server: ``exec`` runs a cell in its kernel, ``upload`` and
#: ``download`` use its contents API. schu-colab puts a local time limit on each such call it starts.
SESSION_CALLS = ("exec", "upload", "download")
_PYTHON = re.compile(r"python[0-9.]*")
#: How long a process gets to end after SIGTERM before it gets SIGKILL.
SIGNAL_WAIT = 3.0


@dataclass(frozen=True)
class LocalProcess:
    """One process here: its pid, argument list and age in seconds."""

    pid: int
    args: list[str]
    age: float


def _uptime() -> float:
    return float(Path("/proc/uptime").read_text(encoding="utf-8").split()[0])


def list_processes() -> list[LocalProcess]:
    """This user's processes, this process left out."""
    uptime, ticks = _uptime(), os.sysconf("SC_CLK_TCK")
    found = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit() or int(entry.name) == os.getpid():
            continue
        try:
            if entry.stat().st_uid != os.getuid():
                continue
            words = (entry / "cmdline").read_bytes().split(b"\0")
            stat = (entry / "stat").read_bytes()
            started = int(stat.rsplit(b")", 1)[1].split()[19])  # field 22, starttime, in clock ticks after boot
        except (OSError, IndexError, ValueError):
            continue
        found.append(LocalProcess(int(entry.name), [os.fsdecode(word) for word in words if word],
                                  round(max(uptime - started / ticks, 0.0), 1)))
    return found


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
        return Path(f"/proc/{pid}/stat").read_bytes().rsplit(b")", 1)[1].split()[0] != b"Z"
    except (OSError, IndexError):
        return False


def wait_gone(pids: Sequence[int], sleep: Callable[[float], None] = time.sleep,
              clock: Callable[[], float] = time.monotonic, seconds: float = SIGNAL_WAIT) -> list[int]:
    """Wait up to ``seconds`` for ``pids`` to end; the pids still alive."""
    deadline = clock() + seconds
    while clock() < deadline and any(process_alive(pid) for pid in pids):
        sleep(0.2)
    return [pid for pid in pids if process_alive(pid)]


def colab_call(words: Sequence[str]) -> tuple[str, list[str]] | None:
    """The subcommand and the words after it when ``words`` run the ``colab`` program, else None."""
    if words and Path(words[0]).name == "colab":
        start = 0
    elif len(words) > 1 and _PYTHON.fullmatch(Path(words[0]).name) and Path(words[1]).name == "colab":
        start = 1  # the script's interpreter, as /proc shows a program started through its #! line
    else:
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


def session_calls(name: str, older_than: float = 0.0) -> list[LocalProcess]:
    """This user's ``colab exec``/``upload``/``download`` calls for session ``name`` at least ``older_than`` s old."""
    return [process for process in list_processes()
            if process.age >= older_than and is_session_call(process.args, name)]


def end_session_calls(name: str, older_than: float, sleep: Callable[[float], None] = time.sleep,
                      clock: Callable[[], float] = time.monotonic) -> dict[str, list]:
    """End this user's ``colab`` calls for session ``name`` at least ``older_than`` s old: SIGTERM (and SIGCONT, as a
    stopped process acts on SIGTERM only once it runs), then SIGKILL for those alive after :data:`SIGNAL_WAIT` that
    still match (a pid reused meanwhile is left alone)."""
    found = session_calls(name, older_than)
    for process in found:
        signal_process(process.pid, signal.SIGTERM)
        signal_process(process.pid, signal.SIGCONT)
    stubborn = wait_gone([process.pid for process in found], sleep, clock)
    again = {process.pid for process in session_calls(name, older_than)}
    killed = [pid for pid in stubborn if pid in again]
    for pid in killed:
        signal_process(pid, signal.SIGKILL)
    return {"ended": [describe(process) for process in found], "needed_sigkill": killed,
            "still_alive": [process.pid for process in found if process_alive(process.pid)]}


def describe(process: LocalProcess) -> dict[str, object]:
    """``{"pid", "age_seconds", "args"}`` of ``process`` (the command line cut at 200 characters)."""
    return {"pid": process.pid, "age_seconds": process.age, "args": " ".join(process.args)[:200]}
