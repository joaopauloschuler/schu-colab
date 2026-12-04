"""The kernel route: shell commands on a Colab VM through ``colab exec`` (the notebook's kernel), no SSH.

For days when Colab refuses SSH (HTTP 403, :data:`schu_colab.ssh.REFUSED_403`) or a caller picks this route on
purpose (:mod:`schu_colab.routes`). The API, from the bottom up:

- :func:`session_lock` -- one ``colab exec`` per session at a time from this computer: ``flock`` on
  :func:`lock_file` (``LOCK_DIR/<hash of NAME>.lock``), held for one call and never across a pause. Every
  schu-colab ``colab exec`` of a session is meant to take it (the keepalive too: ``wait=0`` tries once and raises
  :data:`BUSY`); it does not cover callers that bypass it (another computer, a ``colab exec`` typed by hand).
- :func:`exec_cell` -- one Python cell, sent with ``colab exec -s NAME -f FILE --timeout IDLE`` under a local time
  limit. The cell prints a begin and an end mark around its answer; when a mark is missing (the connection dropped,
  the call hung and was killed at its limit) the cell is sent again after a pause here, up to :data:`CELL_TRIES`
  calls. The kernel runs cells one after another, so a repeat runs after the first try ended: every cell must be
  safe to run twice. The cell runs in a namespace of its own (it binds no name in the notebook).
- :func:`run_snippet` -- a shell line that is safe to run twice, in one cell (``bash -c`` in a process group of its
  own, killed at its time limit); returns its exit code, stdout and stderr.
- :func:`start_detached` -- start a shell line detached, exactly once, in the job layout of :mod:`schu_colab.jobs`
  (a folder with ``cmd``, ``log``, ``exit`` and the one-time mark ``once``): a repeated start cell starts nothing.
- :func:`follow` -- read a detached command's log as it grows (short cells, the pause between them on this
  computer) and return its exit code.
- :class:`KernelSession` -- the face :mod:`schu_colab.jobs` and ``run`` use, like :class:`schu_colab.ssh.Session`.

Commands run with the kernel's environment (not an SSH login's). ``colab exec`` does not create a session, but
nothing here runs before Colab lists NAME (:meth:`KernelSession.prepare`), the rule every route keeps.
"""

from __future__ import annotations

import base64
import binascii
import fcntl
import json
import secrets
import sys
import tempfile
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from schu_colab import jobs, ledger, sessions
from schu_colab.errors import SchuColabError
from schu_colab.process import last_line, run_command
from schu_colab.ssh import DEFAULT_CWD, RUN_SECONDS, Result, Say, remote_command, short_hash

#: Where the per-session lock files live on this computer.
LOCK_DIR = Path.home() / ".cache" / "schu-colab" / "kernel"
#: How long a call waits for the session's lock by default (a holder's call ends within its own time limit).
LOCK_WAIT = 600.0
#: The :class:`SchuColabError` kind raised when the lock is not free in time.
BUSY = "kernel-busy"
#: The :class:`SchuColabError` kind raised when ``colab exec`` says the session is gone.
GONE = "gone"
#: How many calls one cell gets, and the pauses between them (seconds, here, without the lock).
CELL_TRIES = 4
RETRY_PAUSES = (4.0, 7.0, 10.0)
#: ``colab exec --timeout`` (an idle limit) is the cell's own limit plus this; the local cut of a call is the cell's
#: limit plus :data:`STARTUP_SECONDS` (``colab exec`` takes seconds to reach the kernel and can hang before it does).
IDLE_SLACK = 30.0
STARTUP_SECONDS = 90.0
#: The time limit of the shell line of one snippet cell (start, status, log read, kill).
SNIPPET_SECONDS = 60.0
#: Where ``run`` keeps its detached commands on the VM (the job layout, apart from ``job list``).
RUNS_DIR = "/content/.schu-colab/runs"
#: The pauses between log reads of :func:`follow`: the first, the growth factor while nothing new arrives, the most.
FOLLOW_PAUSE = 1.0
FOLLOW_GROWTH = 1.5
FOLLOW_MAX_PAUSE = 10.0
#: The line of a snippet cell that carries its answer.
ANSWER = "schu-colab-answer"

#: Run on the VM in a namespace with LINE (a shell line) and SECONDS; prints one ANSWER line.
SNIPPET_SCRIPT = f"""
import base64, json, os, signal, subprocess
p = subprocess.Popen(["bash", "-c", LINE], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                     start_new_session=True)
try:
    out, err = p.communicate(timeout=SECONDS)
    code = p.returncode
except subprocess.TimeoutExpired:
    os.killpg(p.pid, signal.SIGKILL)
    try:
        out, err = p.communicate(timeout=5)
    except subprocess.TimeoutExpired:
        out, err = b"", b""
    code = 124
    err += ("(timed out after %g s)\\n" % SECONDS).encode()
print({ANSWER!r}, json.dumps({{"exit": code, "stdout": base64.b64encode(out).decode(),
                               "stderr": base64.b64encode(err).decode()}}), flush=True)
"""


def _say_on_stderr(line: str) -> None:
    print(line, file=sys.stderr, flush=True)


# -- the lock -----------------------------------------------------------------------------------------

def lock_file(name: str) -> Path:
    """The lock file of session ``name`` on this computer."""
    return LOCK_DIR / f"{short_hash(name)}.lock"


@contextmanager
def session_lock(name: str, wait: float = LOCK_WAIT, sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.monotonic) -> Iterator[None]:
    """Hold the ``colab exec`` lock of session ``name``, waiting up to ``wait`` seconds (0: try once); raises
    :class:`SchuColabError` of kind :data:`BUSY` when it stays taken."""
    path = lock_file(name)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with path.open("a", encoding="utf-8") as handle:
        start = clock()
        while True:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if clock() - start >= wait:
                    raise SchuColabError(f"another schu-colab process has held the colab exec lock of {name} ({path}) "
                                         f"for {wait:g} s", f"schu-colab doctor {name}", kind=BUSY) from None
                sleep(0.2)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


# -- one cell -----------------------------------------------------------------------------------------

def cell_source(code: str, token: str) -> str:
    """The file ``colab exec`` sends: ``code`` run with ``exec`` in a namespace of its own, between the begin and end
    marks of ``token``; an exception is printed (inside the marks) instead of raised."""
    return (f"print({'[schu-colab ' + token + ' begin]'!r}, flush=True)\n"
            "try:\n"
            f"    exec({code!r}, {{'__name__': 'schu_colab_cell'}})\n"
            "except BaseException as schu_colab_error:\n"
            f"    print({'[schu-colab ' + token + ' failed]'!r}, repr(schu_colab_error), flush=True)\n"
            f"print({'[schu-colab ' + token + ' end]'!r}, flush=True)\n")


def cell_answer(output: str, token: str) -> str | None:
    """The text a cell printed between its marks in ``colab exec``'s ``output``; None when a mark is missing."""
    begin, end = f"[schu-colab {token} begin]", f"[schu-colab {token} end]"
    start = output.find(begin)
    stop = output.find(end, start + 1)
    if start < 0 or stop < 0:
        return None
    return output[start + len(begin):stop].strip("\n")


def exec_cell(name: str, code: str, seconds: float, say: Say = _say_on_stderr,
              sleep: Callable[[float], None] = time.sleep) -> str:
    """Run the Python ``code`` (safe to run twice; at most ``seconds`` long) as one cell on session ``name`` and
    return what it printed. Each try holds :func:`session_lock` for its one ``colab exec`` call; a try whose marks
    are missing is repeated after a pause, up to :data:`CELL_TRIES` tries. Raises :class:`SchuColabError` when the
    code raised, when ``colab exec`` says the session is gone (kind :data:`GONE`), or when no try completed."""
    token = secrets.token_hex(4)
    colab = sessions.colab_program()
    reason = ""
    with tempfile.TemporaryDirectory(prefix="schu-colab-cell-") as folder:
        script = Path(folder) / "cell.py"
        script.write_text(cell_source(code, token), encoding="utf-8")
        for attempt in range(CELL_TRIES):
            with session_lock(name):
                result = run_command([colab, "exec", "-s", name, "-f", str(script), "--timeout",
                                      f"{seconds + IDLE_SLACK:g}"], seconds + STARTUP_SECONDS)
            answer = cell_answer(result.output, token)
            failed = f"[schu-colab {token} failed]"
            if answer is not None and failed in answer:
                raise SchuColabError(f"a kernel cell on {name} raised: {answer.split(failed, 1)[1].strip()}",
                                     f"schu-colab doctor {name}")
            if answer is not None:
                ledger.record_seen({name: ""})
                return answer
            if "appears to be lost" in result.output:
                raise SchuColabError(f"colab exec says the session {name} is lost: {last_line(result.output)}",
                                     "schu-colab list", kind=GONE)
            reason = f"exit {result.returncode}: {last_line(result.output) or 'no output'}"
            if attempt + 1 < CELL_TRIES:
                pause = RETRY_PAUSES[min(attempt, len(RETRY_PAUSES) - 1)]
                say(f"a colab exec cell on {name} did not complete ({reason}); trying again in {pause:g} s")
                sleep(pause)
    raise SchuColabError(f"the kernel of {name} did not complete a cell in {CELL_TRIES} colab exec calls "
                         f"(last: {reason})", f"schu-colab status {name}")


# -- shell lines --------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Answer:
    """What a snippet's shell line did: its exit code (124 at its time limit), stdout and stderr."""

    exit: int
    stdout: str
    stderr: str


def _decode(text: object) -> str:
    if not isinstance(text, str):
        raise ValueError("not text")
    return base64.b64decode(text).decode("utf-8", "replace")


def parse_answer(name: str, printed: str) -> Answer:
    """The :class:`Answer` in a snippet cell's printed text; :class:`SchuColabError` when there is none."""
    for line in printed.splitlines():
        head, _, body = line.partition(" ")
        if head == ANSWER:
            try:
                found = json.loads(body)
                return Answer(int(found["exit"]), _decode(found["stdout"]), _decode(found["stderr"]))
            except (ValueError, KeyError, TypeError, binascii.Error):
                break
    raise SchuColabError(f"a kernel cell on {name} gave no readable answer: {last_line(printed) or 'nothing'}",
                         f"schu-colab doctor {name}")


def run_snippet(name: str, line: str, seconds: float = SNIPPET_SECONDS, say: Say = _say_on_stderr,
                sleep: Callable[[float], None] = time.sleep) -> Answer:
    """Run the shell line ``line`` (safe to run twice) in one cell on session ``name``; ``seconds`` limits it."""
    code = f"LINE = {line!r}\nSECONDS = {seconds!r}\n{SNIPPET_SCRIPT}"
    return parse_answer(name, exec_cell(name, code, seconds + 10.0, say, sleep))


def start_detached(name: str, line: str, job_id: str, cwd: str | None = None, root: str = RUNS_DIR,
                   say: Say = _say_on_stderr, sleep: Callable[[float], None] = time.sleep) -> Answer:
    """Start the shell line ``line`` detached on session ``name`` in ``cwd`` (default ``/content``), once, as
    ``root/job_id`` in the job layout; a repeat of the start cell finds its own one-time mark and starts nothing.
    The answer's exit is 0 when it started, :data:`schu_colab.ssh.NO_CWD` when ``cwd`` does not exist."""
    script = jobs.start_script(jobs.check_id(job_id), line, root, once=secrets.token_hex(8))
    return run_snippet(name, remote_command(script, cwd), SNIPPET_SECONDS, say, sleep)


def watch_script(job_id: str, offset: int, root: str = RUNS_DIR) -> str:
    """The shell lines that print the status line of ``root/job_id`` and then its log from ``offset``
    (:func:`schu_colab.jobs.status_script`, then :func:`schu_colab.jobs.logs_script`)."""
    status = jobs.status_script([job_id], root)
    return f"( {status} )\n{jobs.logs_script(job_id, offset, jobs.KERNEL_LOG_CHUNK, root)}"


def parse_watch(job_id: str, offset: int, output: str) -> tuple[jobs.JobStatus | None, jobs.LogChunk | None]:
    """The status and the log chunk in :func:`watch_script`'s output (None for a part that says the job is gone)."""
    lines = output.split("\n")
    head = [line for line in lines if line.startswith(("job\t", "now\t"))]
    rest = "\n".join(line for line in lines if not line.startswith(("job\t", "now\t")))
    found = jobs.parse_status("\n".join(head))
    return (found[0] if found else None), jobs.parse_logs(job_id, offset, rest)


def follow(name: str, job_id: str, root: str = RUNS_DIR, out: Callable[[str], None] | None = None,
           seconds: float | None = None, say: Say = _say_on_stderr, sleep: Callable[[float], None] = time.sleep,
           clock: Callable[[], float] = time.monotonic) -> tuple[int | None, str]:
    """Read the log of the detached command ``root/job_id`` on session ``name`` until it has ended and the whole log is
    read, giving each new piece to ``out``; return its exit code (None when ``seconds`` passed first) and the whole
    text read. Each read is one short cell; the pause between reads is here and grows while nothing new arrives."""
    deadline = None if seconds is None else clock() + seconds
    offset, pause, text = 0, FOLLOW_PAUSE, []
    while True:
        answer = run_snippet(name, watch_script(job_id, offset, root), SNIPPET_SECONDS, say, sleep)
        if answer.exit != 0:
            raise SchuColabError(f"reading {root}/{job_id}/log on {name} failed (exit {answer.exit}): "
                                 f"{last_line(answer.stderr)}", f"schu-colab doctor {name}")
        status, chunk = parse_watch(job_id, offset, answer.stdout)
        if chunk is None:
            raise SchuColabError(f"the folder {root}/{job_id} is gone from {name}", f"schu-colab status {name}")
        if chunk.text:
            text.append(chunk.text)
            if out is not None:
                out(chunk.text)
        if chunk.complete:
            return chunk.exit_code, "".join(text)
        if status is not None and status.state == "lost" and chunk.next_offset >= chunk.size:
            raise SchuColabError(f"the command {root}/{job_id} on {name} ended without an exit code (its watcher "
                                 f"was killed); its log is {root}/{job_id}/log", f"schu-colab status {name}")
        if deadline is not None and clock() >= deadline:
            return None, "".join(text)
        if chunk.next_offset < chunk.size:
            pause = FOLLOW_PAUSE  # more is waiting: read on at once
            offset = chunk.next_offset
            continue
        pause = FOLLOW_PAUSE if chunk.next_offset > offset else min(FOLLOW_MAX_PAUSE, pause * FOLLOW_GROWTH)
        offset = chunk.next_offset
        sleep(pause if deadline is None else max(0.0, min(pause, deadline - clock())))


def _write(text: str) -> None:
    sys.stdout.write(text)
    sys.stdout.flush()


class KernelSession:
    """Session ``name`` over the kernel route, with the ``run`` of :class:`schu_colab.ssh.Session` (see the module
    docstring). ``listed`` says the caller has already checked that Colab lists the session."""

    route = "kernel"

    def __init__(self, name: str, say: Say = _say_on_stderr, listed: bool = False,
                 sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic) -> None:
        self.name = name
        self.say = say
        self.listed = listed
        self.sleep = sleep
        self.clock = clock

    def prepare(self) -> None:
        """Check once that Colab lists the session (raises :class:`SchuColabError` when it does not)."""
        if not self.listed:
            sessions.session_status(self.name)
            self.listed = True

    def run(self, command: str | Sequence[str], cwd: str | None = None, timeout: float | None = None,
            echo: bool = False, repeatable: bool = False) -> Result:
        """Run ``command`` (a shell line or words) on the VM in ``cwd`` (default ``/content``); exit 3 when ``cwd``
        does not exist, 124 after ``timeout`` (default :data:`schu_colab.ssh.RUN_SECONDS`).

        ``repeatable`` (the command is safe to run twice): one cell runs it and returns its stdout and stderr.
        Otherwise it starts detached, once, in :data:`RUNS_DIR` and its log is read until it ends (``echo`` copies
        it here as it arrives); stdout then holds stdout and stderr together, and after ``timeout`` the command goes
        on running on the VM.
        """
        self.prepare()
        start = self.clock()
        limit = timeout or RUN_SECONDS
        folder = cwd or DEFAULT_CWD
        line = remote_command(command, folder)
        if repeatable:
            answer = run_snippet(self.name, line, limit, self.say, self.sleep)
            return Result(answer.exit, answer.stdout, answer.stderr, round(self.clock() - start, 3))
        job_id = f"run-{time.strftime('%H%M%S')}-{secrets.token_hex(4)}"
        started = start_detached(self.name, jobs.command_line(command), job_id, folder, RUNS_DIR, self.say,
                                 self.sleep)
        if started.exit != 0:
            return Result(started.exit, started.stdout, started.stderr, round(self.clock() - start, 3))
        left = max(0.0, limit - (self.clock() - start))
        code, text = follow(self.name, job_id, RUNS_DIR, _write if echo else None, left, self.say, self.sleep,
                            self.clock)
        seconds = round(self.clock() - start, 3)
        if code is None:
            note = (f"(timed out after {limit:g} s; the command goes on running on the VM, its log is "
                    f"{RUNS_DIR}/{job_id}/log)\n")
            if echo:
                sys.stderr.write(note)
            return Result(124, text, note, seconds)
        return Result(code, text, "", seconds)
