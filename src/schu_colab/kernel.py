"""The kernel route: shell commands on a Colab VM through ``colab exec`` (the notebook's kernel), no SSH.

For days when Colab refuses SSH (HTTP 403, :data:`schu_colab.ssh.REFUSED_403`) or a caller picks this route on
purpose (:mod:`schu_colab.routes`). The API, from the bottom up:

- :func:`session_lock` -- one ``colab exec`` per session at a time from this computer: ``flock`` on
  :func:`lock_file` (``LOCK_DIR/<hash of NAME>.lock``), held for one call and never across a pause; the holder
  writes its pid and command line into the file (:func:`lock_holder`), and a caller that waits longer than
  :data:`LOCK_NOTICE` says so once, naming the holder. Every ``colab exec``, ``upload`` and ``download`` that
  schu-colab starts takes it: :func:`exec_cell`, :func:`copy_file`, :func:`schu_colab.reset.end_on_vm` and the
  keepalive's ping (``wait=0``: it tries once, and :data:`BUSY` skips the ping), each through
  :func:`run_session_call`, which refuses a time limit above :data:`schu_colab.localprocs.MAX_CALL_SECONDS`. It does
  not cover callers that bypass it (another computer, a ``colab exec`` typed by hand); ``doctor NAME`` lists
  leftover calls.
- :func:`exec_cell` -- one Python cell, sent with ``colab exec -s NAME -f FILE --timeout IDLE`` under a local time
  limit. The cell prints a begin and an end mark around its answer; when a mark is missing (the connection dropped,
  the call hung and was killed at its limit) the cell is sent again after a pause here, up to :data:`CELL_TRIES`
  calls. The kernel runs cells one after another, so a repeat runs after the first try ended: every cell must be
  safe to run twice. The cell runs in a namespace of its own (it binds no name in the notebook).
- :func:`copy_file` -- one ``colab upload`` or ``colab download`` call (the Jupyter contents API over HTTP, not a
  cell), under the same lock and a local time limit, repeated like a cell when it fails. The colab CLI 0.8.0 reads
  the whole file into memory and sends it base64-encoded in one request, so callers send large data in parts
  (:mod:`schu_colab.kernel_files`); each call appends one short line (no content) to the history file below.
  :func:`upload_text` sends a text this way (a setup script), so that no cell holds it.
- :func:`run_snippet` -- a shell line that is safe to run twice, in one cell (``bash -c`` in a process group of its
  own, killed at its time limit); returns its exit code, stdout and stderr (as JSON text, not base64: the colab CLI
  appends every cell's code and output to its history file on this computer, ``~/.config/colab-cli/history/NAME.jsonl``,
  and it has no switch to stop that, so every byte a cell prints is also written there).
- :func:`start_detached` -- start a shell line detached, exactly once, in the job layout of :mod:`schu_colab.jobs`
  (a folder with ``cmd``, ``log``, ``exit`` and the one-time mark ``once``): a repeated start cell starts nothing.
  The same cell deletes the folders of commands that ended :data:`schu_colab.jobs.RUN_KEEP_HOURS` ago.
- :func:`follow` -- read a detached command's log as it grows (short cells, gzip-compressed, the pause between them
  on this computer, :data:`schu_colab.jobs.KERNEL_BACKLOG_PAUSE` while a backlog is read) and return its exit code.
- :class:`KernelSession` -- the face :mod:`schu_colab.jobs` and ``run`` use, like :class:`schu_colab.ssh.Session`.

Commands run with the kernel's environment (not an SSH login's). ``colab exec`` does not create a session, but
nothing here runs before Colab lists NAME (:meth:`KernelSession.prepare`), the rule every route keeps.
"""

from __future__ import annotations

import fcntl
import json
import os
import secrets
import sys
import tempfile
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from schu_colab import jobs, ledger, localprocs, sessions, watch
from schu_colab.errors import SchuColabError
from schu_colab.process import CommandResult, last_line, run_command
from schu_colab.ssh import DEFAULT_CWD, NO_CWD, RUN_SECONDS, Result, Say, remote_command, short_hash

#: Where the per-session lock files live on this computer.
LOCK_DIR = Path.home() / ".cache" / "schu-colab" / "kernel"
#: How long a call waits for the session's lock by default (a holder's call ends within its own time limit).
LOCK_WAIT = 600.0
#: How often a waiting caller tries the lock, and after how long it says once on stderr that it waits.
LOCK_POLL = 0.2
LOCK_NOTICE = 5.0
#: The :class:`SchuColabError` kind raised when the lock is not free in time.
BUSY = "kernel-busy"
def lost_marks(name: str) -> tuple[str, str]:
    """What a ``colab`` call on session ``name`` prints when it found no session (colab 0.8.0): ``colab exec`` got
    HTTP 404/401 from the VM ("appears to be lost", and the colab CLI drops its record of the session), or the colab
    CLI has no record of it (``State.get_session``: "not found")."""
    return f"[colab] Session '{name}' appears to be lost", f"[colab] Session '{name}' not found."


#: How many calls one cell gets, and the pauses between them (seconds, here, without the lock).
CELL_TRIES = 4
RETRY_PAUSES = (4.0, 7.0, 10.0)
#: ``colab exec --timeout`` (an idle limit) is the cell's own limit plus this; the local cut of a call is the cell's
#: limit plus :data:`STARTUP_SECONDS` (``colab exec`` takes seconds to reach the kernel and can hang before it does).
IDLE_SLACK = 30.0
STARTUP_SECONDS = 90.0
#: The time limit of the shell line of one snippet cell (start, status, log read, kill).
SNIPPET_SECONDS = 60.0
#: The local time limit of one ``colab upload`` or ``colab download`` call (one part of an archive: at least
#: 37 KB/s for a part of :data:`schu_colab.kernel_files.PART_BYTES`).
COPY_SECONDS = 900.0
#: The pauses between log reads of :func:`follow`: the first, the growth factor while nothing new arrives, the most.
FOLLOW_PAUSE = 1.0
FOLLOW_GROWTH = 1.5
FOLLOW_MAX_PAUSE = 10.0
#: The line of a snippet cell that carries its answer.
ANSWER = "schu-colab-answer"

#: Run on the VM in a namespace with LINE (a shell line) and SECONDS; prints one ANSWER line.
SNIPPET_SCRIPT = f"""
import json, os, signal, subprocess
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
print({ANSWER!r}, json.dumps({{"exit": code, "stdout": out.decode("utf-8", "replace"),
                               "stderr": err.decode("utf-8", "replace")}}), flush=True)
"""


def _say_on_stderr(line: str) -> None:
    print(line, file=sys.stderr, flush=True)


# -- the lock -----------------------------------------------------------------------------------------

def lock_file(name: str) -> Path:
    """The lock file of session ``name`` on this computer."""
    return LOCK_DIR / f"{short_hash(name)}.lock"


def lock_holder(path: Path) -> tuple[int | None, str]:
    """The pid and command line that the holder of the lock file ``path`` wrote into it ((None, "") when unknown)."""
    try:
        text = path.read_text(encoding="utf-8").strip()
    except OSError:
        return None, ""
    pid, _, command = text.partition(" ")
    return (int(pid), command) if pid.isdigit() else (None, "")


def _holder_text(path: Path) -> tuple[str, str]:
    """Who holds the lock ``path`` in words, and the command that shows that process."""
    pid, command = lock_holder(path)
    if pid is None:
        return "another process", f"fuser -v {path}"
    return f"pid {pid} ({command or 'no command line'})", f"ps -o pid,etime,args -p {pid}"


@contextmanager
def session_lock(name: str, wait: float = LOCK_WAIT, say: Say = _say_on_stderr,
                 sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic) -> Iterator[None]:
    """Hold the ``colab exec`` lock of session ``name``, waiting up to ``wait`` seconds (0: try once); raises
    :class:`SchuColabError` of kind :data:`BUSY` when it stays taken. A wait longer than :data:`LOCK_NOTICE` is said
    once through ``say``. The holder's pid and command line stand in the lock file while it holds it."""
    path = lock_file(name)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with path.open("a", encoding="utf-8") as handle:
        start = clock()
        told = False
        while True:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                waited = clock() - start
                if waited >= wait:
                    holder, show = _holder_text(path)
                    raise SchuColabError(f"{holder} has held the colab exec lock of {name} ({path}) for the "
                                         f"{wait:g} s this command waits", show, kind=BUSY) from None
                if not told and waited >= LOCK_NOTICE:
                    told = True
                    say(f"waiting for the colab exec lock of {name}, held by {_holder_text(path)[0]} "
                        f"(up to {wait:g} s)")
                sleep(LOCK_POLL)
        try:
            handle.truncate(0)
            handle.write(f"{os.getpid()} {' '.join(sys.argv)}\n")
            handle.flush()
            yield
        finally:
            handle.truncate(0)
            handle.flush()
            fcntl.flock(handle, fcntl.LOCK_UN)


def run_session_call(args: list[str], seconds: float) -> CommandResult:
    """Run one ``colab exec``, ``upload`` or ``download`` call ``args`` cut after ``seconds``; every such call
    schu-colab starts goes through here. Raises ValueError for a limit above
    :data:`schu_colab.localprocs.MAX_CALL_SECONDS` (``doctor NAME`` takes a call older than that for a leftover)."""
    if not 0 < seconds <= localprocs.MAX_CALL_SECONDS:
        raise ValueError(f"a colab call's time limit must be above 0 and at most {localprocs.MAX_CALL_SECONDS:g} s, "
                         f"not {seconds:g} s")
    return run_command(args, seconds)


def _raise_when_unlisted(name: str, sleep: Callable[[float], None]) -> None:
    """After a ``colab`` call on session ``name`` that failed: raise :func:`schu_colab.watch.ended_error` when
    ``colab sessions`` no longer lists it (or lists another machine under its name), :func:`schu_colab.watch.unnamed_error`
    when it lists its machine without its name; return when it lists it or cannot be read (then the call is tried
    again as before)."""
    state, found = watch.listing(name, sleep=sleep)
    if state == "missing":
        raise watch.ended_error(name)
    if state == "other":
        raise watch.ended_error(name, reason=f"Colab lists another machine under the name {name} ({found})")
    if state == "unnamed":
        raise watch.unnamed_error(name, *found.split(" ", 1))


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
    are missing is repeated after a pause, up to :data:`CELL_TRIES` tries, unless ``colab sessions`` no longer lists
    the session. Raises :class:`SchuColabError` when the code raised, when the session has ended (kind
    :data:`schu_colab.errors.GONE`: ``colab exec`` says it is lost, or Colab no longer lists it), or when no try
    completed."""
    token = secrets.token_hex(4)
    colab = sessions.colab_program()
    reason = ""
    with tempfile.TemporaryDirectory(prefix="schu-colab-cell-") as folder:
        script = Path(folder) / "cell.py"
        script.write_text(cell_source(code, token), encoding="utf-8")
        for attempt in range(CELL_TRIES):
            with session_lock(name, say=say):
                result = run_session_call([colab, "exec", "-s", name, "-f", str(script), "--timeout",
                                           f"{seconds + IDLE_SLACK:g}"], seconds + STARTUP_SECONDS)
            answer = cell_answer(result.output, token)
            failed = f"[schu-colab {token} failed]"
            if answer is not None and failed in answer:
                raise SchuColabError(f"a kernel cell on {name} raised: {answer.split(failed, 1)[1].strip()}",
                                     f"schu-colab doctor {name}")
            if answer is not None:
                ledger.record_seen({name: ""})
                return answer
            if any(mark in result.output for mark in lost_marks(name)):
                raise watch.lost_or_unreachable(name, f"colab exec says: {last_line(result.output)}", sleep)
            reason = f"exit {result.returncode}: {last_line(result.output) or 'no output'}"
            _raise_when_unlisted(name, sleep)
            if attempt + 1 < CELL_TRIES:
                pause = RETRY_PAUSES[min(attempt, len(RETRY_PAUSES) - 1)]
                say(f"a colab exec cell on {name} did not complete ({reason}); trying again in {pause:g} s")
                sleep(pause)
    raise SchuColabError(f"the kernel of {name} did not complete a cell in {CELL_TRIES} colab exec calls "
                         f"(last: {reason})", f"schu-colab status {name}")


# -- whole files --------------------------------------------------------------------------------------

def copy_file(name: str, verb: str, source: str, target: str, seconds: float = COPY_SECONDS,
              say: Say = _say_on_stderr, sleep: Callable[[float], None] = time.sleep) -> None:
    """Copy one file with ``colab upload -s NAME SOURCE TARGET`` (``verb`` ``upload``: a local file to the VM) or
    ``colab download -s NAME SOURCE TARGET`` (``download``: a VM file here). Each try holds :func:`session_lock` and is
    cut after ``seconds``; a try that fails is repeated after a pause, up to :data:`CELL_TRIES` tries (a copy writes
    the whole target again), unless ``colab sessions`` no longer lists the session. Raises :class:`SchuColabError`
    when the session has ended (kind :data:`schu_colab.errors.GONE`), the VM file is missing, or no try completed.
    Error and retry messages quote the colab CLI through :func:`schu_colab.process.last_line`, which redacts the
    runtime's proxy token that a failed upload prints in its URL."""
    colab = sessions.colab_program()
    done = {"upload": "[colab] Uploaded", "download": "[colab] Downloaded"}[verb]
    reason = ""
    for attempt in range(CELL_TRIES):
        with session_lock(name, say=say):
            result = run_session_call([colab, verb, "-s", name, source, target], seconds)
        if result.returncode == 0 and done in result.output:
            ledger.record_seen({name: ""})
            return
        if lost_marks(name)[1] in result.output:
            raise watch.lost_or_unreachable(name, f"colab {verb} says: {last_line(result.output)}", sleep)
        if "File or directory not found" in result.output:
            raise SchuColabError(f"colab {verb} of {source} to {target} on {name} found no such file or folder on "
                                 f"the VM: {last_line(result.output)}", f"schu-colab doctor {name}")
        reason = f"exit {result.returncode}: {last_line(result.output) or 'no output'}"
        _raise_when_unlisted(name, sleep)
        if attempt + 1 < CELL_TRIES:
            pause = RETRY_PAUSES[min(attempt, len(RETRY_PAUSES) - 1)]
            say(f"colab {verb} of {source} on {name} did not complete ({reason}); trying again in {pause:g} s")
            sleep(pause)
    raise SchuColabError(f"colab {verb} of {source} to {target} on {name} failed {CELL_TRIES} times "
                         f"(last: {reason})", f"schu-colab status {name}")


def upload_text(name: str, text: str, target: str, say: Say = _say_on_stderr,
                sleep: Callable[[float], None] = time.sleep) -> None:
    """Write ``text`` to the VM file ``target`` (its folder must exist) with :func:`copy_file`, through a temporary
    file here (mode 0600, deleted also on failure): the colab CLI's history file gets the two paths, not ``text``."""
    descriptor, local = tempfile.mkstemp(prefix="schu-colab-upload-")
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(text)
        copy_file(name, "upload", local, target, say=say, sleep=sleep)
    finally:
        os.unlink(local)


# -- shell lines --------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Answer:
    """What a snippet's shell line did: its exit code (124 at its time limit), stdout and stderr."""

    exit: int
    stdout: str
    stderr: str


def _text(value: object) -> str:
    if not isinstance(value, str):
        raise ValueError("not text")
    return value


def parse_answer(name: str, printed: str) -> Answer:
    """The :class:`Answer` in a snippet cell's printed text; :class:`SchuColabError` when there is none."""
    for line in printed.splitlines():
        head, _, body = line.partition(" ")
        if head == ANSWER:
            try:
                found = json.loads(body)
                return Answer(int(found["exit"]), _text(found["stdout"]), _text(found["stderr"]))
            except (ValueError, KeyError, TypeError):
                break
    raise SchuColabError(f"a kernel cell on {name} gave no readable answer: {last_line(printed) or 'nothing'}",
                         f"schu-colab doctor {name}")


def run_snippet(name: str, line: str, seconds: float = SNIPPET_SECONDS, say: Say = _say_on_stderr,
                sleep: Callable[[float], None] = time.sleep) -> Answer:
    """Run the shell line ``line`` (safe to run twice) in one cell on session ``name``; ``seconds`` limits it."""
    code = f"LINE = {line!r}\nSECONDS = {seconds!r}\n{SNIPPET_SCRIPT}"
    return parse_answer(name, exec_cell(name, code, seconds + 10.0, say, sleep))


def start_detached(name: str, line: str, job_id: str, cwd: str | None = None, root: str | None = None,
                   say: Say = _say_on_stderr, sleep: Callable[[float], None] = time.sleep) -> Answer:
    """Start the shell line ``line`` detached on session ``name`` in ``cwd`` (default ``/content``), once, as
    ``root/job_id`` (default :data:`schu_colab.jobs.RUNS_DIR`) in the job layout; a repeat of the start cell finds
    its own one-time mark and starts nothing. The same cell first deletes the folders in ``root`` that ended
    :data:`schu_colab.jobs.RUN_KEEP_HOURS` ago. The answer's exit is 0 when it started (its stdout is the pid),
    :data:`schu_colab.ssh.NO_CWD` when ``cwd`` does not exist, :data:`schu_colab.jobs.NOT_STARTED` when the runner
    wrote no pid."""
    folder = root or jobs.RUNS_DIR
    script = jobs.start_script(jobs.check_id(job_id), line, folder, once=secrets.token_hex(8))
    return run_snippet(name, f"{jobs.prune_script(folder)}\n{remote_command(script, cwd)}", SNIPPET_SECONDS, say,
                       sleep)


def _read_log(name: str, job_id: str, offset: int, folder: str, say: Say, sleep: Callable[[float], None]
              ) -> jobs.LogChunk:
    """One log read of :func:`follow` (one cell); what it read goes to the log's copy on this computer
    (:func:`schu_colab.jobs.keep_copy`)."""
    answer = run_snippet(name, jobs.logs_script(job_id, offset, jobs.KERNEL_LOG_CHUNK, folder, packed=True),
                         SNIPPET_SECONDS, say, sleep)
    if answer.exit != 0:
        raise SchuColabError(f"reading {folder}/{job_id}/log on {name} failed (exit {answer.exit}): "
                             f"{last_line(answer.stderr)}", f"schu-colab doctor {name}")
    chunk = jobs.parse_logs(job_id, offset, answer.stdout)
    if chunk is None:
        raise SchuColabError(f"the folder {folder}/{job_id} is gone from {name}", f"schu-colab status {name}")
    jobs.keep_copy(name, chunk)
    return chunk


def follow(name: str, job_id: str, root: str | None = None, out: Callable[[str], None] | None = None,
           seconds: float | None = None, say: Say = _say_on_stderr, sleep: Callable[[float], None] = time.sleep,
           clock: Callable[[], float] = time.monotonic) -> tuple[int | None, str]:
    """Read the log of the detached command ``root/job_id`` (default :data:`schu_colab.jobs.RUNS_DIR`) on session
    ``name`` until it has ended and the whole log is read, giving each new piece to ``out``; return its exit code
    (None when ``seconds`` passed first) and the whole text read. Each read is one short cell; the pause between
    reads is here and grows while nothing new arrives. A command that cannot end any more
    (:func:`schu_colab.jobs.stuck`) raises :class:`SchuColabError` once its log is read; a session that has ended
    raises :func:`schu_colab.watch.ended_error` (:class:`schu_colab.watch.Presence`)."""
    folder = root or jobs.RUNS_DIR
    deadline = None if seconds is None else clock() + seconds
    offset, pause, text = 0, FOLLOW_PAUSE, []
    starting_since: float | None = None
    presence = watch.Presence(name, jobs.lost_text(name, job_id), say, sleep, clock)
    while True:
        try:
            chunk = _read_log(name, job_id, offset, folder, say, sleep)
        except SchuColabError as error:
            presence.failed(error)
            continue
        presence.answered()
        if chunk.text:
            text.append(chunk.text)
            if out is not None:
                out(chunk.text)
        if chunk.complete:
            return chunk.exit_code, "".join(text)
        now = clock()
        starting_since = (starting_since or now) if chunk.runner == "starting" else None
        error = jobs.stuck(chunk, name, folder, starting_since, now)
        if error is not None:
            raise error
        if deadline is not None and now >= deadline:
            return None, "".join(text)
        if chunk.next_offset < chunk.size:
            pause = FOLLOW_PAUSE  # more is waiting: read on after a short pause that lets a waiting caller in
            offset = chunk.next_offset
            sleep(jobs.KERNEL_BACKLOG_PAUSE)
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
        Otherwise it starts detached, once, in :data:`schu_colab.jobs.RUNS_DIR` and its log is read until it ends
        (``echo`` copies it here as it arrives); stdout then holds stdout and stderr together. After ``timeout`` or
        Ctrl-C the command goes on running on the VM, and the note on stderr names the ``job kill`` that stops it.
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
        stop = (f"`schu-colab job kill {self.name} {job_id}` stops it, `schu-colab job logs {self.name} {job_id}` "
                "reads its log")
        try:
            started = start_detached(self.name, jobs.command_line(command), job_id, folder, jobs.RUNS_DIR, self.say,
                                     self.sleep)
            if started.exit == NO_CWD:
                return Result(started.exit, started.stdout, started.stderr, round(self.clock() - start, 3))
            if started.exit != 0:
                raise SchuColabError(f"starting the command on {self.name} failed (exit {started.exit}): "
                                     f"{last_line(started.stderr) or 'no message'}", f"schu-colab doctor {self.name}")
            left = max(0.0, limit - (self.clock() - start))
            code, text = follow(self.name, job_id, jobs.RUNS_DIR, _write if echo else None, left, self.say,
                                self.sleep, self.clock)
        except KeyboardInterrupt:
            sys.stderr.write(f"(interrupted; the command may go on running on the VM: {stop})\n")
            raise
        seconds = round(self.clock() - start, 3)
        if code is None:
            note = f"(timed out after {limit:g} s; the command goes on running on the VM: {stop})\n"
            if echo:
                sys.stderr.write(note)
            return Result(124, text, note, seconds)
        return Result(code, text, "", seconds)
