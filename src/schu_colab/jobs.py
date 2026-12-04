"""Detached jobs on a Colab VM: a shell command that keeps running when the SSH connection drops.

- **Folder**: each job lives in ``JOBS_DIR/<id>/`` on the VM: ``cmd`` (the shell line), ``runner``
  (the pid of the watcher), ``pid`` (the job's process group), ``log`` (stdout and stderr),
  ``started``/``ended`` (VM epoch seconds), ``exit`` (written last, when the job ends),
  ``killed`` (when ``kill`` stopped it) and ``once`` (the start's one-time mark).
- **Routes**: every operation is one shell snippet given to ``session.run``, so the same snippets and
  the same folders serve SSH (:class:`schu_colab.ssh.Session`) and the kernel route
  (:class:`schu_colab.kernel.KernelSession`); a job started over one route is read over the other.
  Every snippet is safe to run twice (the kernel route repeats a cell whose answer was lost).
- **Start**: ``setsid nohup bash -c RUNNER`` with stdin, stdout and stderr all redirected, after a
  plain ``;`` (the ``cd DIR || exit 3;`` shape of :func:`schu_colab.ssh.remote_command`): nothing
  holds the ssh channel, so the start returns at once. The runner starts the job with ``setsid``
  again, in a process group of its own, waits for it and writes ``ended`` and ``exit``. ``kill``
  signals only the job's group, so the runner survives to record the exit code (143 or 137).
- **States**: ``running`` (runner alive, no ``exit``), ``done`` (``exit`` written), ``starting``
  (folder made, runner not yet up), ``lost`` (runner gone without an ``exit``, e.g. killed by the
  OOM killer) and ``gone`` (no folder).
- **Logs**: read from a byte offset, base64 over the wire, at most :data:`LOG_CHUNK` bytes per call;
  a UTF-8 character split at the end is held back for the next call.
"""

from __future__ import annotations

import argparse
import base64
import re
import secrets
import shlex
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any, Union

from schu_colab import ledger
from schu_colab.errors import SchuColabError
from schu_colab.process import last_line
from schu_colab.ssh import DEFAULT_CWD, NO_CWD

if TYPE_CHECKING:
    from schu_colab.kernel import KernelSession
    from schu_colab.ssh import Session

#: Where job folders live on the VM.
JOBS_DIR = "/content/.schu-colab/jobs"
#: A job id: letters, digits, ``.``, ``_`` and ``-``; starts with a letter or digit.
ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
#: The most log bytes one :func:`logs` call returns, over SSH and over the kernel route (where a cell's answer
#: passes through base64 twice).
LOG_CHUNK = 4 * 1024 * 1024
KERNEL_LOG_CHUNK = 256 * 1024
#: Exit code of ``job wait`` when its ``--timeout`` passes first.
WAIT_TIMED_OUT = 124
#: Seconds between polls of ``wait`` (growing from the first to the last) and of ``logs --follow``.
WAIT_POLLS = (0.5, 1.0, 2.0, 3.0, 5.0)
FOLLOW_POLL = 1.0
#: Exit code of the start snippet when the job folder already exists.
ID_TAKEN = 5
#: Exit code of a snippet that cannot make the jobs folder or write in it.
NO_FOLDER = 4
#: The time limit of one snippet call (``kill`` waits up to 7 s on the VM).
CALL_SECONDS = 60.0

#: Runs detached as ``bash -c RUNNER schu-colab-job DIR``: starts the job in its own group, records its end.
RUNNER = """d=$1
date +%s.%N > "$d/started"
echo $$ > "$d/runner"
setsid bash "$d/cmd" > "$d/log" 2>&1 < /dev/null &
echo $! > "$d/pid"
wait $!
e=$?
date +%s.%N > "$d/ended"
echo $e > "$d/exit.tmp"
mv "$d/exit.tmp" "$d/exit"
"""


def job_dir(job_id: str, root: str = JOBS_DIR) -> str:
    """The folder of job ``job_id`` on the VM."""
    return f"{root}/{job_id}"


def new_id() -> str:
    """A short, readable job id: the local time and 4 random hex digits (``143201-a3f9``)."""
    return f"{time.strftime('%H%M%S')}-{secrets.token_hex(2)}"


def check_id(job_id: str) -> str:
    """``job_id`` when it matches :data:`ID_PATTERN`; otherwise a :class:`SchuColabError`."""
    if not ID_PATTERN.fullmatch(job_id):
        raise SchuColabError(f"bad job id {job_id!r}: use letters, digits, '.', '_' and '-' (up to 64)",
                             "schu-colab job start NAME --id my-job -- COMMAND...")
    return job_id


def command_line(command: str | Sequence[str]) -> str:
    """One string is a shell line; several words are quoted one by one (as ``run`` does)."""
    line = command if isinstance(command, str) else shlex.join(command)
    if not line.strip():
        raise SchuColabError("no command to start", "schu-colab job start NAME -- COMMAND...")
    return line


def start_script(job_id: str, command: str, root: str = JOBS_DIR, files: Mapping[str, str] | None = None,
                 once: str = "") -> str:
    """The shell lines that make the job folder, write ``files`` (name to text) into it, start the runner
    detached and print the job's ``pid``.

    Every fd of the detached runner is redirected and the ``&`` follows a plain line, so the ssh
    channel closes as soon as these lines end (they wait up to 2 s for the runner's ``pid``). When
    the folder exists and its ``once`` file holds ``once`` (these same lines ran before), or it holds the same
    ``cmd`` and its runner is alive, the lines print that job's ``pid`` and succeed (a start retried after a
    dropped connection starts nothing); otherwise they exit :data:`ID_TAKEN`.
    """
    write_cmd = f"printf '%s\\n' {shlex.quote(command)}"
    wait_pid = 'i=0; while [ ! -s "$d/pid" ] && [ $i -lt 100 ]; do sleep 0.02; i=$((i+1)); done'
    mark = shlex.quote(once)
    return "\n".join([
        f"mkdir -p {shlex.quote(root)} || exit {NO_FOLDER}",
        f"d={shlex.quote(job_dir(job_id, root))}",
        'if ! mkdir "$d" 2>/dev/null; then',
        f"  {wait_pid}",
        *([f'  if [ "$(cat "$d/once" 2>/dev/null)" = {mark} ]; then cat "$d/pid" 2>/dev/null; exit 0; fi']
          if once else []),
        '  r=$(cat "$d/runner" 2>/dev/null)',
        f'  if {write_cmd} | cmp -s - "$d/cmd" && [ ! -e "$d/exit" ] && [ -n "$r" ] && kill -0 "$r" 2>/dev/null; then',
        '    cat "$d/pid"; exit 0',
        "  fi",
        f"  echo 'job {job_id} already exists' >&2; exit {ID_TAKEN}",
        "fi",
        *([f'printf \'%s\' {mark} > "$d/once" || exit {NO_FOLDER}'] if once else []),
        *[f"printf '%s' {shlex.quote(text)} > \"$d/{name}\" || exit {NO_FOLDER}"
          for name, text in (files or {}).items()],
        f'{write_cmd} > "$d/cmd" || exit {NO_FOLDER}',
        f"setsid nohup bash -c {shlex.quote(RUNNER)} schu-colab-job \"$d\" > /dev/null 2>&1 < /dev/null &",
        wait_pid,
        'cat "$d/pid" 2>/dev/null',
    ])


def status_script(job_ids: Sequence[str] = (), root: str = JOBS_DIR) -> str:
    """The shell lines that print one tab-separated ``job`` line per job folder (all, or ``job_ids``),
    then ``now<TAB>EPOCH``; see :func:`parse_status`."""
    names = " ".join(shlex.quote(job_id) for job_id in job_ids) or "*"
    return "\n".join([
        f"cd {shlex.quote(root)} 2>/dev/null || {{ printf 'now\\t%s\\n' \"$(date +%s.%N)\"; exit 0; }}",
        f"for j in {names}; do",
        '  [ -d "$j" ] || continue',
        '  r=$(cat "$j/runner" 2>/dev/null); a=0',
        '  [ -n "$r" ] && kill -0 "$r" 2>/dev/null && a=1',
        '  k=0; [ -e "$j/killed" ] && k=1',
        "  printf 'job\\t%s\\t%s\\t%s\\t%s\\t%s\\t%s\\t%s\\t%s\\t%s\\n' \"$j\" \"$(cat \"$j/pid\" 2>/dev/null)\" "
        '"$(cat "$j/started" 2>/dev/null)" "$(cat "$j/ended" 2>/dev/null)" "$(cat "$j/exit" 2>/dev/null)" '
        '"$r" "$a" "$k" "$(head -c 200 "$j/cmd" 2>/dev/null | tr \'\\t\\n\' \'  \')"',
        "done",
        "printf 'now\\t%s\\n' \"$(date +%s.%N)\"",
    ])


def logs_script(job_id: str, offset: int, limit: int = LOG_CHUNK, root: str = JOBS_DIR) -> str:
    """The shell lines that print ``gone``, or ``SIZE EXIT`` (``-`` while running) and then the log bytes
    from ``offset`` (at most ``limit``) as base64. ``exit`` is read before the size, so a size seen
    with an exit code is the whole log."""
    folder = shlex.quote(job_dir(job_id, root))
    return "\n".join([
        f"d={folder}",
        '[ -d "$d" ] || { echo gone; exit 0; }',
        'e=$(cat "$d/exit" 2>/dev/null)',
        's=$(stat -c %s "$d/log" 2>/dev/null || echo 0)',
        'echo "$s ${e:--}"',
        f"n=$((s - {offset})); [ $n -gt {limit} ] && n={limit}",
        f'[ $n -gt 0 ] && tail -c +{offset + 1} "$d/log" | head -c $n | base64 -w0',
        "echo",
    ])


def kill_script(job_id: str, root: str = JOBS_DIR) -> str:
    """The shell lines that TERM the job's process group, KILL it after 5 s, wait up to 2 s more for
    ``exit``, and print ``gone``, ``done`` (already ended), ``starting`` (no pid yet) or ``killed``."""
    folder = shlex.quote(job_dir(job_id, root))
    return "\n".join([
        f"d={folder}",
        '[ -d "$d" ] || { echo gone; exit 0; }',
        '[ -e "$d/exit" ] && { echo done; exit 0; }',
        'p=$(cat "$d/pid" 2>/dev/null); [ -n "$p" ] || { echo starting; exit 0; }',
        'touch "$d/killed"',
        'kill -TERM -- "-$p" 2>/dev/null',
        'i=0; while kill -0 -- "-$p" 2>/dev/null && [ $i -lt 50 ]; do sleep 0.1; i=$((i+1)); done',
        'kill -KILL -- "-$p" 2>/dev/null',
        'i=0; while [ ! -e "$d/exit" ] && [ $i -lt 20 ]; do sleep 0.1; i=$((i+1)); done',
        "echo killed",
    ])


def remove_script(job_id: str, root: str = JOBS_DIR) -> str:
    """The shell lines that delete the folder of an ended job and print ``removed``, or print ``gone``
    (no folder) or ``running`` (its runner is alive; nothing is deleted)."""
    folder = shlex.quote(job_dir(job_id, root))
    return "\n".join([
        f"d={folder}",
        '[ -d "$d" ] || { echo gone; exit 0; }',
        'r=$(cat "$d/runner" 2>/dev/null)',
        'if [ ! -e "$d/exit" ] && [ -n "$r" ] && kill -0 "$r" 2>/dev/null; then echo running; exit 0; fi',
        'rm -rf "$d" && echo removed',
    ])


@dataclass(frozen=True)
class JobStatus:
    """One job: its ``state`` (running, done, starting, lost or gone), ``exit_code`` when done, the
    pid of its process group, VM epoch times, ``seconds`` run so far (or in all) and ``cmd`` (its
    shell line, first 200 bytes)."""

    id: str
    state: str
    exit_code: int | None = None
    pid: int | None = None
    started: float | None = None
    ended: float | None = None
    seconds: float | None = None
    cmd: str = ""
    killed: bool = False

    @property
    def running(self) -> bool:
        return self.state in ("running", "starting")

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class LogChunk:
    """Log text of one job from byte ``offset`` to ``next_offset``; ``size`` is the log's size then and
    ``done`` whether the job had ended (then ``next_offset == size`` means the whole log was read, and
    ``exit_code`` is the job's)."""

    id: str
    text: str
    offset: int
    next_offset: int
    size: int
    done: bool
    exit_code: int | None = None

    @property
    def complete(self) -> bool:
        return self.done and self.next_offset >= self.size

    def as_dict(self) -> dict[str, Any]:
        return {**asdict(self), "complete": self.complete}


def _number(text: str) -> float | None:
    try:
        return float(text)
    except ValueError:
        return None


def _integer(text: str) -> int | None:
    try:
        return int(text)
    except ValueError:
        return None


def parse_status(output: str) -> list[JobStatus]:
    """The jobs in :func:`status_script`'s output, oldest first."""
    now: float | None = None
    rows: list[list[str]] = []
    for line in output.splitlines():
        fields = line.split("\t")
        if fields[0] == "now" and len(fields) == 2:
            now = _number(fields[1])
        elif fields[0] == "job" and len(fields) == 10:
            rows.append(fields[1:])
    jobs = [_job_from_fields(fields, now) for fields in rows]
    return sorted(jobs, key=lambda job: (job.started is None, job.started or 0.0, job.id))


def _job_from_fields(fields: list[str], now: float | None) -> JobStatus:
    job_id, pid, started, ended, exit_text, runner, alive, killed, command = fields
    exit_code = _integer(exit_text.strip())
    start, end = _number(started.strip()), _number(ended.strip())
    if exit_code is not None:
        state = "done"
    elif alive == "1":
        state = "running"
    elif not runner.strip():
        state = "starting"
    else:
        state = "lost"
    finish = end if state == "done" else now
    seconds = round(finish - start, 1) if start is not None and finish is not None else None
    return JobStatus(job_id, state, exit_code, _integer(pid.strip()), start, end, seconds, command.strip(),
                     killed == "1")


def _complete_utf8(data: bytes) -> int:
    """How many leading bytes of ``data`` end on a whole UTF-8 character (a split one at the end is cut)."""
    for back in range(1, min(4, len(data)) + 1):
        byte = data[-back]
        if byte & 0xC0 == 0x80:
            continue  # a continuation byte: look further back for the lead byte
        need = 2 if byte & 0xE0 == 0xC0 else 3 if byte & 0xF0 == 0xE0 else 4 if byte & 0xF8 == 0xF0 else 1
        return len(data) - back if need > back else len(data)
    return len(data)


def parse_logs(job_id: str, offset: int, output: str) -> LogChunk | None:
    """The :class:`LogChunk` in :func:`logs_script`'s output, or None when the job is gone."""
    lines = output.split("\n", 1)
    head = lines[0].split()
    if head == ["gone"]:
        return None
    if len(head) != 2 or _integer(head[0]) is None:
        raise SchuColabError(f"unexpected log answer for job {job_id}: {last_line(output)!r}",
                             f"schu-colab job status NAME {job_id}")
    size, exit_text = int(head[0]), head[1]
    data = base64.b64decode("".join(lines[1].split())) if len(lines) > 1 else b""
    done = exit_text != "-"
    keep = len(data) if done and offset + len(data) >= size else _complete_utf8(data)
    return LogChunk(job_id, data[:keep].decode("utf-8", "replace"), offset, offset + keep, size, done,
                    _integer(exit_text) if done else None)


# -- the operations (each one Session.run call, except wait and follow) ----------------------------

#: Either way to reach a VM: over SSH or over the kernel route.
VmSession = Union["Session", "KernelSession"]


def run_script(session: VmSession, script: str, what: str, cwd: str | None = None) -> str:
    """Run the snippet ``script`` (safe to run twice) on the session and return its stdout; a failure raises
    :class:`SchuColabError`."""
    result = session.run(script, cwd=cwd, timeout=CALL_SECONDS, repeatable=True)
    if result.exit == NO_CWD and cwd:
        raise SchuColabError(f"the folder {cwd} does not exist on {session.name}",
                             f"schu-colab run {session.name} -- mkdir -p {shlex.quote(cwd)}")
    if result.exit == ID_TAKEN:
        raise SchuColabError(last_line(result.stderr) or "that job id is taken", f"schu-colab job list {session.name}")
    if not result.ok:
        raise SchuColabError(f"{what} on {session.name} failed (exit {result.exit}): {last_line(result.stderr)}",
                             f"schu-colab doctor {session.name}")
    return result.stdout


def _gone(session: VmSession, job_id: str) -> SchuColabError:
    return SchuColabError(f"no job {job_id} on {session.name}", f"schu-colab job list {session.name}")


def start(session: VmSession, command: str | Sequence[str], cwd: str | None = None,
          job_id: str | None = None, files: Mapping[str, str] | None = None) -> JobStatus:
    """Start ``command`` detached on the VM in ``cwd`` (default ``/content``) and return its status.

    ``files`` (name to text) are written into the job folder first. Starting the same command under
    an id whose job still runs returns that job (so a retried start is safe); another command under
    a taken id raises :class:`SchuColabError`.
    """
    from schu_colab import steplog  # the command log notes the job as soon as it runs
    job_id = check_id(job_id) if job_id else new_id()
    line = command_line(command)
    run_script(session, start_script(job_id, line, JOBS_DIR, files, once=secrets.token_hex(8)), f"starting job {job_id}",
               cwd or DEFAULT_CWD)
    steplog.job_started(job_id, line)
    return status(session, job_id)


def status(session: VmSession, job_id: str) -> JobStatus:
    """The status of job ``job_id`` (state ``gone`` when its folder does not exist)."""
    found = _recorded(session, parse_status(run_script(session, status_script([check_id(job_id)], JOBS_DIR),
                                                        f"job status {job_id}")))
    return found[0] if found else JobStatus(job_id, "gone")


def jobs(session: VmSession) -> list[JobStatus]:
    """Every job on the session, oldest first."""
    return _recorded(session, parse_status(run_script(session, status_script((), JOBS_DIR), "listing jobs")))


def _recorded(session: VmSession, found: list[JobStatus]) -> list[JobStatus]:
    """``found``, after writing the ended jobs among them to the cost ledger."""
    ledger.record_jobs(session.name, [(job.id, job.seconds, job.started) for job in found if job.state == "done"])
    return found


def logs(session: VmSession, job_id: str, offset: int = 0, limit: int | None = None) -> LogChunk:
    """The log of job ``job_id`` from byte ``offset`` (at most ``limit`` bytes, default :data:`LOG_CHUNK`, over the
    kernel route :data:`KERNEL_LOG_CHUNK`): pass ``next_offset`` back to read only what is new."""
    if offset < 0:
        raise SchuColabError("the log offset must be 0 or more", f"schu-colab job logs {session.name} {job_id}")
    limit = limit or (KERNEL_LOG_CHUNK if session.route == "kernel" else LOG_CHUNK)
    output = run_script(session, logs_script(check_id(job_id), offset, limit, JOBS_DIR), f"reading the log of {job_id}")
    chunk = parse_logs(job_id, offset, output)
    if chunk is None:
        raise _gone(session, job_id)
    return chunk


def follow(session: VmSession, job_id: str, offset: int = 0, out: Callable[[str], None] | None = None,
           sleep: Callable[[float], None] = time.sleep) -> LogChunk:
    """Read the log from ``offset`` until the job has ended and the whole log is read, giving each piece
    to ``out``; return the last chunk (its ``next_offset`` is the end of the log)."""
    while True:
        chunk = logs(session, job_id, offset)
        if chunk.text and out is not None:
            out(chunk.text)
        if chunk.complete:
            return chunk
        if chunk.next_offset == offset or chunk.next_offset >= chunk.size:
            sleep(FOLLOW_POLL)
        offset = chunk.next_offset


def wait(session: VmSession, job_id: str, timeout: float | None = None, sleep: Callable[[float], None] = time.sleep,
         clock: Callable[[], float] = time.monotonic) -> JobStatus:
    """Poll job ``job_id`` until it is done (or ``timeout`` seconds pass: then it is still running).
    A job that is gone or lost raises :class:`SchuColabError`."""
    deadline = None if timeout is None else clock() + timeout
    polls = 0
    while True:
        job = status(session, job_id)
        if job.state == "gone":
            raise _gone(session, job_id)
        if job.state == "lost":
            raise SchuColabError(f"job {job_id} on {session.name} ended without an exit code (its watcher was killed)",
                                 f"schu-colab job logs {session.name} {job_id}")
        if not job.running:
            return job
        pause = WAIT_POLLS[min(polls, len(WAIT_POLLS) - 1)]
        if deadline is not None:
            left = deadline - clock()
            if left <= 0:
                return job
            pause = min(pause, left)
        sleep(pause)
        polls += 1


def kill(session: VmSession, job_id: str) -> JobStatus:
    """Kill job ``job_id``'s whole process group (TERM, then KILL after 5 s) and return its status."""
    answer = run_script(session, kill_script(check_id(job_id), JOBS_DIR), f"killing job {job_id}").strip()
    if answer == "gone":
        raise _gone(session, job_id)
    if answer == "starting":
        raise SchuColabError(f"job {job_id} has no process yet", f"schu-colab job kill {session.name} {job_id}")
    return status(session, job_id)


def remove(session: VmSession, job_id: str) -> str:
    """Delete the folder of job ``job_id`` when it has ended, so its id can be used again; return
    ``removed``, ``gone`` (there was none) or ``running`` (left alone)."""
    return run_script(session, remove_script(check_id(job_id), JOBS_DIR), f"removing job {job_id}").strip()


# -- commands ---------------------------------------------------------------------------------------

def format_job(job: JobStatus) -> str:
    """One line for a job: id, state, exit code, run time and command."""
    parts = [job.id, job.state]
    if job.exit_code is not None:
        parts.append(f"exit {job.exit_code}")
    if job.killed:
        parts.append("killed")
    if job.seconds is not None:
        parts.append(f"{job.seconds:g} s")
    if job.cmd:
        parts.append(f"  {job.cmd}")
    return " ".join(parts)


def _session(args: argparse.Namespace) -> VmSession:
    from schu_colab.routes import open_session  # routes imports ssh, which imports this module
    return open_session(args.name, args.route)


def _run_start(args: argparse.Namespace) -> dict[str, Any]:
    words = args.passed
    command: str | list[str] = words[0] if len(words) == 1 else words
    session = _session(args)
    job = start(session, command, args.cwd, args.id)
    return {"command": "job start", "ok": True, "session": args.name, "route": session.route, **job.as_dict()}


def _run_status(args: argparse.Namespace) -> dict[str, Any]:
    session = _session(args)
    job = status(session, args.id)
    return {"command": "job status", "ok": job.state != "gone", "session": args.name, "route": session.route,
            **job.as_dict()}


def _run_list(args: argparse.Namespace) -> dict[str, Any]:
    session = _session(args)
    found = jobs(session)
    return {"command": "job list", "ok": True, "session": args.name, "route": session.route,
            "jobs": [job.as_dict() for job in found]}


def _write(text: str) -> None:
    sys.stdout.write(text)
    sys.stdout.flush()


def _run_logs(args: argparse.Namespace) -> dict[str, Any]:
    session = _session(args)
    if args.follow:
        chunk = follow(session, args.id, args.offset, None if args.json else _write)
        return {"command": "job logs", "ok": True, "session": args.name, "route": session.route, **chunk.as_dict(),
                "offset": args.offset}
    chunk = logs(session, args.id, args.offset)
    if not args.json:
        _write(chunk.text)
        if chunk.next_offset < chunk.size:
            print(f"next: schu-colab job logs {args.name} {args.id} --from {chunk.next_offset}", file=sys.stderr)
    return {"command": "job logs", "ok": True, "session": args.name, "route": session.route, **chunk.as_dict()}


def _run_wait(args: argparse.Namespace) -> dict[str, Any]:
    session = _session(args)
    job = wait(session, args.id, args.timeout)
    timed_out = job.running
    code = WAIT_TIMED_OUT if timed_out else int(job.exit_code or 0)
    return {"command": "job wait", "ok": not timed_out and code == 0, "session": args.name, "route": session.route,
            "timed_out": timed_out, **job.as_dict(), "exit": code}


def _run_kill(args: argparse.Namespace) -> dict[str, Any]:
    session = _session(args)
    job = kill(session, args.id)
    return {"command": "job kill", "ok": not job.running, "session": args.name, "route": session.route,
            **job.as_dict()}


def _render_job(result: dict[str, Any]) -> str:
    return format_job(JobStatus(**{key: result[key] for key in JobStatus.__dataclass_fields__}))


def _render_wait(result: dict[str, Any]) -> str:
    line = _render_job(result)
    return f"{line}\n(timed out; the job goes on)" if result["timed_out"] else line


def _render_list(result: dict[str, Any]) -> str:
    return "\n".join(format_job(JobStatus(**job)) for job in result["jobs"]) or "no jobs"


def add_parser(subparsers: argparse._SubParsersAction, parent: argparse.ArgumentParser) -> None:
    """Register ``schu-colab job start|status|list|logs|wait|kill``."""
    from schu_colab.routes import add_route_option  # routes imports ssh, which imports this module
    job = subparsers.add_parser(
        "job", parents=[parent], help="detached jobs that survive a dropped SSH connection",
        description=f"Run shell commands detached on a session (setsid nohup), each in {JOBS_DIR}/<id>/ with its "
                    "cmd, pid, log (stdout and stderr), started/ended times and exit code. Every verb goes over SSH, "
                    "or through `colab exec` (the kernel route, said on stderr; --json: route) when Colab refuses "
                    "SSH with HTTP 403 or with --route kernel; both routes use the same folders, so a job started "
                    "over one is read over the other.")
    verbs = job.add_subparsers(dest="job_command", metavar="VERB", required=True)

    def verb(name: str, help_text: str, description: str) -> argparse.ArgumentParser:
        parser = verbs.add_parser(name, parents=[parent], help=help_text, description=description)
        parser.add_argument("name", metavar="NAME")
        add_route_option(parser)
        return parser

    start_parser = verb("start", "start a command detached; print its id",
                        "Start COMMAND detached on the session NAME in /content (or --cwd) and print the job id. "
                        "One word is a shell line; several words are quoted one by one. The same command under the id of a running "
                        "job returns that job; another command under a taken id is refused.")
    start_parser.usage = "schu-colab job start NAME [--cwd DIR] [--id ID] [--route auto|ssh|kernel] [--json] -- COMMAND..."
    start_parser.add_argument("--cwd", metavar="DIR", help=f"the folder on the VM (default {DEFAULT_CWD})")
    start_parser.add_argument("--id", metavar="ID", help="the job id (default: HHMMSS-xxxx)")
    start_parser.set_defaults(handler=_run_start, render=lambda result: result["id"], takes_command=True)
    status_parser = verb("status", "running, done (exit code), starting, lost or gone, with the run time",
                         "Print the state of job ID: running, done (with its exit code), starting, lost (ended "
                         "without an exit code) or gone (no folder; exit 1), and its run time.")
    status_parser.add_argument("id", metavar="ID")
    status_parser.set_defaults(handler=_run_status, render=_render_job)
    list_parser = verb("list", "every job on a session", "List every job on the session NAME, oldest first.")
    list_parser.set_defaults(handler=_run_list, render=_render_list)
    logs_parser = verb("logs", "print a job's log (from a byte offset; --follow)",
                       f"Print the log of job ID from byte --from (default 0), at most {LOG_CHUNK // (1024 * 1024)} MiB "
                       "per call; when more remains, the next offset is printed on stderr (--json: next_offset), and "
                       "--from NEXT_OFFSET reads on from there. --follow reads everything and streams until the job "
                       "ends.")
    logs_parser.add_argument("id", metavar="ID")
    logs_parser.add_argument("--from", dest="offset", type=int, default=0, metavar="OFFSET",
                             help="the byte offset to start at")
    logs_parser.add_argument("--follow", action="store_true", help="keep reading until the job ends")
    logs_parser.set_defaults(handler=_run_logs, render=lambda result: "")
    wait_parser = verb("wait", "wait for a job to end; exit with its exit code",
                       f"Poll job ID until it ends and exit with its exit code; exit {WAIT_TIMED_OUT} when "
                       "--timeout passes first (the job goes on; --json says timed_out).")
    wait_parser.add_argument("id", metavar="ID")
    wait_parser.add_argument("--timeout", type=float, metavar="SECONDS", help="stop waiting after this long")
    wait_parser.set_defaults(handler=_run_wait, render=_render_wait)
    kill_parser = verb("kill", "kill a job's whole process group",
                       "Send TERM to job ID's process group, KILL after 5 s; the exit code is recorded (143 or 137).")
    kill_parser.add_argument("id", metavar="ID")
    kill_parser.set_defaults(handler=_run_kill, render=_render_job)
