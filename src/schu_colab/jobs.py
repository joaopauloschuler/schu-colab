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
  OOM killer) and ``gone`` (no folder). ``logs --follow`` and ``wait`` end with an error on a ``lost`` job
  and on one ``starting`` for :data:`NEVER_STARTED_SECONDS`.
- **Logs**: read from a byte offset, base64 over the wire (gzip-compressed first over the kernel route), at most
  :data:`LOG_CHUNK` bytes per call; a UTF-8 character split at the end is held back for the next call.
- **Runs**: ``run`` over the kernel route keeps its commands in :data:`RUNS_DIR` under ids of the form
  :data:`RUN_ID_PATTERN`; every job verb given such an id works on that folder (``job kill NAME RUN_ID`` stops one).
"""

from __future__ import annotations

import argparse
import base64
import gzip
import re
import secrets
import shlex
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any, Union

from schu_colab import joblogs, ledger, runlimit
from schu_colab.errors import GONE, SchuColabError
from schu_colab.process import last_line
from schu_colab.ssh import DEFAULT_CWD, NO_CWD

if TYPE_CHECKING:
    from schu_colab.kernel import KernelSession
    from schu_colab.ssh import Session

#: Where job folders live on the VM.
JOBS_DIR = "/content/.schu-colab/jobs"
#: Where ``run`` over the kernel route keeps its detached commands on the VM (the job layout, not in ``job list``).
RUNS_DIR = "/content/.schu-colab/runs"
#: The id ``run`` gives such a command; job verbs given an id of this form use :data:`RUNS_DIR`.
RUN_ID_PATTERN = re.compile(r"run-[0-9]{6}-[0-9a-f]{8}")
#: A new ``run`` over the kernel route deletes the folders in :data:`RUNS_DIR` that ended this long ago.
RUN_KEEP_HOURS = 24
#: A job id: letters, digits, ``.``, ``_`` and ``-``; starts with a letter or digit.
ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
#: Where the kernel route uploads a job's command as a file (``colab upload``), so that no cell holds its text.
COMMANDS_DIR = "/content/.schu-colab/commands"
#: The most bytes of one argument (its closing NUL included) that Linux passes to a program (``MAX_ARG_STRLEN``):
#: the SSH route sends a whole start script as one argument of ``ssh`` and of the VM's ``bash -c``.
ARG_MAX = 131_072
#: The most log bytes one :func:`logs` call returns, over SSH and over the kernel route (where the colab CLI copies
#: each cell's output into its history file on this computer, so the bytes go gzip-compressed).
LOG_CHUNK = 4 * 1024 * 1024
KERNEL_LOG_CHUNK = 256 * 1024
#: The most log bytes the status poll of ``job wait`` fetches for the log's copy (:func:`poll`), on both routes: over
#: SSH 256 KiB is about 350 kB of base64, about 22 s of the poll's 60 s call (:data:`CALL_SECONDS`) on a link of
#: 128 kbit/s, so a backlog never makes every poll time out; the copy catches up over the following polls.
POLL_LOG_CHUNK = 256 * 1024
#: The pause between two log reads over the kernel route while more is waiting, so that another caller waiting for
#: the session's ``colab exec`` lock (:func:`schu_colab.kernel.session_lock`) gets its turn.
KERNEL_BACKLOG_PAUSE = 0.5
#: How long (local seconds) a job may stay ``starting`` (a folder, no runner) before ``logs --follow`` and ``wait``
#: give up on it: a start writes the runner's pid within 10 s or fails.
NEVER_STARTED_SECONDS = 30.0
#: Exit code of ``job wait`` when its ``--timeout`` passes first.
WAIT_TIMED_OUT = 124
#: Seconds between polls of ``wait`` (growing from the first to the last) and of ``logs --follow``.
WAIT_POLLS = (0.5, 1.0, 2.0, 3.0, 5.0)
FOLLOW_POLL = 1.0
#: Exit code of the start snippet when the job folder already exists.
ID_TAKEN = 5
#: Exit code of a snippet that cannot make the jobs folder or write in it.
NO_FOLDER = 4
#: Exit code of the start snippet when the runner wrote no pid within 10 s.
NOT_STARTED = 6
#: The :class:`SchuColabError` kinds of a job that cannot end any more (see :func:`stuck`).
LOST = "job-lost"
NEVER_STARTED = "job-never-started"
#: The kind of the error of a poll that answered that the session has no job of that id.
NO_JOB = "no-job"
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


def root_of(job_id: str) -> str:
    """The folder that holds job ``job_id``: :data:`RUNS_DIR` for an id of ``run`` (:data:`RUN_ID_PATTERN`), else
    :data:`JOBS_DIR`."""
    return RUNS_DIR if RUN_ID_PATTERN.fullmatch(job_id) else JOBS_DIR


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
                 once: str = "", command_file: str = "") -> str:
    """The shell lines that make the job folder, write ``files`` (name to text) into it, start the runner
    detached and print the job's ``pid``.

    With ``command_file`` (a VM file holding ``command`` and a newline, the bytes these lines would write) the job's
    ``cmd`` is copied from that file and ``command`` is not in the lines; the file is deleted when they end.

    Every fd of the detached runner is redirected and the ``&`` follows a plain line, so the ssh
    channel closes as soon as these lines end (they wait up to 10 s for the runner's ``pid`` and exit
    :data:`NOT_STARTED` without one). When the folder exists:

    - its ``once`` file holds ``once`` (these same lines ran before): with a ``pid`` they print it and succeed (a start
      repeated after a lost answer starts nothing); when the earlier lines ended before they started the runner (no
      ``pid``, ``started`` or ``runner``, also after 1 s) they start it now; a runner without a ``pid`` exits
      :data:`NOT_STARTED`;
    - it holds the same ``cmd`` and its runner is alive: they print that job's ``pid`` and succeed;
    - otherwise they exit :data:`ID_TAKEN`.
    """
    write_cmd = f"cat {shlex.quote(command_file)}" if command_file else f"printf '%s\\n' {shlex.quote(command)}"
    wait_pid = 'i=0; while [ ! -s "$d/pid" ] && [ $i -lt 500 ]; do sleep 0.02; i=$((i+1)); done'
    not_started = f"echo 'job {job_id}: its runner wrote no pid within 10 s' >&2; exit {NOT_STARTED}"
    mark = shlex.quote(once)
    ran = '[ -e "$d/started" ] || [ -e "$d/runner" ] || [ -s "$d/pid" ]'
    mine = [f'  if [ "$(cat "$d/once" 2>/dev/null)" = {mark} ]; then',
            f"    {ran} || sleep 1",
            f"    if {ran}; then",
            f"      {wait_pid}",
            '      if [ -s "$d/pid" ]; then cat "$d/pid"; exit 0; fi',
            f"      {not_started}",
            "    fi",
            "  else"] if once else []
    indent = "  " if once else ""
    return "\n".join([
        *([f"trap {shlex.quote('rm -f ' + shlex.quote(command_file))} EXIT"] if command_file else []),
        f"mkdir -p {shlex.quote(root)} || exit {NO_FOLDER}",
        f"d={shlex.quote(job_dir(job_id, root))}",
        'if mkdir "$d" 2>/dev/null; then',
        f'  printf \'%s\' {mark} > "$d/once" || exit {NO_FOLDER}' if once else "  :",
        "else",
        *mine,
        f"{indent}  {wait_pid}",
        f'{indent}  r=$(cat "$d/runner" 2>/dev/null)',
        f'{indent}  if {write_cmd} | cmp -s - "$d/cmd" && [ ! -e "$d/exit" ] && [ -n "$r" ] '
        '&& kill -0 "$r" 2>/dev/null; then',
        f'{indent}    cat "$d/pid"; exit 0',
        f"{indent}  fi",
        f"{indent}  echo 'job {job_id} already exists' >&2; exit {ID_TAKEN}",
        *(["  fi"] if once else []),
        "fi",
        *[f"printf '%s' {shlex.quote(text)} > \"$d/{name}\" || exit {NO_FOLDER}"
          for name, text in (files or {}).items()],
        f'{write_cmd} > "$d/cmd" || exit {NO_FOLDER}',
        f"setsid nohup bash -c {shlex.quote(RUNNER)} schu-colab-job \"$d\" > /dev/null 2>&1 < /dev/null &",
        wait_pid,
        f'[ -s "$d/pid" ] || {{ {not_started}; }}',
        'cat "$d/pid"',
    ])


def commands_folder_script(hours: int = RUN_KEEP_HOURS) -> str:
    """The shell line that makes :data:`COMMANDS_DIR` (``colab upload`` needs the folder) and deletes the files in it
    older than ``hours`` (left by a start cut before its end); it fails only when the folder cannot be made."""
    folder = shlex.quote(COMMANDS_DIR)
    return f"mkdir -p {folder} && {{ find {folder} -type f -mmin +{hours * 60} -delete 2>/dev/null; true; }}"


def prune_script(root: str = RUNS_DIR, hours: int = RUN_KEEP_HOURS) -> str:
    """The shell line that deletes the folders in ``root`` whose ``exit`` was written more than ``hours`` ago (ended
    ones only: a running or starting folder has no ``exit``); it never fails."""
    return (f"find {shlex.quote(root)} -mindepth 2 -maxdepth 2 -name exit -mmin +{hours * 60} -printf '%h\\0' "
            "2>/dev/null | xargs -0 -r rm -rf -- 2>/dev/null; true")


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


def logs_script(job_id: str, offset: int, limit: int = LOG_CHUNK, root: str = JOBS_DIR, packed: bool = False,
                expect: str | None = None, cap: int | None = None) -> str:
    """The shell lines that print ``gone``, or ``SIZE EXIT RUNNER PACKING FROM RUN`` and then the log bytes from
    FROM (``offset``, at most ``limit``) as base64, gzip-compressed first when ``packed`` (PACKING ``gz``, else
    ``b64``). EXIT is ``-`` while running; RUNNER is ``running``, ``starting`` (none yet) or ``lost`` (gone without an
    exit code); RUN is the run's mark, the job's ``started`` file (``-`` before the runner wrote it). With ``expect``
    (the run a copy holds; empty for none), FROM is 0 when RUN differs from it; with ``cap``, no byte past ``cap`` is
    sent. The runner is checked before ``exit`` is read (it writes ``exit`` before it ends) and ``exit`` before the
    size, so a size seen with an exit code is the whole log."""
    folder = shlex.quote(job_dir(job_id, root))
    encode = "gzip -c | base64 -w0" if packed else "base64 -w0"
    return "\n".join([
        f"d={folder}",
        '[ -d "$d" ] || { echo gone; exit 0; }',
        'r=$(cat "$d/runner" 2>/dev/null); a=starting',
        'if [ -n "$r" ]; then if kill -0 "$r" 2>/dev/null; then a=running; else a=lost; fi; fi',
        'e=$(cat "$d/exit" 2>/dev/null)',
        's=$(stat -c %s "$d/log" 2>/dev/null || echo 0)',
        't=$(cat "$d/started" 2>/dev/null | tr -d " \\n")',
        f"o={offset}; m={limit}",
        *([f'[ "$t" = {shlex.quote(expect)} ] || o=0'] if expect is not None else []),
        *([f"c=$(({cap} - o)); [ $m -gt $c ] && m=$c"] if cap is not None else []),
        f'echo "$s ${{e:--}} $a {"gz" if packed else "b64"} $o ${{t:--}}"',
        "n=$((s - o)); [ $n -gt $m ] && n=$m",
        f'[ $n -gt 0 ] && tail -c +$((o + 1)) "$d/log" | head -c $n | {encode}',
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
    ``exit_code`` is the job's); ``runner`` is ``running``, ``starting`` or ``lost`` (see :func:`logs_script`);
    ``run`` the run's mark (the job's ``started`` time; None before it started); ``raw`` the bytes of ``text`` as read
    (not in :meth:`as_dict`)."""

    id: str
    text: str
    offset: int
    next_offset: int
    size: int
    done: bool
    exit_code: int | None = None
    runner: str = "running"
    run: str | None = None
    raw: bytes = field(default=b"", repr=False, compare=False)

    @property
    def complete(self) -> bool:
        return self.done and self.next_offset >= self.size

    def as_dict(self) -> dict[str, Any]:
        document = asdict(self)
        del document["raw"]
        return {**document, "complete": self.complete}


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


def parse_logs(job_id: str, output: str) -> LogChunk | None:
    """The :class:`LogChunk` in :func:`logs_script`'s output, or None when the job is gone."""
    lines = output.split("\n", 1)
    head = lines[0].split()
    if head == ["gone"]:
        return None
    if len(head) != 6 or _integer(head[0]) is None or head[3] not in ("gz", "b64") or _integer(head[4]) is None:
        raise SchuColabError(f"unexpected log answer for job {job_id}: {last_line(output)!r}",
                             f"schu-colab job status NAME {job_id}")
    size, exit_text, runner, packing, offset = int(head[0]), head[1], head[2], head[3], int(head[4])
    run = None if head[5] == "-" else head[5]
    data = base64.b64decode("".join(lines[1].split())) if len(lines) > 1 else b""
    if packing == "gz" and data:
        data = gzip.decompress(data)
    done = exit_text != "-"
    keep = len(data) if done and offset + len(data) >= size else _complete_utf8(data)
    return LogChunk(job_id, data[:keep].decode("utf-8", "replace"), offset, offset + keep, size, done,
                    _integer(exit_text) if done else None, runner, run, data[:keep])


def keep_copy(name: str, chunk: LogChunk) -> None:
    """Add what ``chunk`` (a read of a job's log on session ``name``) holds to the job's copy on this computer
    (:func:`schu_colab.joblogs.keep`)."""
    joblogs.keep(name, chunk.id, chunk.offset, chunk.raw, chunk.size, chunk.done, chunk.exit_code, chunk.run)


def lost_text(name: str, job_id: str) -> Callable[[], str]:
    """What :class:`schu_colab.watch.Presence` says is lost with the session ``name`` for job ``job_id``, worked out
    when the error is raised (a copy of the log may exist by then)."""
    from schu_colab import watch  # watch imports sessions, which imports ssh, which imports this module
    return lambda: watch.lost_files(job_dir(job_id, root_of(job_id)), name)


def stuck(chunk: LogChunk, name: str, root: str, starting_since: float | None, now: float) -> SchuColabError | None:
    """The error that ends a reader of ``chunk`` (the last read of job ``chunk.id`` in ``root`` on session ``name``)
    when the job cannot end any more: its runner is ``lost`` and the whole log is read, or it has been ``starting``
    since ``starting_since`` for :data:`NEVER_STARTED_SECONDS` (``now`` on the same clock); else None."""
    folder = job_dir(chunk.id, root)
    if chunk.done or chunk.next_offset < chunk.size:
        return None
    if chunk.runner == "lost":
        return SchuColabError(f"the command {folder} on {name} ended without an exit code (its runner was killed, "
                              f"for example by the out-of-memory killer); its log is {folder}/log",
                              f"schu-colab job status {name} {chunk.id}", kind=LOST)
    if chunk.runner == "starting" and starting_since is not None and now - starting_since >= NEVER_STARTED_SECONDS:
        return SchuColabError(f"the command {folder} on {name} has had no runner for {NEVER_STARTED_SECONDS:g} s: "
                              "its start did not complete, and it will not run",
                              f"schu-colab job status {name} {chunk.id}",
                              kind=NEVER_STARTED)
    return None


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
    if result.exit == NOT_STARTED:
        raise SchuColabError(f"{what} on {session.name} failed: {last_line(result.stderr)}",
                             f"schu-colab job list {session.name}")
    if not result.ok:
        raise SchuColabError(f"{what} on {session.name} failed (exit {result.exit}): {last_line(result.stderr)}",
                             f"schu-colab doctor {session.name}")
    return result.stdout


def _gone(session: VmSession, job_id: str) -> SchuColabError:
    return SchuColabError(f"no job {job_id} on {session.name}", f"schu-colab job list {session.name}", kind=NO_JOB)


def start(session: VmSession, command: str | Sequence[str], cwd: str | None = None,
          job_id: str | None = None, files: Mapping[str, str] | None = None, command_file: str = "") -> JobStatus:
    """Start ``command`` detached on the VM in ``cwd`` (default ``/content``) and return its status.

    ``files`` (name to text) are written into the job folder first. Starting the same command under
    an id whose job still runs returns that job (so a retried start is safe); another command under
    a taken id raises :class:`SchuColabError`. ``command_file``: see :func:`start_script`.
    """
    from schu_colab import steplog  # the command log notes the job as soon as it runs
    job_id = check_id(job_id) if job_id else new_id()
    if RUN_ID_PATTERN.fullmatch(job_id):
        raise SchuColabError(f"job ids of the form run-HHMMSS-xxxxxxxx ({job_id}) belong to `run`; choose another",
                             f"schu-colab job start {session.name} --id my-job -- COMMAND...")
    line = command_line(command)
    run_script(session, start_script(job_id, line, JOBS_DIR, files, secrets.token_hex(8), command_file),
               f"starting job {job_id}", cwd or DEFAULT_CWD)
    steplog.job_started(job_id, line)
    return status(session, job_id)


def status(session: VmSession, job_id: str) -> JobStatus:
    """The status of job ``job_id`` (state ``gone`` when its folder does not exist)."""
    found = _recorded(session, parse_status(run_script(session, status_script([check_id(job_id)], root_of(job_id)),
                                                        f"job status {job_id}")))
    return found[0] if found else JobStatus(job_id, "gone")


#: The line between the status and the log part of :func:`poll`'s snippet.
POLL_SEPARATOR = "schu-colab-log-part"


def poll(session: VmSession, job_id: str) -> JobStatus:
    """:func:`status` of job ``job_id``, for ``job wait``: when copies are kept (:func:`schu_colab.joblogs.wanted`),
    the same call (one SSH command, or one cell over the kernel route) also reads up to :data:`POLL_LOG_CHUNK` new
    log bytes, from byte 0 when the Colab machine has another run of the job than the copy, and adds them to the
    copy. A call whose log part fails gives the status all the same (its exit code is the status part's; a failed
    call is repeated once as a plain :func:`status`)."""
    check_id(job_id)
    root = root_of(job_id)
    wanted = joblogs.wanted(session.name, job_id)
    if wanted is None:
        return status(session, job_id)
    offset, run = wanted
    log_part = logs_script(job_id, offset, POLL_LOG_CHUNK, root, packed=session.route == "kernel",
                           expect=run or "", cap=joblogs.JOB_CAP)
    script = (f"( {status_script([job_id], root)}\n)\nq=$?\necho {POLL_SEPARATOR}\n( {log_part}\n) || true\n"
              "exit $q")
    try:
        output = run_script(session, script, f"job status {job_id}")
    except SchuColabError:
        return status(session, job_id)
    head, _, tail = output.partition(f"{POLL_SEPARATOR}\n")
    found = _recorded(session, parse_status(head))
    if tail.strip():
        try:
            chunk = parse_logs(job_id, tail)
        except (SchuColabError, ValueError, OSError, EOFError):  # an unreadable log part leaves the copy as it was
            chunk = None
        if chunk is not None:
            keep_copy(session.name, chunk)
    return found[0] if found else JobStatus(job_id, "gone")


def jobs(session: VmSession) -> list[JobStatus]:
    """Every job on the session, oldest first."""
    return _recorded(session, parse_status(run_script(session, status_script((), JOBS_DIR), "listing jobs")))


def _recorded(session: VmSession, found: list[JobStatus]) -> list[JobStatus]:
    """``found``, after writing the ended jobs among them to the cost ledger."""
    ledger.record_jobs(session.name, [(job.id, job.seconds, job.started) for job in found if job.state == "done"])
    return found


def check_offset(name: str, job_id: str, offset: int) -> None:
    """Refuse a negative log offset (``job logs --from``), on a session and on a copy alike."""
    if offset < 0:
        raise SchuColabError("the log offset must be 0 or more", f"schu-colab job logs {name} {job_id}")


def logs(session: VmSession, job_id: str, offset: int = 0, limit: int | None = None) -> LogChunk:
    """The log of job ``job_id`` from byte ``offset`` (at most ``limit`` bytes, default :data:`LOG_CHUNK`, over the
    kernel route :data:`KERNEL_LOG_CHUNK`): pass ``next_offset`` back to read only what is new."""
    check_offset(session.name, job_id, offset)
    kernel = session.route == "kernel"
    limit = limit or (KERNEL_LOG_CHUNK if kernel else LOG_CHUNK)
    output = run_script(session, logs_script(check_id(job_id), offset, limit, root_of(job_id), packed=kernel),
                        f"reading the log of {job_id}")
    chunk = parse_logs(job_id, output)
    if chunk is None:
        raise _gone(session, job_id)
    keep_copy(session.name, chunk)
    return chunk


def follow(session: VmSession, job_id: str, offset: int = 0, out: Callable[[str], None] | None = None,
           sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic) -> LogChunk:
    """Read the log from ``offset`` until the job has ended and the whole log is read, giving each piece
    to ``out``; return the last chunk (its ``next_offset`` is the end of the log). A job that cannot end any more
    (:func:`stuck`: lost, or never started) raises :class:`SchuColabError` once its log is read; a session that has
    ended raises :func:`schu_colab.watch.ended_error` (:class:`schu_colab.watch.Presence`)."""
    from schu_colab import watch  # watch imports sessions, which imports ssh, which imports this module
    starting_since: float | None = None
    presence = watch.Presence(session.name, lost_text(session.name, job_id), sleep=sleep, clock=clock)
    while True:
        try:
            chunk = logs(session, job_id, offset)
        except SchuColabError as error:
            presence.failed(error, answered=error.kind == NO_JOB)
            continue
        presence.answered()
        if chunk.text and out is not None:
            out(chunk.text)
        if chunk.complete:
            return chunk
        now = clock()
        starting_since = (starting_since or now) if chunk.runner == "starting" else None
        error = stuck(chunk, session.name, root_of(job_id), starting_since, now)
        if error is not None:
            raise error
        if chunk.next_offset == offset or chunk.next_offset >= chunk.size:
            sleep(FOLLOW_POLL)
        elif session.route == "kernel":
            sleep(KERNEL_BACKLOG_PAUSE)
        offset = chunk.next_offset


def wait(session: VmSession, job_id: str, timeout: float | None = None, sleep: Callable[[float], None] = time.sleep,
         clock: Callable[[], float] = time.monotonic) -> JobStatus:
    """Poll job ``job_id`` until it is done (or ``timeout`` seconds pass: then it is still running).
    A job that is gone, lost or starting for :data:`NEVER_STARTED_SECONDS` raises :class:`SchuColabError`; a session
    that has ended raises :func:`schu_colab.watch.ended_error` (:class:`schu_colab.watch.Presence`)."""
    from schu_colab import watch  # watch imports sessions, which imports ssh, which imports this module
    deadline = None if timeout is None else clock() + timeout
    polls = 0
    starting_since: float | None = None
    presence = watch.Presence(session.name, lost_text(session.name, job_id), sleep=sleep, clock=clock)
    while True:
        try:
            job = poll(session, job_id)
        except SchuColabError as error:
            presence.failed(error, retry=deadline is None or clock() < deadline)
            continue
        if job.state == "gone":  # no folder: on this machine, or on another one Colab now lists under the name
            presence.failed(_gone(session, job_id), answered=True)
        presence.answered()
        if job.state == "lost":
            raise SchuColabError(f"job {job_id} on {session.name} ended without an exit code (its watcher was killed)",
                                 f"schu-colab job logs {session.name} {job_id}", kind=LOST)
        starting_since = (starting_since or clock()) if job.state == "starting" else None
        if starting_since is not None and clock() - starting_since >= NEVER_STARTED_SECONDS:
            raise SchuColabError(f"job {job_id} on {session.name} has had no runner for {NEVER_STARTED_SECONDS:g} s: "
                                 "its start did not complete, and it will not run",
                                 f"schu-colab job status {session.name} {job_id}", kind=NEVER_STARTED)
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
    answer = run_script(session, kill_script(check_id(job_id), root_of(job_id)), f"killing job {job_id}").strip()
    if answer == "gone":
        raise _gone(session, job_id)
    if answer == "starting":
        raise SchuColabError(f"job {job_id} has no process yet", f"schu-colab job kill {session.name} {job_id}")
    return status(session, job_id)


def remove(session: VmSession, job_id: str, before: str = "") -> str:
    """Delete the folder of job ``job_id`` when it has ended, so its id can be used again; return
    ``removed``, ``gone`` (there was none) or ``running`` (left alone). ``before``: a shell line run first in the same
    call (its failure fails the call)."""
    script = remove_script(check_id(job_id), root_of(job_id))
    return run_script(session, f"{before} || exit 1\n{script}" if before else script, f"removing job {job_id}").strip()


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
    runlimit.warn_near_limit(args.name, session.say)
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


def _with_earlier(error: SchuColabError, name: str, job_id: str) -> SchuColabError:
    """``error`` (the session ``name`` has no job ``job_id``, or has ended without a copy of its log), naming the
    copies of that job's log that earlier sessions of ``name`` left on this computer and the command that prints the
    latest (``job logs NAME ID --copy START``); ``error`` itself when there are none."""
    starts = joblogs.earlier(name, job_id)
    if not starts:
        return error
    command = f"schu-colab job logs {name} {job_id} --copy {starts[0]}"
    return SchuColabError(f"{error.message}; this computer keeps a copy of the log of job {job_id} from an earlier "
                          f"session {name}, started {', '.join(starts)} (START, UTC; the latest first): `{command}` "
                          "prints it", command, kind=error.kind, details={**error.details, "earlier_copies": starts})


def _print_copy(args: argparse.Namespace, copy: joblogs.Copy, data: bytes, note: str,
                extra: dict[str, Any]) -> dict[str, Any]:
    """Print a copy's bytes ``data`` (from ``--from``) with ``note`` on stderr; the result of ``job logs``."""
    text = data.decode("utf-8", "replace")
    if not args.json:
        _write(text)
        if text and not text.endswith("\n"):
            _write("\n")
        print(note, file=sys.stderr, flush=True)
    return {"command": "job logs", "ok": True, "session": args.name, "id": args.id, "copy": copy.as_dict(),
            "text": text, "offset": args.offset, "next_offset": args.offset + len(data), "size": copy.size,
            "complete": copy.complete, "note": note, **extra}


def _from_copy(args: argparse.Namespace, error: SchuColabError) -> dict[str, Any]:
    """``job logs`` of a session that has ended (or that no colab command reaches, ``error``): the job's log as its
    copy on this computer has it, with a note on stderr that it is a copy and how far it reaches; ``error`` itself
    (naming copies of earlier sessions of the name) when there is no copy or it cannot be read."""
    check_offset(args.name, check_id(args.id), args.offset)
    copy = joblogs.find(args.name, args.id)
    data = None if copy is None else joblogs.read(copy, args.offset)
    if copy is None or data is None:
        raise _with_earlier(error, args.name, args.id)
    ended = error.kind == GONE or error.details.get("stopped") is not None
    state = "has ended" if ended and not error.details.get("still_listed") else "cannot be reached from here"
    note = (f"(the session {args.name} {state}; this is the copy of the log of job {args.id} kept on this computer, "
            f"{copy.path}: {joblogs.describe(copy)})")
    return _print_copy(args, copy, data, note, {"session_error": {"kind": error.kind, "error": error.message}})


def _from_earlier_copy(args: argparse.Namespace) -> dict[str, Any]:
    """``job logs NAME ID --copy START``: the copy of job ID's log kept from the session NAME that started at START,
    read on this computer only (no colab command)."""
    check_offset(args.name, check_id(args.id), args.offset)
    copy = joblogs.find_started(args.name, args.copy, args.id)
    data = None if copy is None else joblogs.read(copy, args.offset)
    if copy is None or data is None:
        current = joblogs.folder(args.name)
        starts = joblogs.earlier(args.name, args.id) + ([current.name] if current is not None and
                                                         joblogs.find(args.name, args.id) is not None else [])
        known = ", ".join(f"--copy {start}" for start in sorted(starts, reverse=True)) or "none"
        raise SchuColabError(f"this computer keeps no copy of the log of job {args.id} of a session {args.name} "
                             f"started {args.copy} (copies of that job: {known})",
                             f"schu-colab job logs {args.name} {args.id}" + (f" --copy {max(starts)}" if starts else ""))
    note = (f"(the copy of the log of job {args.id} kept on this computer from the session {args.name} started "
            f"{args.copy}, {copy.path}: {joblogs.describe(copy)})")
    return _print_copy(args, copy, data, note, {"started": args.copy})


def _run_logs(args: argparse.Namespace) -> dict[str, Any]:
    from schu_colab import watch  # watch imports sessions, which imports ssh, which imports this module
    if args.copy is not None:
        if args.follow:
            raise SchuColabError("--copy reads a copy on this computer; it cannot --follow",
                                 f"schu-colab job logs {args.name} {args.id} --copy {args.copy}")
        return _from_earlier_copy(args)
    try:
        session = _session(args)
    except SchuColabError as error:
        if error.kind not in (GONE, watch.STOPPED, watch.UNNAMED):
            raise
        return _from_copy(args, error)
    try:
        if args.follow:
            chunk = follow(session, args.id, args.offset, None if args.json else _write)
            return {"command": "job logs", "ok": True, "session": args.name, "route": session.route,
                    **chunk.as_dict(), "offset": args.offset}
        chunk = logs(session, args.id, args.offset)
    except SchuColabError as error:
        raise (_with_earlier(error, args.name, args.id) if error.kind == NO_JOB else error) from None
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


#: What the help of ``job`` says of the log copies (:mod:`schu_colab.joblogs`).
COPY_HELP = (f"Every log read (job logs, --follow, job wait, run over the kernel route, setup) is also kept on this "
             f"computer, in {joblogs.COPY_DIR}/NAME/START/ID.log (folders 0700, files 0600; START is the session's "
             f"start in the ledger, so a session schu-colab did not create gets no copy): at most "
             f"{joblogs.JOB_CAP // (1024 * 1024)} MiB per job (its start) and {joblogs.TOTAL_CAP // (1024 * 1024)} MiB "
             f"in all, the copies changed longest ago removed first; {joblogs.OFF_ENV}=off turns copying off.")


def add_parser(subparsers: argparse._SubParsersAction, parent: argparse.ArgumentParser) -> None:
    """Register ``schu-colab job start|status|list|logs|wait|kill``."""
    from schu_colab.routes import add_route_option  # routes imports ssh, which imports this module
    job = subparsers.add_parser(
        "job", parents=[parent], help="detached jobs that survive a dropped SSH connection",
        description=f"Run shell commands detached on a session (setsid nohup), each in {JOBS_DIR}/<id>/ with its "
                    "cmd, pid, log (stdout and stderr), started/ended times and exit code. Every verb goes over SSH, "
                    "or through `colab exec` (the kernel route, said on stderr; --json: route) when Colab refuses "
                    "SSH with HTTP 403 or with --route kernel; both routes use the same folders, so a job started "
                    f"over one is read over the other. {COPY_HELP}")
    verbs = job.add_subparsers(dest="job_command", metavar="VERB", required=True)

    def verb(name: str, help_text: str, description: str) -> argparse.ArgumentParser:
        parser = verbs.add_parser(name, parents=[parent], help=help_text, description=description)
        parser.add_argument("name", metavar="NAME")
        add_route_option(parser)
        return parser

    start_parser = verb("start", "start a command detached; print its id",
                        "Start COMMAND detached on the session NAME in /content (or --cwd) and print the job id. "
                        "One word is a shell line; several words are quoted one by one. The same command under the id of a running "
                        "job returns that job; another command under a taken id is refused. Warns on stderr, without "
                        f"refusing, when less than {runlimit.WARN_HOURS:g} h is left before {runlimit.LIMIT_SOURCE} "
                        f"({runlimit.NOT_GUARANTEED}).")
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
                       "ends. When the session has ended (or Colab lists it without its name), it prints the copy kept "
                       "on this computer instead, from --from, and says on stderr that it is a copy, how far it "
                       "reaches and that later output is lost (--json: copy, note); without a copy it fails as the "
                       "session check does. A copy holds one run of the job: a job id used again (setup, serve) "
                       "replaces the copy of the earlier run. When NAME was ended and created again, the copies "
                       "of the earlier session stay on this computer: --copy START prints one (START is the earlier "
                       "session's start, UTC, as the 'no job' error names it), without any colab command. "
                       f"{COPY_HELP}")
    logs_parser.add_argument("id", metavar="ID")
    logs_parser.add_argument("--from", dest="offset", type=int, default=0, metavar="OFFSET",
                             help="the byte offset to start at")
    logs_parser.add_argument("--copy", metavar="START",
                             help="print the copy kept on this computer from the session NAME that started at START "
                                  "(UTC, as 20261205T031500Z; the 'no job' error names the earlier ones)")
    logs_parser.add_argument("--follow", action="store_true", help="keep reading until the job ends")
    logs_parser.set_defaults(handler=_run_logs, render=lambda result: "")
    wait_parser = verb("wait", "wait for a job to end; exit with its exit code",
                       f"Poll job ID until it ends and exit with its exit code; exit {WAIT_TIMED_OUT} when "
                       "--timeout passes first (the job goes on; --json says timed_out); exit 69 when the session has "
                       "ended without `schu-colab stop` (`colab sessions`, read once a minute and after a failed poll, "
                       "no longer lists it; --json: kind gone). `logs --follow` ends the same way. Each status poll "
                       f"also fetches up to {POLL_LOG_CHUNK // 1024} KiB of the log's new bytes for its copy on this "
                       "computer, in the same SSH call or colab exec cell (no extra cell; over the kernel route they also land in the colab CLI's "
                       "history file, about 1.3 times their gzip-compressed size).")
    wait_parser.add_argument("id", metavar="ID")
    wait_parser.add_argument("--timeout", type=float, metavar="SECONDS",
                             help="stop waiting after this many seconds (a number of seconds: 3600 is one hour)")
    wait_parser.set_defaults(handler=_run_wait, render=_render_wait)
    kill_parser = verb("kill", "kill a job's whole process group",
                       "Send TERM to job ID's process group, KILL after 5 s; the exit code is recorded (143 or 137). "
                       "ID may be the run-HHMMSS-xxxxxxxx id of a `run` over the kernel route (its timeout and Ctrl-C "
                       "notes print it); status, logs and wait take such ids too.")
    kill_parser.add_argument("id", metavar="ID")
    kill_parser.set_defaults(handler=_run_kill, render=_render_job)
