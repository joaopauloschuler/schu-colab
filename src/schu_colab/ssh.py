"""The SSH connection to a Colab VM: ``ssh`` through ``colab ssh --proxy-mode``, one held master per session.

- **Session check**: ``colab ssh --proxy-mode -s NAME`` creates a missing session (billed), so a
  master is opened only after ``colab sessions`` lists NAME. Calls through the master carry
  ``ProxyCommand=false``: when the master is gone they fail (ssh's exit code 255) instead of
  starting a ``colab ssh`` of their own, and :meth:`Session.run` then checks and reconnects once.
- **Key**: only ``~/.ssh/colab_ed25519`` (:data:`schu_colab.doctor.KEY`), created with
  ``ssh-keygen`` when missing; ``colab ssh`` sends its public half to the VM.
- **Master**: ``ControlMaster=yes``, ``ControlPersist`` :data:`PERSIST` (a forgotten master ends
  after that long idle). The socket and a per-session known_hosts file live in
  :data:`SOCKET_DIR` (mode 0700); the socket is named from a short hash of the session name so
  the ControlPath fits a Unix socket path (:data:`SOCKET_PATH_MAX`). Opening is serialised by a
  lock file per session; calls are not (they may run in parallel).
- **No user config**: ``ssh -F /dev/null``; ``~/.ssh/config`` and ``~/.ssh/known_hosts`` are never
  read or written. The login is ``root@colab`` (``colab ssh`` maps any host to the session).
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import os
import shlex
import sys
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, Any

from schu_colab import doctor, ledger, sessions, watch
from schu_colab.errors import SchuColabError
from schu_colab.process import CommandResult, StreamResult, find_program, last_line, run_command, stream_command

if TYPE_CHECKING:
    from schu_colab.files import Transfer
    from schu_colab.forwards import Forward
    from schu_colab.jobs import JobStatus, LogChunk
    from schu_colab.machine_setup import SetupReport
    from schu_colab.recipes import Recipe
    from schu_colab.services import Service

#: Where the master sockets, known_hosts files and lock files live.
SOCKET_DIR = Path.home() / ".cache" / "schu-colab" / "ssh"
#: A Unix socket path must fit in 108 bytes (``sun_path``), its end byte included.
SOCKET_PATH_MAX = 107
LOGIN = "root@colab"
#: The loopback address: a forward's default bind address (see :mod:`schu_colab.forwards`).
LOCALHOST = "127.0.0.1"
#: A master nobody uses ends after this long.
PERSIST = "20m"
#: The folder a command runs in unless ``cwd`` says otherwise.
DEFAULT_CWD = "/content"
#: The time limit of one :meth:`Session.run` unless ``timeout`` says otherwise.
RUN_SECONDS = 600.0
OPEN_SECONDS = 90.0
CONTROL_SECONDS = 15.0
KEYGEN_SECONDS = 30.0
#: ssh's own exit code: the connection failed (or the remote command exited 255).
SSH_FAILED = 255
#: The cheap command that proves a new master carries commands.
PROBE = "echo schu-colab-ssh-ok"
#: Exit code of a command whose ``cwd`` does not exist on the VM.
NO_CWD = 3

Say = Callable[[str], None]


def _say_on_stderr(line: str) -> None:
    print(line, file=sys.stderr, flush=True)


def short_hash(text: str) -> str:
    """12 hex characters of the SHA-256 of ``text``."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def control_path(name: str, socket_dir: Path | None = None) -> Path:
    """The master socket of session ``name``: in ``socket_dir`` (default :data:`SOCKET_DIR`), else in
    ``/tmp/schu-colab-UID`` when that path would not fit :data:`SOCKET_PATH_MAX` bytes."""
    path = (socket_dir or SOCKET_DIR) / short_hash(name)
    if len(os.fsencode(str(path))) > SOCKET_PATH_MAX:
        path = Path("/tmp") / f"schu-colab-{os.getuid()}" / short_hash(name)
    return path


def ensure_key(key: Path, say: Say = _say_on_stderr) -> bool:
    """Create the SSH key ``key`` when it is missing (``ssh-keygen``, no passphrase); True when created."""
    if key.is_file():
        return False
    keygen = find_program("ssh-keygen")
    if keygen is None:
        raise SchuColabError("`ssh-keygen` is not on PATH", "sudo apt install openssh-client")
    key.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    result = run_command([keygen, "-t", "ed25519", "-N", "", "-C", "schu-colab", "-f", str(key)], KEYGEN_SECONDS)
    if not result.ok or not key.is_file():
        raise SchuColabError(f"could not create the SSH key {key}: {last_line(result.output)}",
                             f'ssh-keygen -t ed25519 -N "" -C schu-colab -f {key}')
    say(f"created the SSH key {key} (colab ssh sends its public half to the VM)")
    return True


@dataclass(frozen=True)
class Result:
    """One remote command: its exit code, stdout, stderr and wall time in seconds."""

    exit: int
    stdout: str
    stderr: str
    seconds: float

    @property
    def ok(self) -> bool:
        return self.exit == 0

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def remote_command(command: str | Sequence[str], cwd: str | None = None) -> str:
    """The shell line run on the VM: ``cd CWD || exit 3; COMMAND``.

    ``command`` is a shell line (a string) or words (a sequence, each quoted). ``;`` rather than
    ``&&`` after the ``cd``: ``cd X && cmd &`` would put the whole list in a background subshell
    that keeps the ssh channel open until ``cmd`` ends. Anything detached must follow this shape.
    """
    line = command if isinstance(command, str) else shlex.join(command)
    if not line.strip():
        raise SchuColabError("no command to run", "schu-colab run NAME -- COMMAND...")
    return f"cd {shlex.quote(cwd or DEFAULT_CWD)} || exit {NO_CWD}; {line}"


class Session:
    """The SSH connection to the Colab session ``name`` (see the module docstring).

    ``run`` connects on first use. ``close`` ends the master when this object opened it. Usable as
    a context manager. ``name`` must already exist (``schu-colab new``); nothing here creates one.
    """

    #: How this object reaches the VM (:mod:`schu_colab.kernel` has the other route).
    route = "ssh"

    def __init__(self, name: str, say: Say = _say_on_stderr, socket_dir: Path | None = None) -> None:
        self.name = name
        self.say = say
        self.socket_dir = socket_dir or SOCKET_DIR
        self.opened = False

    # -- paths and command lines ------------------------------------------------------------------

    @property
    def key(self) -> Path:
        return doctor.KEY

    @property
    def control_path(self) -> Path:
        return control_path(self.name, self.socket_dir)

    @property
    def known_hosts(self) -> Path:
        return self.socket_dir / f"{short_hash(self.name)}.known_hosts"

    @property
    def forwards_file(self) -> Path:
        """The local port forwards on the current master (see :mod:`schu_colab.forwards`)."""
        return self.socket_dir / f"{short_hash(self.name)}.forwards.json"

    @property
    def proxy_errors(self) -> Path:
        """Where the ``colab ssh`` ProxyCommand of a master being opened writes its stderr: ssh does not pass it on
        once ``ControlPersist`` puts the master in the background."""
        return self.socket_dir / f"{short_hash(self.name)}.proxy-errors"

    def _proxy(self, errors: Path | None = None) -> str:
        colab = find_program("colab") or "colab"
        line = shlex.join([colab, "ssh", "--proxy-mode", "-s", self.name, "-i", str(self.key)])
        return f"{line} 2>{shlex.quote(str(errors))}" if errors is not None else line

    def ssh_args(self, *extra: str, proxy: bool = False, proxy_errors: Path | None = None) -> list[str]:
        """``ssh`` with schu-colab's options, then ``extra``. Only ``proxy=True`` carries the real
        ``colab ssh`` ProxyCommand (its stderr to ``proxy_errors`` when given); otherwise the call can only go
        through the master."""
        options = ["-F", "/dev/null", "-i", str(self.key), "-o", "IdentitiesOnly=yes",
                   "-o", f"ProxyCommand={self._proxy(proxy_errors) if proxy else 'false'}",
                   "-o", "StrictHostKeyChecking=accept-new", "-o", f"UserKnownHostsFile={self.known_hosts}",
                   "-o", "BatchMode=yes", "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=4",
                   "-o", "LogLevel=ERROR", "-o", f"ControlPath={self.control_path}"]
        return [find_program("ssh") or "ssh", *options, *extra]

    def login_args(self) -> list[str]:
        """The ``ssh`` command a person or agent can run by hand: the master if one is up, else its own
        connection through ``colab ssh --proxy-mode``."""
        return self.ssh_args(LOGIN, proxy=True)

    # -- master -----------------------------------------------------------------------------------

    def prepare(self) -> None:
        """Check Colab lists the session, create the key if needed, and make the socket folders (0700)."""
        sessions.session_status(self.name)  # raises when Colab does not list it (colab ssh would create it)
        ensure_key(self.key, self.say)
        for folder in {self.socket_dir, self.control_path.parent}:
            folder.mkdir(parents=True, exist_ok=True, mode=0o700)
            folder.chmod(0o700)

    def master_up(self) -> bool:
        """Whether a master for this session answers (``ssh -O check``, local and cheap)."""
        return run_command(self.ssh_args("-O", "check", LOGIN), CONTROL_SECONDS).ok

    @property
    def lock_file(self) -> Path:
        """The lock that serialises opening this session's master."""
        return self.socket_dir / f"{short_hash(self.name)}.lock"

    @contextmanager
    def open_lock(self) -> Iterator[None]:
        """Hold :attr:`lock_file` (other processes' :meth:`connect` waits)."""
        with self.lock_file.open("a", encoding="utf-8") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)

    def connect(self) -> None:
        """Check Colab lists the session, create the key if needed, and open a master when none
        answers; a new master must carry :data:`PROBE`."""
        if self.master_up():
            return
        self.prepare()
        with self.open_lock():
            if self.master_up():
                return
            self.open_master()

    def open_master(self) -> None:
        """Open a new master and check it carries :data:`PROBE`; the caller holds :meth:`open_lock` and has checked
        that Colab lists the session."""
        self.known_hosts.unlink(missing_ok=True)  # a new VM has a new host key
        self.control_path.unlink(missing_ok=True)
        self.forwards_file.unlink(missing_ok=True)  # a new master has no forwards
        self.proxy_errors.unlink(missing_ok=True)
        result = run_command(self.ssh_args("-o", "ControlMaster=yes", "-o", f"ControlPersist={PERSIST}",
                                           "-f", "-N", LOGIN, proxy=True, proxy_errors=self.proxy_errors),
                             OPEN_SECONDS)
        if not result.ok or not self.master_up():
            raise open_error(self.name, result.returncode, result.output, _read_text(self.proxy_errors))
        self.opened = True
        probe = self._probe()
        if probe.returncode != 0 or "schu-colab-ssh-ok" not in probe.stdout:
            raise SchuColabError(f"the SSH connection to {self.name} opened but does not run commands: "
                                 f"{last_line(probe.stderr) or 'no answer to the probe'}", f"schu-colab status {self.name}")

    def _probe(self) -> StreamResult:
        return self._call(PROBE, CONTROL_SECONDS, echo=False)

    def answers(self) -> bool:
        """Whether the current master runs :data:`PROBE` (opens no connection: False when no master is up)."""
        probe = self._probe()
        return probe.returncode == 0 and "schu-colab-ssh-ok" in probe.stdout

    def close(self) -> None:
        """End the master when this object opened it (safe to repeat)."""
        if self.opened:
            run_command(self.ssh_args("-O", "exit", LOGIN), CONTROL_SECONDS)
            self.forwards_file.unlink(missing_ok=True)
            self.opened = False

    def __enter__(self) -> Session:
        return self

    def __exit__(self, kind: type[BaseException] | None, error: BaseException | None,
                 trace: TracebackType | None) -> None:
        self.close()

    # -- commands ---------------------------------------------------------------------------------

    def _call(self, line: str, timeout_seconds: float, echo: bool) -> StreamResult:
        return stream_command(self.ssh_args("-o", "ControlMaster=no", LOGIN, line), timeout_seconds, echo)

    def run(self, command: str | Sequence[str], cwd: str | None = None, timeout: float | None = None,
            echo: bool = False, repeatable: bool = False) -> Result:
        """Run ``command`` on the VM in ``cwd`` (default ``/content``) and return its :class:`Result`.

        ``command`` is a shell line or a list of words. ``timeout`` (default :data:`RUN_SECONDS`)
        stops the local ssh (exit 124); the remote command may go on running. ``echo`` copies
        stdout and stderr here as they arrive. When the call fails with 255 and the master is gone,
        it reconnects once and runs the command again; when that fails and Colab no longer lists the
        session, it raises :func:`schu_colab.watch.ended_error` (kind :data:`schu_colab.errors.GONE`).
        ``repeatable`` (the command is safe to run twice) changes nothing here;
        :meth:`schu_colab.kernel.KernelSession.run` uses it.
        """
        line = remote_command(command, cwd)
        start = time.monotonic()
        self.connect()
        result = self._call(line, timeout or RUN_SECONDS, echo)
        if result.returncode == SSH_FAILED and not self.master_up():
            self.say(f"ssh to {self.name} dropped ({last_line(result.stderr)}); reconnecting once")
            try:
                self.connect()
            except SchuColabError as error:
                watch.Presence(self.name, say=self.say).failed(error, retry=False)
            result = self._call(line, timeout or RUN_SECONDS, echo)
        if result.returncode != SSH_FAILED:
            ledger.record_seen({self.name: ""})
        return Result(result.returncode, result.stdout, result.stderr, round(time.monotonic() - start, 3))

    # -- files (rsync over the master; see :mod:`schu_colab.files`) ------------------------------

    def push(self, local: str | Path, remote: str | None = None, sha256: bool | None = None) -> Transfer:
        """Copy a local file or folder to the VM (default ``/content/<basename>``); see
        :func:`schu_colab.files.push`."""
        from schu_colab import files
        return files.push(self, local, remote, sha256)

    def pull(self, remote: str, local: str | Path | None = None, sha256: bool | None = None) -> Transfer:
        """Copy a file or folder from the VM here (default ``./<basename>``); see :func:`schu_colab.files.pull`."""
        from schu_colab import files
        return files.pull(self, remote, local, sha256)

    def sync(self, local_dir: str | Path, remote_dir: str, delete: bool = False, protect: Sequence[str] = (),
             exclude: Sequence[str] = (), back: bool = False, sha256: bool = False) -> Transfer:
        """Make ``remote_dir`` match ``local_dir`` (``back``: the other way); see :func:`schu_colab.files.sync`."""
        from schu_colab import files
        return files.sync(self, local_dir, remote_dir, delete, protect, exclude, back, sha256)

    # -- detached jobs (see :mod:`schu_colab.jobs`) ----------------------------------------------

    def job_start(self, command: str | Sequence[str], cwd: str | None = None, id: str | None = None) -> JobStatus:
        """Start ``command`` detached in ``cwd`` (default ``/content``); see :func:`schu_colab.jobs.start`."""
        from schu_colab import jobs
        return jobs.start(self, command, cwd, id)

    def job_status(self, id: str) -> JobStatus:
        """The status of job ``id`` (state ``gone`` when it does not exist)."""
        from schu_colab import jobs
        return jobs.status(self, id)

    def jobs(self) -> list[JobStatus]:
        """Every job on this session, oldest first."""
        from schu_colab import jobs
        return jobs.jobs(self)

    def job_logs(self, id: str, offset: int = 0) -> LogChunk:
        """Job ``id``'s log from byte ``offset``; pass ``next_offset`` back to read only what is new."""
        from schu_colab import jobs
        return jobs.logs(self, id, offset)

    def job_wait(self, id: str, timeout: float | None = None) -> JobStatus:
        """Wait until job ``id`` is done (still ``running`` when ``timeout`` passes first)."""
        from schu_colab import jobs
        return jobs.wait(self, id, timeout)

    def job_kill(self, id: str) -> JobStatus:
        """Kill job ``id``'s whole process group and return its status."""
        from schu_colab import jobs
        return jobs.kill(self, id)

    def distill(self, script: str, args: Sequence[str] = (), id: str | None = None) -> JobStatus:
        """Sync the shipped distillation scripts and start ``script`` (``prune``, ``train``, ``evaluate`` or
        ``benchmark``) with ``args`` as a detached job; see :func:`schu_colab.distill.start`."""
        from schu_colab import distill
        return distill.start(self, script, list(args), id)

    def benchmark(self, args: Sequence[str], id: str | None = None) -> JobStatus:
        """Sync the shipped benchmark script and start it with ``args`` (``--model``, ``--tasks``, ``--out`` ...) as
        a detached job; see :func:`schu_colab.benchmark.start`."""
        from schu_colab import benchmark
        return benchmark.start(self, list(args), id)

    # -- services and port forwards (see :mod:`schu_colab.services`, :mod:`schu_colab.forwards`) --

    def serve(self, command: str | Sequence[str], port: int, name: str | None = None, cwd: str | None = None,
              wait: float | None = None, forward: bool = False, bind: str = LOCALHOST) -> Service:
        """Start ``command`` as the service ``name`` (default ``svc-<port>``) and wait until ``port`` answers
        on the VM; with ``forward``, then forward it here on ``bind``. See :func:`schu_colab.services.serve`."""
        from schu_colab import services
        return services.serve(self, command, port, name, cwd, wait, forward=forward, bind=bind)

    def services(self) -> list[Service]:
        """Every service started with :meth:`serve`, with its job state and whether its port answers now."""
        from schu_colab import services
        return services.services(self)

    def forward(self, port: int, local: int | None = None, bind: str = LOCALHOST) -> int:
        """Forward ``bind:local`` here to ``127.0.0.1:port`` on the VM over the master; return the local
        port (default ``port``, or the next free one). ``bind`` is an IPv4 address of this computer or
        ``0.0.0.0``; anything but loopback opens the port to other computers. It lives as long as the master."""
        from schu_colab import forwards
        return forwards.forward(self, port, local, bind)

    def unforward(self, port: int) -> int:
        """Remove the forward of VM port ``port``; return the local port it used."""
        from schu_colab import forwards
        return forwards.unforward(self, port)

    def forwards(self) -> list[Forward]:
        """The local port forwards on the current master (none when no master is up)."""
        from schu_colab import forwards
        return forwards.forwards(self)


    # -- setup from recipes (see :mod:`schu_colab.machine_setup`) ----------------------------------

    def setup(self, recipes: Recipe | Sequence[Recipe], only: Sequence[str] = (), force: bool = False,
              out: Callable[[str], None] | None = None) -> SetupReport:
        """Apply ``recipes`` as one detached job, giving each ``###`` timing line to ``out``; items done before
        are skipped unless ``force``. See :func:`schu_colab.machine_setup.setup`."""
        from schu_colab import machine_setup
        from schu_colab.recipes import Recipe
        found = [recipes] if isinstance(recipes, Recipe) else list(recipes)
        return machine_setup.setup(self, found, only, force, out)

def end_master(name: str) -> bool:
    """End the master of session ``name`` (and so its port forwards) whoever opened it; True when one was running."""
    session = Session(name)
    session.forwards_file.unlink(missing_ok=True)  # the forwards end with the master
    if not session.master_up():
        return False
    run_command(session.ssh_args("-O", "exit", LOGIN), CONTROL_SECONDS)
    return True


#: What ``colab ssh`` says when Colab refuses a second SSH connection to a runtime.
ALREADY_CONNECTED = ("HTTP 429", "Already-active SSH session")
#: The :class:`SchuColabError` kind of that refusal.
REFUSED = "ssh-refused-429"
#: What ``colab ssh`` says when Colab refuses the SSH WebSocket itself (seen on new L4 sessions on 2026-12-03).
FORBIDDEN = "(HTTP 403)"
#: The :class:`SchuColabError` kind of that refusal.
REFUSED_403 = "ssh-refused-403"


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def open_error(name: str, code: int, ssh_output: str, proxy_output: str) -> SchuColabError:
    """The error for a master that did not open: the reason from ssh, else from the ``colab ssh`` ProxyCommand,
    never empty; Colab's refusal of a second connection is explained."""
    reason = last_line(proxy_output) or last_line(ssh_output)
    if any(mark in proxy_output + ssh_output for mark in ALREADY_CONNECTED):
        return SchuColabError(
            f"cannot open an SSH connection to {name}: Colab refuses it because it counts another SSH connection to "
            f"this runtime ({reason}). That connection may be open from another computer or another process here, "
            f"or it ended without Colab noticing. `schu-colab ssh {name} --reset` ends the SSH connections to {name} on "
            "the VM (one from another computer too) and the leftovers here, then reconnects; detached jobs and services "
            "keep running (`schu-colab ssh --help` says what else ends)",
            f"schu-colab ssh {name} --reset", kind=REFUSED)
    if FORBIDDEN in proxy_output + ssh_output:
        return SchuColabError(
            f"cannot open an SSH connection to {name}: Colab refuses it with HTTP 403 ({reason}). "
            f"`schu-colab ssh {name} --reset` does not help (it is for HTTP 429). `run`, `job`, `push`, `pull`, "
            f"`sync`, `setup` and `replay` reach {name} without SSH, through `colab exec`, `colab upload` and "
            "`colab download` (the kernel route): they take it by themselves after this refusal, or with --route "
            "kernel. serve, forward, distill, benchmark and the ssh login need SSH (a replay stops at a serve, "
            "distill or benchmark step)",
            f"schu-colab run {name} --route kernel -- COMMAND...", kind=REFUSED_403)
    if not reason:
        reason = f"ssh exited with code {code} and printed no reason"
    return SchuColabError(f"cannot open an SSH connection to {name}: {reason}", f"schu-colab status {name}")


def check_connection(name: str) -> doctor.Check:
    """The doctor check for session ``name``: connect and run :data:`PROBE`, timed. Leaves the master up."""
    start = time.monotonic()
    try:
        result = Session(name).run(PROBE, timeout=CONTROL_SECONDS)
    except SchuColabError as error:
        fix = error.next_command
        return doctor.Check(f"ssh to {name}", False, error.message,
                            f"schu-colab status {name}" if fix == f"schu-colab doctor {name}" else fix)
    if not result.ok:
        return doctor.Check(f"ssh to {name}", False, f"exit {result.exit}: {last_line(result.stderr)}",
                            f"schu-colab status {name}")
    return doctor.Check(f"ssh to {name}", True, f"{LOGIN} answers ({time.monotonic() - start:.1f} s)")


# -- commands ---------------------------------------------------------------------------------------

def _run_run(args: argparse.Namespace) -> dict[str, Any]:
    from schu_colab.routes import open_session  # routes imports this module
    words = args.passed
    command: str | list[str] = words[0] if len(words) == 1 else words
    session = open_session(args.name, args.route)
    result = session.run(command, cwd=args.cwd, timeout=args.timeout, echo=not args.json)
    return {"command": "run", "ok": result.ok, "session": args.name, "route": session.route, **result.as_dict()}


def _run_ssh(args: argparse.Namespace) -> dict[str, Any]:
    if args.reset:
        from schu_colab.reset import reset  # reset imports this module
        return reset(args.name, force=args.force)
    if args.force:
        raise SchuColabError("--force goes only with --reset", f"schu-colab ssh {args.name} --reset --force")
    session = Session(args.name)
    session.prepare()
    login = session.login_args()
    return {"command": "ssh", "ok": True, "session": args.name, "argv": login, "line": shlex.join(login)}


def _render_ssh(result: dict[str, Any]) -> str:
    if "line" not in result:  # ssh NAME --reset
        from schu_colab.reset import format_reset
        return format_reset(result)
    return str(result["line"])


def add_parser(subparsers: argparse._SubParsersAction, parent: argparse.ArgumentParser) -> None:
    """Register ``schu-colab run`` and ``schu-colab ssh``."""
    from schu_colab.routes import add_route_option  # routes imports this module
    run = subparsers.add_parser(
        "run", parents=[parent], help="run a command on a session over SSH (or colab exec)", usage="schu-colab run "
        "NAME [--cwd DIR] [--timeout SECONDS] [--route auto|ssh|kernel] [--json] -- COMMAND...",
        description="Run COMMAND on the session NAME in /content (or --cwd), streaming its stdout and stderr; "
                    "exit with its exit code: 3 when --cwd does not exist, 124 after --timeout (the remote command "
                    "may go on running). One word is a shell line ('ls | wc -l'); several words are quoted one by one. "
                    "When the connection drops, it reconnects once and runs COMMAND again. When Colab refuses SSH "
                    "with HTTP 403 (or with --route kernel), COMMAND runs through `colab exec` instead (the kernel "
                    "route, said on stderr; --json: route): it starts detached on the VM, once, with its log in "
                    "/content/.schu-colab/runs/<id>/, and its output (stdout and stderr together) arrives in pieces, "
                    "one short colab exec call each; after --timeout or Ctrl-C it goes on running there, and the "
                    "note on stderr names the `job kill NAME RUN_ID` that stops it. Each new run there deletes the "
                    "run folders that ended 24 h ago.")
    run.add_argument("name", metavar="NAME")
    add_route_option(run)
    run.add_argument("--cwd", metavar="DIR", help=f"the folder on the VM (default {DEFAULT_CWD})")
    run.add_argument("--timeout", type=float, metavar="SECONDS",
                     help=f"stop waiting after this long, exit 124 (default {RUN_SECONDS:g})")
    run.set_defaults(handler=_run_run, render=lambda result: "", takes_command=True)
    ssh = subparsers.add_parser(
        "ssh", parents=[parent], help="print the ssh command line for a session; --reset ends stuck connections",
        usage="schu-colab ssh NAME [--reset [--force]] [--json]",
        description="Print the exact ssh command (ProxyCommand and ControlPath included) for the session NAME. "
                    "It opens no shell. Check NAME is listed first: the ProxyCommand creates a missing session. "
                    "--reset is the way out when Colab refuses every new SSH connection with \"Already-active SSH "
                    "session (HTTP 429)\": Colab's server on the VM allows one SSH connection at a time and keeps "
                    "counting one whose network path died. --reset first checks the current connection (it answers: "
                    "refused unless --force) and tries a new one (it opens: nothing was stuck, nothing ends). Only "
                    "after a 429 refusal, or with --force, it ends: on the VM through `colab exec` (the kernel channel, "
                    "no SSH), the connection processes of the sshd listening on 127.0.0.1:2222 (an SSH connection from "
                    "another computer too) and the processes still under them in their SSH sessions; on the local "
                    "computer, NAME's SSH master and this user's `colab ssh --proxy-mode -s NAME` processes. Then it "
                    "opens a new connection, trying again for up to 60 s while Colab still refuses it. A schu-colab run, "
                    "push, pull or sync in flight waits for it and starts its call once more from the start, so do not "
                    "reset while a command that is not safe to repeat is in flight; `job logs --follow` reads on. Port "
                    "forwards end (listed, with the command that starts each again). Detached jobs, services, the "
                    "keepalive and processes already reparented away from their sshd keep running. If Colab still "
                    "refuses after the reset, waiting may clear it; the remaining way is `schu-colab stop NAME` and "
                    "`schu-colab new`. Never creates a session.")
    ssh.add_argument("name", metavar="NAME")
    ssh.add_argument("--reset", action="store_true",
                     help="when Colab refuses SSH (HTTP 429): end the old SSH connections to NAME, then reconnect")
    ssh.add_argument("--force", action="store_true", help="with --reset: end the connections without checking first")
    ssh.set_defaults(handler=_run_ssh, render=_render_ssh)
