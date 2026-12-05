"""Test guards: no test reaches the real ``colab``, ``ssh``, ``scp``, ``rsync``, ``ssh-keygen`` or ``~/.ssh``.

``colab ssh --proxy-mode -s NAME`` creates a missing session (it is billed), so a real call from a
test can cost money. Every test gets these guards; a test that needs one of those programs fakes
``schu_colab.process.run_command`` or ``find_program`` instead. The one exception: the local
``rsync`` may run when its ``-e`` program lies inside the test's ``tmp_path`` (a fake ``ssh`` that
runs the far side on this computer; ``tests/test_files.py``). No test binds a socket to an IPv4
address other than loopback or ``0.0.0.0`` (a LAN address would open a port to the network;
``--bind`` tests fake :func:`schu_colab.forwards.port_free` or ``socket``). No test opens a URL
(``urllib.request.urlopen`` is refused). No test lists or signals this computer's processes: :data:`schu_colab.localprocs.PROC` points at
``tmp_path/proc`` (a fake ``/proc`` tree a test may fill in) and :func:`schu_colab.localprocs.signal_process` is
refused.
"""

from __future__ import annotations

import ipaddress
import os
import shlex
import shutil
import socket
import subprocess
import sys
import threading
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from schu_colab.process import CommandResult

#: The programs no test may start.
GUARDED_PROGRAMS = frozenset({"colab", "ssh", "scp", "rsync", "ssh-keygen"})


def _program_name(args: Any) -> str:
    """The base name of the program a ``Popen``/``exec`` call would start."""
    if isinstance(args, (str, bytes, os.PathLike)):
        first = os.fsdecode(args).split()[0] if os.fsdecode(args).split() else ""
    else:
        first = os.fsdecode(list(args)[0]) if list(args) else ""
    return Path(first).name


def _rsh_inside(args: Any, folder: Path | None) -> bool:
    """Whether ``args`` is an rsync call whose ``-e`` program lies inside ``folder``."""
    if folder is None or isinstance(args, (str, bytes, os.PathLike)):
        return False
    words = [os.fsdecode(word) for word in args]
    if "-e" not in words[:-1]:
        return False
    program = Path(shlex.split(words[words.index("-e") + 1])[0])
    return program.is_relative_to(folder)


def _is_keepalive_child(args: Any) -> bool:
    """Whether ``args`` starts a real keepalive loop (``python -m schu_colab keepalive ...``), which calls the real ``colab``."""
    if isinstance(args, (str, bytes, os.PathLike)):
        words = os.fsdecode(args).split()
    else:
        words = [os.fsdecode(word) for word in args]
    return "schu_colab" in words and "keepalive" in words


def _refuse_lan_bind(address: Any) -> None:
    """Refuse an IPv4 bind address that is neither loopback nor ``0.0.0.0``."""
    if isinstance(address, tuple) and isinstance(address[0], str) and address[0] not in ("", "0.0.0.0"):
        try:
            parsed = ipaddress.ip_address(address[0])
        except ValueError:
            raise AssertionError(f"a test bound a socket to the host name {address[0]!r}") from None
        if not parsed.is_loopback:
            raise AssertionError(f"a test bound a socket to {address[0]}; fake schu_colab.forwards.port_free instead")


def _refuse_if_guarded(args: Any, tmp_path: Path | None = None) -> None:
    if _is_keepalive_child(args):
        raise AssertionError("a test started a real keepalive process; fake schu_colab.keepalive.start_detached instead")
    name = _program_name(args)
    if name == "rsync" and _rsh_inside(args, tmp_path):
        return
    if name in GUARDED_PROGRAMS:
        raise AssertionError(f"a test started the real `{name}`; fake schu_colab.process.run_command instead")


@pytest.fixture(autouse=True)
def _no_real_colab_or_ssh(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Refuse the guarded programs at every way to start a process and socket binds to LAN addresses; point
    the SSH key, sockets (and their forward records), the kernel route's lock files, cost ledger, command log, job log
    copies, keepalive state, colab history folder and the process file system read by :mod:`schu_colab.localprocs` at
    ``tmp_path``; ``colab usage`` is not found by :mod:`schu_colab.costs` unless a test fakes it."""
    real_popen = subprocess.Popen

    def guarded_popen(args: Any, *rest: Any, **kwargs: Any) -> subprocess.Popen:
        _refuse_if_guarded(kwargs.get("executable") or args, tmp_path)
        return real_popen(args, *rest, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", guarded_popen)
    real_bind = socket.socket.bind

    def guarded_bind(self: socket.socket, address: Any) -> None:
        _refuse_lan_bind(address)
        real_bind(self, address)

    monkeypatch.setattr(socket.socket, "bind", guarded_bind)
    monkeypatch.setattr(os, "system", lambda command: _refuse_if_guarded(command) or os.EX_SOFTWARE)
    for name in ("execv", "execve", "execvp", "execvpe", "posix_spawn", "posix_spawnp"):
        if hasattr(os, name):
            real = getattr(os, name)
            monkeypatch.setattr(os, name, _guard_path_first(real))
    def no_network(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("a test opened a URL (benchmark's gated check takes an injected fetcher)")

    monkeypatch.setattr(urllib.request, "urlopen", no_network)
    monkeypatch.setattr("schu_colab.doctor.KEY", tmp_path / "ssh-key" / "colab_ed25519")
    monkeypatch.setattr("schu_colab.ssh.SOCKET_DIR", tmp_path / "ssh-sockets")
    monkeypatch.setattr("schu_colab.kernel.LOCK_DIR", tmp_path / "kernel-locks")
    monkeypatch.setattr("schu_colab.ledger.LEDGER", tmp_path / "ledger" / "ledger.jsonl")
    monkeypatch.setattr("schu_colab.sessions.CONFIRM_PAUSE", 0.0)  # the second listing that confirms a session left
    monkeypatch.setattr("schu_colab.steplog.LOG_DIR", tmp_path / "ledger" / "log")
    monkeypatch.setattr("schu_colab.joblogs.COPY_DIR", tmp_path / "ledger" / "job-logs")
    monkeypatch.delenv("SCHU_COLAB_LOG_COPIES", raising=False)
    monkeypatch.setattr("schu_colab.costs.find_program", lambda name: None)  # no `colab usage` unless a test fakes it
    monkeypatch.setattr("schu_colab.keepalive.KEEPALIVE_DIR", tmp_path / "keepalive")
    monkeypatch.setattr("schu_colab.keepalive.HISTORY_DIR", tmp_path / "colab-history")
    monkeypatch.setattr("schu_colab.localprocs.PROC", tmp_path / "proc")
    monkeypatch.setattr("schu_colab.localprocs.signal_process", _refuse_signals)


def _refuse_signals(*args: Any) -> Any:
    """A stand-in for :func:`schu_colab.localprocs.signal_process`: no test signals this computer's real processes."""
    raise AssertionError("a test reached the real schu_colab.localprocs.signal_process; fake it")


def _guard_path_first(real: Any) -> Any:
    """Wrap an ``os.exec*``/``posix_spawn*`` function (program path first) with the guard."""

    def guarded(path: Any, *rest: Any, **kwargs: Any) -> Any:
        _refuse_if_guarded([path])
        return real(path, *rest, **kwargs)

    return guarded


@pytest.fixture
def fake_vm(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Fake the sync and the job functions for the shipped-script commands (``distill``, ``benchmark``); record what
    they were asked (``sync``: the last sync, ``synced``: every one; ``parses``: calls of
    :func:`schu_colab.scripts.check_args`)."""
    from schu_colab import files, jobs, scripts
    from schu_colab.jobs import JobStatus

    calls: dict[str, Any] = {}

    def sync(session: Any, local: Any, remote: str, **kwargs: Any) -> files.Transfer:
        calls["sync"] = (str(local), remote, kwargs)
        calls.setdefault("synced", []).append(calls["sync"])
        return files.Transfer("sync", "up", session.name, str(local), remote, "folder")

    def start(session: Any, command: Any, cwd: Any, job_id: str) -> JobStatus:
        calls["start"] = (command, cwd, job_id)
        return JobStatus(job_id, "running", pid=7, cmd=" ".join(command))

    def follow(session: Any, job_id: str, offset: int, out: Any) -> None:
        calls["follow"] = job_id
        if out:
            out("log text\n")

    monkeypatch.setattr(files, "sync", sync)
    monkeypatch.setattr(jobs, "start", start)
    monkeypatch.setattr(jobs, "follow", follow)
    monkeypatch.setattr(jobs, "wait", lambda session, job_id: JobStatus(job_id, "done", 3, seconds=9.0))
    real_check = scripts.check_args

    def check_args(folder: Any, script: str, args: list[str], help_command: str) -> Any:
        calls["parses"] = calls.get("parses", 0) + 1
        return real_check(folder, script, args, help_command)

    monkeypatch.setattr(scripts, "check_args", check_args)
    return calls


class LocalKernel:
    """A fake ``colab exec``, ``colab upload`` and ``colab download``: runs the cell file with this Python, and copies
    a file as a local copy (the VM's paths are paths on this computer). ``drop`` lists calls (counted from 0) whose
    answer is lost after the cell ran or the copy failed; ``calls`` counts calls, ``overlaps`` calls that ran while
    another did, ``copies`` the upload and download calls, ``code_sizes`` the bytes of each cell's code, ``history``
    what the colab CLI would write to its history file (each cell's code and output, each copy's two paths).
    ``colab sessions`` (:meth:`list_sessions`) lists every session a call named, except those in ``ended``, whose
    calls fail as colab 0.8.0 fails them; ``listings`` counts the listings."""

    def __init__(self) -> None:
        self.names: set[str] = set()
        self.ended: set[str] = set()
        self.listings = 0
        self.calls = 0
        self.drop: set[int] = set()
        self.running = 0
        self.overlaps = 0
        self.args: list[list[str]] = []
        self.printed: list[int] = []
        self.copies: list[list[str]] = []
        self.code_sizes: list[int] = []
        self.history: list[str] = []
        self.guard = threading.Lock()

    def _copy(self, args: list[str]) -> CommandResult:
        verb, source, target = args[1], args[4], args[5]
        word = "Upload" if verb == "upload" else "Download"
        self.copies.append(args)
        self.history.append(f"{verb} {source} {target}")
        if not Path(source).is_file() or not Path(target).parent.is_dir():
            return CommandResult(1, f"[colab] {word} failed: File or directory not found: {source}\n")
        shutil.copyfile(source, target)
        return CommandResult(0, f"[colab] {word}ed '{source}' to '{target}'\n")

    def list_sessions(self, note_missing: bool = True) -> list[Any]:
        from schu_colab.sessions import SessionInfo
        self.listings += 1
        return [SessionInfo(name, f"ep-{name}") for name in sorted(self.names - self.ended)]

    def run_command(self, args: list[str], timeout_seconds: float) -> CommandResult:
        assert args[1] in ("upload", "download") or (args[1:3] == ["exec", "-s"] and "--timeout" in args)
        self.args.append(args)
        self.names.add(args[3])
        if args[3] in self.ended:  # what colab 0.8.0 prints for a session whose VM answers 404, or that it dropped
            return CommandResult(1, f"[colab] Session '{args[3]}' appears to be lost (404/401). Cleaning up.\n"
                                 if args[1] == "exec" else f"[colab] Session '{args[3]}' not found.\n")
        with self.guard:
            call = self.calls
            self.calls += 1
            self.running += 1
            self.overlaps += self.running > 1
        try:
            if args[1] != "exec":
                copied = self._copy(args)
                return CommandResult(1, "[colab] Upload failed: Connection reset\n") if call in self.drop else copied
            code = Path(args[args.index("-f") + 1]).read_text(encoding="utf-8")
            self.code_sizes.append(len(code.encode("utf-8")))
            self.history.append(code)
            done = subprocess.run([sys.executable, args[args.index("-f") + 1]], capture_output=True, text=True,
                                  timeout=timeout_seconds, check=False)
        finally:
            with self.guard:
                self.running -= 1
        if call in self.drop:
            return CommandResult(1, "RuntimeError: Connection was lost\n")
        self.printed.append(len(done.stdout + done.stderr))
        self.history.append(done.stdout + done.stderr)
        return CommandResult(done.returncode, done.stdout + done.stderr)


@pytest.fixture
def local(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> LocalKernel:
    """The kernel route against :class:`LocalKernel`: jobs, runs and transfers keep their VM folders in ``tmp_path``."""
    from schu_colab import jobs, kernel, kernel_files

    fake = LocalKernel()
    monkeypatch.setattr(kernel, "run_command", fake.run_command)
    monkeypatch.setattr(kernel.sessions, "colab_program", lambda: "/usr/bin/colab")
    monkeypatch.setattr(kernel.sessions, "session_status", lambda name: None)
    monkeypatch.setattr(kernel.sessions, "list_sessions", fake.list_sessions)
    monkeypatch.setattr(jobs, "RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setattr(jobs, "JOBS_DIR", str(tmp_path / "jobs"))
    monkeypatch.setattr(jobs, "COMMANDS_DIR", str(tmp_path / "commands"))
    monkeypatch.setattr(kernel, "DEFAULT_CWD", str(tmp_path))
    monkeypatch.setattr(jobs, "DEFAULT_CWD", str(tmp_path))
    monkeypatch.setattr(kernel, "FOLLOW_MAX_PAUSE", 0.2)
    monkeypatch.setattr(kernel_files, "XFER_DIR", str(tmp_path / "vm-xfer"))
    monkeypatch.setattr(kernel_files, "MANIFESTS_DIR", str(tmp_path / "vm-manifests"))
    monkeypatch.setattr(kernel_files, "BIN_DIR", str(tmp_path / "vm-bin"))
    return fake
