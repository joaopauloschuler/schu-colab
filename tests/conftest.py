"""Test guards: no test reaches the real ``colab``, ``ssh``, ``scp``, ``rsync``, ``ssh-keygen`` or ``~/.ssh``.

``colab ssh --proxy-mode -s NAME`` creates a missing session (it is billed), so a real call from a
test can cost money. Every test gets these guards; a test that needs one of those programs fakes
``schu_colab.process.run_command`` or ``find_program`` instead. The one exception: the local
``rsync`` may run when its ``-e`` program lies inside the test's ``tmp_path`` (a fake ``ssh`` that
runs the far side on this computer; ``tests/test_files.py``). No test binds a socket to an IPv4
address other than loopback or ``0.0.0.0`` (a LAN address would open a port to the network;
``--bind`` tests fake :func:`schu_colab.forwards.port_free` or ``socket``). No test opens a URL
(``urllib.request.urlopen`` is refused). No test lists or signals this computer's processes (the process seams of
:mod:`schu_colab.reset` are refused).
"""

from __future__ import annotations

import ipaddress
import os
import shlex
import socket
import subprocess
import urllib.request
from pathlib import Path
from typing import Any

import pytest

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
    the SSH key, sockets (and their forward records), the kernel route's lock files, cost ledger, command log, keepalive state and colab history folder at
    ``tmp_path``."""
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
    monkeypatch.setattr("schu_colab.steplog.LOG_DIR", tmp_path / "ledger" / "log")
    monkeypatch.setattr("schu_colab.keepalive.KEEPALIVE_DIR", tmp_path / "keepalive")
    monkeypatch.setattr("schu_colab.keepalive.HISTORY_DIR", tmp_path / "colab-history")
    for seam in ("list_processes", "signal_process", "process_alive"):
        monkeypatch.setattr(f"schu_colab.reset.{seam}", _refuse_real_processes(seam))


def _refuse_real_processes(seam: str) -> Any:
    """A stand-in for :mod:`schu_colab.reset`'s ``seam``: no test lists or signals this computer's real processes."""

    def refuse(*args: Any) -> Any:
        raise AssertionError(f"a test reached the real schu_colab.reset.{seam}; fake it")

    return refuse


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
