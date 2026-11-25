"""Test guards: no test reaches the real ``colab``, ``ssh``, ``scp``, ``rsync``, ``ssh-keygen`` or ``~/.ssh``.

``colab ssh --proxy-mode -s NAME`` creates a missing session (it is billed), so a real call from a
test can cost money. Every test gets these guards; a test that needs one of those programs fakes
``schu_colab.process.run_command`` or ``find_program`` instead.
"""

from __future__ import annotations

import os
import subprocess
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


def _refuse_if_guarded(args: Any) -> None:
    name = _program_name(args)
    if name in GUARDED_PROGRAMS:
        raise AssertionError(f"a test started the real `{name}`; fake schu_colab.process.run_command instead")


@pytest.fixture(autouse=True)
def _no_real_colab_or_ssh(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Refuse the guarded programs at every way to start a process; point the SSH key and sockets at ``tmp_path``."""
    real_popen = subprocess.Popen

    def guarded_popen(args: Any, *rest: Any, **kwargs: Any) -> subprocess.Popen:
        _refuse_if_guarded(kwargs.get("executable") or args)
        return real_popen(args, *rest, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", guarded_popen)
    monkeypatch.setattr(os, "system", lambda command: _refuse_if_guarded(command) or os.EX_SOFTWARE)
    for name in ("execv", "execve", "execvp", "execvpe", "posix_spawn", "posix_spawnp"):
        if hasattr(os, name):
            real = getattr(os, name)
            monkeypatch.setattr(os, name, _guard_path_first(real))
    monkeypatch.setattr("schu_colab.doctor.KEY", tmp_path / "ssh-key" / "colab_ed25519")
    monkeypatch.setattr("schu_colab.ssh.SOCKET_DIR", tmp_path / "ssh-sockets")


def _guard_path_first(real: Any) -> Any:
    """Wrap an ``os.exec*``/``posix_spawn*`` function (program path first) with the guard."""

    def guarded(path: Any, *rest: Any, **kwargs: Any) -> Any:
        _refuse_if_guarded([path])
        return real(path, *rest, **kwargs)

    return guarded
