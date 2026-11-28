"""The conftest guard refuses the real colab/ssh programs and leaves other programs alone."""

from __future__ import annotations

import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from schu_colab import doctor


@pytest.mark.parametrize("args", [["colab", "sessions"], ["/usr/bin/ssh", "-V"], ["scp"], ["rsync", "-a"],
                                  ["ssh-keygen", "-l"], "ssh -V"])
def test_guarded_programs_are_refused(args: list[str] | str) -> None:
    with pytest.raises(AssertionError, match="a test started the real"):
        subprocess.run(args, capture_output=True, check=False, shell=isinstance(args, str))


def test_os_level_starts_are_refused() -> None:
    with pytest.raises(AssertionError):
        os.system("colab new")
    with pytest.raises(AssertionError):
        os.execvp("ssh", ["ssh"])


def test_other_programs_still_run() -> None:
    done = subprocess.run([sys.executable, "-c", "print('hi')"], capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "hi"


def test_the_ssh_key_points_into_tmp_path(tmp_path: Path) -> None:
    assert doctor.KEY == tmp_path / "ssh-key" / "colab_ed25519"


@pytest.mark.parametrize("address", ["192.168.1.20", "10.0.2.15", "localhost"])
def test_a_bind_to_a_lan_address_is_refused(address: str) -> None:
    with socket.socket() as probe, pytest.raises(AssertionError, match="a test bound a socket to"):
        probe.bind((address, 0))


def test_loopback_and_any_binds_still_work() -> None:
    for address in ("127.0.0.1", "0.0.0.0"):
        with socket.socket() as probe:
            probe.bind((address, 0))
