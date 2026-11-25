"""Port forwards over the master: the ``ssh -O`` command lines, the local port pick and the state file (ssh faked)."""

from __future__ import annotations

import json
import socket
from typing import Any

import pytest

from schu_colab import Forward, Session, cli, forwards, ssh
from schu_colab.errors import SchuColabError
from schu_colab.process import CommandResult


class FakeMaster:
    """Fakes ``forwards.run_command`` (``ssh -O forward|cancel``) and the session's master."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.up = True
        self.fail = ""
        self.commands: list[list[str]] = []
        monkeypatch.setattr(forwards, "run_command", self.run_command)
        monkeypatch.setattr(ssh, "find_program", lambda name: f"/usr/bin/{name}")
        monkeypatch.setattr(Session, "connect", lambda session: None)
        monkeypatch.setattr(Session, "master_up", lambda session: self.up)

    def run_command(self, args: list[str], timeout_seconds: float) -> CommandResult:
        self.commands.append(args)
        return CommandResult(255 if self.fail else 0, self.fail)


@pytest.fixture
def master(monkeypatch: pytest.MonkeyPatch) -> FakeMaster:
    return FakeMaster(monkeypatch)


def _all_free(port: int) -> bool:
    return True


def test_forward_runs_ssh_o_forward_on_the_master(master: FakeMaster) -> None:
    session = Session("sc6")
    assert forwards.forward(session, 8765, free=_all_free) == 8765
    args = master.commands[-1]
    assert args[0] == "/usr/bin/ssh" and f"ControlPath={session.control_path}" in args
    assert args[-5:] == ["-O", "forward", "-L", "127.0.0.1:8765:127.0.0.1:8765", ssh.LOGIN]
    assert json.loads(session.forwards_file.read_text(encoding="utf-8")) == [{"local": 8765, "remote": 8765}]
    assert forwards.forward(session, 8765, free=_all_free) == 8765  # already there: no second ssh call
    assert len(master.commands) == 1
    with pytest.raises(SchuColabError, match="already forwarded to 8765"):
        forwards.forward(session, 8765, 9000, free=_all_free)


def test_a_taken_local_port_moves_to_the_next_free_one(master: FakeMaster) -> None:
    session = Session("sc6")
    assert forwards.forward(session, 8188, free=lambda port: port > 8189) == 8190
    assert master.commands[-1][-2] == "127.0.0.1:8190:127.0.0.1:8188"
    with pytest.raises(SchuColabError, match="local port 9000 is taken"):
        forwards.forward(session, 8189, 9000, free=lambda port: False)


def test_pick_local_skips_recorded_ports_and_gives_up() -> None:
    assert forwards.pick_local(8000, {8000, 8001}, _all_free) == 8002
    with pytest.raises(SchuColabError, match="no free local port from 65530 to 65535"):
        forwards.pick_local(65530, set(), lambda port: False)


def test_port_free_sees_a_bound_port() -> None:
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen()
        assert forwards.port_free(server.getsockname()[1]) is False


def test_cancel_and_list(master: FakeMaster) -> None:
    session = Session("sc6")
    forwards.forward(session, 8765, free=_all_free)
    forwards.forward(session, 8188, 18188, free=_all_free)
    assert forwards.forwards(session) == [Forward(8765, 8765), Forward(18188, 8188)]
    assert forwards.unforward(session, 8188) == 18188
    assert master.commands[-1][-5:] == ["-O", "cancel", "-L", "127.0.0.1:18188:127.0.0.1:8188", ssh.LOGIN]
    assert forwards.forwards(session) == [Forward(8765, 8765)]
    with pytest.raises(SchuColabError, match="port 8188 of sc6 is not forwarded"):
        forwards.unforward(session, 8188)
    forwards.unforward(session, 8765)
    assert not session.forwards_file.exists()


def test_the_record_goes_with_the_master(master: FakeMaster) -> None:
    session = Session("sc6")
    forwards.forward(session, 8765, free=_all_free)
    master.up = False
    assert forwards.forwards(session) == [] and not session.forwards_file.exists()
    forwards.write_state(session.forwards_file, [Forward(1, 2)])
    assert ssh.end_master("sc6") is False and not session.forwards_file.exists()


def test_a_refused_forward_is_not_recorded(master: FakeMaster) -> None:
    master.fail = "mux_client_forward: forwarding request failed: Port forwarding failed"
    session = Session("sc6")
    with pytest.raises(SchuColabError, match="Port forwarding failed"):
        forwards.forward(session, 8765, free=_all_free)
    assert not session.forwards_file.exists()


def test_a_broken_record_reads_as_empty(tmp_path: Any) -> None:
    path = tmp_path / "f.json"
    path.write_text("{not json", encoding="utf-8")
    assert forwards.read_state(path) == []


def test_cli_forward(master: FakeMaster, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(forwards, "port_free", _all_free)
    assert cli.main(["forward", "sc6", "8765"]) == 0
    assert capsys.readouterr().out == "127.0.0.1:8765 -> VM 127.0.0.1:8765\n"
    assert cli.main(["--json", "forward", "sc6", "--list"]) == 0
    assert json.loads(capsys.readouterr().out)["forwards"] == [{"local": 8765, "remote": 8765}]
    assert cli.main(["forward", "sc6", "8765", "--cancel"]) == 0
    assert capsys.readouterr().out == "cancelled 127.0.0.1:8765 -> VM 127.0.0.1:8765\n"
    assert cli.main(["forward", "sc6"]) == 2
    assert "needs a VM port" in capsys.readouterr().err
    assert cli.main(["forward", "sc6", "70000"]) == 2
