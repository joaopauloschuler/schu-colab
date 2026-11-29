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


def _all_free(port: int, bind: str = "127.0.0.1") -> bool:
    return True


def test_forward_runs_ssh_o_forward_on_the_master(master: FakeMaster) -> None:
    session = Session("sc6")
    assert forwards.forward(session, 8765, free=_all_free) == 8765
    args = master.commands[-1]
    assert args[0] == "/usr/bin/ssh" and f"ControlPath={session.control_path}" in args
    assert args[-5:] == ["-O", "forward", "-L", "127.0.0.1:8765:127.0.0.1:8765", ssh.LOGIN]
    assert json.loads(session.forwards_file.read_text(encoding="utf-8")) == [
        {"local": 8765, "remote": 8765, "bind": "127.0.0.1"}]
    assert forwards.forward(session, 8765, free=_all_free) == 8765  # already there: no second ssh call
    assert len(master.commands) == 1
    with pytest.raises(SchuColabError, match="already forwarded to 127.0.0.1:8765"):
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


@pytest.mark.parametrize("text", ['{"local": 1, "remote": 2}', "8188", '"rows"', "null", ""])
def test_a_record_that_is_not_a_json_list_reads_as_empty(tmp_path: Any, text: str) -> None:
    path = tmp_path / "f.json"
    path.write_text(text, encoding="utf-8")
    assert forwards.read_state(path) == []


BAD_ROWS = [{"remote": 8000}, {"local": 8001}, {"local": "8002", "remote": 8002}, {"local": 8003, "remote": None},
            {"local": True, "remote": 8004}, {"local": 8005.0, "remote": 8005}, {"local": 0, "remote": 8006},
            {"local": 8007, "remote": 70000}, {"local": 8008, "remote": 8008, "bind": 127},
            {"local": 8009, "remote": 8009, "bind": "localhost"}, {"local": 8010, "remote": 8010, "bind": "::1"},
            [8011, 8011], "8012", 8013, None]


def test_a_malformed_row_is_skipped_and_the_good_ones_are_kept(tmp_path: Any) -> None:
    path = tmp_path / "f.json"
    rows = [BAD_ROWS[0], {"local": 8765, "remote": 8765}, *BAD_ROWS[1:],
            {"local": 18188, "remote": 8188, "bind": "0.0.0.0"}]
    path.write_text(json.dumps(rows), encoding="utf-8")
    assert forwards.read_state(path) == [Forward(8765, 8765), Forward(18188, 8188, "0.0.0.0")]


def test_list_and_cancel_work_past_malformed_rows(master: FakeMaster, capsys: pytest.CaptureFixture[str]) -> None:
    session = Session("sc6")
    session.forwards_file.parent.mkdir(parents=True, exist_ok=True)
    rows = [*BAD_ROWS[:5], {"local": 18188, "remote": 8188, "bind": "0.0.0.0"}, *BAD_ROWS[5:],
            {"local": 8765, "remote": 8765}]
    session.forwards_file.write_text(json.dumps(rows), encoding="utf-8")
    assert cli.main(["--json", "forward", "sc6", "--list"]) == 0
    assert json.loads(capsys.readouterr().out)["forwards"] == [
        {"local": 18188, "remote": 8188, "bind": "0.0.0.0"}, {"local": 8765, "remote": 8765, "bind": "127.0.0.1"}]
    assert forwards.cancel(session, 8188) == Forward(18188, 8188, "0.0.0.0")
    assert master.commands[-1][-5:] == ["-O", "cancel", "-L", "0.0.0.0:18188:127.0.0.1:8188", ssh.LOGIN]
    # the rewrite keeps only the rows that were read: the malformed ones are gone from the file
    assert json.loads(session.forwards_file.read_text(encoding="utf-8")) == [
        {"local": 8765, "remote": 8765, "bind": "127.0.0.1"}]


def test_cli_forward(master: FakeMaster, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(forwards, "port_free", _all_free)
    assert cli.main(["forward", "sc6", "8765"]) == 0
    assert capsys.readouterr().out == "127.0.0.1:8765 -> VM 127.0.0.1:8765\n"
    assert cli.main(["--json", "forward", "sc6", "--list"]) == 0
    assert json.loads(capsys.readouterr().out)["forwards"] == [{"local": 8765, "remote": 8765, "bind": "127.0.0.1"}]
    assert cli.main(["forward", "sc6", "8765", "--cancel"]) == 0
    assert capsys.readouterr().out == "cancelled 127.0.0.1:8765 -> VM 127.0.0.1:8765\n"
    assert cli.main(["forward", "sc6"]) == 2
    assert "needs a VM port" in capsys.readouterr().err
    assert cli.main(["forward", "sc6", "70000"]) == 2


# -- the bind address -------------------------------------------------------------------------------

@pytest.mark.parametrize(("bind", "spec"), [
    ("127.0.0.1", "127.0.0.1:8188:127.0.0.1:8188"),
    ("192.168.1.20", "192.168.1.20:8188:127.0.0.1:8188"),
    ("0.0.0.0", "0.0.0.0:8188:127.0.0.1:8188"),
])
def test_the_l_spec_carries_the_bind_address(master: FakeMaster, bind: str, spec: str) -> None:
    session = Session("sc6")
    probed: list[tuple[int, str]] = []
    assert forwards.forward(session, 8188, bind=bind, free=lambda port: probed.append((port, bind)) or True) == 8188
    assert master.commands[-1][-5:] == ["-O", "forward", "-L", spec, ssh.LOGIN]
    assert "GatewayPorts=yes" not in " ".join(master.commands[-1])
    assert forwards.forwards(session) == [Forward(8188, 8188, bind)]
    assert forwards.unforward(session, 8188) == 8188
    assert master.commands[-1][-5:] == ["-O", "cancel", "-L", spec, ssh.LOGIN]


@pytest.mark.parametrize(("address", "message"), [
    ("localhost", "'localhost' is not an IPv4 address"),
    ("my-pc.lan", "is not an IPv4 address; give an IPv4 address of this computer or 0.0.0.0"),
    ("::1", "'::1' is an IPv6 address; only IPv4 addresses .or 0.0.0.0. are accepted"),
    ("[fe80::1]", "is not an IPv4 address"),
    ("300.1.1.1", "is not an IPv4 address"),
    ("", "is not an IPv4 address"),
    ("224.0.0.1", "'224.0.0.1' is a multicast address"),
    ("255.255.255.255", "'255.255.255.255' is the broadcast address"),
    ("240.0.0.1", "'240.0.0.1' is a reserved address"),
])
def test_a_bind_that_is_not_ipv4_is_an_error(master: FakeMaster, address: str, message: str) -> None:
    with pytest.raises(SchuColabError, match=message) as error:
        forwards.forward(Session("sc6"), 8188, bind=address, free=_all_free)
    assert error.value.next_command == "ip -4 addr" and master.commands == []


def test_the_probe_binds_the_address_that_will_be_bound(master: FakeMaster, monkeypatch: pytest.MonkeyPatch) -> None:
    probed: list[tuple[int, str]] = []
    monkeypatch.setattr(forwards, "port_free", lambda port, bind: probed.append((port, bind)) or port != 8188)
    assert forwards.forward(Session("sc6"), 8188, bind="192.168.1.20") == 8189
    assert probed == [(8188, "192.168.1.20"), (8189, "192.168.1.20")]
    with pytest.raises(SchuColabError, match="the local port 8188 is taken on 0.0.0.0"):
        forwards.forward(Session("sc6"), 9000, 8188, bind="0.0.0.0")


class FakeSocket:
    """A socket whose ``bind`` fails with ``errno`` when the address is in ``refuse``."""

    def __init__(self, refuse: dict[tuple[str, int], int], bound: list[tuple[str, int]]) -> None:
        self.refuse, self.bound = refuse, bound

    def __enter__(self) -> FakeSocket:
        return self

    def __exit__(self, *exc: Any) -> None:
        pass

    def setsockopt(self, level: int, option: int, value: int) -> None:
        assert (level, option, value) == (socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)

    def bind(self, address: tuple[str, int]) -> None:
        self.bound.append(address)
        if address in self.refuse:
            raise OSError(self.refuse[address], "refused")


def test_port_free_probes_the_bind_address(monkeypatch: pytest.MonkeyPatch) -> None:
    import errno
    bound: list[tuple[str, int]] = []
    refuse = {("192.168.1.20", 8188): errno.EADDRINUSE, ("10.9.9.9", 8188): errno.EADDRNOTAVAIL}
    monkeypatch.setattr(forwards.socket, "socket", lambda *args: FakeSocket(refuse, bound))
    assert forwards.port_free(8188) is True and bound[-1] == ("127.0.0.1", 8188)
    assert forwards.port_free(8188, "192.168.1.20") is False
    assert forwards.port_free(8188, "0.0.0.0") is True and bound[-1] == ("0.0.0.0", 8188)
    with pytest.raises(SchuColabError, match="10.9.9.9 is not an address of this computer") as error:
        forwards.port_free(8188, "10.9.9.9")
    assert error.value.next_command == "ip -4 addr"


def test_a_port_in_time_wait_counts_as_free() -> None:
    with socket.socket() as server:
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind(("127.0.0.1", 0))
        server.listen()
        port = server.getsockname()[1]
        client = socket.create_connection(("127.0.0.1", port), 2)
        accepted, _ = server.accept()
        accepted.close()  # the side that closes first keeps 127.0.0.1:port in TIME-WAIT
        client.close()
    assert forwards.port_free(port) is True and forwards.port_free(port, "0.0.0.0") is True


def test_0000_is_taken_when_loopback_has_the_port() -> None:
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen()
        port = server.getsockname()[1]
        assert forwards.port_free(port, "0.0.0.0") is False


def test_another_bind_for_a_forwarded_port_is_an_error_naming_cancel(master: FakeMaster) -> None:
    session = Session("sc6")
    forwards.forward(session, 8188, free=_all_free)
    assert forwards.forward(session, 8188, bind="127.0.0.1", free=_all_free) == 8188  # same bind: reused
    with pytest.raises(SchuColabError, match="already forwarded to 127.0.0.1:8188 here; cancel it first") as error:
        forwards.forward(session, 8188, bind="0.0.0.0", free=_all_free)
    assert error.value.next_command == "schu-colab forward sc6 8188 --cancel" and len(master.commands) == 1


def test_an_old_record_without_bind_reads_as_loopback(tmp_path: Any) -> None:
    path = tmp_path / "f.json"
    path.write_text(json.dumps([{"local": 8765, "remote": 8765}]), encoding="utf-8")
    assert forwards.read_state(path) == [Forward(8765, 8765, "127.0.0.1")]


def test_exposure_warns_only_off_loopback() -> None:
    assert forwards.exposure("sc6", Forward(8188, 8188)) == {
        "bind": "127.0.0.1", "url": "http://127.0.0.1:8188/", "lan_urls": [], "warning": None}
    assert forwards.format_exposure(forwards.exposure("sc6", Forward(8188, 8188, "127.0.0.2"))) == []
    lan = forwards.exposure("sc6", Forward(8188, 8188, "192.168.1.20"))
    assert lan["url"] == "http://192.168.1.20:8188/" and lan["lan_urls"] == [
        {"url": "http://192.168.1.20:8188/", "interface": None}]
    assert lan["warning"].startswith("192.168.1.20:8188 is reachable by every computer that can reach 192.168.1.20.")
    for text in ("ComfyUI has no login", "spend your compute units", "A local firewall may still block the port",
                 "schu-colab forward sc6 8188 --cancel"):
        assert text in lan["warning"]
    every = forwards.exposure("sc6", Forward(8189, 8188, "0.0.0.0"), lambda: [("eth0", "192.168.1.20"), ("wg0", "10.1.0.2")])
    assert every["url"] == "http://127.0.0.1:8189/"
    assert every["lan_urls"] == [{"url": "http://192.168.1.20:8189/", "interface": "eth0"},
                                 {"url": "http://10.1.0.2:8189/", "interface": "wg0"}]
    lines = forwards.format_exposure(every)
    assert lines[0].startswith("bound to any address of this computer")
    assert lines[1:4] == ["  http://192.168.1.20:8189/ (eth0)", "  http://10.1.0.2:8189/ (wg0)",
                          "this computer: http://127.0.0.1:8189/"]
    assert lines[4].startswith("WARNING: Port 8189 listens on every address of this computer")
    none = forwards.format_exposure(forwards.exposure("sc6", Forward(8188, 8188, "0.0.0.0"), lambda: []))
    assert none[1] == "  (none found here: run `ip -4 addr` to see them)"


def test_127_0_0_2_is_accepted_as_loopback() -> None:
    assert forwards.check_bind("127.0.0.2") == "127.0.0.2" and forwards.is_loopback("127.0.0.2")
    assert forwards.check_bind(" 10.0.0.5 ") == "10.0.0.5" and not forwards.is_loopback("10.0.0.5")


def test_a_port_below_1024_without_root_is_its_own_error(monkeypatch: pytest.MonkeyPatch) -> None:
    import errno
    monkeypatch.setattr(forwards.socket, "socket", lambda *args: FakeSocket({("127.0.0.1", 80): errno.EACCES}, []))
    with pytest.raises(SchuColabError, match="listening on port 80 here needs root .ports below 1024.; give a "
                                             "--local port of 1024 or more") as error:
        forwards.port_free(80)
    assert error.value.next_command == "schu-colab forward NAME PORT --local 8080"


def test_a_port_below_1024_is_not_scanned(master: FakeMaster, monkeypatch: pytest.MonkeyPatch) -> None:
    import errno
    bound: list[tuple[str, int]] = []
    monkeypatch.setattr(forwards.socket, "socket", lambda *args: FakeSocket({("127.0.0.1", 80): errno.EACCES}, bound))
    with pytest.raises(SchuColabError, match="needs root"):
        forwards.forward(Session("sc6"), 80)
    assert bound == [("127.0.0.1", 80)] and master.commands == []


def test_local_ipv4_reads_each_interface_and_leaves_loopback_out(monkeypatch: pytest.MonkeyPatch) -> None:
    import struct
    addresses = {"lo": "127.0.0.1", "eth0": "192.168.1.20", "wg0": "10.1.0.2"}

    def ioctl(fd: int, request: int, packed: bytes) -> bytes:
        assert request == forwards.SIOCGIFADDR
        name = packed.rstrip(b"\0").decode()
        if name not in addresses:
            raise OSError(99, "no IPv4 address")
        return struct.pack("16sH2s4s", name.encode(), socket.AF_INET, b"", socket.inet_aton(addresses[name])).ljust(40, b"\0")

    monkeypatch.setattr(forwards.socket, "if_nameindex", lambda: [(1, "lo"), (2, "eth0"), (3, "dock"), (4, "wg0")])
    monkeypatch.setattr(forwards.fcntl, "ioctl", ioctl)
    assert forwards.local_ipv4() == [("eth0", "192.168.1.20"), ("wg0", "10.1.0.2")]

    def broken() -> list[tuple[int, str]]:
        raise OSError(38, "not supported")

    monkeypatch.setattr(forwards.socket, "if_nameindex", broken)
    assert forwards.local_ipv4() == []


def test_a_record_written_before_bind_existed_lists_cancels_and_is_reused(master: FakeMaster) -> None:
    session = Session("sc6")
    session.forwards_file.parent.mkdir(parents=True, exist_ok=True)
    session.forwards_file.write_text(json.dumps([{"local": 8765, "remote": 8765}]), encoding="utf-8")
    assert forwards.forwards(session) == [Forward(8765, 8765, "127.0.0.1")]
    assert forwards.forward(session, 8765, free=_all_free) == 8765 and master.commands == []  # reused
    with pytest.raises(SchuColabError, match="already forwarded to 127.0.0.1:8765 here; cancel it first"):
        forwards.forward(session, 8765, bind="0.0.0.0", free=_all_free)
    assert forwards.cancel(session, 8765) == Forward(8765, 8765, "127.0.0.1")
    assert master.commands[-1][-2] == "127.0.0.1:8765:127.0.0.1:8765" and not session.forwards_file.exists()


def test_the_warning_names_the_reachability_caveat() -> None:
    warning = forwards.exposure("sc6", Forward(8188, 8188, "0.0.0.0"), lambda: [])["warning"]
    assert "a VM guest behind NAT (VirtualBox NAT, for example) or a container is not reachable" in warning
    assert "not proof that they can be reached" in warning


def test_cli_forward_with_bind(master: FakeMaster, monkeypatch: pytest.MonkeyPatch,
                               capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(forwards, "port_free", _all_free)
    monkeypatch.setattr(forwards, "local_ipv4", lambda: [("eth0", "192.168.1.20")])
    assert cli.main(["forward", "sc6", "8188", "--bind", "224.0.0.1"]) == 2
    assert "is a multicast address" in capsys.readouterr().err
    assert cli.main(["forward", "sc6", "8188", "--bind", "0.0.0.0"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0] == "0.0.0.0:8188 -> VM 127.0.0.1:8188" and out[2] == "  http://192.168.1.20:8188/ (eth0)"
    assert out[-1].startswith("WARNING: ") and "ComfyUI has no login" in out[-1]
    assert cli.main(["forward", "sc6", "--list"]) == 0
    assert capsys.readouterr().out == "0.0.0.0:8188 -> VM 127.0.0.1:8188\n"
    assert cli.main(["--json", "forward", "sc6", "8188", "--cancel"]) == 0
    assert json.loads(capsys.readouterr().out) == {"command": "forward", "ok": True, "session": "sc6",
                                                   "action": "cancel", "local": 8188, "remote": 8188, "bind": "0.0.0.0"}
    assert master.commands[-1][-2] == "0.0.0.0:8188:127.0.0.1:8188"
    assert cli.main(["--json", "forward", "sc6", "8188", "--bind", "192.168.1.20"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert {key: result[key] for key in ("action", "local", "remote", "bind", "url")} == {
        "action": "forward", "local": 8188, "remote": 8188, "bind": "192.168.1.20", "url": "http://192.168.1.20:8188/"}
    assert result["lan_urls"] == [{"url": "http://192.168.1.20:8188/", "interface": None}] and result["warning"]
    assert cli.main(["--json", "forward", "sc6", "8765"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert (result["bind"], result["url"], result["lan_urls"], result["warning"]) == (
        "127.0.0.1", "http://127.0.0.1:8765/", [], None)
    assert cli.main(["forward", "sc6", "8188", "--bind", "localhost"]) == 2
    assert capsys.readouterr().err.endswith("next: ip -4 addr\n")
    assert cli.main(["forward", "sc6", "8188", "--cancel", "--bind", "0.0.0.0"]) == 2
    assert "--bind goes with a new forward" in capsys.readouterr().err
