"""The SSH connection, ``run``, ``ssh`` and ``doctor NAME`` (ssh, ssh-keygen and colab are all faked)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import pytest

from schu_colab import Result, Session, cli, doctor, ledger, process, sessions, ssh
from schu_colab.errors import GONE, SchuColabError
from schu_colab.process import CommandResult, StreamResult

SC3 = sessions.SessionInfo("sc3", "m-s-abc", {"Hardware": "CPU", "Shape": "Standard", "Variant": "DEFAULT"})


class FakeVm:
    """Fakes ``run_command`` (ssh -O / master, ssh-keygen) and ``stream_command`` (calls) for ``ssh``."""

    def __init__(self, master: bool = False, listed: tuple[str, ...] = ("sc3",)) -> None:
        self.master = master
        self.listed = listed
        self.drops = 0             # calls that lose the master before answering
        self.answer = StreamResult(0, "4\n", "", 0.1)
        self.commands: list[list[str]] = []
        self.calls: list[list[str]] = []
        self.opens = 0

    def run_command(self, args: list[str], timeout_seconds: float) -> CommandResult:
        self.commands.append(args)
        if Path(args[0]).name == "ssh-keygen":
            key = Path(args[args.index("-f") + 1])
            key.write_text("private", encoding="utf-8")
            key.with_name(key.name + ".pub").write_text("public", encoding="utf-8")
            return CommandResult(0, "")
        if "-O" in args:
            verb = args[args.index("-O") + 1]
            if verb == "exit":
                self.master = False
            return CommandResult(0 if self.master else 255, "")
        if "ControlMaster=yes" in args:
            self.opens += 1
            self.master = True
            return CommandResult(0, "")
        raise AssertionError(f"unexpected command {args}")

    def stream_command(self, args: list[str], timeout_seconds: float, echo: bool) -> StreamResult:
        self.calls.append(args)
        if self.drops:
            self.drops -= 1
            self.master = False
        if not self.master:
            return StreamResult(255, "", "kex_exchange_identification: Connection closed by remote host\n", 0.1)
        if args[-1] == ssh.PROBE:
            return StreamResult(0, "schu-colab-ssh-ok\n", "", 0.1)
        return self.answer

    def status(self, name: str) -> sessions.SessionInfo:
        if name not in self.listed:
            raise SchuColabError(f"no session named {name!r}", "schu-colab list")
        return SC3

    def option(self, args: list[str], name: str) -> str:
        return next(word.split("=", 1)[1] for word in args if word.startswith(f"{name}="))


@pytest.fixture
def vm(monkeypatch: pytest.MonkeyPatch) -> FakeVm:
    fake = FakeVm()
    monkeypatch.setattr(ssh, "run_command", fake.run_command)
    monkeypatch.setattr(ssh, "stream_command", fake.stream_command)
    monkeypatch.setattr(ssh, "find_program", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(ssh.sessions, "session_status", fake.status)
    monkeypatch.setattr(ssh.sessions, "list_sessions",
                        lambda note_missing=True: [fake.status(name) for name in fake.listed])
    return fake


def _quiet(name: str = "sc3") -> tuple[Session, list[str]]:
    said: list[str] = []
    return Session(name, say=said.append), said


# -- command lines ----------------------------------------------------------------------------------

def test_calls_go_only_through_the_master(vm: FakeVm) -> None:
    session, _ = _quiet()
    args = session.ssh_args("-o", "ControlMaster=no", ssh.LOGIN, "nproc")
    assert args[:3] == ["/usr/bin/ssh", "-F", "/dev/null"]
    assert vm.option(args, "ProxyCommand") == "false"
    assert vm.option(args, "ControlPath") == str(session.control_path)
    assert vm.option(args, "UserKnownHostsFile") == str(session.known_hosts)
    assert args[-2:] == [ssh.LOGIN, "nproc"]


def test_the_login_line_carries_the_colab_proxy(vm: FakeVm) -> None:
    session, _ = _quiet()
    args = session.login_args()
    assert vm.option(args, "ProxyCommand") == f"/usr/bin/colab ssh --proxy-mode -s sc3 -i {doctor.KEY}"
    assert args[-1] == "root@colab" and "-i" in args and str(doctor.KEY) in args


def test_no_option_reads_the_users_ssh_files(vm: FakeVm) -> None:
    line = " ".join(Session("sc3").login_args())
    assert str(Path.home() / ".ssh" / "config") not in line
    assert str(Path.home() / ".ssh" / "known_hosts") not in line


def test_remote_command_shapes() -> None:
    assert ssh.remote_command("nproc") == "cd /content || exit 3; nproc"
    assert ssh.remote_command(["python3", "-c", "print(1)"], "/tmp/my dir") == \
        "cd '/tmp/my dir' || exit 3; python3 -c 'print(1)'"
    with pytest.raises(SchuColabError, match="no command"):
        ssh.remote_command("  ")


def test_control_path_is_short(tmp_path: Path) -> None:
    path = ssh.control_path("a" * 200, tmp_path / "s")
    assert len(os.fsencode(str(path))) <= ssh.SOCKET_PATH_MAX
    assert path.name == ssh.short_hash("a" * 200)


def test_control_path_falls_back_to_tmp_when_too_long(tmp_path: Path) -> None:
    path = ssh.control_path("sc3", tmp_path / ("x" * 120))
    assert path.parent == Path("/tmp") / f"schu-colab-{os.getuid()}"
    assert len(os.fsencode(str(path))) <= ssh.SOCKET_PATH_MAX


def test_default_socket_dir_is_under_108_bytes() -> None:
    real = Path.home() / ".cache" / "schu-colab" / "ssh"
    assert len(os.fsencode(str(ssh.control_path("a-long-session-name", real)))) <= ssh.SOCKET_PATH_MAX


# -- key --------------------------------------------------------------------------------------------

def test_a_missing_key_is_created_once(vm: FakeVm) -> None:
    said: list[str] = []
    assert ssh.ensure_key(doctor.KEY, said.append) is True
    keygen = vm.commands[-1]
    assert keygen == ["/usr/bin/ssh-keygen", "-t", "ed25519", "-N", "", "-C", "schu-colab", "-f", str(doctor.KEY)]
    assert len(said) == 1 and str(doctor.KEY) in said[0]
    assert ssh.ensure_key(doctor.KEY, said.append) is False
    assert len(vm.commands) == 1


# -- connecting -------------------------------------------------------------------------------------

def test_an_unlisted_session_is_refused_before_any_ssh(vm: FakeVm) -> None:
    session, _ = _quiet("ltx2")
    with pytest.raises(SchuColabError, match="no session"):
        session.run("nproc")
    assert vm.opens == 0 and vm.calls == []
    assert all("ControlMaster=yes" not in args for args in vm.commands)


def test_first_run_opens_the_master_and_probes(vm: FakeVm) -> None:
    session, said = _quiet()
    result = session.run("nproc")
    assert result == Result(0, "4\n", "", result.seconds)
    assert vm.opens == 1 and session.opened
    assert [args[-1] for args in vm.calls] == [ssh.PROBE, "cd /content || exit 3; nproc"]
    assert oct(session.socket_dir.stat().st_mode & 0o777) == "0o700"
    assert any("created the SSH key" in line for line in said)


def test_an_existing_master_is_reused_without_colab_sessions(vm: FakeVm, monkeypatch: pytest.MonkeyPatch) -> None:
    vm.master = True
    monkeypatch.setattr(ssh.sessions, "session_status", lambda name: pytest.fail("listed again"))
    session, _ = _quiet()
    assert session.run("nproc").ok
    assert vm.opens == 0 and not session.opened


def test_a_dropped_connection_reconnects_once(vm: FakeVm) -> None:
    vm.master = True
    vm.drops = 1
    session, said = _quiet()
    assert session.run("nproc").ok
    assert vm.opens == 1
    assert any("reconnecting once" in line for line in said)


def test_a_second_drop_is_returned_not_retried_again(vm: FakeVm) -> None:
    vm.master = True
    vm.drops = 3
    session, _ = _quiet()
    with pytest.raises(SchuColabError, match="does not run commands"):
        session.run("nproc")


def test_a_drop_whose_reconnect_finds_the_session_unlisted_ends_with_the_gone_error(
        vm: FakeVm, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ssh.sessions, "CONFIRM_PAUSE", 0.0)
    vm.master = True
    vm.drops = 1
    vm.listed = ()
    session, _ = _quiet()
    with pytest.raises(SchuColabError) as ended:
        session.run("sleep 600")
    assert ended.value.kind == GONE and ended.value.next_command == "schu-colab cost sc3"
    assert "the session sc3 has ended: Colab no longer lists it" in ended.value.message


def test_a_remote_255_with_the_master_up_is_not_rerun(vm: FakeVm) -> None:
    vm.master = True
    vm.answer = StreamResult(255, "", "", 0.1)
    session, _ = _quiet()
    assert session.run("exit 255").exit == 255
    assert len(vm.calls) == 1 and vm.opens == 0


def test_close_ends_only_a_master_it_opened(vm: FakeVm) -> None:
    vm.master = True
    with Session("sc3") as session:
        session.run("nproc")
    assert vm.master is True
    vm.master = False
    with Session("sc3", say=lambda line: None) as session:
        session.run("nproc")
    assert vm.master is False and not session.opened
    assert vm.commands[-1][-3:] == ["-O", "exit", "root@colab"]


# -- CLI --------------------------------------------------------------------------------------------

def test_run_json_and_remote_exit_code(vm: FakeVm, capsys: pytest.CaptureFixture[str]) -> None:
    vm.master = True
    vm.answer = StreamResult(7, "out\n", "err\n", 0.2)
    assert cli.main(["run", "sc3", "--json", "--", "false"]) == 7
    document = json.loads(capsys.readouterr().out)
    assert {key: document[key] for key in ("command", "ok", "exit", "stdout", "stderr")} == \
        {"command": "run", "ok": False, "exit": 7, "stdout": "out\n", "stderr": "err\n"}
    assert isinstance(document["seconds"], float)
    assert [(event["event"], event["name"]) for event in ledger.read()] == [("seen", "sc3")]  # alive, for the ledger


def test_run_words_cwd_and_timeout(vm: FakeVm, monkeypatch: pytest.MonkeyPatch) -> None:
    vm.master = True
    seen: dict[str, Any] = {}

    def record(args: list[str], timeout_seconds: float, echo: bool) -> StreamResult:
        seen.update(line=args[-1], timeout=timeout_seconds, echo=echo)
        return StreamResult(0, "", "", 0.0)

    monkeypatch.setattr(ssh, "stream_command", record)
    assert cli.main(["run", "sc3", "--cwd", "/tmp", "--timeout", "5", "--", "python3", "-c", "print(1)"]) == 0
    assert seen == {"line": "cd /tmp || exit 3; python3 -c 'print(1)'", "timeout": 5.0, "echo": True}
    assert cli.main(["run", "sc3", "--", "ls | wc -l"]) == 0
    assert seen["line"] == "cd /content || exit 3; ls | wc -l" and seen["timeout"] == ssh.RUN_SECONDS


def test_ssh_prints_the_line_and_checks_the_session(vm: FakeVm, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["ssh", "sc3"]) == 0
    line = capsys.readouterr().out.strip()
    assert line.startswith("/usr/bin/ssh -F /dev/null") and "ControlPath=" in line
    assert "'ProxyCommand=/usr/bin/colab ssh --proxy-mode -s sc3" in line
    assert vm.calls == [] and vm.opens == 0
    assert cli.main(["ssh", "nope"]) == 2


def test_doctor_name_adds_the_ssh_check(vm: FakeVm, monkeypatch: pytest.MonkeyPatch,
                                        capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(doctor, "run_checks", lambda: [doctor.Check("colab CLI", True, "ok")])
    monkeypatch.setattr(doctor.localprocs, "list_processes", lambda: [])
    assert cli.main(["doctor", "sc3", "--json"]) == 0
    checks = json.loads(capsys.readouterr().out)["checks"]
    assert checks[1]["name"] == "ssh to sc3" and checks[1]["ok"] is True
    vm.master = False
    assert cli.main(["doctor", "nope", "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["next"] == "schu-colab list"


# -- streaming (a real local program, not ssh) ------------------------------------------------------

def test_stream_command_keeps_streams_apart_and_echoes(capsys: pytest.CaptureFixture[str]) -> None:
    code = "import sys; print('out'); print('é', file=sys.stderr); sys.exit(4)"
    result = process.stream_command([sys.executable, "-c", code], 30, echo=True)
    assert (result.returncode, result.stdout, result.stderr) == (4, "out\n", "é\n")
    captured = capsys.readouterr()
    assert captured.out == "out\n" and captured.err == "é\n"


def test_stream_command_timeout_gives_124() -> None:
    result = process.stream_command([sys.executable, "-c", "import time; time.sleep(5)"], 0.2, echo=False)
    assert result.returncode == 124 and "timed out" in result.stderr


def test_words_after_dashes_only_for_run(vm: FakeVm, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["status", "sc3", "--", "ls"]) == 2
    assert "unexpected words" in capsys.readouterr().err
    vm.master = True
    assert cli.main(["run", "sc3"]) == 2
    assert "no command" in capsys.readouterr().err


def test_end_master_ends_any_running_master(vm: FakeVm) -> None:
    assert ssh.end_master("sc3") is False
    vm.master = True
    assert ssh.end_master("sc3") is True
    assert vm.master is False and vm.commands[-1][-3:] == ["-O", "exit", "root@colab"]


def test_a_refused_master_names_the_proxy_reason(vm: FakeVm, monkeypatch: pytest.MonkeyPatch) -> None:
    refusal = "[colab] Already-active SSH session (HTTP 429): another `colab ssh` is connected to this runtime.\n"
    session, _ = _quiet()

    def refused(args: list[str], timeout_seconds: float) -> CommandResult:
        if "ControlMaster=yes" in args:
            proxy = vm.option(args, "ProxyCommand")
            assert proxy.endswith(f" 2>{session.proxy_errors}")  # ssh drops the proxy's stderr under ControlPersist
            session.proxy_errors.write_text(refusal, encoding="utf-8")
            return CommandResult(255, "")
        return vm.run_command(args, timeout_seconds)

    monkeypatch.setattr(ssh, "run_command", refused)
    with pytest.raises(SchuColabError) as error:
        session.run("true")
    assert "Colab refuses it because it counts another SSH connection" in error.value.message
    assert "HTTP 429" in error.value.message
    assert error.value.next_command == "schu-colab ssh sc3 --reset"
    assert "2>" not in vm.option(session.login_args(), "ProxyCommand")  # the printed line shows errors to a person
    check = ssh.check_connection("sc3")
    assert not check.ok and check.fix == "schu-colab ssh sc3 --reset"


def test_an_open_failure_without_output_still_gives_a_reason(vm: FakeVm, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ssh, "run_command", lambda args, timeout: CommandResult(255, "") if "ControlMaster=yes" in args
                        else vm.run_command(args, timeout))
    with pytest.raises(SchuColabError) as error:
        _quiet()[0].run("true")
    assert error.value.message.endswith("ssh exited with code 255 and printed no reason")
    assert error.value.next_command == "schu-colab status sc3"
    check = ssh.check_connection("sc3")
    assert check.fix == "schu-colab status sc3"
