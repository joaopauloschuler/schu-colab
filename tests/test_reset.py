"""``schu-colab ssh NAME --reset`` (ssh, colab exec and the local process table are all faked)."""

from __future__ import annotations

import fcntl
import functools
import json
import signal
from pathlib import Path
from typing import Any

import pytest

from schu_colab import cli, forwards, reset, ssh
from schu_colab.errors import SchuColabError
from schu_colab.process import CommandResult
from tests.test_ssh import FakeVm

REFUSAL = "[colab] Already-active SSH session (HTTP 429): another `colab ssh` is connected to this runtime.\n"


def vm_line(connections: int = 1, foreground: int = 2) -> str:
    """A result line of the VM script."""
    return reset.MARK + " " + json.dumps({
        "listeners": [133], "connections": [{"pid": 500 + i, "age": 300, "cmd": "sshd: root@notty"}
                                            for i in range(connections)],
        "foreground": [{"pid": 600 + i, "cmd": "sleep 600"} for i in range(foreground)], "killed": [], "left": []})


class Here:
    """The local process table, the signals sent, colab exec calls and time, for one reset."""

    def __init__(self, vm: FakeVm) -> None:
        self.vm = vm
        self.table: dict[int, list[str]] = {}
        self.stubborn: set[int] = set()   # pids that ignore SIGTERM
        self.signals: list[tuple[int, int]] = []
        self.execs: list[list[str]] = []
        self.scripts: list[str] = []
        self.exec_results = [CommandResult(0, vm_line())]
        self.refusals = 0                 # opens Colab refuses with HTTP 429 before one succeeds
        self.now = 0.0

    def list_processes(self) -> list[tuple[int, list[str]]]:
        return list(self.table.items())

    def signal_process(self, pid: int, number: int) -> bool:
        self.signals.append((pid, number))
        if pid not in self.table:
            return False
        if number == signal.SIGKILL or (number == signal.SIGTERM and pid not in self.stubborn):
            del self.table[pid]
        return True

    def process_alive(self, pid: int) -> bool:
        return pid in self.table

    def run_command(self, args: list[str], timeout_seconds: float) -> CommandResult:
        self.execs.append(args)
        self.scripts.append(Path(args[args.index("-f") + 1]).read_text(encoding="utf-8"))
        return self.exec_results.pop(0) if len(self.exec_results) > 1 else self.exec_results[0]

    def ssh_command(self, args: list[str], timeout_seconds: float) -> CommandResult:
        if "ControlMaster=yes" in args and self.refusals:
            self.refusals -= 1
            Path(self.vm.option(args, "ProxyCommand").rsplit("2>", 1)[1]).write_text(REFUSAL, encoding="utf-8")
            return CommandResult(255, "")
        return self.vm.run_command(args, timeout_seconds)

    def sleep(self, seconds: float) -> None:
        self.now += seconds

    def clock(self) -> float:
        return self.now

    def signalled(self) -> set[int]:
        return {pid for pid, _ in self.signals}


@pytest.fixture
def here(monkeypatch: pytest.MonkeyPatch) -> Here:
    vm = FakeVm()
    fake = Here(vm)
    monkeypatch.setattr(ssh, "run_command", fake.ssh_command)
    monkeypatch.setattr(ssh, "stream_command", vm.stream_command)
    monkeypatch.setattr(ssh, "find_program", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(ssh.sessions, "session_status", vm.status)
    monkeypatch.setattr(reset, "list_processes", fake.list_processes)
    monkeypatch.setattr(reset, "signal_process", fake.signal_process)
    monkeypatch.setattr(reset, "process_alive", fake.process_alive)
    monkeypatch.setattr(reset, "run_command", fake.run_command)
    monkeypatch.setattr(reset.sessions, "colab_program", lambda: "/usr/bin/colab")
    monkeypatch.setattr(reset, "reset", functools.partial(reset.reset, sleep=fake.sleep, clock=fake.clock))
    return fake


def _reset(here: Here, name: str = "sc3", force: bool = False) -> dict[str, Any]:
    said: list[str] = []

    def say(line: str) -> None:
        said.append(f"{len(here.execs)} {len(here.signals)} {line}")

    result = reset.reset(name, force=force, say=say, sleep=here.sleep, clock=here.clock)
    assert "0 0 resetting SSH to sc3: " in said[-1] and "detached jobs and services keep running" in said[-1]
    return result


# -- refusals -----------------------------------------------------------------------------------------

def test_a_session_colab_does_not_list_is_refused_before_anything_ends(here: Here) -> None:
    with pytest.raises(SchuColabError) as error:
        reset.reset("other", say=lambda line: None)
    assert "no session named 'other'" in error.value.message
    assert here.execs == [] and here.signals == [] and here.vm.opens == 0


def test_a_connection_that_answers_is_refused_without_force(here: Here) -> None:
    here.vm.master = True
    with pytest.raises(SchuColabError) as error:
        reset.reset("sc3", say=lambda line: None)
    assert "--force" in error.value.message and "detached jobs and services keep running" in error.value.message
    assert error.value.next_command == "schu-colab run sc3 -- true"
    assert here.execs == [] and here.signals == [] and here.vm.master


def test_force_resets_a_connection_that_answers(here: Here) -> None:
    here.vm.master = True
    result = _reset(here, force=True)
    assert result["ok"] and result["opened"] and here.vm.opens == 1
    assert result["local"]["master_ended"] is True
    assert result["vm"]["ok"] and [item["pid"] for item in result["vm"]["connections"]] == [500]


def test_force_needs_reset() -> None:
    with pytest.raises(SchuColabError) as error:
        cli.execute(cli.parse(["ssh", "sc3", "--force"])[1], ["ssh", "sc3", "--force"])
    assert error.value.next_command == "schu-colab ssh sc3 --reset --force"


# -- the local side -----------------------------------------------------------------------------------

def test_only_this_sessions_leftovers_are_ended(here: Here) -> None:
    control = str(ssh.Session("sc3").control_path)
    other = str(ssh.Session("sc30").control_path)
    here.table = {
        10: ["/x/bin/python3", "/x/bin/colab", "ssh", "--proxy-mode", "-s", "sc3", "-i", "k"],
        11: ["/x/bin/colab", "ssh", "--session=sc3", "--proxy-mode"],
        12: ["/usr/bin/ssh", "-F", "/dev/null", "-o", f"ControlPath={control}", "-o", "ControlMaster=yes", "root@colab"],
        20: ["/x/bin/python3", "/x/bin/colab", "ssh", "--proxy-mode", "-s", "sc30", "-i", "k"],
        21: ["/usr/bin/ssh", "-o", f"ControlPath={other}", "root@colab"],
        22: ["/x/bin/python3", "/x/bin/colab", "ssh", "-s", "sc3"],                     # no --proxy-mode
        23: ["grep", "colab ssh --proxy-mode -s sc3"],
        24: ["/x/bin/python3", "/x/bin/colab", "exec", "-s", "sc3", "--proxy-mode"],  # not `colab ssh`
    }
    here.stubborn = {11}
    result = _reset(here)
    local = result["local"]
    assert here.signalled() == {10, 11, 12}
    assert [(item["pid"], item["kind"]) for item in local["processes"]] == [(10, "proxy"), (11, "proxy"), (12, "ssh")]
    assert local["killed"] == [11] and local["left"] == []
    assert (11, signal.SIGKILL) in here.signals and (10, signal.SIGKILL) not in here.signals
    assert set(here.table) == {20, 21, 22, 23, 24}


def test_a_socket_left_without_a_master_is_removed(here: Here) -> None:
    session = ssh.Session("sc3")
    session.control_path.parent.mkdir(parents=True, exist_ok=True)
    session.control_path.write_text("", encoding="utf-8")
    result = reset.end_local("sc3", here.sleep, here.clock)
    assert result == {"master_ended": False, "socket_removed": True, "processes": [], "killed": [], "left": []}
    assert not session.control_path.exists()


@pytest.mark.parametrize(("words", "found"), [
    (["/x/python3", "/x/colab", "ssh", "--proxy-mode", "-s", "sc3"], True),
    (["/x/colab", "ssh", "--proxy-mode", "--session", "sc3"], True),
    (["/x/colab", "ssh", "--proxy-mode", "-s", "sc3x"], False),
    (["/x/colab", "ssh", "--proxy-mode", "-i", "sc3"], False),
    (["/x/colab-other", "ssh", "--proxy-mode", "-s", "sc3"], False),
    (["sh", "-c", "/x/colab", "ssh", "--proxy-mode", "-s", "sc3"], False),
    ([], False),
])
def test_proxy_matching_is_exact(words: list[str], found: bool) -> None:
    assert reset.is_proxy(words, "sc3") is found


# -- the VM side --------------------------------------------------------------------------------------

def test_the_vm_script_goes_through_colab_exec_with_a_timeout(here: Here) -> None:
    result = reset.end_on_vm("sc3")
    args = here.execs[0]
    assert args[:4] == ["/usr/bin/colab", "exec", "-s", "sc3"]
    assert args[args.index("--timeout") + 1] == str(reset.VM_IDLE_SECONDS)
    assert here.scripts == [reset.VM_SCRIPT]
    assert not Path(args[args.index("-f") + 1]).exists()  # the script file is temporary
    compile(reset.VM_SCRIPT, "vm-script", "exec")
    assert result["ok"] and result["tries"] == 1 and len(result["foreground"]) == 2


@pytest.mark.parametrize(("output", "connections"), [
    ("noise\n" + vm_line(0, 0) + "\n", 0),
    ("Starting the kernel client\n" + vm_line(2, 1), 2),
])
def test_vm_results_are_read_from_the_mark_line(output: str, connections: int) -> None:
    found = reset.parse_vm_output(output)
    assert found is not None and len(found["connections"]) == connections


@pytest.mark.parametrize("output", [
    "", "no result", f"{reset.MARK} not json", f"{reset.MARK} []", f"{reset.MARK} " + json.dumps({"listeners": [1]}),
    f"{reset.MARK} " + json.dumps({"listeners": [], "connections": [{"pid": "x"}], "foreground": [], "killed": [],
                                    "left": []}),
    f"{reset.MARK} " + json.dumps({"listeners": ["1"], "connections": [], "foreground": [], "killed": [], "left": []}),
])
def test_malformed_vm_output_gives_no_result(output: str) -> None:
    assert reset.parse_vm_output(output) is None


def test_a_failed_or_hung_exec_is_tried_again_then_reported(here: Here) -> None:
    here.exec_results = [CommandResult(124, "Starting the kernel client\n(timed out after 60 s)"),
                         CommandResult(1, "Traceback\nRuntimeError: Connection was lost.")]
    result = reset.end_on_vm("sc3")
    assert len(here.execs) == reset.VM_TRIES
    assert result == {"ok": False, "tries": 2, "error": "`colab exec` gave no result within 60 s; "
                                                         "`colab exec` exited 1: RuntimeError: Connection was lost."}


def test_a_second_exec_that_answers_is_used(here: Here) -> None:
    here.exec_results = [CommandResult(124, ""), CommandResult(0, vm_line(1, 0))]
    result = reset.end_on_vm("sc3")
    assert result["ok"] and result["tries"] == 2


def test_the_vm_script_ends_ssh_connections_and_their_commands_only() -> None:
    names: dict[str, Any] = {"__name__": "not-main"}
    exec(compile(reset.VM_SCRIPT, "vm-script", "exec"), names)

    def row(ppid: int, sid: int, exe: str) -> dict[str, Any]:
        return {"ppid": ppid, "sid": sid, "exe": exe, "cmd": exe, "age": 1}

    procs = {
        1: row(0, 1, "docker-init"), 132: row(1, 1, "bash"), 133: row(132, 1, "sshd"),      # the listener
        500: row(133, 500, "sshd"), 501: row(500, 501, "bash"), 502: row(501, 501, "sleep"),  # a connection, a command
        503: row(501, 503, "bash"), 504: row(503, 503, "python3"),                            # setsid: a detached job
        600: row(133, 600, "sshd-session"), 601: row(600, 600, "sshd-session"), 602: row(601, 602, "bash"),
        700: row(1, 700, "bash"), 701: row(700, 700, "python3"),                              # a job started earlier
        4347: row(1, 4347, "python3"), 900: row(4347, 4347, "python3"),                       # the kernel, this script
    }
    listeners, connections, foreground = names["choose"](procs, 900)
    assert listeners == [133]
    assert connections == [500, 600]
    assert foreground == [501, 502, 602]


# -- opening again ------------------------------------------------------------------------------------

def test_ssh_opens_after_colab_releases_the_connection(here: Here) -> None:
    here.refusals = 3
    result = _reset(here)
    assert result["ok"] and result["opened"] and here.vm.opens == 1
    assert result["open_seconds"] == 3 * reset.RETRY_PAUSE
    assert result["next"] == "schu-colab run sc3 -- true"


def test_ssh_still_refused_after_the_reset_says_what_remains(here: Here) -> None:
    here.refusals = 1000
    result = _reset(here)
    assert not result["ok"] and not result["opened"]
    assert here.now <= reset.RELEASE_SECONDS + reset.SIGNAL_WAIT
    assert "Colab still refuses a new SSH connection to sc3 (HTTP 429)" in result["reason"]
    assert "still counts an old connection" in result["reason"]
    assert "Waiting may clear it" in result["reason"] and "stop the session" in result["reason"]
    assert result["next"] == "schu-colab ssh sc3 --reset   (later; else schu-colab stop sc3, then schu-colab new)"


def test_another_open_failure_is_not_retried(here: Here, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ssh, "run_command", lambda args, timeout: CommandResult(255, "")
                        if "ControlMaster=yes" in args else here.vm.run_command(args, timeout))
    result = _reset(here)
    assert not result["ok"] and result["reason"].endswith("printed no reason")
    assert result["next"] == "schu-colab status sc3" and here.now < reset.RETRY_PAUSE


def test_the_open_lock_is_held_while_the_reset_runs(here: Here, monkeypatch: pytest.MonkeyPatch) -> None:
    held: list[bool] = []
    real = reset.end_on_vm

    def end_on_vm(name: str) -> dict[str, Any]:
        lock = ssh.Session(name).socket_dir / f"{ssh.short_hash(name)}.lock"
        with lock.open("a", encoding="utf-8") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                held.append(False)
            except BlockingIOError:
                held.append(True)
        return real(name)

    monkeypatch.setattr(reset, "end_on_vm", end_on_vm)
    _reset(here)
    assert held == [True]


# -- the error that points here, doctor, output ---------------------------------------------------------

def test_the_429_error_and_doctor_name_the_reset(here: Here) -> None:
    here.refusals = 2
    with pytest.raises(SchuColabError) as error:
        ssh.Session("sc3", say=lambda line: None).run("true")
    assert error.value.next_command == "schu-colab ssh sc3 --reset"
    assert "HTTP 429" in error.value.message and "--reset" in error.value.message
    check = ssh.check_connection("sc3")
    assert not check.ok and check.fix == "schu-colab ssh sc3 --reset"


def test_json_and_text_output_report_both_sides_and_the_forwards(here: Here, capsys: pytest.CaptureFixture[str]
                                                                  ) -> None:
    session = ssh.Session("sc3")
    session.socket_dir.mkdir(parents=True, exist_ok=True)
    forwards.write_state(session.forwards_file, [forwards.Forward(8188, 8188), forwards.Forward(9000, 8080, "0.0.0.0")])
    here.table = {10: ["/x/colab", "ssh", "--proxy-mode", "-s", "sc3"]}
    assert cli.main(["ssh", "sc3", "--reset", "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["ok"] and result["reset"] and result["local"]["processes"][0]["pid"] == 10
    assert result["vm"]["connections"][0]["pid"] == 500
    assert [item["again"] for item in result["forwards_ended"]] == [
        "schu-colab forward sc3 8188", "schu-colab forward sc3 8080 --local 9000 --bind 0.0.0.0"]
    assert result["next"] == "schu-colab forward sc3 8188"

    here.exec_results = [CommandResult(124, "")]
    assert cli.main(["ssh", "sc3", "--reset", "--force"]) == 0
    text = capsys.readouterr().out
    assert "local computer: master ended" in text
    assert "VM: not reached: `colab exec` gave no result within 60 s" in text
    assert "SSH opens again" in text and text.rstrip().endswith("next: schu-colab run sc3 -- true")


def test_text_lists_what_ended_on_the_vm(here: Here) -> None:
    text = reset.format_reset(_reset(here))
    assert "local computer: nothing left over" in text
    assert "VM: 1 SSH connection process(es) ended: 500 (sshd: root@notty, 300 s old), 2 command(s) in them" in text


def test_a_failed_reset_exits_1_with_its_next_command(here: Here, capsys: pytest.CaptureFixture[str]) -> None:
    here.refusals = 1000
    assert cli.main(["ssh", "sc3", "--reset"]) == 1
    assert "SSH does not open: Colab still refuses" in capsys.readouterr().out


def test_the_help_states_the_release_wait() -> None:
    parser = cli.build_parser()
    commands = next(action for action in parser._actions if action.dest == "command")
    assert f"for up to {reset.RELEASE_SECONDS:g} s" in commands.choices["ssh"].description
