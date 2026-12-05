"""``schu-colab ssh NAME --reset`` (ssh, colab exec and the local process table are all faked).

:data:`schu_colab.reset.VM_SCRIPT` signals the processes of the computer it runs on. Tests exec it only with ``RUN``
false (its functions only; without ``RUN`` it raises NameError) or through :func:`schu_colab.reset.vm_payload` with a
deadline already past (it prints and returns before it reads /proc).
"""

from __future__ import annotations

import contextlib
import fcntl
import functools
import importlib.util
import io
import json
import signal
import time
from pathlib import Path
from typing import Any

import pytest

from schu_colab import cli, forwards, kernel, localprocs, reset, ssh
from schu_colab.errors import SchuColabError
from schu_colab.process import CommandResult
from tests.test_ssh import FakeVm

REFUSAL = "[colab] Already-active SSH session (HTTP 429): another `colab ssh` is connected to this runtime.\n"


def vm_line(connections: int = 1, foreground: int = 2) -> str:
    """A result line of the VM script."""
    return reset.MARK + " " + json.dumps({
        "vm_time": time.time(), "listeners": [133],
        "connections": [{"pid": 500 + i, "age": 300, "cmd": "sshd: root@notty"} for i in range(connections)],
        "foreground": [{"pid": 600 + i, "cmd": "sleep 600"} for i in range(foreground)],
        "needed_sigkill": [], "still_alive": []})


def vm_names(**names: Any) -> dict[str, Any]:
    """VM_SCRIPT's namespace with RUN false: its functions, nothing run."""
    found = {"MARK": reset.MARK, "DEADLINE": 0.0, "PORT": reset.SSHD_PORT, "RUN": False, **names}
    exec(compile(reset.VM_SCRIPT, "vm-script", "exec"), found)
    return found


class Here:
    """The local process table, the signals sent, colab exec calls, Colab's answers and time, for one reset."""

    def __init__(self, vm: FakeVm) -> None:
        self.vm = vm
        self.table: dict[int, list[str]] = {}
        self.stubborn: set[int] = set()    # pids that ignore SIGTERM
        self.signals: list[tuple[int, int]] = []
        self.execs: list[list[str]] = []
        self.scripts: list[str] = []
        self.exec_results = [CommandResult(0, vm_line())]
        self.refusals = 0                  # opens Colab refuses with HTTP 429 before one succeeds
        self.refusal = REFUSAL             # what colab ssh prints when it refuses
        self.listed_checks = 0
        self.listed = True
        self.now = 0.0

    def list_processes(self) -> list[localprocs.LocalProcess]:
        return [localprocs.LocalProcess(pid, words, 60.0) for pid, words in self.table.items()]

    def signal_process(self, pid: int, number: int) -> bool:
        self.signals.append((pid, number))
        if pid not in self.table:
            return False
        if number == signal.SIGKILL or (number == signal.SIGTERM and pid not in self.stubborn):
            if "ControlMaster=yes" in self.table.pop(pid):  # its calls end with ssh's 255
                for client in [p for p, words in self.table.items() if "ControlMaster=no" in words
                               and p not in self.stubborn]:
                    del self.table[client]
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
            Path(self.vm.option(args, "ProxyCommand").rsplit("2>", 1)[1]).write_text(self.refusal, encoding="utf-8")
            return CommandResult(255, "")
        return self.vm.run_command(args, timeout_seconds)

    def status(self, name: str) -> Any:
        self.listed_checks += 1
        if not self.listed:
            raise SchuColabError(f"no session named {name!r}", "schu-colab list")
        return self.vm.status(name)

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
    monkeypatch.setattr(ssh.sessions, "session_status", fake.status)
    monkeypatch.setattr(localprocs, "list_processes", fake.list_processes)
    monkeypatch.setattr(localprocs, "signal_process", fake.signal_process)
    monkeypatch.setattr(localprocs, "process_alive", fake.process_alive)
    monkeypatch.setattr(kernel, "run_command", fake.run_command)
    monkeypatch.setattr(reset.sessions, "colab_program", lambda: "/usr/bin/colab")
    monkeypatch.setattr(reset, "reset", functools.partial(reset.reset, sleep=fake.sleep, clock=fake.clock))
    return fake


def _reset(here: Here, force: bool = False, said: list[str] | None = None) -> dict[str, Any]:
    lines = said if said is not None else []

    def say(line: str) -> None:
        if not line.startswith("created the SSH key"):
            lines.append(f"{len(here.execs)} {line}")

    return reset.reset("sc3", force=force, say=say, sleep=here.sleep, clock=here.clock)


# -- the flow -----------------------------------------------------------------------------------------

def test_a_session_colab_does_not_list_is_refused_before_anything_ends(here: Here) -> None:
    with pytest.raises(SchuColabError) as error:
        reset.reset("other", say=lambda line: None)
    assert "no session named 'other'" in error.value.message
    assert here.execs == [] and here.signals == [] and here.vm.opens == 0


def test_a_connection_that_answers_is_refused_without_force(here: Here) -> None:
    here.vm.master = True
    with pytest.raises(SchuColabError) as error:
        _reset(here)
    assert "--force" in error.value.message and "from the start" in error.value.message
    assert error.value.next_command == "schu-colab run sc3 -- true"
    assert here.execs == [] and here.signals == [] and here.vm.master


def test_nothing_stuck_opens_and_ends_nothing(here: Here) -> None:
    said: list[str] = []
    result = _reset(here, said=said)
    assert result["ok"] and result["opened"] and result["reset"] is False
    assert "nothing was stuck" in result["reason"] and result["next"] == "schu-colab run sc3 -- true"
    assert here.execs == [] and here.signals == [] and here.vm.opens == 1
    assert reset.format_reset(result).startswith("nothing was stuck")
    assert [line.split(" ", 1)[1] for line in said] == ["checking the current SSH connection to sc3",
                                                        "trying a new SSH connection to sc3"]


def test_a_429_resets_the_vm_then_here_then_opens(here: Here) -> None:
    here.refusals = 1
    said: list[str] = []
    result = _reset(here, said=said)
    assert result["ok"] and result["reset"] and here.vm.opens == 1 and len(here.execs) == 1
    assert [item["pid"] for item in result["vm"]["connections"]] == [500]
    phases = [line.split(" ", 1)[1].split(" (")[0].split(":")[0] for line in said]
    assert phases == ["checking the current SSH connection to sc3", "trying a new SSH connection to sc3",
                      "Colab refuses it", "ending the SSH connections on the VM through colab exec",
                      "ending leftover SSH processes on the local computer", "opening a new SSH connection"]
    assert said[3].startswith("0 ") and said[4].startswith("1 ")  # the VM step comes before the local one


def test_another_first_open_failure_is_reported_and_nothing_ends(here: Here, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ssh, "run_command", lambda args, timeout: CommandResult(255, "")
                        if "ControlMaster=yes" in args else here.vm.run_command(args, timeout))
    result = _reset(here)
    assert not result["ok"] and not result["reset"] and result["reason"].endswith("printed no reason")
    assert result["next"] == "schu-colab status sc3" and here.execs == [] and here.signals == []


def test_force_resets_a_connection_that_answers_without_trying_first(here: Here) -> None:
    here.vm.master = True
    result = _reset(here, force=True)
    assert result["ok"] and result["reset"] and here.vm.opens == 1 and len(here.execs) == 1
    assert result["local"]["master_ended"] is True


def test_force_needs_reset() -> None:
    with pytest.raises(SchuColabError) as error:
        cli.execute(cli.parse(["ssh", "sc3", "--force"])[1], ["ssh", "sc3", "--force"])
    assert error.value.next_command == "schu-colab ssh sc3 --reset --force"


def test_every_open_checks_colab_still_lists_the_session(here: Here) -> None:
    here.refusals = 3
    result = _reset(here)
    assert result["ok"] and here.listed_checks == 1 + 1 + 3  # prepare, the first try, three opens in open_again


def test_a_session_that_ends_meanwhile_is_never_opened_again(here: Here, monkeypatch: pytest.MonkeyPatch) -> None:
    here.refusals = 1000
    real = reset.end_local

    def end_local(*args: Any) -> dict[str, Any]:
        here.listed = False  # the session ends while the reset runs
        return real(*args)

    monkeypatch.setattr(reset, "end_local", end_local)
    opens_before = here.refusals
    result = _reset(here)
    assert not result["ok"] and result["next"] == "schu-colab list" and "no session named" in result["reason"]
    assert opens_before - here.refusals == 1  # only the first try reached colab ssh


# -- the local side -----------------------------------------------------------------------------------

def test_only_this_sessions_leftovers_end_and_calls_end_with_the_master(here: Here) -> None:
    control = str(ssh.Session("sc3").control_path)
    other = str(ssh.Session("sc30").control_path)
    here.table = {
        10: ["/x/bin/python3", "/x/bin/colab", "ssh", "--proxy-mode", "-s", "sc3", "-i", "k"],
        11: ["/x/bin/colab", "ssh", "--session=sc3", "--proxy-mode"],
        12: ["/usr/bin/ssh", "-o", f"ControlPath={control}", "-o", "ControlMaster=yes", "-f", "-N", "root@colab"],
        13: ["/usr/bin/ssh", "-o", f"ControlPath={control}", "-o", "ControlMaster=no", "root@colab", "sleep 1"],
        14: ["/usr/bin/ssh", "-o", f"ControlPath={control}", "-o", "ControlMaster=no", "root@colab", "stuck"],
        20: ["/x/bin/python3", "/x/bin/colab", "ssh", "--proxy-mode", "-s", "sc30", "-i", "k"],
        21: ["/usr/bin/ssh", "-o", f"ControlPath={other}", "-o", "ControlMaster=yes", "root@colab"],
        22: ["/x/bin/python3", "/x/bin/colab", "ssh", "-s", "sc3"],                     # no --proxy-mode
        23: ["grep", "colab ssh --proxy-mode -s sc3"],
        24: ["/x/bin/python3", "/x/bin/colab", "exec", "-s", "sc3", "--proxy-mode"],  # not `colab ssh`
    }
    here.stubborn = {11, 14}
    result = reset.end_local("sc3", here.sleep, here.clock)
    assert here.signalled() == {10, 11, 12, 14}
    assert (13, signal.SIGTERM) not in here.signals  # ended with its master: ssh's 255, so `run` reconnects
    assert [(item["pid"], item["kind"]) for item in result["processes"]] == [
        (10, "proxy"), (11, "proxy"), (12, "master"), (13, "client"), (14, "client")]
    assert result["needed_sigterm"] == [11, 14] and result["needed_sigkill"] == [11, 14] and result["still_alive"] == []
    assert set(here.table) == {20, 21, 22, 23, 24}


@pytest.mark.parametrize(("words", "found"), [
    (["/x/python3", "/x/colab", "ssh", "--proxy-mode", "-s", "sc3"], True),
    (["/x/python3.13t", "/x/colab", "ssh", "--proxy-mode", "-s", "sc3"], True),
    (["/x/pypy3", "/x/colab", "ssh", "--proxy-mode", "-s", "sc3"], True),
    (["/x/python3", "-u", "/x/colab", "ssh", "--proxy-mode", "-s", "sc3"], True),
    (["timeout", "60", "/x/colab", "ssh", "--proxy-mode", "-s", "sc3"], False),
    (["env", "/x/colab", "ssh", "--proxy-mode", "-s", "sc3"], False),
    (["/x/colab", "ssh", "--proxy-mode", "--session", "sc3"], True),
    (["/x/colab", "ssh", "--proxy-mode", "-ssc3"], True),
    (["/x/colab", "ssh", "--proxy-mode", "-s", "sc3x"], False),
    (["/x/colab", "ssh", "--proxy-mode", "-ssc3x"], False),
    (["/x/colab", "ssh", "--proxy-mode", "-i", "sc3"], False),
    (["/x/colab-other", "ssh", "--proxy-mode", "-s", "sc3"], False),
    (["sh", "-c", "/x/colab", "ssh", "--proxy-mode", "-s", "sc3"], False),
    ([], False),
])
def test_proxy_matching_is_exact(words: list[str], found: bool) -> None:
    assert reset.is_proxy(words, "sc3") is found


def test_signalling_a_process_of_another_user_is_reported_not_raised(monkeypatch: pytest.MonkeyPatch) -> None:
    spec = importlib.util.find_spec("schu_colab.localprocs")
    assert spec is not None and spec.loader is not None
    fresh = importlib.util.module_from_spec(spec)  # the real signal_process (conftest replaces the module's one)
    spec.loader.exec_module(fresh)

    def refused(pid: int, number: int) -> None:
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr("os.kill", refused)
    assert fresh.signal_process(1, signal.SIGTERM) is False


# -- the VM side --------------------------------------------------------------------------------------

def test_the_payload_goes_through_colab_exec_with_a_deadline(here: Here) -> None:
    before = time.time()
    result = reset.end_on_vm("sc3")
    args = here.execs[0]
    assert args[:4] == ["/usr/bin/colab", "exec", "-s", "sc3"]
    assert args[args.index("--timeout") + 1] == str(reset.VM_IDLE_SECONDS)
    assert not Path(args[args.index("-f") + 1]).exists()  # the script file is temporary
    payload = here.scripts[0]
    assert payload.startswith("exec(") and payload.count("\n") == 1  # one statement: nothing bound in the notebook
    deadline = float(payload.split("'DEADLINE': ")[1].split(",")[0])
    assert before + reset.VM_SECONDS - reset.DEADLINE_SLACK <= deadline <= time.time() + reset.VM_SECONDS
    assert result["ok"] and result["tries"] == 1 and len(result["foreground"]) == 2
    assert abs(result["clock_offset_seconds"]) < 5


def test_the_payload_waits_for_the_colab_exec_lock_and_gives_up_when_it_stays_taken(
        here: Here, monkeypatch: pytest.MonkeyPatch) -> None:
    held: list[bool] = []
    real = here.run_command

    def colab(args: list[str], timeout_seconds: float) -> CommandResult:
        with pytest.raises(SchuColabError):  # the reset holds the session's colab exec lock during its call
            with kernel.session_lock("sc3", wait=0):
                pass
        held.append(True)
        return real(args, timeout_seconds)

    monkeypatch.setattr(kernel, "run_command", colab)
    assert reset.end_on_vm("sc3")["ok"] and held == [True]
    monkeypatch.setattr(reset, "LOCK_SECONDS", 0.0)
    path = kernel.lock_file("sc3")
    with path.open("a", encoding="utf-8") as holder:  # flock locks per open file: like another process
        fcntl.flock(holder, fcntl.LOCK_EX)
        result = reset.end_on_vm("sc3")
    assert result["ok"] is False and "has held the colab exec lock of sc3" in result["error"]
    assert held == [True]  # no colab exec while another command held the lock


def test_an_expired_payload_signals_nothing_and_binds_no_name(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_kill(*args: Any) -> None:
        raise AssertionError("the expired script signalled")

    def no_proc(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("the expired script read /proc")

    monkeypatch.setattr("os.kill", no_kill)
    monkeypatch.setattr("os.listdir", no_proc)
    notebook: dict[str, Any] = {}
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        exec(compile(reset.vm_payload(time.time() - 1), "cell", "exec"), notebook)
    assert set(notebook) == {"__builtins__"}
    found = reset.parse_vm_output(out.getvalue())
    assert found is not None and found["expired"] is True


def test_the_vm_script_without_run_does_nothing() -> None:
    with pytest.raises(NameError):
        exec(compile(reset.VM_SCRIPT, "vm-script", "exec"), {"__name__": "__main__"})


def test_a_payload_that_ran_after_its_deadline_is_reported(here: Here) -> None:
    here.exec_results = [CommandResult(0, reset.MARK + ' {"expired": true, "vm_time": 1.0}')]
    result = reset.end_on_vm("sc3")
    assert not result["ok"] and "ran after its deadline and ended nothing" in result["error"]


@pytest.mark.parametrize(("output", "connections"), [
    ("noise\n" + vm_line(0, 0) + "\n", 0),
    ("Starting the kernel client\n" + vm_line(2, 1), 2),
    ("│ " + vm_line(1, 0) + " │", 1),
    (vm_line(1, 0) + f"\n{reset.MARK} {{truncated", 1),
])
def test_vm_results_are_read_from_the_last_good_mark_line(output: str, connections: int) -> None:
    found = reset.parse_vm_output(output)
    assert found is not None and len(found["connections"]) == connections


@pytest.mark.parametrize("output", [
    "", "no result", f"{reset.MARK} not json", f"{reset.MARK} []",
    f"{reset.MARK} " + json.dumps({"vm_time": 1, "listeners": [1]}),
    f"{reset.MARK} " + json.dumps({"listeners": [], "connections": [], "foreground": [], "needed_sigkill": [],
                                    "still_alive": []}),
    f"{reset.MARK} " + json.dumps({"vm_time": 1, "listeners": [], "connections": [{"pid": "x"}], "foreground": [],
                                    "needed_sigkill": [], "still_alive": []}),
])
def test_malformed_vm_output_gives_no_result(output: str) -> None:
    assert reset.parse_vm_output(output) is None


def test_a_failed_or_hung_exec_is_tried_again_then_reported(here: Here) -> None:
    here.exec_results = [CommandResult(124, "Starting the kernel client\n(timed out after 60 s)"),
                         CommandResult(1, "Traceback\nRuntimeError: Connection was lost.")]
    result = reset.end_on_vm("sc3")
    assert len(here.execs) == reset.VM_TRIES and here.scripts[0] != here.scripts[1]  # each try has its own deadline
    assert not result["ok"] and result["tries"] == 2
    assert "gave no result within 60 s (the kernel may be busy running a cell" in result["error"]
    assert result["error"].endswith("`colab exec` exited 1: RuntimeError: Connection was lost.")


def test_a_second_exec_that_answers_is_used(here: Here) -> None:
    here.exec_results = [CommandResult(124, ""), CommandResult(0, vm_line(1, 0))]
    result = reset.end_on_vm("sc3")
    assert result["ok"] and result["tries"] == 2


def test_the_vm_script_ends_the_colab_sshds_connections_and_their_commands_only() -> None:
    names = vm_names()

    def row(ppid: int, sid: int, exe: str) -> dict[str, Any]:
        return {"ppid": ppid, "sid": sid, "exe": exe, "cmd": exe, "age": 1}

    procs = {
        1: row(0, 1, "docker-init"), 132: row(1, 1, "bash"), 133: row(132, 1, "sshd"),      # the listener on :2222
        500: row(133, 500, "sshd"), 501: row(500, 501, "bash"), 502: row(501, 501, "sleep"),  # a connection, a command
        503: row(501, 503, "bash"), 504: row(503, 503, "python3"),                            # setsid: a detached job
        600: row(133, 600, "sshd-session"), 601: row(600, 600, "sshd-session"), 602: row(601, 602, "bash"),
        700: row(1, 700, "bash"), 701: row(700, 700, "python3"),                              # reparented already
        800: row(1, 800, "sshd"), 801: row(800, 801, "sshd"), 802: row(801, 802, "bash"),    # the user's own sshd
        4347: row(1, 4347, "python3"), 900: row(4347, 4347, "python3"),                       # the kernel, this script
    }
    sockets = {133: {"111", "5"}, 800: {"222"}, 500: {"333"}}
    listeners = names["listeners_of"](procs, {"111"}, lambda pid: sockets.get(pid, set()))
    assert listeners == [133]
    assert names["choose"](procs, 900, listeners) == ([500, 600], [501, 502, 602])


def test_the_listening_socket_of_port_2222_on_loopback_is_found() -> None:
    names = vm_names()
    text = ("  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode\n"
            "   0: 0100007F:08AE 00000000:0000 0A 00000000:00000000 00:00000000 00000000     0        0 111 1\n"
            "   1: 00000000:08AE 00000000:0000 0A 00000000:00000000 00:00000000 00000000     0        0 222 1\n"
            "   2: 0100007F:08AE 0100007F:9A3C 01 00000000:00000000 00:00000000 00000000     0        0 333 1\n"
            "   3: 0100007F:0016 00000000:0000 0A 00000000:00000000 00:00000000 00000000     0        0 444 1\n")
    assert names["listening_inodes"](text, 2222) == {"111"}


def test_no_colab_sshd_found_means_nothing_ends_on_the_vm(here: Here) -> None:
    here.refusals = 1
    here.exec_results = [CommandResult(0, reset.MARK + " " + json.dumps({
        "vm_time": time.time(), "listeners": [], "connections": [], "foreground": [], "needed_sigkill": [],
        "still_alive": []}))]
    text = reset.format_reset(_reset(here))
    assert "VM: no sshd listening on 127.0.0.1:2222 found; nothing ended there" in text


# -- opening again ------------------------------------------------------------------------------------

def test_ssh_opens_after_colab_releases_the_connection(here: Here) -> None:
    here.refusals = 4
    result = _reset(here)
    assert result["ok"] and result["opened"] and here.vm.opens == 1
    assert result["open_seconds"] == 3 * reset.RETRY_PAUSE
    assert result["next"] == "schu-colab run sc3 -- true"


def test_ssh_still_refused_after_the_reset_says_what_remains(here: Here) -> None:
    here.refusals = 1000
    result = _reset(here)
    assert not result["ok"] and not result["opened"] and result["reset"]
    assert here.now <= reset.RELEASE_SECONDS + 2 * reset.SIGNAL_WAIT
    assert "Colab still refuses a new SSH connection to sc3 (HTTP 429)" in result["reason"]
    assert "Waiting may clear it" in result["reason"] and "stop the session" in result["reason"]
    assert result["next"] == "schu-colab ssh sc3 --reset   (later; else schu-colab stop sc3, then schu-colab new)"


def test_refusal_is_recognised_by_its_kind_not_its_text(here: Here) -> None:
    error = SchuColabError("HTTP 429 Already-active SSH session", "x")
    assert error.kind == ""
    here.refusals = 1
    session = ssh.Session("sc3", say=lambda line: None)
    session.prepare()
    found = reset.try_open(session)
    assert found is not None and found.kind == ssh.REFUSED and found.next_command == "schu-colab ssh sc3 --reset"


# -- the open lock ------------------------------------------------------------------------------------

def test_the_open_lock_is_held_while_the_reset_runs(here: Here, monkeypatch: pytest.MonkeyPatch) -> None:
    held: list[bool] = []
    real = reset.end_on_vm

    def end_on_vm(name: str) -> dict[str, Any]:
        with ssh.Session(name).lock_file.open("a", encoding="utf-8") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                held.append(False)
            except BlockingIOError:
                held.append(True)
        return real(name)

    monkeypatch.setattr(reset, "end_on_vm", end_on_vm)
    here.refusals = 1
    _reset(here)
    assert held == [True]


def test_a_lock_held_too_long_names_its_holder(here: Here) -> None:
    session = ssh.Session("sc3")
    session.prepare()
    said: list[str] = []
    with session.lock_file.open("a", encoding="utf-8") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        with pytest.raises(SchuColabError) as error:
            _reset(here, said=said)
    assert any("waiting for another schu-colab command" in line for line in said)
    assert f"for {reset.LOCK_SECONDS:g} s and still holds its lock" in error.value.message
    assert error.value.next_command.startswith("schu-colab ssh sc3 --reset")
    assert here.execs == [] and here.signals == [] and here.vm.opens == 0


# -- the error that points here, doctor, output ---------------------------------------------------------

def test_the_429_error_and_doctor_name_the_reset(here: Here) -> None:
    here.refusals = 2
    with pytest.raises(SchuColabError) as error:
        ssh.Session("sc3", say=lambda line: None).run("true")
    assert error.value.next_command == "schu-colab ssh sc3 --reset" and error.value.kind == ssh.REFUSED
    check = ssh.check_connection("sc3")
    assert not check.ok and check.fix == "schu-colab ssh sc3 --reset"


FORBIDDEN = ("[colab] Forbidden (HTTP 403): the server refused this request; the runtime-proxy token may lack "
             "permission for this action. (A runtime without SSH enabled returns 404, not 403.)\n")


def test_the_403_error_says_reset_does_not_help_and_names_the_kernel_route(here: Here) -> None:
    here.refusals, here.refusal = 9, FORBIDDEN
    with pytest.raises(SchuColabError) as error:
        ssh.Session("sc3", say=lambda line: None).run("true")
    assert error.value.kind == ssh.REFUSED_403
    assert "HTTP 403" in error.value.message and "`schu-colab ssh sc3 --reset` does not help" in error.value.message
    assert "`run`, `job`, `push`, `pull`, `sync`, `setup` and `replay` reach sc3 without SSH" in error.value.message
    assert "serve, forward, distill, benchmark and the ssh login need SSH" in error.value.message
    assert error.value.next_command == "schu-colab run sc3 --route kernel -- COMMAND..."
    check = ssh.check_connection("sc3")
    assert not check.ok and check.fix == "schu-colab run sc3 --route kernel -- COMMAND..."
    result = _reset(here)  # the reset tries a new connection first; a 403 is not a 429, so nothing ends
    assert not result["ok"] and not result["reset"] and "does not help" in result["reason"]
    assert result["next"] == "schu-colab run sc3 --route kernel -- COMMAND..."
    assert here.execs == [] and here.signals == []


def test_json_and_text_output_report_both_sides_and_the_forwards(here: Here, capsys: pytest.CaptureFixture[str]
                                                                  ) -> None:
    session = ssh.Session("sc3")
    session.socket_dir.mkdir(parents=True, exist_ok=True)
    forwards.write_state(session.forwards_file, [forwards.Forward(8188, 8188), forwards.Forward(9000, 8080, "0.0.0.0")])
    here.table = {10: ["/x/colab", "ssh", "--proxy-mode", "-s", "sc3"]}
    here.refusals = 1
    assert cli.main(["ssh", "sc3", "--reset", "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["ok"] and result["reset"] and result["local"]["processes"][0]["pid"] == 10
    assert result["vm"]["connections"][0]["pid"] == 500
    assert [item["again"] for item in result["forwards_ended"]] == [
        "schu-colab forward sc3 8188", "schu-colab forward sc3 8080 --local 9000 --bind 0.0.0.0"]
    assert result["next"] == "schu-colab forward sc3 8188"

    here.exec_results = [CommandResult(124, "")]
    here.vm.master = True
    assert cli.main(["ssh", "sc3", "--reset", "--force"]) == 0
    text = capsys.readouterr().out
    assert "local computer: master ended" in text
    assert "VM: not reached: `colab exec` gave no result within 60 s (the kernel may be busy" in text
    assert "SSH opens again" in text and text.rstrip().endswith("next: schu-colab run sc3 -- true")


def test_text_lists_what_ended_on_the_vm(here: Here) -> None:
    here.refusals = 1
    text = reset.format_reset(_reset(here))
    assert "local computer: nothing left over" in text
    assert "VM: 1 SSH connection process(es) ended: 500 (sshd: root@notty, 300 s old), 2 command process(es) " \
           "under them" in text


def test_nothing_stuck_prints_its_text(here: Here, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["ssh", "sc3", "--reset"]) == 0
    assert capsys.readouterr().out.startswith("nothing was stuck: a new SSH connection opened, and nothing was ended")


def test_a_failed_reset_exits_1_with_its_next_command(here: Here, capsys: pytest.CaptureFixture[str]) -> None:
    here.refusals = 1000
    assert cli.main(["ssh", "sc3", "--reset"]) == 1
    assert "SSH does not open: Colab still refuses" in capsys.readouterr().out


def test_the_help_states_the_release_wait_and_port() -> None:
    parser = cli.build_parser()
    commands = next(action for action in parser._actions if action.dest == "command")
    description = commands.choices["ssh"].description
    assert f"for up to {reset.RELEASE_SECONDS:g} s" in description
    assert f"127.0.0.1:{reset.SSHD_PORT}" in description
