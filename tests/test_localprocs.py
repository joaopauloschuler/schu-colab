"""The local computer's processes: exact matching of ``colab`` calls for a session and the ending of leftover ones
(the process table and signals are faked, except one read of the real /proc for a child this test starts)."""

from __future__ import annotations

import importlib.util
import signal
import subprocess
import sys

import pytest

from schu_colab import localprocs
from schu_colab.localprocs import LocalProcess

COLAB = "/home/u/x/bin/colab"


@pytest.mark.parametrize(("words", "found"), [
    ([COLAB, "exec", "-s", "sc3", "-f", "cell.py", "--timeout", "60"], True),
    (["/home/u/x/bin/python3", COLAB, "exec", "-s", "sc3", "-f", "c.py"], True),
    ([COLAB, "upload", "--session", "sc3", "a", "b"], True),
    ([COLAB, "download", "--session=sc3", "a", "b"], True),
    ([COLAB, "exec", "-ssc3", "-f", "c.py"], True),
    ([COLAB, "exec", "-s", "sc33", "-f", "c.py"], False),       # another session
    ([COLAB, "exec", "-f", "sc3", "-s", "other"], False),         # the name as another option's value
    ([COLAB, "ssh", "--proxy-mode", "-s", "sc3"], False),         # not a call through the Jupyter server
    ([COLAB, "sessions"], False),
    (["/usr/bin/colabx", "exec", "-s", "sc3"], False),            # not the colab program
    (["vim", "/tmp/colab", "exec", "-s", "sc3"], False),          # an editor of a file called colab
    (["bash", "-c", f"{COLAB} exec -s sc3 -f c.py"], False),      # a shell line that mentions it
    (["timeout", "60", COLAB, "exec", "-s", "sc3"], False),       # the program is timeout
    ([], False),
])
def test_a_session_call_is_matched_on_the_program_the_verb_and_the_session(words: list[str], found: bool) -> None:
    assert localprocs.is_session_call(words, "sc3") is found


class Table:
    """A fake process table and the signals sent to it."""

    def __init__(self, processes: list[LocalProcess]) -> None:
        self.processes = {process.pid: process for process in processes}
        self.stubborn: set[int] = set()
        self.signals: list[tuple[int, int]] = []

    def list_processes(self) -> list[LocalProcess]:
        return list(self.processes.values())

    def signal_process(self, pid: int, number: int) -> bool:
        self.signals.append((pid, number))
        if pid not in self.processes:
            return False
        if number == signal.SIGKILL or (number == signal.SIGTERM and pid not in self.stubborn):
            del self.processes[pid]
        return True

    def process_alive(self, pid: int) -> bool:
        return pid in self.processes


@pytest.fixture
def table(monkeypatch: pytest.MonkeyPatch) -> Table:
    fake = Table([
        LocalProcess(10, [COLAB, "exec", "-s", "sc3", "-f", "cell.py"], 3000.0),      # the 50-minute hung call
        LocalProcess(11, [COLAB, "download", "-s", "sc3", "a", "b"], 2500.0),
        LocalProcess(12, [COLAB, "exec", "-s", "sc3", "-f", "cell.py"], 40.0),       # in use by a running command
        LocalProcess(13, [COLAB, "exec", "-s", "other", "-f", "cell.py"], 9000.0),   # another session
        LocalProcess(14, [COLAB, "ssh", "--proxy-mode", "-s", "sc3"], 9000.0),       # the SSH proxy: not a call
        LocalProcess(15, ["bash", "-c", f"{COLAB} exec -s sc3"], 9000.0),
    ])
    monkeypatch.setattr(localprocs, "list_processes", fake.list_processes)
    monkeypatch.setattr(localprocs, "signal_process", fake.signal_process)
    monkeypatch.setattr(localprocs, "process_alive", fake.process_alive)
    return fake


def test_only_old_calls_of_the_session_are_ended(table: Table) -> None:
    now = [0.0]
    table.stubborn.add(11)

    def sleep(seconds: float) -> None:
        now[0] += seconds

    result = localprocs.end_session_calls("sc3", 2100.0, sleep=sleep, clock=lambda: now[0])
    assert [item["pid"] for item in result["ended"]] == [10, 11]
    assert result["ended"][0] == {"pid": 10, "age_seconds": 3000.0, "args": f"{COLAB} exec -s sc3 -f cell.py"}
    assert result["needed_sigkill"] == [11] and result["still_alive"] == []
    assert {pid for pid, _ in table.signals} == {10, 11}
    assert sorted(table.processes) == [12, 13, 14, 15]


def test_a_pid_reused_before_sigkill_is_left_alone(table: Table) -> None:
    table.stubborn.add(10)
    now = [0.0]

    def sleep(seconds: float) -> None:
        now[0] += seconds
        if now[0] > 1.0 and table.processes[10].args[0] == COLAB:  # the call ends, and its pid goes to a new process
            table.processes[10] = LocalProcess(10, ["python3", "editor.py"], 1.0)

    result = localprocs.end_session_calls("sc3", 2100.0, sleep=sleep, clock=lambda: now[0])
    assert result["needed_sigkill"] == [] and (10, signal.SIGKILL) not in table.signals
    assert result["still_alive"] == [10]


def test_list_processes_reads_pid_args_and_age_from_proc() -> None:
    spec = importlib.util.find_spec("schu_colab.localprocs")
    assert spec is not None and spec.loader is not None
    fresh = importlib.util.module_from_spec(spec)  # the real list_processes (conftest replaces the module's one)
    spec.loader.exec_module(fresh)
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)", "schu-colab-localprocs-test"])
    try:
        found = [process for process in fresh.list_processes() if process.pid == child.pid]
        assert len(found) == 1 and found[0].args[-1] == "schu-colab-localprocs-test"
        assert 0.0 <= found[0].age < 30.0
        assert fresh.process_alive(child.pid)
    finally:
        child.kill()
        child.wait()
    assert not fresh.process_alive(child.pid)
