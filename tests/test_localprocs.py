"""The local computer's processes: exact matching of ``colab`` calls for a session, the rule that spares a call a
lock holder awaits, and the ending of leftover ones (a fake ``/proc`` tree in ``tmp_path``, faked signals)."""

from __future__ import annotations

import os
import signal
from pathlib import Path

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
    (["/usr/bin/python3.13t", COLAB, "exec", "-s", "sc3"], True),  # a free-threaded interpreter
    (["/usr/bin/pypy3", COLAB, "exec", "-s", "sc3"], True),
    (["python3", "-u", COLAB, "exec", "-s", "sc3"], True),          # interpreter options before the script
    (["python3", "-W", "ignore", "-X", "dev", "-uB", COLAB, "exec", "-s", "sc3"], True),
    (["python3", "--", COLAB, "exec", "-s", "sc3"], True),
    (["python3", "-c", "import x", COLAB, "exec", "-s", "sc3"], False),  # -c: no script
    (["python3", "-m", "colab", "exec", "-s", "sc3"], False),
    (["python3", "-u"], False),
    (["env", "python3", COLAB, "exec", "-s", "sc3"], False),
    (["sudo", COLAB + "x", "exec", "-s", "sc3"], False),
    (["sh", COLAB, "exec", "-s", "sc3"], False),
    (["nano", COLAB, "exec", "-s", "sc3"], False),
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
    monkeypatch.setattr(localprocs, "lock_holder_pids", lambda path: [])
    return fake


LOCK = Path("/nonexistent/sc3.lock")


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def sleep(self, seconds: float) -> None:
        self.now += seconds

    def clock(self) -> float:
        return self.now


def test_only_old_calls_of_the_session_are_ended(table: Table) -> None:
    time = Clock()
    table.stubborn.add(11)
    result = localprocs.end_session_calls("sc3", 2100.0, LOCK, sleep=time.sleep, clock=time.clock)
    assert [item["pid"] for item in result["ended"]] == [10, 11]
    assert result["ended"][0] == {"pid": 10, "age_seconds": 3000.0, "args": f"{COLAB} exec -s sc3 -f cell.py"}
    assert result["needed_sigkill"] == [11] and result["still_alive"] == []
    assert {pid for pid, _ in table.signals} == {10, 11}
    assert sorted(table.processes) == [12, 13, 14, 15]


def test_a_pid_reused_before_sigkill_is_left_alone(table: Table) -> None:
    table.stubborn.add(10)
    time = Clock()

    def sleep(seconds: float) -> None:
        time.sleep(seconds)
        if time.now > 1.0 and table.processes[10].args[0] == COLAB:  # the call ends, and its pid goes to a new process
            table.processes[10] = LocalProcess(10, ["python3", "editor.py"], 1.0)

    result = localprocs.end_session_calls("sc3", 2100.0, LOCK, sleep=sleep, clock=time.clock)
    assert result["needed_sigkill"] == [] and (10, signal.SIGKILL) not in table.signals
    assert result["still_alive"] == [10]


def test_after_sigkill_the_calls_get_a_bounded_wait_to_go(table: Table, monkeypatch: pytest.MonkeyPatch) -> None:
    table.stubborn.add(10)
    time = Clock()
    gone_at: dict[int, float] = {}
    real_signal = table.signal_process

    def signal_process(pid: int, number: int) -> bool:
        if number == signal.SIGKILL:  # the kernel takes a moment to end a killed process
            gone_at[pid] = time.now + 1.0
            table.signals.append((pid, number))
            return True
        return real_signal(pid, number)

    def alive(pid: int) -> bool:
        if pid in gone_at and time.now >= gone_at[pid]:
            table.processes.pop(pid, None)
        return pid in table.processes

    monkeypatch.setattr(localprocs, "signal_process", signal_process)
    monkeypatch.setattr(localprocs, "process_alive", alive)
    result = localprocs.end_session_calls("sc3", 2100.0, LOCK, sleep=time.sleep, clock=time.clock)
    assert result["needed_sigkill"] == [10] and result["still_alive"] == []
    assert localprocs.SIGNAL_WAIT + 1.0 <= time.now <= localprocs.SIGNAL_WAIT + localprocs.KILL_WAIT + 0.5


def test_a_call_that_descends_from_the_lock_holder_is_in_use_whatever_its_age(table: Table,
                                                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    table.processes[700] = LocalProcess(700, ["python3", "/v/bin/schu-colab", "pull", "sc3", "x"], 3100.0, 1)
    table.processes[10] = LocalProcess(10, [COLAB, "exec", "-s", "sc3", "-f", "cell.py"], 3000.0, 700)
    table.processes[11] = LocalProcess(11, [COLAB, "download", "-s", "sc3", "a", "b"], 2500.0, 1)  # parent gone
    monkeypatch.setattr(localprocs, "lock_holder_pids", lambda path: [700])
    calls = localprocs.classify_session_calls("sc3", 2100.0, LOCK)
    assert [process.pid for process in calls.leftovers] == [11]
    assert sorted(process.pid for process in calls.in_use) == [10, 12] and calls.holders == [700]
    monkeypatch.setattr(localprocs, "lock_holder_pids", lambda path: None)
    calls = localprocs.classify_session_calls("sc3", 2100.0, LOCK)
    assert calls.leftovers == [] and calls.holders is None and len(calls.in_use) == 3


def test_descends_from_stops_at_a_loop_and_at_pid_1() -> None:
    table = {2: LocalProcess(2, ["a"], 1.0, 3), 3: LocalProcess(3, ["b"], 1.0, 2)}
    assert not localprocs.descends_from(LocalProcess(9, ["c"], 1.0, 2), {7}, table)
    assert not localprocs.descends_from(LocalProcess(9, ["c"], 1.0, 1), {1}, table)
    assert localprocs.descends_from(LocalProcess(9, ["c"], 1.0, 2), {3}, table)


def _fake_process(proc: Path, pid: int, words: list[bytes], ppid: int, started_ticks: int) -> None:
    folder = proc / str(pid)
    folder.mkdir(parents=True)
    (folder / "cmdline").write_bytes(b"\0".join(words) + b"\0")
    fields = ["S", str(ppid)] + ["0"] * 17 + [str(started_ticks)] + ["0"] * 10
    (folder / "stat").write_bytes(f"{pid} (n) a) {' '.join(fields)}\n".encode())


def test_list_processes_reads_pid_args_ppid_and_age_from_proc() -> None:
    proc = localprocs.PROC
    proc.mkdir()
    ticks = os.sysconf("SC_CLK_TCK")
    (proc / "uptime").write_text("1000.00 500.00\n", encoding="utf-8")
    _fake_process(proc, 4321, [COLAB.encode(), b"exec", b"-s", b"sc3"], 700, 400 * ticks)
    _fake_process(proc, 4322, [b"broken"], 700, 0)
    (proc / "4322" / "stat").write_bytes(b"4322 (x) S")  # too short: skipped
    (proc / "self").mkdir()
    (proc / "locks").write_text("", encoding="utf-8")
    assert localprocs.list_processes() == [LocalProcess(4321, [COLAB, "exec", "-s", "sc3"], 600.0, 700)]
    assert localprocs.process_alive(4321) and not localprocs.process_alive(99)
    assert localprocs.command_line(4321) == f"{COLAB} exec -s sc3" and localprocs.command_line(99) == ""
    (proc / "4321" / "stat").write_bytes(b"4321 (colab) Z 700\n")
    assert not localprocs.process_alive(4321)


def test_lock_holders_match_the_device_and_the_inode(tmp_path: Path) -> None:
    proc = localprocs.PROC
    proc.mkdir()
    lock = tmp_path / "sc3.lock"
    lock.write_text("", encoding="utf-8")
    status = lock.stat()
    major, minor, inode = os.major(status.st_dev), os.minor(status.st_dev), status.st_ino
    assert localprocs.lock_holder_pids(lock) is None  # no /proc/locks
    (proc / "locks").write_text(
        f"1: FLOCK  ADVISORY  WRITE 700 {major:02x}:{minor:02x}:{inode} 0 EOF\n"
        f"1: -> FLOCK  ADVISORY  WRITE 701 {major:02x}:{minor:02x}:{inode} 0 EOF\n"   # a waiter, not a holder
        f"2: FLOCK  ADVISORY  WRITE 702 {major + 1:02x}:{minor:02x}:{inode} 0 EOF\n"  # the same inode, other disk
        f"3: POSIX  ADVISORY  READ 703 {major:02x}:{minor:02x}:{inode + 1} 0 EOF\n"
        "4: garbage\n", encoding="utf-8")
    assert localprocs.lock_holder_pids(lock) == [700]
    assert localprocs.lock_holder_pids(tmp_path / "missing.lock") == []
