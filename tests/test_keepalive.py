"""Keepalive: rounds (gone, skip-recent, one checked ``colab exec``), the loop's end, start/stop/status and ``stop NAME`` (colab faked)."""

from __future__ import annotations

import fcntl
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from schu_colab import cli, kernel, keepalive, ledger, sessions
from schu_colab.errors import SchuColabError
from schu_colab.process import CommandResult

LTX = "[ltx] gpu-l4-s-ass1a1-2kplqnxw0eyqp | Hardware: L4 | Shape: Standard | Variant: GPU"
EMPTY = "[colab] No active sessions found on server."


class FakeColab:
    """``colab sessions`` answers from ``listed``; ``colab exec`` runs the sent script's ``print`` (or ``exec_output``)."""

    def __init__(self, listed: list[str]) -> None:
        self.listed = listed
        self.exec_output: str | None = None
        self.calls: list[list[str]] = []

    def __call__(self, args: list[str], timeout_seconds: float) -> CommandResult:
        self.calls.append(args)
        if args[1] == "sessions":
            return CommandResult(0, "\n".join(self.listed) if self.listed else EMPTY)
        if args[1] == "exec":
            if self.exec_output is not None:
                return CommandResult(1, self.exec_output)
            match = re.fullmatch(r"print\('(.+)', (\d+) \+ 1\)\n", Path(args[args.index("-f") + 1]).read_text(encoding="utf-8"))
            assert match, "unexpected keepalive script"
            return CommandResult(0, f"[colab] Starting the kernel client\n{match[1]} {int(match[2]) + 1}\n")
        if args[1] == "stop":
            self.listed = []
            return CommandResult(0, "Session terminated.")
        raise AssertionError(f"unexpected colab call {args}")

    def verbs(self) -> list[str]:
        return [call[1] for call in self.calls]


class Clock:
    def __init__(self) -> None:
        self.now = 1_000_000.0
        self.slept: list[float] = []

    def wall(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> FakeColab:
    colab = FakeColab([LTX])
    monkeypatch.setattr(sessions, "run_command", colab)
    monkeypatch.setattr(kernel, "run_command", colab)
    monkeypatch.setattr(sessions, "find_program", lambda name: "/usr/bin/colab")
    monkeypatch.setattr("schu_colab.ssh.end_master", lambda name: False)
    return colab


def _loop(clock: Clock, lines: list[str], every: float = 420.0, hours: float = 1.0) -> keepalive.Keepalive:
    return keepalive.Keepalive("ltx", every, hours, wall=clock.wall, sleep=clock.sleep, rand=lambda: 41, out=lines.append)


def test_durations() -> None:
    assert [keepalive.parse_duration(text) for text in ("30s", "7m", "1h", "2", "1.5m")] == [30, 420, 3600, 120, 90]
    with pytest.raises(SchuColabError):
        keepalive.parse_duration("soon")


def test_an_idle_round_sends_one_checked_exec(fake: FakeColab) -> None:
    clock, lines = Clock(), []
    assert _loop(clock, lines).round() == "ok rtt=0.0s"
    exec_call = fake.calls[-1]
    assert exec_call[:6] == ["/usr/bin/colab", "exec", "-s", "ltx", "--timeout", "30"] and exec_call[6] == "-f"
    assert fake.verbs() == ["sessions", "exec"]


def test_a_wrong_or_missing_answer_is_reported(fake: FakeColab) -> None:
    clock, lines = Clock(), []
    fake.exec_output = "schu-colab-keepalive 7\n"
    assert _loop(clock, lines).round() == "wrong-answer"
    fake.exec_output = "[colab] Starting the kernel client\n(timed out after 60 s)"
    assert _loop(clock, lines).round() == "no-answer: exit 1, (timed out after 60 s)"


def test_a_recent_colab_exec_by_someone_else_skips(fake: FakeColab) -> None:
    clock, lines = Clock(), []
    history = keepalive.HISTORY_DIR / "ltx.jsonl"
    history.parent.mkdir(parents=True)
    history.write_text("{}\n", encoding="utf-8")
    os.utime(history, (clock.now - 100, clock.now - 100))
    loop = _loop(clock, lines)
    assert loop.round() == "skip-recent (100s ago)"
    assert "exec" not in fake.verbs()
    os.utime(history, (clock.now - 500, clock.now - 500))
    assert loop.round().startswith("ok")


def test_its_own_exec_does_not_skip_the_next_round(fake: FakeColab, monkeypatch: pytest.MonkeyPatch) -> None:
    clock, lines = Clock(), []
    loop = _loop(clock, lines, hours=0.25)
    history = keepalive.HISTORY_DIR / "ltx.jsonl"
    history.parent.mkdir(parents=True)

    def colab_writes_history(args: list[str], timeout_seconds: float) -> CommandResult:
        result = fake(args, timeout_seconds)
        if args[1] == "exec":
            history.write_text("{}\n", encoding="utf-8")
            os.utime(history, (clock.now, clock.now))
        return result

    monkeypatch.setattr(kernel, "run_command", colab_writes_history)
    assert loop.run() == "stop after 0.25 h"
    assert fake.verbs().count("exec") == 3          # rounds at 0, 420 and 840 s of a 900 s run
    assert clock.slept == [420.0, 420.0]
    log = keepalive.log_file("ltx").read_text(encoding="utf-8").splitlines()
    assert log == lines and log[0].endswith(f"ltx start: every 420 s for 0.25 h (pid {os.getpid()})")
    assert [line.split(" ", 3)[3] for line in log[1:]] == ["ok rtt=0.0s"] * 3 + ["stop after 0.25 h"]


def test_a_gone_session_ends_the_loop_without_any_exec(fake: FakeColab) -> None:
    fake.listed = []
    clock, lines = Clock(), []
    assert _loop(clock, lines).run() == "gone"
    assert fake.verbs() == ["sessions"] and clock.slept == []


def test_a_session_listed_without_its_name_does_not_end_the_loop_and_gets_no_ping(fake: FakeColab) -> None:
    ledger.record_new("ltx", "L4", "Standard", "gpu-l4-s-ass1a1-2kplqnxw0eyqp")
    fake.listed = [LTX.replace("[ltx]", "[?]")]
    clock, lines = Clock(), []
    loop = _loop(clock, lines, every=600.0, hours=0.5)
    assert loop.run() == "stop after 0.5 h"
    unnamed = [line for line in lines if " skip-unnamed (" in line]
    assert len(unnamed) == 3 and "as [?]" in unnamed[0] and "answers 'not found'" in unnamed[0]
    assert "Colab may end the session as idle" in unnamed[0]
    assert "Colab may end the session as idle" in keepalive.SKIP_REASONS[keepalive.SKIP_UNNAMED]
    assert "exec" not in fake.verbs()
    fake.listed = []
    assert _loop(Clock(), []).round() == "gone"


def test_sigterm_ends_the_loop_and_restores_the_handler(fake: FakeColab) -> None:
    clock, lines = Clock(), []
    loop = _loop(clock, lines)
    loop.sleep = lambda seconds: os.kill(os.getpid(), signal.SIGTERM)
    before = signal.getsignal(signal.SIGTERM)
    assert loop.run() == "stop (SIGTERM)"
    assert signal.getsignal(signal.SIGTERM) is before
    assert lines[-1].endswith("ltx stop (SIGTERM)")


def _started(child: subprocess.Popen, words: list[str]) -> subprocess.Popen:
    """``child`` once its ``/proc/PID/cmdline`` holds ``words`` (``Popen`` returns before the kernel fills it)."""
    expected = "\0".join(words).encode("utf-8")
    cmdline = Path(f"/proc/{child.pid}/cmdline")
    deadline = time.monotonic() + 5
    while expected not in cmdline.read_bytes():
        if time.monotonic() > deadline:
            child.kill()
            child.wait()
            raise AssertionError(f"process {child.pid} has no command line with {words} after 5 s")
        time.sleep(0.01)
    return child


def _sleeper(name: str) -> subprocess.Popen:
    """A harmless local process whose command line looks like ``schu-colab keepalive NAME --foreground``."""
    words = ["keepalive", name, "--foreground"]
    return _started(subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", *words]), words)


def test_start_runs_a_detached_process_and_reports_the_rate(fake: FakeColab, monkeypatch: pytest.MonkeyPatch) -> None:
    started: list[list[str]] = []
    children: list[subprocess.Popen] = []

    def start_detached(args: list[str], stderr_log: Path) -> int:
        started.append(args)
        children.append(_sleeper("ltx"))
        return children[-1].pid

    monkeypatch.setattr(keepalive, "start_detached", start_detached)
    try:
        result = keepalive.start_keepalive("ltx", every=300, hours=2, sleep=lambda seconds: None)
        assert started == [[sys.executable, "-m", "schu_colab", "keepalive", "ltx", "--foreground",
                            "--every", "300s", "--hours", "2"]]
        assert result["started"] is True and result["keepalive"]["running"] is True
        assert result["units_per_hour"] == 2.73 and result["max_units"] == 5.46
        again = keepalive.start_keepalive("ltx", every=300, hours=2, sleep=lambda seconds: None)
        assert again["started"] is False and len(started) == 1
        with pytest.raises(SchuColabError, match="already runs") as error:
            keepalive.start_keepalive("ltx", every=60, hours=2, sleep=lambda seconds: None)
        assert error.value.next_command == "schu-colab keepalive ltx --stop"
        assert [session["keepalive"] for session in sessions.with_hours(sessions.list_sessions())] == [True]
        assert keepalive.stop_keepalive("ltx") is True
        children[0].wait(timeout=10)
        assert keepalive.keepalive_status("ltx").running is False
        assert keepalive.stop_keepalive("ltx") is False
    finally:
        for child in children:
            child.kill()
            child.wait()


def test_start_refuses_a_session_colab_does_not_list(fake: FakeColab, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(keepalive, "start_detached", lambda args, log: pytest.fail("started a keepalive"))
    with pytest.raises(SchuColabError, match="no session named 'sc9'"):
        keepalive.start_keepalive("sc9")
    assert "exec" not in fake.verbs()


def test_a_process_that_ends_at_once_is_an_error(fake: FakeColab, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(keepalive, "start_detached", lambda args, log: 2 ** 22 + 1)  # above Linux's default pid_max
    with pytest.raises(SchuColabError, match="ended at once") as error:
        keepalive.start_keepalive("ltx", sleep=lambda seconds: None)
    assert error.value.next_command == "schu-colab keepalive ltx --foreground"


def test_a_reused_pid_is_never_signalled(monkeypatch: pytest.MonkeyPatch) -> None:
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        keepalive._write_state("ltx", other.pid, 420, 8, 0)
        assert keepalive.keepalive_status("ltx").running is False
        assert keepalive.stop_keepalive("ltx") is False
        assert other.poll() is None
    finally:
        other.kill()
        other.wait()


def test_stop_session_ends_its_keepalive_first(fake: FakeColab) -> None:
    child = _sleeper("ltx")
    try:
        keepalive._write_state("ltx", child.pid, 420, 8, 0)
        result = sessions.stop_session("ltx")
        assert result["keepalive_stopped"] is True
        assert child.wait(timeout=10) == -signal.SIGTERM
        assert fake.verbs() == ["sessions", "stop", "sessions"]
    finally:
        child.kill()
        child.wait()


def test_cli_status_stop_and_errors(fake: FakeColab, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["keepalive", "ltx", "--status", "--json"]) == 0
    document = json.loads(capsys.readouterr().out)
    assert document["keepalive"]["running"] is False and document["action"] == "status"
    assert cli.main(["keepalive", "ltx", "--stop"]) == 0
    assert capsys.readouterr().out == "keepalive for ltx was not running\n"
    assert cli.main(["keepalive", "ltx", "--every", "10s", "--json"]) == 2
    document = json.loads(capsys.readouterr().out)
    assert document["ok"] is False and document["next"] == "schu-colab keepalive NAME --every 7m"
    assert cli.main(["keepalive", "ltx", "--stop", "--status"]) == 2
    assert "next:" in capsys.readouterr().err


def test_cli_foreground_runs_the_loop_here(fake: FakeColab, capsys: pytest.CaptureFixture[str]) -> None:
    fake.listed = []
    assert cli.main(["keepalive", "ltx", "--foreground", "--json"]) == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out)["last"] == "gone"
    assert captured.err.splitlines()[1].endswith("ltx gone")


QUESTION = "[?] m-s-unknown | Hardware: CPU | Shape: Standard | Variant: DEFAULT"


def test_list_and_status_survive_a_session_named_question_mark(fake: FakeColab, capsys: pytest.CaptureFixture[str]) -> None:
    fake.listed = [LTX, QUESTION]
    assert cli.main(["list", "--json"]) == 0
    listed = json.loads(capsys.readouterr().out)["sessions"]
    assert [(session["name"], session["keepalive"]) for session in listed] == [("ltx", False), ("?", False)]
    assert cli.main(["status", "ltx"]) == 0


@pytest.mark.parametrize("state", [
    "{not json", "[]", '{"session": "ltx"}', '{"session": "ltx", "pid": "12", "every_seconds": 420, "hours": 8, "started": 0}',
    '{"session": "ltx", "pid": 12, "every_seconds": null, "hours": 8, "started": 0}',
    '{"session": "ltx", "pid": 12, "every_seconds": 420, "hours": "x", "started": 0}',
    '{"session": "ltx", "pid": 12, "every_seconds": 420, "hours": Infinity, "started": 0}',
    '{"session": "ltx", "pid": -1, "every_seconds": 420, "hours": 8, "started": 0}',
    '{"session": "ltx", "pid": true, "every_seconds": 420, "hours": 8, "started": 0}',
])
def test_a_malformed_state_file_never_blocks_stop(fake: FakeColab, state: str) -> None:
    path = keepalive.state_file("ltx")
    path.parent.mkdir(parents=True)
    path.write_text(state, encoding="utf-8")
    assert keepalive.keepalive_status("ltx").running is False
    assert keepalive.stop_keepalive("ltx") is False
    result = sessions.stop_session("ltx")
    assert result["keepalive_stopped"] is False and fake.verbs() == ["sessions", "stop", "sessions"]


def test_a_process_that_ends_between_check_and_kill_is_not_an_error(fake: FakeColab, monkeypatch: pytest.MonkeyPatch) -> None:
    keepalive._write_state("ltx", 4321, 420, 8, 0)
    monkeypatch.setattr(keepalive, "process_is_keepalive", lambda pid, name: True)

    def gone(pid: int, number: int) -> None:
        raise ProcessLookupError(pid)

    monkeypatch.setattr(keepalive.os, "kill", gone)
    assert keepalive.stop_keepalive("ltx") is True
    assert sessions.stop_session("ltx")["keepalive_stopped"] is True


def test_a_kill_refused_by_the_system_still_stops_the_session(fake: FakeColab, monkeypatch: pytest.MonkeyPatch,
                                                              capsys: pytest.CaptureFixture[str]) -> None:
    keepalive._write_state("ltx", 4321, 420, 8, 0)
    monkeypatch.setattr(keepalive, "process_is_keepalive", lambda pid, name: True)

    def refused(pid: int, number: int) -> None:
        raise PermissionError(pid)

    monkeypatch.setattr(keepalive.os, "kill", refused)
    assert sessions.stop_session("ltx")["keepalive_stopped"] is False
    assert "stop" in fake.verbs() and "could not end the keepalive of ltx" in capsys.readouterr().err


def test_stop_ends_the_keepalive_when_colab_no_longer_lists_the_session(fake: FakeColab) -> None:
    fake.listed = []
    child = _sleeper("ltx")
    try:
        keepalive._write_state("ltx", child.pid, 420, 8, 0)
        with pytest.raises(SchuColabError, match="no session named 'ltx'"):
            sessions.stop_session("ltx")
        assert child.wait(timeout=10) == -signal.SIGTERM
        assert "stop" not in fake.verbs()
    finally:
        child.kill()
        child.wait()


def test_a_failing_colab_stop_still_ends_the_keepalive(fake: FakeColab, monkeypatch: pytest.MonkeyPatch) -> None:
    child = _sleeper("ltx")
    original = fake.__call__

    def stuck(args: list[str], timeout_seconds: float) -> CommandResult:
        if args[1] == "stop":
            return CommandResult(1, "Error: 500 Internal Server Error")
        return original(args, timeout_seconds)

    monkeypatch.setattr(sessions, "run_command", stuck)
    try:
        keepalive._write_state("ltx", child.pid, 420, 8, 0)
        with pytest.raises(SchuColabError, match="still listed after `colab stop`: Error: 500"):
            sessions.stop_session("ltx")
        assert child.wait(timeout=10) == -signal.SIGTERM
    finally:
        child.kill()
        child.wait()


def test_the_name_must_follow_the_keepalive_word() -> None:
    words = ["keepalive", "ltx", "--foreground", "--hours", "8"]
    child = _started(subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", *words]), words)
    try:
        assert keepalive.process_is_keepalive(child.pid, "ltx") is True
        assert keepalive.process_is_keepalive(child.pid, "8") is False
        assert keepalive.process_is_keepalive(child.pid, "--foreground") is False
    finally:
        child.kill()
        child.wait()


@pytest.mark.parametrize("words", [["--hours", "inf"], ["--hours", "nan"], ["--hours", "0"], ["--every", "20s"]])
def test_settings_must_be_finite_and_in_range(fake: FakeColab, capsys: pytest.CaptureFixture[str], words: list[str]) -> None:
    assert cli.main(["keepalive", "ltx", *words, "--json"]) == 2
    assert json.loads(capsys.readouterr().out)["ok"] is False


def test_settings_reach_the_child_exactly(fake: FakeColab, monkeypatch: pytest.MonkeyPatch) -> None:
    started: list[list[str]] = []
    children: list[subprocess.Popen] = []

    def start_detached(args: list[str], stderr_log: Path) -> int:
        started.append(args)
        children.append(_sleeper("ltx"))
        return children[-1].pid

    monkeypatch.setattr(keepalive, "start_detached", start_detached)
    try:
        every, hours = 420.1234567, 1.0000001
        keepalive.start_keepalive("ltx", every, hours, sleep=lambda seconds: None)
        assert keepalive.parse_duration(started[0][started[0].index("--every") + 1]) == every
        assert float(started[0][started[0].index("--hours") + 1]) == hours
        assert keepalive.start_keepalive("ltx", every, hours, sleep=lambda seconds: None)["started"] is False
        assert keepalive.parse_duration("1e+16s") == 1e16
    finally:
        for child in children:
            child.kill()
            child.wait()


def test_the_test_guard_refuses_a_real_keepalive_child(tmp_path: Path) -> None:
    with pytest.raises(AssertionError, match="real keepalive process"):
        keepalive.start_detached([sys.executable, "-m", "schu_colab", "keepalive", "ltx", "--foreground"],
                                 tmp_path / "log")


def test_an_overrunning_round_skips_the_missed_slots(fake: FakeColab, monkeypatch: pytest.MonkeyPatch) -> None:
    clock, lines = Clock(), []
    loop = _loop(clock, lines, every=60, hours=0.1)   # 360 s
    original = fake.__call__

    def slow_first_exec(args: list[str], timeout_seconds: float) -> CommandResult:
        if args[1] == "exec" and "exec" not in fake.verbs():
            clock.now += 150                         # the first exec runs past two slots
        return original(args, timeout_seconds)

    monkeypatch.setattr(kernel, "run_command", slow_first_exec)
    loop.run()
    assert clock.slept == [30.0, 60.0, 60.0]         # rounds at 0 (ends 150), 180, 240, 300
    assert fake.verbs().count("exec") == 4


def test_a_failed_sessions_call_is_logged_and_the_loop_goes_on(fake: FakeColab, monkeypatch: pytest.MonkeyPatch) -> None:
    clock, lines = Clock(), []
    answers = iter([CommandResult(1, "Error: 503 Service Unavailable")])
    original = fake.__call__

    def flaky(args: list[str], timeout_seconds: float) -> CommandResult:
        if args[1] == "sessions":
            failed = next(answers, None)
            if failed is not None:
                return failed
        return original(args, timeout_seconds)

    monkeypatch.setattr(sessions, "run_command", flaky)
    assert _loop(clock, lines, hours=0.2).run() == "stop after 0.2 h"
    results = [line.split(" ", 3)[3] for line in lines[1:]]
    assert results[0].startswith("sessions-failed: `colab sessions` failed: Error: 503")
    assert results[1] == "ok rtt=0.0s"


def test_status_text_shows_the_last_log_line_of_a_running_keepalive() -> None:
    status = {"session": "ltx", "running": True, "pid": 7, "every_seconds": 420.0, "ends": None, "log": "/k.log",
              "last": "2026-11-30 08:05:07 ltx ok rtt=4.1s", "rounds": {}, "last_skip": "", "held": ""}
    text = keepalive._render({"action": "status", "keepalive": status})
    assert text.splitlines()[-1] == "last: 2026-11-30 08:05:07 ltx ok rtt=4.1s"
    assert "last:" not in keepalive._render({"action": "status", "keepalive": {**status, "last": ""}})


def test_a_busy_lock_skips_the_ping_and_names_the_holder(fake: FakeColab) -> None:
    clock, lines = Clock(), []
    path = kernel.lock_file("ltx")
    path.parent.mkdir(parents=True)
    with path.open("a", encoding="utf-8") as holder:  # flock locks per open file: like another process
        fcntl.flock(holder, fcntl.LOCK_EX)
        holder.write("4242 schu-colab run ltx --route kernel -- make\n")
        holder.flush()
        result = _loop(clock, lines).round()
    assert result == "skip-busy (the colab exec lock is held, pid 4242: schu-colab run ltx --route kernel -- make)"
    assert fake.verbs() == ["sessions"]
    assert _loop(clock, lines).round() == "ok rtt=0.0s"  # released: the next round pings


def test_the_ping_holds_the_lock_and_releases_it(fake: FakeColab, monkeypatch: pytest.MonkeyPatch) -> None:
    clock, lines = Clock(), []
    held: list[bool] = []

    def colab(args: list[str], timeout_seconds: float) -> CommandResult:
        if args[1] == "exec":
            with pytest.raises(SchuColabError) as busy:
                with kernel.session_lock("ltx", wait=0):
                    pass
            held.append(busy.value.kind == kernel.BUSY)
        return fake(args, timeout_seconds)

    monkeypatch.setattr(kernel, "run_command", colab)
    assert _loop(clock, lines).round() == "ok rtt=0.0s"
    assert held == [True]
    with kernel.session_lock("ltx", wait=0):
        pass


def test_a_kernel_route_cell_counts_as_recent_activity(fake: FakeColab, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every kernel-route cell is a `colab exec`, and the colab CLI appends its execution to NAME's history file when
    it ends; the keepalive's skip-recent rule reads that file's modification time."""
    clock, lines = Clock(), []
    history = keepalive.HISTORY_DIR / "ltx.jsonl"
    history.parent.mkdir(parents=True)
    loop = _loop(clock, lines)
    assert loop.round() == "ok rtt=0.0s"  # its own ping: no history write in this fake, nothing recent

    def colab_exec(args: list[str], timeout_seconds: float) -> CommandResult:
        token = re.search(r"\[schu-colab (\w+) begin\]", Path(args[args.index("-f") + 1]).read_text(encoding="utf-8"))
        assert token and args[1] == "exec"
        with history.open("a", encoding="utf-8") as handle:  # what colab_cli/commands/execution.py does at the end
            handle.write(json.dumps({"event_type": "execution"}) + "\n")
        os.utime(history, (clock.now + 30, clock.now + 30))
        answer = json.dumps({"exit": 0, "stdout": "ok\n", "stderr": ""})
        return CommandResult(0, f"[schu-colab {token[1]} begin]\n{kernel.ANSWER} {answer}\n[schu-colab {token[1]} end]\n")

    monkeypatch.setattr(kernel, "run_command", colab_exec)
    monkeypatch.setattr(kernel.ledger, "record_seen", lambda names: None)
    assert kernel.run_snippet("ltx", "echo ok").stdout == "ok\n"
    clock.now += 420
    assert loop.round() == "skip-recent (390s ago)"
    assert fake.verbs().count("exec") == 1


def test_status_counts_the_rounds_since_the_last_start_and_the_skips(fake: FakeColab,
                                                                     capsys: pytest.CaptureFixture[str]) -> None:
    keepalive._write_state("ltx", os.getpid(), 420.0, 8.0, time.time())
    log = keepalive.log_file("ltx")
    log.write_text("\n".join([
        "2026-12-04 10:00:00 ltx start: every 420 s for 8 h (pid 1)", "2026-12-04 10:00:01 ltx ok rtt=3.0s",
        "2026-12-04 10:01:00 ltx stop (SIGTERM)",
        "2026-12-04 11:00:00 ltx start: every 420 s for 8 h (pid 2)", "2026-12-04 11:00:01 ltx ok rtt=3.0s",
        "2026-12-04 11:07:01 ltx skip-recent (40s ago)",
        "2026-12-04 11:14:01 ltx skip-busy (the colab exec lock is held, pid 9: schu-colab run ltx)",
        "2026-12-04 11:21:01 ltx ok rtt=4.0s", "2026-12-04 11:28:01 ltx no-answer: exit 124, (timed out after 60 s)",
    ]) + "\n", encoding="utf-8")
    status = keepalive.keepalive_status("ltx")
    assert status.rounds == {"ok": 2, "skip-recent": 1, "skip-busy": 1, "no-answer:": 1}
    assert status.last_skip.endswith("skip-busy (the colab exec lock is held, pid 9: schu-colab run ltx)")
    text = keepalive._render({"action": "status", "keepalive": {**status.as_dict(), "running": True}})
    assert "rounds since start: ok 2, skip-recent 1, skip-busy 1, no-answer 1" in text
    assert f"  skip-busy: {keepalive.SKIP_REASONS['skip-busy']}" in text
    assert "last skipped: 2026-12-04 11:14:01 ltx skip-busy" in text


def test_a_lock_held_by_one_holder_through_busy_rounds_becomes_skip_held(fake: FakeColab) -> None:
    clock, lines = Clock(), []
    loop = _loop(clock, lines)
    path = kernel.lock_file("ltx")
    path.parent.mkdir(parents=True)
    rounds_to_held = int(-(-keepalive.HELD_SECONDS // 420))  # busy rounds before the one at HELD_SECONDS
    with path.open("a", encoding="utf-8") as holder:  # a schu-colab command stopped with Ctrl-Z inside its call
        fcntl.flock(holder, fcntl.LOCK_EX)
        holder.write("4242 schu-colab pull ltx out\n")
        holder.flush()
        results = []
        for _ in range(rounds_to_held + 1):
            results.append(loop.round())
            clock.now += 420
        assert all(result.startswith("skip-busy ") for result in results[:rounds_to_held])
        assert results[-1] == (f"skip-held (the colab exec lock has been held for at least "
                               f"{rounds_to_held * 7} min, pid 4242: schu-colab pull ltx out; it may be stopped or "
                               "hung, nothing talks to the kernel; inspect with `schu-colab doctor ltx`)")
        holder.truncate(0)
        holder.write("4243 schu-colab push ltx in\n")  # another holder: its streak starts again
        holder.flush()
        assert loop.round().startswith("skip-busy ")
    assert fake.verbs().count("exec") == 0  # it never broke the lock
    assert loop.round() == "ok rtt=0.0s" and loop.busy_since is None


def test_another_round_kind_ends_the_busy_streak(fake: FakeColab) -> None:
    clock, lines = Clock(), []
    loop = _loop(clock, lines)
    loop.busy_pid, loop.busy_since = 4242, clock.now - keepalive.HELD_SECONDS + 1
    history = keepalive.HISTORY_DIR / "ltx.jsonl"
    history.parent.mkdir(parents=True)
    history.write_text("{}\n", encoding="utf-8")
    os.utime(history, (clock.now, clock.now))
    assert loop.round().startswith("skip-recent ") and loop.busy_since is None


def test_status_warns_while_the_last_round_was_skip_held(fake: FakeColab) -> None:
    keepalive._write_state("ltx", os.getpid(), 420.0, 8.0, time.time())
    held = ("2026-12-04 11:42:01 ltx skip-held (the colab exec lock has been held for at least 42 min, pid 9: "
            "schu-colab pull ltx out; it may be stopped or hung, nothing talks to the kernel; inspect with "
            "`schu-colab doctor ltx`)")
    log = keepalive.log_file("ltx")
    log.write_text("2026-12-04 11:00:00 ltx start: every 420 s for 8 h (pid 2)\n" + held + "\n", encoding="utf-8")
    status = keepalive.keepalive_status("ltx")
    assert status.held == held and status.rounds == {"skip-held": 1}
    text = keepalive._render({"action": "status", "keepalive": {**status.as_dict(), "running": True}})
    assert f"\nwarning: {held}" in text and "schu-colab doctor ltx" in text
    with log.open("a", encoding="utf-8") as handle:
        handle.write("2026-12-04 11:49:01 ltx ok rtt=3.0s\n")
    assert keepalive.keepalive_status("ltx").held == ""
