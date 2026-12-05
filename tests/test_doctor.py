"""``schu-colab doctor`` with a faked PATH and a faked ``colab`` (no real program runs)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from schu_colab import cli, doctor, localprocs
from schu_colab.process import CommandResult

SESSIONS_OUTPUT = ("[ltx] gpu-l4-s-abc | Hardware: L4 | Status: running\n"
                   "[cpu] cpu-hm-s-def | Hardware: CPU (high-RAM) | Status: running\n")


class FakeColab:
    """Fakes PATH and ``colab``; records every command doctor runs."""

    def __init__(self, missing: tuple[str, ...] = (), sessions: CommandResult | None = None) -> None:
        self.missing = missing
        self.sessions = sessions or CommandResult(0, SESSIONS_OUTPUT)
        self.calls: list[list[str]] = []

    def find_program(self, name: str) -> str | None:
        return None if name in self.missing else f"/usr/bin/{name}"

    def run_command(self, args: list[str], timeout_seconds: float) -> CommandResult:
        self.calls.append(args)
        if args[1:] == ["version"]:
            return CommandResult(0, "Version: 0.8.0\n")
        if args[1:] == ["sessions"]:
            return self.sessions
        raise AssertionError(f"doctor ran an unexpected command: {args}")


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> FakeColab:
    fake = FakeColab()
    monkeypatch.setattr(doctor, "find_program", fake.find_program)
    monkeypatch.setattr(doctor, "run_command", fake.run_command)
    return fake


def _make_key(key: Path) -> None:
    key.parent.mkdir(parents=True)
    key.write_text("private", encoding="utf-8")
    key.with_name(key.name + ".pub").write_text("public", encoding="utf-8")


def _by_name(checks: list[doctor.Check]) -> dict[str, doctor.Check]:
    return {check.name: check for check in checks}


def test_all_checks_pass(fake: FakeColab) -> None:
    _make_key(doctor.KEY)
    checks = _by_name(doctor.run_checks())
    assert all(check.ok for check in checks.values())
    assert list(checks) == ["colab CLI", "signed in", "ssh key", "ssh", "rsync", "ssh-keygen"]
    assert "version 0.8.0" in checks["colab CLI"].detail
    assert "2 sessions listed" in checks["signed in"].detail


def test_the_no_sessions_notice_is_not_counted(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeColab(sessions=CommandResult(0, "[colab] No active sessions found on server.\n"))
    monkeypatch.setattr(doctor, "find_program", fake.find_program)
    monkeypatch.setattr(doctor, "run_command", fake.run_command)
    _make_key(doctor.KEY)
    assert "0 sessions listed" in _by_name(doctor.run_checks())["signed in"].detail


def test_doctor_only_runs_version_and_sessions(fake: FakeColab) -> None:
    doctor.run_checks()
    assert fake.calls == [["/usr/bin/colab", "version"], ["/usr/bin/colab", "sessions"]]


def test_colab_missing_fails_both_colab_checks(fake: FakeColab) -> None:
    fake.missing = ("colab",)
    checks = _by_name(doctor.run_checks())
    assert not checks["colab CLI"].ok and not checks["signed in"].ok
    assert "pip install google-colab-cli" in checks["colab CLI"].fix
    assert fake.calls == []


def test_failed_sessions_means_not_signed_in(fake: FakeColab) -> None:
    fake.sessions = CommandResult(1, "╭─ Error ─╮\n│ invalid_grant: token expired │\n╰─────────╯\n")
    check = doctor.check_signed_in()
    assert not check.ok
    assert check.detail.endswith("invalid_grant: token expired")
    assert check.fix == doctor.SIGN_IN_FIX


def test_missing_key_is_reported_not_created(fake: FakeColab) -> None:
    check = doctor.check_key()
    assert not check.ok
    assert check.fix == f'ssh-keygen -t ed25519 -N "" -f {doctor.KEY}'
    assert not doctor.KEY.exists()


def test_missing_public_key(fake: FakeColab) -> None:
    doctor.KEY.parent.mkdir(parents=True)
    doctor.KEY.write_text("private", encoding="utf-8")
    check = doctor.check_key()
    assert not check.ok and "colab_ed25519.pub is missing" in check.detail


def test_missing_program_has_an_apt_fix(fake: FakeColab) -> None:
    fake.missing = ("rsync",)
    check = _by_name(doctor.run_checks())["rsync"]
    assert not check.ok and check.fix == "sudo apt install rsync"


def test_result_next_is_the_first_failed_fix(fake: FakeColab) -> None:
    fake.missing = ("rsync",)
    result = doctor.doctor_result(doctor.run_checks())
    assert result["ok"] is False
    assert result["next"] == f'ssh-keygen -t ed25519 -N "" -f {doctor.KEY}'


def test_text_report_has_a_fix_line_under_each_failure(fake: FakeColab) -> None:
    text = doctor.format_doctor(doctor.doctor_result(doctor.run_checks()))
    lines = text.splitlines()
    key_line = next(i for i, line in enumerate(lines) if line.startswith("FAIL  ssh key"))
    assert "fix: ssh-keygen" in lines[key_line + 1]
    assert lines[-1].startswith("next: ssh-keygen")


# -- doctor NAME: the colab exec lock and leftover colab calls ------------------------------------------

def test_every_time_limit_on_a_colab_call_is_below_the_leftover_age() -> None:
    from schu_colab import kernel, kernel_files, keepalive, reset, ssh

    cell = kernel.STARTUP_SECONDS + 10.0  # run_snippet adds 10 s to its line's limit, exec_cell the startup time
    limits = [kernel.COPY_SECONDS, kernel_files.SURVEY_SECONDS + cell, ssh.RUN_SECONDS + cell,
              kernel.SNIPPET_SECONDS + cell, keepalive.EXEC_SECONDS, reset.VM_SECONDS]
    assert max(limits) < doctor.LEFTOVER_SECONDS


def _named(monkeypatch: pytest.MonkeyPatch, processes: list[localprocs.LocalProcess]) -> list[tuple[int, int]]:
    """Fake the SSH check and the process table; return the signals sent."""
    signals: list[tuple[int, int]] = []
    table = {process.pid: process for process in processes}
    monkeypatch.setattr(doctor, "run_checks", lambda: [doctor.Check("colab CLI", True, "ok")])
    monkeypatch.setattr("schu_colab.ssh.check_connection", lambda name: doctor.Check(f"ssh to {name}", True, "ok"))
    monkeypatch.setattr(localprocs, "list_processes", lambda: list(table.values()))
    monkeypatch.setattr(localprocs, "process_alive", lambda pid: pid in table)

    def signal_process(pid: int, number: int) -> bool:
        signals.append((pid, number))
        return table.pop(pid, None) is not None

    monkeypatch.setattr(localprocs, "signal_process", signal_process)
    return signals


HUNG = localprocs.LocalProcess(4321, ["/x/bin/colab", "exec", "-s", "sc3", "-f", "/tmp/c.py", "--timeout", "90"],
                               3000.0)
IN_USE = localprocs.LocalProcess(4322, ["/x/bin/colab", "exec", "-s", "sc3", "-f", "/tmp/d.py"], 30.0)


def test_doctor_name_lists_old_colab_calls_and_names_the_command_that_ends_them(
        monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    signals = _named(monkeypatch, [HUNG, IN_USE])
    assert cli.main(["doctor", "sc3"]) == 1
    out = capsys.readouterr().out
    assert "FAIL  colab calls for sc3 older than 35 min  pid 4321, 50m00s old: /x/bin/colab exec -s sc3" in out
    assert "1 younger call(s) in use, left alone" in out
    assert "fix: schu-colab doctor sc3 --end-leftovers" in out and signals == []
    assert cli.main(["doctor", "sc3", "--end-leftovers", "--json"]) == 0
    document = json.loads(capsys.readouterr().out)
    check = next(item for item in document["checks"] if item["name"].startswith("colab calls"))
    assert check["ok"] and check["detail"].startswith("ended 1: pid 4321 (50m00s)")
    assert {pid for pid, _ in signals} == {4321}


def test_doctor_name_shows_the_lock_holder_and_flags_one_that_no_longer_exists(
        monkeypatch: pytest.MonkeyPatch) -> None:
    from schu_colab import kernel

    _named(monkeypatch, [IN_USE])
    assert doctor.check_kernel_lock("sc3").detail == "free"
    monkeypatch.setattr(kernel.sys, "argv", ["schu-colab", "run", "sc3"])
    with kernel.session_lock("sc3", wait=0):  # /proc/locks names this process
        detail = doctor.check_kernel_lock("sc3").detail
    assert detail.startswith(f"held by pid {os.getpid()} ")
    path = kernel.lock_file("sc3")
    path.write_text("999999 schu-colab push sc3 .\n", encoding="utf-8")  # left by a holder killed with SIGKILL
    detail = doctor.check_kernel_lock("sc3").detail
    assert detail.startswith(f"free; {path} still names pid 999999 (schu-colab push sc3 .), which no longer exists")
    path.write_text("4322 schu-colab push sc3 .\n", encoding="utf-8")
    assert "a process that exists but does not hold the lock" in doctor.check_kernel_lock("sc3").detail


def test_end_leftovers_needs_a_name(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["doctor", "--end-leftovers"]) == 2
    assert "next: schu-colab doctor NAME --end-leftovers" in capsys.readouterr().err
