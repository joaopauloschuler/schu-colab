"""``schu-colab doctor`` with a faked PATH and a faked ``colab`` (no real program runs)."""

from __future__ import annotations

from pathlib import Path

import pytest

from schu_colab import doctor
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
