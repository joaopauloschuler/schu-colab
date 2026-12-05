"""The ``schu-colab`` command: ``--version``, ``--json`` and error output (doctor is faked)."""

from __future__ import annotations

import json
from typing import Any

import pytest

from schu_colab import __version__, cli, doctor
from schu_colab.errors import SchuColabError


def _fake_checks(ok: bool) -> list[doctor.Check]:
    return [doctor.Check("colab CLI", True, "/usr/bin/colab (version 0.8.0)"),
            doctor.Check("ssh key", ok, "~/.ssh/colab_ed25519" if ok else "no key", "" if ok else "ssh-keygen ...")]


@pytest.fixture
def checks_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(doctor, "run_checks", lambda: _fake_checks(True))


@pytest.fixture
def checks_fail(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(doctor, "run_checks", lambda: _fake_checks(False))


def _json_out(capsys: pytest.CaptureFixture[str]) -> Any:
    return json.loads(capsys.readouterr().out)


def test_version(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["--version"]) == 0
    assert capsys.readouterr().out.strip() == f"schu-colab {__version__}"


def test_version_json(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["--json", "--version"]) == 0
    assert _json_out(capsys) == {"ok": True, "version": __version__}


def test_no_command_prints_help(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main([]) == 0
    assert "doctor" in capsys.readouterr().out


def test_no_command_json_lists_commands(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["--json"]) == 0
    assert _json_out(capsys) == {"ok": True, "commands": ["benchmark", "cost", "distill", "doctor", "forward", "guide", "job", "keepalive", "list", "log", "new", "presets", "pull",
                                                         "push", "replay", "run", "serve", "services", "setup", "ssh", "status", "stop",
                                                         "sync", "watch"]}


@pytest.mark.parametrize("argv", [["--json", "doctor"], ["doctor", "--json"]])
def test_doctor_json_before_or_after_the_command(argv: list[str], checks_pass: None,
                                                 capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(argv) == 0
    document = _json_out(capsys)
    assert document["command"] == "doctor" and document["ok"] is True and document["next"] is None
    assert [check["name"] for check in document["checks"]] == ["colab CLI", "ssh key"]


def test_doctor_failure_exits_1(checks_fail: None, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["doctor"]) == 1
    out = capsys.readouterr().out
    assert "FAIL  ssh key" in out and out.strip().endswith("next: ssh-keygen ...")


def test_unknown_command_error_ends_with_next(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["bogus"]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "invalid choice: 'bogus'" in captured.err
    assert captured.err.strip().splitlines()[-1] == "next: schu-colab --help"


def test_usage_error_as_json(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["doctor", "--bogus", "--json"]) == 2
    document = _json_out(capsys)
    assert document == {"ok": False, "error": "unrecognized arguments: --bogus", "next": "schu-colab --help"}


@pytest.mark.parametrize("argv", [["run", "s1", "--rout", "kernel", "--", "x"], ["setup", "s1", "--for"],
                                  ["job", "start", "s1", "--i", "j", "--", "x"], ["--js", "doctor"]])
def test_options_are_spelled_in_full(argv: list[str]) -> None:
    """No abbreviations: every word that the command log, ``log --save`` and ``replay`` look for (``--route``,
    ``--json``, ``--id``, ``--out``, ...) has one spelling; the words after ``--`` are never parsed."""
    with pytest.raises(SchuColabError, match="unrecognized arguments: --"):
        cli.parse(argv)
    assert cli.parse(["run", "s1", "--", "x", "--rout"])[1].passed == ["x", "--rout"]


def test_user_error_from_a_command(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    def broken() -> list[doctor.Check]:
        raise SchuColabError("no session named 'x'", "schu-colab list")

    monkeypatch.setattr(doctor, "run_checks", broken)
    assert cli.main(["doctor"]) == 2
    assert capsys.readouterr().err == "error: no session named 'x'\nnext: schu-colab list\n"
