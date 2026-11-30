"""``schu-colab replay``: up-front checks, order, waits, ``--from``, ``--dry-run`` (all faked; no session)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from schu_colab import cli, replayfile, sessions, steplog
from schu_colab.jobs import JobStatus
from schu_colab.sessions import SessionInfo
from schu_colab.ssh import Result

L4 = SessionInfo("s2", "ep", {"Hardware": "L4", "Shape": "Standard", "Variant": "GPU"})


@pytest.fixture
def vm(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """A fake session ``s2``: ``Session.run`` records its commands and fails a command holding ``fail``."""
    state: dict[str, Any] = {"listed": [L4], "ran": [], "waited": []}
    monkeypatch.setattr(sessions, "list_sessions", lambda: state["listed"])

    def run(self: Any, command: Any, cwd: Any = None, timeout: Any = None, echo: bool = False) -> Result:
        state["ran"].append((self.name, command))
        return Result(1 if "fail" in command else 0, "", "", 0.1)

    monkeypatch.setattr("schu_colab.ssh.Session.run", run)
    monkeypatch.setattr("schu_colab.jobs.start", lambda session, command, cwd=None, job_id=None, files=None:
                        JobStatus(job_id or "j1", "running", cmd=str(command)))

    def wait(session: Any, job_id: str) -> JobStatus:
        state["waited"].append(job_id)
        return JobStatus(job_id, "done", 0, seconds=1.0)

    monkeypatch.setattr("schu_colab.jobs.wait", wait)
    return state


def _write(tmp_path: Path, steps: list[dict[str, Any]], machine: dict[str, str] | None = None) -> Path:
    document = replayfile.ReplayFile("s1", "k", machine or {"hardware": "L4", "shape": "Standard"},
                                     {"version": "0.1.0", "commit": None, "dirty": None},
                                     [replayfile.Step(step["command"], step.get("files", {}),
                                                      step.get("replay_with", [])) for step in steps])
    path = tmp_path / "r.yaml"
    path.write_text(replayfile.dump_yaml(document), encoding="utf-8")
    return path


def _run(*words: str) -> list[str]:
    return ["run", "{name}", "--", *words]


def test_steps_run_in_order_on_the_named_session_and_are_logged(vm: dict[str, Any], tmp_path: Path,
                                                               capsys: pytest.CaptureFixture[str]) -> None:
    path = _write(tmp_path, [{"command": _run("echo", "one")}, {"command": ["job", "start", "{name}", "--", "sleep 1"]},
                             {"command": _run("echo", "", "two words")}])
    assert cli.main(["replay", str(path), "s2", "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["ok"] and [step["step"] for step in result["steps"]] == [1, 2, 3]
    assert vm["ran"] == [("s2", ["echo", "one"]), ("s2", ["echo", "", "two words"])]
    assert vm["waited"] == ["j1"]
    assert [line["command"] for line in steplog.read_lines("s2")] == ["run", "job start", "run"]  # replay is not
    assert steplog.read_lines("s1") == []


def test_a_missing_session_is_refused_naming_the_new_command(vm: dict[str, Any], tmp_path: Path,
                                                             capsys: pytest.CaptureFixture[str]) -> None:
    vm["listed"] = []
    path = _write(tmp_path, [{"command": _run("true")}], {"hardware": "CPU", "shape": "High-RAM"})
    assert cli.main(["replay", str(path), "s2"]) == 2
    err = capsys.readouterr().err
    assert "never creates" in err and "next: schu-colab new s2 --gpu CPU --high-mem" in err
    assert vm["ran"] == []
    assert cli.main(["replay", str(path), "s2", "--dry-run"]) == 0
    assert "no session named 's2'" in capsys.readouterr().out


def test_hardware_and_changed_files_warn_and_a_missing_file_refuses_before_any_step(
        vm: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("schu_colab.files.push", lambda *args, **kwargs: _transfer())
    local = tmp_path / "a.txt"
    local.write_text("now", encoding="utf-8")
    steps = [{"command": _run("echo", "first")},
             {"command": ["push", "{name}", str(local)], "files": {str(local): "sha256:" + "0" * 64}}]
    path = _write(tmp_path, steps, {"hardware": "T4", "shape": "High-RAM"})
    assert cli.main(["replay", str(path), "s2", "--dry-run", "--json"]) == 0
    warnings = json.loads(capsys.readouterr().out)["warnings"]
    assert any("recorded on T4 High-RAM" in line for line in warnings)
    assert any(f"{local} differs" in line for line in warnings)
    assert vm["ran"] == []
    local.unlink()
    assert cli.main(["replay", str(path), "s2"]) == 2
    err = capsys.readouterr().err
    assert "does not exist here" in err and "--from 2" in err
    assert vm["ran"] == []  # refused before step 1 ran


def _transfer() -> Any:
    from schu_colab.files import Transfer
    return Transfer("push", "up", "s2", "a", "/content/a", "file")


def test_the_first_failing_step_stops_and_from_goes_on(vm: dict[str, Any], tmp_path: Path,
                                                       capsys: pytest.CaptureFixture[str]) -> None:
    path = _write(tmp_path, [{"command": _run("echo", "a")}, {"command": _run("fail")}, {"command": _run("echo", "c")}])
    assert cli.main(["replay", str(path), "s2"]) == 2
    err = capsys.readouterr().err
    assert "step 2 (run) failed: exit 1" in err and f"next: schu-colab replay {path} s2 --from 2" in err
    assert [command for _, command in vm["ran"]] == [["echo", "a"], "fail"]
    vm["ran"].clear()
    assert cli.main(["replay", str(path), "s2", "--from", "3"]) == 0
    assert [command for _, command in vm["ran"]] == [["echo", "c"]]
    assert cli.main(["replay", str(path), "s2", "--from", "4"]) == 2


def test_jobs_get_wait_and_substitutions_apply(vm: dict[str, Any], fake_vm: dict[str, Any], tmp_path: Path,
                                               capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("schu_colab.jobs.wait", lambda session, job_id: JobStatus(job_id, "done", 0, seconds=1.0))
    words = ["--teacher", "t", "--student", "s", "--data", "d", "--out", "o", "--minutes", "1"]
    path = _write(tmp_path, [{"command": ["distill", "{name}", "train", "--", *words],
                              "replay_with": [{"replace": ["--minutes", "1"], "with": ["--steps", "9"]}]}])
    assert cli.main(["replay", str(path), "s2", "--dry-run", "--json"]) == 0
    planned = json.loads(capsys.readouterr().out)["steps"][0]["argv"]
    assert planned == ["distill", "s2", "train", "--wait", "--", *words[:-2], "--steps", "9"]
    assert cli.main(["replay", str(path), "s2", "--json"]) == 0
    assert fake_vm["start"][0][-2:] == ["--steps", "9"]
    [line] = steplog.read_lines("s2")
    assert "--wait" in line["argv"]


@pytest.mark.parametrize("command, message", [
    (["stop", "{name}"], "is not a step a replay runs"),
    (["new", "{name}", "--gpu", "L4"], "is not a step a replay runs"),
    (["job", "kill", "{name}", "x"], "is not a step a replay runs"),
    (["run", "other", "--", "true"], "names the session 'other'"),
    (["run", "{name}", "--bogus"], "does not parse"),
])
def test_steps_a_replay_must_not_run_are_refused_up_front(vm: dict[str, Any], tmp_path: Path, command: list[str],
                                                          message: str, capsys: pytest.CaptureFixture[str]) -> None:
    path = _write(tmp_path, [{"command": _run("echo", "a")}, {"command": command}])
    assert cli.main(["replay", str(path), "s2"]) == 2
    assert message in capsys.readouterr().err
    assert vm["ran"] == []


def test_a_bad_file_is_refused(vm: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "x.yaml"
    path.write_text("steps: []\n", encoding="utf-8")
    assert cli.main(["replay", str(path), "s2"]) == 2
    assert "not a schu-colab replay file" in capsys.readouterr().err
    path.write_text("schu_colab_replay: 1\nsteps:\n- command: [run, '{name}', 3]\n", encoding="utf-8")
    assert cli.main(["replay", str(path), "s2"]) == 2
    assert "must be a list of strings" in capsys.readouterr().err
    path.write_text("schu_colab_replay: 1\nsteps:\n- command: [run, '{name}', --, a]\n  replay_with:\n"
                    "  - {replace: [--minutes, '1'], with: [--steps, '2']}\n", encoding="utf-8")
    assert cli.main(["replay", str(path), "s2"]) == 2
    assert "is not in its command" in capsys.readouterr().err
    assert cli.main(["replay", str(tmp_path / "missing.yaml"), "s2"]) == 2


def test_a_job_id_the_session_already_has_is_refused_up_front(vm: dict[str, Any], tmp_path: Path,
                                                              capsys: pytest.CaptureFixture[str],
                                                              monkeypatch: pytest.MonkeyPatch) -> None:
    asked = []
    monkeypatch.setattr("schu_colab.jobs.jobs", lambda session: asked.append(session.name) or [JobStatus("t1", "done", 0)])
    path = _write(tmp_path, [{"command": _run("echo", "a")}])
    assert cli.main(["replay", str(path), "s2"]) == 0
    assert asked == []  # no step names an id: the session is not asked
    path = _write(tmp_path, [{"command": _run("echo", "a")}, {"command": ["job", "start", "{name}", "--id", "t1", "--", "x"]}])
    assert cli.main(["replay", str(path), "s2"]) == 2
    assert "step 2 starts job 't1', which s2 already has" in capsys.readouterr().err
    assert vm["ran"] == [("s2", ["echo", "a"])]  # only the first replay's step
