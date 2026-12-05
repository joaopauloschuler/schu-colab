"""``schu-colab replay``: up-front checks, order, waits, ``--from``, ``--dry-run``, ``--new-ids`` (all faked)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from schu_colab import cli, jobs, replayfile, sessions, steplog
from schu_colab.errors import SchuColabError
from schu_colab.jobs import JobStatus
from schu_colab.sessions import SessionInfo
from schu_colab.ssh import Result

L4 = SessionInfo("s2", "ep", {"Hardware": "L4", "Shape": "Standard", "Variant": "GPU"})


def _status_line(job_id: str, alive: bool = False) -> str:
    """One ``job`` line of :func:`schu_colab.jobs.status_script` (an ended job, or a running one)."""
    return f"job\t{job_id}\t7\t1.0\t{'' if alive else '2.0'}\t{'' if alive else '0'}\t9\t{int(alive)}\t0\tcmd"


@pytest.fixture
def vm(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """A fake session ``s2``: ``Session.run`` records its commands and fails a command holding ``fail``; the
    up-front check call answers ``checked`` (job lines, ``ckpt`` lines) and is counted in ``checks``."""
    state: dict[str, Any] = {"listed": [L4], "ran": [], "waited": [], "checked": "", "checks": []}
    monkeypatch.setattr(sessions, "list_sessions", lambda: state["listed"])

    def run(self: Any, command: Any, cwd: Any = None, timeout: Any = None, echo: bool = False) -> Result:
        state["ran"].append((self.name, command))
        return Result(1 if "fail" in command else 0, "", "", 0.1)

    monkeypatch.setattr("schu_colab.ssh.Session.run", run)
    monkeypatch.setattr("schu_colab.ssh.Session.connect", lambda self: None)  # SSH opens
    monkeypatch.setattr(jobs, "start", lambda session, command, cwd=None, job_id=None, files=None:
                        JobStatus(job_id or "j1", "running", cmd=str(command)))

    def check(session: Any, script: str, what: str, cwd: Any = None) -> str:
        state["checks"].append(script)
        return state["checked"]

    monkeypatch.setattr(jobs, "run_script", check)

    def wait(session: Any, job_id: str) -> JobStatus:
        state["waited"].append(job_id)
        return JobStatus(job_id, "done", 0, seconds=1.0)

    monkeypatch.setattr(jobs, "wait", wait)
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


def _commands() -> list[str]:
    return [step["command"] for step in steplog.merged(steplog.read_lines("s2"))]


def test_steps_run_in_order_on_the_named_session_and_are_logged(vm: dict[str, Any], tmp_path: Path,
                                                               capsys: pytest.CaptureFixture[str]) -> None:
    path = _write(tmp_path, [{"command": _run("echo", "one")}, {"command": ["job", "start", "{name}", "--", "sleep 1"]},
                             {"command": _run("echo", "", "two words", "{{name}}")}])
    assert cli.main(["replay", str(path), "s2", "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["ok"] and [step["step"] for step in result["steps"]] == [1, 2, 3]
    assert vm["ran"] == [("s2", ["echo", "one"]), ("s2", ["echo", "", "two words", "{name}"])]
    assert vm["waited"] == ["j1"] and vm["checks"] == []  # no step names an id: the session is not asked
    assert _commands() == ["run", "job start", "run"]  # replay itself is not logged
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


def _transfer() -> Any:
    from schu_colab.files import Transfer
    return Transfer("push", "up", "s2", "a", "/content/a", "file")


def test_hardware_and_changed_files_warn_and_a_missing_file_refuses_before_any_step(
        vm: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("schu_colab.files.push", lambda *args, **kwargs: _transfer())
    local = tmp_path / "a.txt"
    local.write_text("now", encoding="utf-8")
    steps = [{"command": _run("echo", "first")},
             {"command": ["push", "{name}", str(local)], "files": {str(local): "sha256:" + "0" * 64}}]
    path = _write(tmp_path, steps, {"hardware": "T4", "shape": "High-RAM"})
    assert cli.main(["replay", str(path), "s2", "--dry-run", "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert any("recorded on T4 High-RAM" in line for line in result["warnings"])
    assert any(f"{local} differs" in line for line in result["warnings"])
    assert result["steps"][1]["reads"] == [str(local)]
    assert cli.main(["replay", str(path), "s2", "--dry-run"]) == 0
    assert f"reads here: {local}" in capsys.readouterr().out
    assert vm["ran"] == []
    local.unlink()
    assert cli.main(["replay", str(path), "s2"]) == 2
    err = capsys.readouterr().err
    assert "does not exist here" in err and "--from 2" in err
    assert vm["ran"] == []  # refused before step 1 ran


def test_the_first_failing_step_stops_keeping_the_results_and_from_goes_on(vm: dict[str, Any], tmp_path: Path,
                                                                          capsys: pytest.CaptureFixture[str]) -> None:
    path = _write(tmp_path, [{"command": _run("echo", "a")}, {"command": _run("fail")}, {"command": _run("echo", "c")}])
    assert cli.main(["replay", str(path), "s2", "--json"]) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["ok"] is False and result["error"] == "step 2 (run) failed: exit 1"
    assert result["next"] == f"schu-colab replay {path} s2 --from 2"
    assert [(step["step"], step["ok"]) for step in result["steps"]] == [(1, True), (2, False)]
    assert [command for _, command in vm["ran"]] == [["echo", "a"], "fail"]
    vm["ran"].clear()
    assert cli.main(["replay", str(path), "s2", "--from", "3"]) == 0
    assert [command for _, command in vm["ran"]] == [["echo", "c"]]
    assert cli.main(["replay", str(path), "s2", "--from", "4"]) == 2


def test_ctrl_c_names_the_running_job_and_the_from_line(vm: dict[str, Any], tmp_path: Path,
                                                        monkeypatch: pytest.MonkeyPatch,
                                                        capsys: pytest.CaptureFixture[str]) -> None:
    def interrupted(session: Any, job_id: str) -> JobStatus:
        steplog.LAST_JOB = job_id
        raise KeyboardInterrupt

    monkeypatch.setattr(jobs, "wait", interrupted)
    path = _write(tmp_path, [{"command": _run("echo", "a")}, {"command": ["job", "start", "{name}", "--", "sleep 9"]}])
    assert cli.main(["replay", str(path), "s2"]) == 2
    err = capsys.readouterr().err
    assert "replay interrupted at step 2; job j1 goes on running on s2" in err
    assert f"schu-colab replay {path} s2 --from 2" in err and "next: schu-colab job kill s2 j1" in err


def test_jobs_get_wait_and_substitutions_apply(vm: dict[str, Any], fake_vm: dict[str, Any], tmp_path: Path,
                                               capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(jobs, "wait", lambda session, job_id: JobStatus(job_id, "done", 0, seconds=1.0))
    monkeypatch.setattr(jobs, "run_script", lambda session, script, what, cwd=None: "")
    words = ["--teacher", "t", "--student", "s", "--data", "d", "--out", "o", "--minutes", "1"]
    path = _write(tmp_path, [{"command": ["distill", "{name}", "train", "--", *words],
                              "replay_with": [{"replace": ["--minutes", "1"], "with": ["--steps", "9"]}]}])
    assert cli.main(["replay", str(path), "s2", "--dry-run", "--json"]) == 0
    planned = json.loads(capsys.readouterr().out)["steps"][0]["argv"]
    assert planned == ["distill", "s2", "train", "--wait", "--", *words[:-2], "--steps", "9"]
    assert cli.main(["replay", str(path), "s2", "--json"]) == 0
    assert fake_vm["start"][0][-2:] == ["--steps", "9"]
    [step] = steplog.merged(steplog.read_lines("s2"))
    assert "--wait" in step["argv"]


@pytest.mark.parametrize("command, message", [
    (["stop", "{name}"], "is not a step a replay runs"),
    (["new", "{name}", "--gpu", "L4"], "is not a step a replay runs"),
    (["job", "kill", "{name}", "x"], "is not a step a replay runs"),
    (["run", "other", "--", "true"], "names the session 'other'"),
    (["run", "{name}", "--bogus"], "does not parse"),
    (["setup", "{name}", "missing-recipe.yaml"], "missing-recipe.yaml"),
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


def _job_step(job_id: str) -> dict[str, Any]:
    return {"command": ["job", "start", "{name}", "--id", job_id, "--", "x"]}


def test_job_ids_the_session_has_or_the_file_repeats_are_refused_and_new_ids_drops_them(
        vm: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    vm["checked"] = _status_line("t1")
    path = _write(tmp_path, [{"command": _run("echo", "a")}, _job_step("t1")])
    assert cli.main(["replay", str(path), "s2"]) == 2
    err = capsys.readouterr().err
    assert f"step 2 starts job 't1', which s2 already has: remove `--id t1` from step 2 in {path}" in err
    assert "--new-ids" in err and vm["ran"] == [] and len(vm["checks"]) == 1
    assert cli.main(["replay", str(path), "s2", "--new-ids", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["steps"][1]["argv"] == ["job", "start", "s2", "--", "x"]
    path = _write(tmp_path, [_job_step("t2"), _job_step("t2")])
    assert cli.main(["replay", str(path), "s2"]) == 2
    assert "starts job 't2' more than once" in capsys.readouterr().err


def test_training_folders_with_checkpoints_and_ended_services_are_refused_in_one_call(
        vm: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    train = ["distill", "{name}", "train", "--", "--teacher", "t", "--student", "s", "--data", "d", "--out", "o",
             "--minutes", "1"]
    path = _write(tmp_path, [{"command": train}, {"command": ["serve", "{name}", "--port", "80", "--", "srv"]}])
    vm["checked"] = "ckpt\t/content/o\n"
    assert cli.main(["replay", str(path), "s2"]) == 2
    assert "trains into /content/o, which holds checkpoints on s2" in capsys.readouterr().err
    assert len(vm["checks"]) == 1 and "/content/o/checkpoints" in vm["checks"][0]
    vm["checked"] = _status_line("svc-80")  # an ended service: serve replaces it, nothing to say
    assert cli.main(["replay", str(path), "s2", "--dry-run"]) == 0
    assert "svc-80" not in capsys.readouterr().out
    vm["checked"] = _status_line("svc-80", alive=True)
    assert cli.main(["replay", str(path), "s2", "--dry-run"]) == 0
    assert "service svc-80 already runs on s2" in capsys.readouterr().out
    resumed = _write(tmp_path, [{"command": [*train, "--resume"]}])
    vm["checked"], vm["checks"] = "ckpt\t/content/o\n", []
    assert cli.main(["replay", str(resumed), "s2", "--dry-run"]) == 0  # --resume continues them
    assert vm["checks"] == []


@pytest.fixture
def refused(vm: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Colab refuses SSH to ``s2`` with HTTP 403 (counted in ``connects``); the kernel route's ``run`` and its listing
    check are faked (``ran`` gets ``("kernel", command)``)."""
    from schu_colab import kernel, ssh
    vm["connects"] = 0

    def connect(self: Any) -> None:
        vm["connects"] += 1
        raise SchuColabError("Colab refuses SSH with HTTP 403", "x", kind=ssh.REFUSED_403)

    def run(self: Any, command: Any, cwd: Any = None, timeout: Any = None, echo: bool = False,
            repeatable: bool = False) -> Result:
        vm["ran"].append(("kernel", command))
        return Result(0, "", "", 0.1)

    monkeypatch.setattr("schu_colab.ssh.Session.connect", connect)
    monkeypatch.setattr(kernel.KernelSession, "prepare", lambda self: None)
    monkeypatch.setattr(kernel.KernelSession, "run", run)
    return vm


def test_after_a_403_every_step_with_a_kernel_route_gets_it_and_serve_stops_the_replay(
        refused: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = _write(tmp_path, [{"command": ["run", "{name}", "--route", "ssh", "--", "echo", "one"]},
                             {"command": ["job", "start", "{name}", "--", "sleep 1"]},
                             {"command": ["serve", "{name}", "--port", "80", "--", "srv"]},
                             {"command": _run("echo", "never")}])
    assert cli.main(["replay", str(path), "s2"]) == 1
    captured = capsys.readouterr()
    assert refused["connects"] == 1  # the replay tries SSH once; the steps are told the route
    assert "route: kernel (colab exec) to s2: Colab refuses SSH with HTTP 403" in captured.err
    assert "warning: step 3 (serve) has no kernel route (it needs SSH for a port forward), and this replay reaches " \
           "s2 over the kernel route (Colab refuses SSH with HTTP 403): the replay stops there" in captured.out
    assert "step 1/4: schu-colab run s2 --route kernel -- echo one" in captured.out
    assert "step 2/4: schu-colab job start s2 --route kernel -- 'sleep 1'" in captured.out
    assert "step 3/4" not in captured.out and refused["ran"] == [("kernel", ["echo", "one"])]
    assert refused["waited"] == ["j1"]
    assert "Replay from step 3 on a day Colab allows SSH, or skip it with --from 4" in captured.out
    assert f"next: schu-colab replay {path} s2 --from 3 --route auto" in captured.out
    logged = steplog.merged(steplog.read_lines("s2"))
    assert [step["argv"] for step in logged] == [["run", "s2", "--route", "kernel", "--", "echo", "one"],
                                                 ["job", "start", "s2", "--route", "kernel", "--", "sleep 1"]]
    assert [step.get("route") for step in logged] == ["kernel", "kernel"]


def test_the_replay_route_replaces_a_recorded_one_and_kernel_is_known_before_any_step(
        refused: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = _write(tmp_path, [{"command": ["run", "{name}", "--route=kernel", "--", "a"]},
                             {"command": ["benchmark", "{name}", "--", "--model", "m"]}])
    assert cli.main(["replay", str(path), "s2", "--dry-run", "--route", "kernel", "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["route"] == "kernel" and result["steps"][0]["argv"] == ["run", "s2", "--route", "kernel", "--", "a"]
    assert "step 2 (benchmark) has no kernel route (it needs SSH for rsync of its shipped scripts)" in \
           result["warnings"][0] and "--route kernel or SCHU_COLAB_ROUTE=kernel" in result["warnings"][0]
    assert refused["connects"] == 0 and refused["ran"] == []
    assert cli.main(["replay", str(path), "s2", "--dry-run", "--json"]) == 0  # auto: the recorded route goes
    result = json.loads(capsys.readouterr().out)
    assert result["route"] == "auto" and result["steps"][0]["argv"] == ["run", "s2", "--", "a"]
    assert refused["connects"] == 0 and result["warnings"] == []  # a dry run asks nothing it does not need


def test_with_route_and_without_route_touch_only_the_words_before_the_command() -> None:
    from schu_colab import replay
    argv = ["run", "s2", "--route", "ssh", "--", "x", "--route", "y"]
    assert replayfile.without_route(argv) == ["run", "s2", "--", "x", "--route", "y"]
    assert replay.with_route(argv, "kernel") == ["run", "s2", "--route", "kernel", "--", "x", "--route", "y"]
    assert replay.with_route(["push", "s2", "a", "--route=kernel"], "auto") == ["push", "s2", "a"]


def test_a_stop_at_the_last_step_says_nothing_remains_after_it(refused: dict[str, Any], tmp_path: Path,
                                                               capsys: pytest.CaptureFixture[str]) -> None:
    path = _write(tmp_path, [{"command": _run("echo", "one")}, {"command": ["serve", "{name}", "--port", "80", "--", "srv"]}])
    assert cli.main(["replay", str(path), "s2"]) == 1
    out = capsys.readouterr().out
    assert "Replay from step 2 on a day Colab allows SSH; it is the last step, so nothing remains after it" in out
    assert "--from 3" not in out and f"next: schu-colab replay {path} s2 --from 2 --route auto" in out


def test_the_wait_of_a_job_step_follows_the_route_of_its_step(vm: dict[str, Any], tmp_path: Path,
                                                             monkeypatch: pytest.MonkeyPatch,
                                                             capsys: pytest.CaptureFixture[str]) -> None:
    """SSH works when the replay reaches the session, then Colab refuses it with 403 before the job step: the step
    goes over the kernel route, and so does the replay's wait for its job."""
    from schu_colab import kernel, ssh
    monkeypatch.setattr(kernel.KernelSession, "prepare", lambda self: None)
    routes_seen: list[str] = []
    connects: list[int] = []

    def connect(self: Any) -> None:  # the replay's own connect works; every later one is refused
        connects.append(1)
        if len(connects) > 1:
            raise SchuColabError("Colab refuses SSH with HTTP 403", "x", kind=ssh.REFUSED_403)

    def start(session: Any, command: Any, cwd: Any = None, job_id: Any = None, files: Any = None) -> JobStatus:
        routes_seen.append(f"start {session.route}")
        return JobStatus("j1", "running", cmd=str(command))

    def wait(session: Any, job_id: str) -> JobStatus:
        routes_seen.append(session.route)
        if session.route == "ssh":
            session.connect()  # the held SSH session reconnects and is refused
        return JobStatus(job_id, "done", 0, seconds=1.0)

    monkeypatch.setattr("schu_colab.ssh.Session.connect", connect)
    monkeypatch.setattr(jobs, "start", start)
    monkeypatch.setattr(jobs, "wait", wait)
    path = _write(tmp_path, [{"command": ["job", "start", "{name}", "--id", "j1", "--", "sleep 1"]}])
    assert cli.main(["replay", str(path), "s2", "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["ok"] and routes_seen == ["start kernel", "ssh", "kernel"]
    assert steplog.merged(steplog.read_lines("s2"))[0]["route"] == "kernel"


def test_a_session_that_ends_during_a_step_stops_the_replay_with_exit_69(vm: dict[str, Any], tmp_path: Path,
                                                                         monkeypatch: pytest.MonkeyPatch,
                                                                         capsys: pytest.CaptureFixture[str]) -> None:
    from schu_colab import watch
    from schu_colab.errors import GONE, GONE_EXIT

    def ended(session: Any, job_id: str) -> JobStatus:
        raise watch.ended_error("s2", watch.lost_files(f"/content/.schu-colab/jobs/{job_id}"))

    monkeypatch.setattr(jobs, "wait", ended)
    path = _write(tmp_path, [{"command": _run("echo", "a")}, {"command": ["job", "start", "{name}", "--", "sleep 9"]},
                             {"command": _run("echo", "c")}])
    assert cli.main(["replay", str(path), "s2", "--json"]) == GONE_EXIT
    result = json.loads(capsys.readouterr().out)
    assert result["ok"] is False and result["kind"] == GONE and result["next"] == "schu-colab cost s2"
    assert result["error"].startswith("step 2 (job start) failed: the session s2 has ended")
    assert [step["step"] for step in result["steps"]] == [1, 2]
    assert cli.main(["replay", str(path), "s2"]) == GONE_EXIT
    assert capsys.readouterr().out.rstrip().endswith("next: schu-colab cost s2")
