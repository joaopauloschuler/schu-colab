"""The command log (:mod:`schu_colab.steplog`), ``schu-colab log`` and the saved formats (all faked; no session)."""

from __future__ import annotations

import json
import shlex
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

from schu_colab import cli, ledger, replayfile, snapshots, steplog
from schu_colab.errors import SchuColabError
from schu_colab.jobs import JobStatus
from schu_colab.ssh import Result

#: Every command and verb with its logged kind (None: not logged).
DECISIONS = {
    "doctor": None, "guide": None, "new": "new", "list": None, "status": None, "stop": "stop", "keepalive": None,
    "cost": None, "run": "step", "ssh": None, "push": "step", "pull": None, "sync": "step", "job start": "step",
    "job status": None, "job list": None, "job logs": None, "job wait": None, "job kill": "step", "serve": "step",
    "services": None, "forward": None, "setup": "step", "presets": None, "distill": "step", "benchmark": "step",
    "log": None, "replay": None,
}
SAMPLE_ARGS = {"new": ["--gpu", "L4"], "serve": ["--port", "1"], "distill": ["prune"], "replay": ["f.yaml"]}


@pytest.fixture
def remote(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Fake ``Session.run``: every call is recorded; the answer is ``answers`` popped, else exit 0."""
    calls: list[Any] = []

    def run(self: Any, command: Any, cwd: Any = None, timeout: Any = None, echo: bool = False) -> Result:
        calls.append(command)
        return Result(0, "", "", 0.1)

    monkeypatch.setattr("schu_colab.ssh.Session.run", run)
    return calls


def _lines(name: str = "s1") -> list[dict[str, Any]]:
    return steplog.read_lines(name)


def _argv_for(command: str) -> list[str]:
    words = command.split()
    if words[0] in ("doctor", "guide", "list", "cost", "presets", "log"):
        return words
    if words[0] == "replay":
        return ["replay", "f.yaml", "s1"]
    tail = ["--", "true"] if words[0] in ("run", "serve") or command == "job start" else []
    tail = ["--", "--out", "o"] if words[0] in ("distill", "benchmark") else tail
    return [*words, "s1", *SAMPLE_ARGS.get(words[0], []), *(["ID"] if words[0] == "job" and words[1] != "start" and
                                                              words[1] != "list" else []),
            *(["x"] if words[0] in ("push",) else []), *(["a", "b"] if words[0] == "sync" else []),
            *(["/x"] if words[0] == "pull" else []), *(["80"] if words[0] == "forward" else []), *tail]


def test_every_command_has_an_explicit_logging_decision() -> None:
    parser = cli.build_parser()
    names = set(parser.parse_args([]).command_names)
    covered = {command.split()[0] for command in DECISIONS}
    assert names == covered, "decide whether the new command is logged (DECISIONS and steplog.kind_of)"
    for command, kind in DECISIONS.items():
        args = cli.parse(_argv_for(command))[1]
        assert steplog.kind_of(args) == kind, command


def test_sync_back_and_script_help_are_not_logged() -> None:
    assert steplog.kind_of(cli.parse(["sync", "s1", "a", "b", "--back"])[1]) is None
    assert steplog.kind_of(cli.parse(["distill", "s1", "train", "--", "--help"])[1]) is None


def test_a_run_is_logged_with_its_arguments_and_the_name_found(remote: list[Any]) -> None:
    argv = ["run", "--cwd", "s1", "s1", "--", "echo", "", "a b", "--", "s1"]
    assert cli.main(argv) == 0
    [line] = _lines()
    assert line["kind"] == "step" and line["command"] == "run" and line["argv"] == argv and line["ok"] is True
    assert line["name_at"] == 3 and line["exit"] == 0 and line["version"] and "commit" in line
    assert replayfile.saved_command(line) == ["run", "--cwd", "s1", "{name}", "--", "echo", "", "a b", "--", "s1"]


def test_a_failed_command_is_logged_and_still_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(self: Any, *args: Any, **kwargs: Any) -> Result:
        raise SchuColabError("no session named 's1'", "schu-colab list")

    monkeypatch.setattr("schu_colab.ssh.Session.run", refuse)
    assert cli.main(["run", "s1", "--", "true"]) == 2
    [line] = _lines()
    assert line["ok"] is False and line["error"] == "no session named 's1'"


def test_a_recording_failure_never_fails_the_command(remote: list[Any], monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                                     capsys: pytest.CaptureFixture[str]) -> None:
    real_index = steplog.name_index
    monkeypatch.setattr(steplog, "name_index", lambda argv, name: 1 / 0)
    assert cli.main(["run", "s1", "--", "true"]) == 0
    assert "cannot write the command log" in capsys.readouterr().err
    monkeypatch.setattr(steplog, "name_index", real_index)
    blocked = steplog.LOG_DIR
    assert blocked.is_relative_to(tmp_path)  # the conftest guard: never the real log
    blocked.parent.mkdir(parents=True, exist_ok=True)
    blocked.write_text("a file where the folder goes", encoding="utf-8")
    assert cli.main(["run", "s1", "--", "true"]) == 0
    assert "cannot write the command log" in capsys.readouterr().err


def test_runs_follow_the_ledger_and_a_stop_ends_a_run_of_a_session_made_elsewhere(remote: list[Any]) -> None:
    cli.main(["run", "s1", "--", "one"])                 # a session made elsewhere: a run of the log's own
    cli.main(["run", "s1", "--", "two"])
    ledger.append({"event": "stop", "name": "s1", "time": ledger.stamp(ledger.utc_now())})
    ledger.record_new("s1", "T4", "High-RAM", "ep1")
    cli.main(["run", "s1", "--", "three"])
    found = steplog.runs("s1")
    assert [len(run.steps) for run in found] == [2, 1]
    assert found[0].ended is not None and found[0].machine is None
    assert found[1].machine == {"hardware": "T4", "shape": "High-RAM"} and found[1].ended is None
    assert found[1].key == next(event["time"] for event in ledger.read() if event["event"] == "new")


def test_push_keeps_digests_and_small_contents(remote: list[Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("schu_colab.files.push", lambda session, local, remote, sha256: _transfer(session.name))
    folder = tmp_path / "proj"
    (folder / "sub").mkdir(parents=True)
    (folder / "a.txt").write_text("alpha", encoding="utf-8")
    (folder / "sub" / "big.bin").write_bytes(b"x" * (snapshots.BLOB_CAP + 1))
    assert cli.main(["push", "s1", str(folder), "/content/proj"]) == 0
    [line] = _lines()
    assert line["files"][str(folder)].startswith("tree:")
    kept = line["contents"][str(folder)]
    assert kept["sub/big.bin"] is None
    assert (steplog.blobs_dir() / kept["a.txt"]).read_text(encoding="utf-8") == "alpha"
    assert snapshots.snapshot(str(folder))[0] == line["files"][str(folder)]
    (folder / "a.txt").write_text("beta", encoding="utf-8")
    assert snapshots.snapshot(str(folder))[0] != line["files"][str(folder)]


def test_large_inputs_are_digested_by_sizes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(snapshots, "HASH_CAP", 3)
    path = tmp_path / "f"
    path.write_text("abcd", encoding="utf-8")
    digest, kept = snapshots.snapshot(str(path), tmp_path / "blobs")
    assert digest.startswith("sizes:") and kept == {}
    assert snapshots.snapshot(str(tmp_path / "missing")) == (None, {})


def _transfer(name: str) -> Any:
    from schu_colab.files import Transfer
    return Transfer("push", "up", name, "x", "/content/x", "file")


def test_setup_keeps_the_recipe_and_the_compiled_script(remote: list[Any], tmp_path: Path,
                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    from schu_colab import machine_setup
    recipe = tmp_path / "tiny.yaml"
    recipe.write_text("pip: [rich]\n", encoding="utf-8")
    report = machine_setup.SetupReport("s1", "setup-tiny", ["tiny"], [], 1, 0.1, 0)
    monkeypatch.setattr(machine_setup, "setup", lambda *args, **kwargs: report)
    assert cli.main(["setup", "s1", str(recipe)]) == 0
    [line] = _lines()
    sha = line["contents"][str(recipe)]["."]
    assert line["files"][str(recipe)] == f"sha256:{sha}"
    script = (steplog.blobs_dir() / line["vm"]["setup_script"]).read_text(encoding="utf-8")
    assert "rich" in script


def test_distill_keeps_the_shipped_scripts(fake_vm: dict[str, Any]) -> None:
    assert cli.main(["distill", "s1", "prune", "--json", "--", "--model", "m", "--out", "o", "--data", "d"]) == 0
    [line] = _lines()
    assert line["job"].startswith("prune-") and line["out"] == "o"
    kept = line["vm"]["scripts"]
    assert "distill/prune.py" in kept and "hub/hub_lib.py" in kept
    assert not any("__pycache__" in key for key in kept)
    assert all((steplog.blobs_dir() / sha).is_file() for sha in kept.values())


TRAIN = ["--teacher", "t", "--student", "s", "--data", "d", "--out", "/content/o", "--minutes", "1"]


def test_a_waited_train_logs_its_step_count_and_saves_it_as_steps(fake_vm: dict[str, Any], tmp_path: Path,
                                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    asked = []

    def fetch(name: str, out: str, started: Any, ended: Any) -> int:
        asked.append((name, out))
        return 342

    monkeypatch.setattr(steplog, "fetch_train_steps", fetch)
    monkeypatch.setattr("schu_colab.jobs.wait", lambda session, job_id: JobStatus(job_id, "done", 0, seconds=60.0))
    assert cli.main(["distill", "s1", "train", "--wait", "--json", "--", *TRAIN]) == 0
    assert asked == [("s1", "/content/o")]
    [line] = _lines()
    assert line["train_steps"] == 342
    target = tmp_path / "run.yaml"
    assert cli.main(["log", "s1", "--save", str(target)]) == 0
    saved = yaml.safe_load(target.read_text(encoding="utf-8"))
    assert saved["steps"][0]["replay_with"] == [{"replace": ["--minutes", "1"], "with": ["--steps", "342"]}]
    document = replayfile.load(target)
    assert replayfile.apply(document.steps[0], "s2", 1)[-2:] == ["--steps", "342"]
    shell = tmp_path / "run.sh"
    assert cli.main(["log", "s1", "--save", str(shell)]) == 0
    text = shell.read_text(encoding="utf-8")
    assert "# recorded with --minutes 1; --steps 342 is what that run took" in text
    assert 'schu-colab distill "$name" train --wait -- --teacher t' in text and text.rstrip().endswith("--steps 342")


def test_an_unknown_step_count_keeps_minutes_and_save_reads_it_while_the_run_lasts(
        fake_vm: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert cli.main(["distill", "s1", "train", "--id", "tr1", "--json", "--", *TRAIN]) == 0
    monkeypatch.setattr("schu_colab.jobs.status", lambda session, job_id: JobStatus(job_id, "done", 0, started=10.0,
                                                                                   ended=99.0))
    monkeypatch.setattr("schu_colab.ssh.Session.run", lambda self, command, **kwargs: Result(
        0, json.dumps({"steps": 77, "mtime": 98.5}) + "\n", "", 0.1))
    target = tmp_path / "run.yaml"
    assert cli.main(["log", "s1", "--save", str(target)]) == 0
    assert "--steps, '77'" in target.read_text(encoding="utf-8")
    assert [line["kind"] for line in _lines()] == ["step", "result"]
    monkeypatch.setattr("schu_colab.ssh.Session.run", lambda self, command, **kwargs: Result(
        0, json.dumps({"steps": 5, "mtime": 500.0}) + "\n", "", 0.1))  # written by a later job: not this one
    assert steplog.fetch_train_steps("s1", "/content/o", 10.0, 99.0) is None


def test_no_step_count_keeps_minutes_and_says_nothing(fake_vm: dict[str, Any], tmp_path: Path,
                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    assert cli.main(["distill", "s1", "train", "--id", "tr1", "--json", "--", *TRAIN]) == 0
    ledger.append({"event": "stop", "name": "s1", "time": ledger.stamp(ledger.utc_now())})  # the run has ended

    def no_call(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("the session was asked after its run ended")

    monkeypatch.setattr("schu_colab.jobs.status", no_call)
    target = tmp_path / "run.yaml"
    assert cli.main(["log", "s1", "--save", str(target)]) == 0
    assert "replay_with" not in target.read_text(encoding="utf-8")


TRICKY = ["", " ", "yes", "no", "null", "~", "1", "1e3", "0x1F", "--", "-", "- a", "a: b", "#c", "'q'", '"d"', "a\nb",
          "tab\there", "{name}x", "[x]", "{a: 1}", "é ü 日本", "*star", "&anchor", "!tag", "%", "@at", "`tick`", "\\"]


def test_yaml_round_trip_reproduces_argument_lists_exactly(tmp_path: Path) -> None:
    lines = [{"kind": "step", "argv": ["run", "s1", "--cwd", "--", "--", *TRICKY], "name_at": 1, "ok": True,
              "command": "run", "version": "0.1.0", "commit": "abc", "dirty": False},
             {"kind": "step", "argv": ["--json", "push", "s1", "a b.txt", ""], "name_at": 2, "ok": True,
              "command": "push", "files": {"a b.txt": "sha256:00"}, "version": "0.1.0", "commit": "abc", "dirty": False}]
    run = steplog.LogRun(1, "2026-01-01T00:00:00+00:00", "2026-01-01T00:00:00+00:00", None,
                         {"hardware": "L4", "shape": "Standard"}, lines)
    document, left_out = replayfile.from_run("s1", run)
    path = tmp_path / "r.yaml"
    path.write_text(replayfile.dump_yaml(document), encoding="utf-8")
    loaded = replayfile.load(path)
    assert [step.command for step in loaded.steps] == [replayfile.saved_command(line) for line in lines]
    assert replayfile.apply(loaded.steps[0], "s9", 1) == ["run", "s9", "--cwd", "--", "--", *TRICKY]
    assert replayfile.apply(loaded.steps[1], "s9", 2) == ["push", "s9", "a b.txt", ""]
    assert loaded.steps[1].files == {"a b.txt": "sha256:00"} and loaded.machine == run.machine
    assert left_out == []


def test_the_shell_file_quotes_every_word_and_waits_for_jobs(tmp_path: Path) -> None:
    lines = [{"kind": "step", "argv": ["run", "s1", "--", "echo", "it's", "$HOME", ""], "name_at": 1, "ok": True,
              "command": "run"},
             {"kind": "step", "argv": ["job", "start", "s1", "--", "sleep 1"], "name_at": 2, "ok": True,
              "command": "job start"},
             {"kind": "step", "argv": ["job", "kill", "s1", "x"], "name_at": 2, "ok": True, "command": "job kill"},
             {"kind": "step", "argv": ["run", "s1", "--", "false"], "name_at": 1, "ok": False, "command": "run"}]
    run = steplog.LogRun(1, "k", "k", None, None, lines)
    document, left_out = replayfile.from_run("s1", run)
    assert [note.split(" (")[0] for note in left_out] == ["step 3", "step 4"]
    text = replayfile.dump_shell(document)
    assert text.startswith("#!/usr/bin/env bash\n") and "set -euo pipefail\n" in text
    assert "secrets" in text and "schu-colab new NAME --gpu GPU" in text
    assert "schu-colab run \"$name\" -- echo 'it'\"'\"'s' '$HOME' ''\n" in text
    assert 'id=$(schu-colab job start "$name" -- \'sleep 1\')\nschu-colab job wait "$name" "$id"\n' in text
    script = tmp_path / "r.sh"
    script.write_text(text, encoding="utf-8")
    assert subprocess.run(["bash", "-n", str(script)], check=False).returncode == 0
    words = shlex.split(text.splitlines()[-3].replace('"$name"', "s1"))
    assert words == ["schu-colab", "run", "s1", "--", "echo", "it's", "$HOME", ""]
    assert len(replayfile.from_run("s1", run, failed=True)[0].steps) == 3


def test_log_lists_sessions_and_runs_and_saves_with_care(remote: list[Any], tmp_path: Path,
                                                         capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["log"]) == 0
    assert capsys.readouterr().out.strip() == "no commands logged"
    cli.main(["run", "s1", "--", "echo", "hi"])
    capsys.readouterr()
    assert cli.main(["log", "--json"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert listed["sessions"][0]["name"] == "s1" and listed["sessions"][0]["runs"][0]["steps"] == 1
    assert cli.main(["log", "s1"]) == 0
    assert "schu-colab run s1 -- echo hi" in capsys.readouterr().out
    for bad in ("run.py", "run.txt", "run"):
        assert cli.main(["log", "s1", "--save", str(tmp_path / bad)]) == 2
        assert ".yaml, .yml, .sh" in capsys.readouterr().err
    target = tmp_path / "run.yml"
    assert cli.main(["log", "s1", "--save", str(target)]) == 0
    assert "secrets" in capsys.readouterr().out
    assert cli.main(["log", "s1", "--save", str(target)]) == 2
    assert "--force" in capsys.readouterr().err
    assert cli.main(["log", "s1", "--save", str(target), "--force"]) == 0
    assert cli.main(["log", "s1", "--run", "2"]) == 2
    assert cli.main(["log", "nobody"]) == 2
    assert [line["command"] for line in _lines()] == ["run"]  # log itself is not logged
