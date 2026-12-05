"""The command log (:mod:`schu_colab.steplog`), ``schu-colab log`` and the saved formats (all faked; no session)."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import signal
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import pytest
import yaml

from schu_colab import cli, jobs, ledger, logcommand, replayfile, snapshots, steplog
from schu_colab.errors import SchuColabError
from schu_colab.jobs import JobStatus
from schu_colab.ssh import Result

#: Every command and verb with its logged kind (None: not logged).
DECISIONS = {
    "doctor": None, "guide": None, "new": "new", "list": None, "status": None, "stop": "stop", "keepalive": None,
    "cost": None, "run": "step", "ssh": None, "push": "step", "pull": None, "sync": "step", "job start": "step",
    "job status": None, "job list": None, "job logs": None, "job wait": None, "job kill": "step", "serve": "step",
    "services": None, "forward": None, "setup": "step", "presets": None, "distill": "step", "benchmark": "step",
    "log": None, "replay": None, "watch": None,
}
ARGV = {"doctor": [], "guide": [], "list": [], "cost": [], "presets": [], "log": [], "replay": ["f.yaml", "s1"],
        "new": ["s1", "--gpu", "L4"], "serve": ["s1", "--port", "1", "--", "true"], "run": ["s1", "--", "true"],
        "job start": ["s1", "--", "true"], "job list": ["s1"], "push": ["s1", "x"], "sync": ["s1", "a", "b"],
        "pull": ["s1", "/x"], "forward": ["s1", "80"], "distill": ["s1", "prune", "--", "--out", "o"],
        "benchmark": ["s1", "--", "--out", "o"], "status": ["s1"], "stop": ["s1"], "keepalive": ["s1"],
        "ssh": ["s1"], "services": ["s1"], "watch": ["s1"]}


def _verbs(parser: argparse.ArgumentParser) -> dict[str, list[str]]:
    """Each command and its verbs (none for a command without verbs)."""
    commands = next(action for action in parser._actions if isinstance(action, argparse._SubParsersAction))
    found = {}
    for name, command in commands.choices.items():
        verbs = [action for action in command._actions if isinstance(action, argparse._SubParsersAction)]
        found[name] = sorted(verbs[0].choices) if verbs else []
    return found


@pytest.fixture
def remote(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Fake ``Session.run``: every call is recorded and exits 0."""
    calls: list[Any] = []

    def run(self: Any, command: Any, cwd: Any = None, timeout: Any = None, echo: bool = False,
            repeatable: bool = False) -> Result:
        calls.append(command)
        return Result(0, "", "", 0.1)

    monkeypatch.setattr("schu_colab.ssh.Session.run", run)
    monkeypatch.setattr("schu_colab.ssh.Session.connect", lambda self: None)  # SSH opens
    return calls


def _steps(name: str = "s1") -> list[dict[str, Any]]:
    return steplog.merged(steplog.read_lines(name))


def test_every_command_and_verb_has_an_explicit_logging_decision() -> None:
    parser = cli.build_parser()
    expected = {f"{name} {verb}".strip() for name, verbs in _verbs(parser).items() for verb in verbs or [""]}
    assert expected == {command for command in DECISIONS if command.split()[0] != "distill"} | {"distill"}, \
        "decide whether the new command or verb is logged (DECISIONS and steplog.kind_of)"
    for command, kind in DECISIONS.items():
        argv = [*command.split(), *ARGV.get(command, ARGV.get(command.split()[0], ["s1", "ID"]))]
        assert steplog.kind_of(cli.parse(argv, parser)[1]) == kind, command


def test_sync_back_script_help_and_ssh_reset_are_not_logged() -> None:
    assert steplog.kind_of(cli.parse(["sync", "s1", "a", "b", "--back"])[1]) is None
    assert steplog.kind_of(cli.parse(["ssh", "s1", "--reset", "--force"])[1]) is None  # repairs a connection: no step
    assert steplog.kind_of(cli.parse(["distill", "s1", "train", "--", "--help"])[1]) is None


def test_a_run_logs_a_begin_and_an_end_line_with_the_remote_line(remote: list[Any]) -> None:
    argv = ["run", "--cwd", "s1", "s1", "--", "echo", "", "a b", "--", "s1"]
    assert cli.main(argv) == 0
    assert [line["kind"] for line in steplog.read_lines("s1")] == ["step", "end"]
    [step] = _steps()
    assert step["command"] == "run" and step["argv"] == argv and step["ok"] is True and step["exit"] == 0
    assert step["name_at"] == 3 and step["version"] and "commit" in step and steplog.state(step) == "ok"
    assert step["vm_line"] == "cd s1 || exit 3; echo '' 'a b' -- s1"
    assert replayfile.saved_command(step) == ["run", "--cwd", "s1", "{name}", "--", "echo", "", "a b", "--", "s1"]


def test_a_killed_command_is_interrupted_and_signals_complete_the_line(monkeypatch: pytest.MonkeyPatch) -> None:
    pending = steplog.begin(cli.parse(["run", "s1", "--", "x"])[1], ["run", "s1", "--", "x"])
    assert pending is not None  # and the process dies here: no end line
    steplog.ACTIVE = None
    assert steplog.state(_steps()[0]) == "interrupted"

    def stopped(self: Any, *args: Any, **kwargs: Any) -> Result:
        os.kill(os.getpid(), signal.SIGTERM)
        raise AssertionError("the signal did not interrupt")

    monkeypatch.setattr("schu_colab.ssh.Session.run", stopped)
    monkeypatch.setattr("schu_colab.ssh.Session.connect", lambda self: None)  # SSH opens
    before = signal.getsignal(signal.SIGTERM)
    assert cli.main(["run", "s1", "--", "y"]) == 128 + signal.SIGTERM
    assert signal.getsignal(signal.SIGTERM) is before
    second = _steps()[1]
    assert second["ok"] is None and second["interrupted"] == "ended by SIGTERM" and steplog.state(second) == "interrupted"


def test_a_failed_command_is_logged_and_still_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(self: Any, *args: Any, **kwargs: Any) -> Result:
        raise SchuColabError("no session named 's1'", "schu-colab list")

    monkeypatch.setattr("schu_colab.ssh.Session.run", refuse)
    monkeypatch.setattr("schu_colab.ssh.Session.connect", lambda self: None)  # SSH opens
    assert cli.main(["run", "s1", "--", "true"]) == 2
    [step] = _steps()
    assert step["ok"] is False and step["error"] == "no session named 's1'" and steplog.state(step) == "failed"


def test_a_recording_failure_never_fails_the_command(remote: list[Any], monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                                     capsys: pytest.CaptureFixture[str]) -> None:
    real_index = steplog.name_index
    monkeypatch.setattr(steplog, "name_index", lambda *args: 1 / 0)
    assert cli.main(["run", "s1", "--", "true"]) == 0
    assert "cannot write the command log" in capsys.readouterr().err
    monkeypatch.setattr(steplog, "name_index", real_index)
    blocked = steplog.LOG_DIR
    assert blocked.is_relative_to(tmp_path)  # the conftest guard: never the real log
    blocked.parent.mkdir(parents=True, exist_ok=True)
    blocked.write_text("a file where the folder goes", encoding="utf-8")
    assert cli.main(["run", "s1", "--", "true"]) == 0
    assert "cannot write the command log" in capsys.readouterr().err


def test_a_bad_name_gives_one_error_and_no_log_warning(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["new", "../x", "--gpu", "L4"]) == 2
    assert "warning" not in capsys.readouterr().err
    assert cli.main(["log", "../ledger"]) == 2
    assert "bad session name" in capsys.readouterr().err


def test_the_log_and_blobs_are_private_and_loose_modes_are_tightened(remote: list[Any]) -> None:
    steplog.LOG_DIR.mkdir(parents=True, mode=0o775)
    steplog.LOG_DIR.chmod(0o775)
    steplog.log_file("s1").write_text("", encoding="utf-8")
    steplog.log_file("s1").chmod(0o644)
    blob = snapshots.keep(b"old", steplog.blobs_dir())
    (steplog.blobs_dir() / blob).chmod(0o644)
    steplog.blobs_dir().chmod(0o775)
    other = steplog.log_file("s9")
    other.write_text("", encoding="utf-8")
    other.chmod(0o644)
    assert cli.main(["run", "s1", "--", "true"]) == 0  # keeps no blob, and still tightens everything
    mode = lambda path: path.stat().st_mode & 0o777  # noqa: E731
    assert mode(steplog.LOG_DIR) == 0o700 and mode(steplog.log_file("s1")) == 0o600
    assert mode(steplog.blobs_dir()) == 0o700 and mode(steplog.blobs_dir() / blob) == 0o600 and mode(other) == 0o600
    snapshots.keep(b"new", steplog.blobs_dir())
    assert all(mode(path) == 0o600 for path in steplog.blobs_dir().iterdir())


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


def test_a_new_vm_under_an_old_name_starts_another_run(remote: list[Any]) -> None:
    ledger.record_new("s1", "L4", "Standard", "ep1")
    cli.main(["run", "s1", "--", "one"])
    ledger.append({"event": "seen", "name": "s1", "time": ledger.stamp(ledger.utc_now()), "endpoint": "ep2"})
    cli.main(["run", "s1", "--", "two"])
    cli.main(["run", "s1", "--", "three"])
    assert [len(run.steps) for run in steplog.runs("s1")] == [1, 2]


def test_a_failed_new_makes_no_run_and_runs_without_steps_are_not_listed(monkeypatch: pytest.MonkeyPatch,
                                                                         remote: list[Any]) -> None:
    def refuse(*args: Any, **kwargs: Any) -> None:
        raise SchuColabError("no L4 capacity", "schu-colab new s1 --gpu L4")

    monkeypatch.setattr("schu_colab.sessions.new_session", refuse)
    assert cli.main(["new", "s1", "--gpu", "L4"]) == 2
    assert steplog.runs("s1") == []
    ledger.record_new("s1", "L4", "Standard", "ep1")
    monkeypatch.setattr("schu_colab.sessions.new_session", lambda *args, **kwargs: {"command": "new", "ok": True})
    assert cli.main(["new", "s1", "--gpu", "L4", "--json"]) == 0      # a run with no step yet: not listed
    assert steplog.runs("s1") == []
    cli.main(["run", "s1", "--", "one"])
    [run] = steplog.runs("s1")
    assert run.number == 1 and [line["kind"] for line in run.lines] == ["new", "step"]


def test_commands_that_begin_at_once_on_a_new_session_share_one_run(monkeypatch: pytest.MonkeyPatch) -> None:
    gate = threading.Barrier(2)
    real_read = ledger.read

    def slow_read(*args: Any) -> list[dict[str, Any]]:  # both would choose a run before either writes, unlocked
        found = real_read(*args)
        time.sleep(0.05)
        return found

    monkeypatch.setattr(ledger, "read", slow_read)
    parser = cli.build_parser()

    def start(word: str) -> None:
        argv = ["run", "s1", "--", word]
        args = cli.parse(argv, parser)[1]
        gate.wait()
        steplog.begin(args, argv, parser)

    threads = [threading.Thread(target=start, args=(word,)) for word in ("a", "b")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    steplog.ACTIVE = None
    assert len({step["run"] for step in _steps()}) == 1


def test_push_keeps_digests_and_small_contents(remote: list[Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("schu_colab.files.push", lambda session, local, remote, sha256: _transfer(session.name))
    folder = tmp_path / "proj"
    (folder / "sub").mkdir(parents=True)
    (folder / "a.txt").write_text("alpha", encoding="utf-8")
    (folder / "sub" / "big.bin").write_bytes(b"x" * (snapshots.BLOB_CAP + 1))
    assert cli.main(["push", "s1", str(folder), "/content/proj"]) == 0
    [step] = _steps()
    assert step["files"][str(folder)].startswith("tree:")
    assert step["contents"][str(folder)] == {"a.txt": step["contents"][str(folder)]["a.txt"]}  # no null entries
    assert step["contents_skipped"] == {str(folder): 1} and step["contents_missing"] == {str(folder): ["sub/big.bin"]}
    assert step["target"] == "/content/x" and "contents_exec" not in step
    assert (steplog.blobs_dir() / step["contents"][str(folder)]["a.txt"]).read_text(encoding="utf-8") == "alpha"
    assert snapshots.snapshot(str(folder))[0] == step["files"][str(folder)]
    (folder / "a.txt").write_text("beta", encoding="utf-8")
    assert snapshots.snapshot(str(folder))[0] != step["files"][str(folder)]


def test_sync_leaves_excluded_files_out_of_digests_and_blobs(remote: list[Any], tmp_path: Path,
                                                             monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("schu_colab.files.sync", lambda *args, **kwargs: _transfer("s1"))
    folder = tmp_path / "proj"
    (folder / "keep").mkdir(parents=True)
    (folder / "a.py").write_text("code", encoding="utf-8")
    (folder / "secret.env").write_text("TOKEN=1", encoding="utf-8")
    (folder / "keep" / "x").write_text("protected", encoding="utf-8")
    assert cli.main(["sync", "s1", str(folder), "/content/p", "--exclude", "*.env", "--protect", "keep/**"]) == 0
    [step] = _steps()
    assert step["contents"][str(folder)].keys() == {"a.py"}
    stored = {path.read_bytes() for path in steplog.blobs_dir().iterdir()}
    assert b"TOKEN=1" not in stored and b"protected" not in stored
    (folder / "secret.env").write_text("TOKEN=2", encoding="utf-8")
    assert snapshots.snapshot(str(folder), exclude=["*.env", "keep/**"])[0] == step["files"][str(folder)]
    assert cli.main(["sync", "s1", str(folder), "/content/p", "--exclude", "[[:digit:]]*"]) == 0
    second = _steps()[1]
    assert second["contents"][str(folder)] == {} and "no contents kept" in second["contents_note"]


@pytest.mark.parametrize("pattern, path, excluded", [
    ("*.env", "secret.env", True), ("*.env", "deep/er/secret.env", True), ("*.env", "secret.envx", False),
    ("/top.txt", "top.txt", True), ("/top.txt", "sub/top.txt", False), ("sub/", "sub/file", True),
    ("sub/", "file/sub", False), ("keep/**", "keep/a/b", True), ("a/b", "x/a/b", True), ("a/b", "a/bc", False),
    ("cache", "x/cache/y", True), ("?.log", "a.log", True), ("?.log", "ab.log", False), ("[ab].c", "b.c", True),
    ("[!ab].c", "b.c", False), ("data/***", "data/x/y", True), ("**/tmp", "a/b/tmp", True),
])
def test_excludes_follow_rsync_rules(pattern: str, path: str, excluded: bool) -> None:
    assert snapshots.excluded(path, [pattern]) is excluded


def test_large_inputs_are_digested_by_sizes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(snapshots, "HASH_CAP", 3)
    path = tmp_path / "f"
    path.write_text("abcd", encoding="utf-8")
    digest, kept, skipped, _ = snapshots.snapshot(str(path), tmp_path / "blobs")
    assert digest.startswith("sizes:") and kept == {} and skipped == ["."]
    assert snapshots.snapshot(str(tmp_path / "missing")) == (None, {}, [], [])
    monkeypatch.setattr(snapshots, "HASH_CAP", 100)
    path.chmod(0o755)
    assert snapshots.snapshot(str(path), tmp_path / "blobs").executable == ["."]


def _transfer(name: str) -> Any:
    from schu_colab.files import Transfer
    return Transfer("push", "up", name, "x", "/content/x", "file")


def test_setup_keeps_the_recipe_and_the_compiled_script(remote: list[Any], tmp_path: Path,
                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    from schu_colab import machine_setup
    recipe = tmp_path / "tiny.yaml"
    recipe.write_text("pip: [rich]\n", encoding="utf-8")
    ran = []
    report = machine_setup.SetupReport("s1", "setup-tiny", ["tiny"], [], 1, 0.1, 0)
    monkeypatch.setattr(machine_setup, "run_setup_script", lambda session, recipes, script, out: ran.append(script)
                        or report)
    assert cli.main(["setup", "s1", str(recipe)]) == 0
    [step] = _steps()
    sha = step["contents"][str(recipe)]["."]
    assert step["files"][str(recipe)] == f"sha256:{sha}"
    assert (steplog.blobs_dir() / step["vm"]["setup_script"]).read_text(encoding="utf-8") == ran[0]


def test_a_job_start_logs_its_job_and_vm_line_as_soon_as_it_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = []

    def run_script(session: Any, script: str, what: str, cwd: Any = None) -> str:
        seen.append([line["kind"] for line in steplog.read_lines("s1")])
        return ""

    monkeypatch.setattr(jobs, "run_script", run_script)
    monkeypatch.setattr("schu_colab.ssh.Session.connect", lambda self: None)  # SSH opens
    monkeypatch.setattr(jobs, "status", lambda session, job_id: (seen.append(
        [line["kind"] for line in steplog.read_lines("s1")]), JobStatus(job_id, "running"))[1])
    assert cli.main(["job", "start", "s1", "--id", "j1", "--", "sleep", "9"]) == 0
    assert seen == [["step"], ["step", "job"]]
    [step] = _steps()
    assert step["job"] == "j1" and step["vm_line"] == "sleep 9"


def test_distill_keeps_the_shipped_scripts(fake_vm: dict[str, Any]) -> None:
    assert cli.main(["distill", "s1", "prune", "--json", "--", "--model", "m", "--out", "o", "--data", "d"]) == 0
    [step] = _steps()
    assert step["job"].startswith("prune-") and step["out"] == "o"
    kept = step["vm"]["scripts"]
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
    [step] = _steps()
    assert step["train_steps"] == 342
    target = tmp_path / "run.yaml"
    assert cli.main(["log", "s1", "--save", str(target)]) == 0
    assert target.stat().st_mode & 0o777 == 0o600
    saved = yaml.safe_load(target.read_text(encoding="utf-8"))
    assert saved["steps"][0]["replay_with"] == [{"replace": ["--minutes", "1"], "with": ["--steps", "342"]}]
    document = replayfile.load(target)
    assert replayfile.apply(document.steps[0], "s2", 1)[-2:] == ["--steps", "342"]
    shell = tmp_path / "run.sh"
    assert cli.main(["log", "s1", "--save", str(shell)]) == 0
    assert shell.stat().st_mode & 0o777 == 0o700
    text = shell.read_text(encoding="utf-8")
    assert "# recorded with --minutes 1; --steps 342 is what that run took" in text
    assert 'schu-colab distill "$name" train --wait -- --teacher t' in text and text.rstrip().endswith("--steps 342")


def test_save_reads_job_states_and_step_counts_while_the_run_lasts(fake_vm: dict[str, Any], tmp_path: Path,
                                                                   monkeypatch: pytest.MonkeyPatch,
                                                                   capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["distill", "s1", "train", "--id", "tr1", "--json", "--", *TRAIN]) == 0
    assert cli.main(["distill", "s1", "prune", "--id", "pr1", "--json", "--", "--model", "m", "--out", "o",
                     "--data", "d"]) == 0
    listings = []

    def listed(session: Any) -> list[JobStatus]:
        listings.append(session.name)
        return [JobStatus("tr1", "done", 0, started=10.0, ended=99.0), JobStatus("pr1", "done", 1, started=1.0,
                                                                              ended=2.0)]

    monkeypatch.setattr("schu_colab.jobs.jobs", listed)
    monkeypatch.setattr("schu_colab.ssh.Session.connect", lambda self: None)  # SSH opens
    monkeypatch.setattr("schu_colab.ssh.Session.run", lambda self, command, **kwargs: Result(
        0, json.dumps({"steps": 77, "mtime": 98.5}) + "\n", "", 0.1))
    target = tmp_path / "run.yaml"
    capsys.readouterr()
    assert cli.main(["log", "s1", "--save", str(target)]) == 0
    out = capsys.readouterr().out
    assert listings == ["s1"]  # one listing for both jobs
    assert "--steps, '77'" in target.read_text(encoding="utf-8") and "prune" not in target.read_text(encoding="utf-8")
    assert "left out log step 2 (distill prune): it failed, job exit 1" in out
    assert "(job pr1 done, exit 1)" in out
    assert [line["kind"] for line in steplog.read_lines("s1")].count("result") == 2
    assert cli.main(["log", "s1", "--save", str(target), "--force"]) == 0
    assert listings == ["s1"]  # nothing missing any more: the session is not asked again
    monkeypatch.setattr("schu_colab.ssh.Session.run", lambda self, command, **kwargs: Result(
        0, json.dumps({"steps": 5, "mtime": 500.0}) + "\n", "", 0.1))  # written by a later job: not this one
    assert steplog.fetch_train_steps("s1", "/content/o", 10.0, 99.0) is None
    assert steplog.fetch_train_steps("s1", "/content/o", None, 99.0) is None


def test_no_step_count_keeps_minutes_and_says_nothing(fake_vm: dict[str, Any], tmp_path: Path,
                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    assert cli.main(["distill", "s1", "train", "--id", "tr1", "--json", "--", *TRAIN]) == 0
    ledger.append({"event": "stop", "name": "s1", "time": ledger.stamp(ledger.utc_now())})  # the run has ended

    def no_call(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("the session was asked after its run ended")

    monkeypatch.setattr("schu_colab.jobs.jobs", no_call)
    target = tmp_path / "run.yaml"
    assert cli.main(["log", "s1", "--save", str(target)]) == 0
    assert "replay_with" not in target.read_text(encoding="utf-8")


TRICKY = ["", " ", "yes", "no", "null", "~", "1", "1e3", "0x1F", "--", "-", "- a", "a: b", "#c", "'q'", '"d"', "a\nb",
          "tab\there", "{name}", "{{name}}", "{name}x", "[x]", "{a: 1}", "é ü 日本", "\x85nel", "a b", "*star",
          "&anchor", "!tag", "%", "@at", "`tick`", "\\"]


def _line(argv: list[str], name_at: int, **more: Any) -> dict[str, Any]:
    return {"kind": "step", "argv": argv, "name_at": name_at, "ok": True, "ended": "t", "command": argv[0],
            "version": "0.1.0", "commit": "abc", "dirty": False, **more}


def test_yaml_round_trip_reproduces_argument_lists_exactly(tmp_path: Path) -> None:
    lines = [_line(["run", "s1", "--cwd", "--", "--", *TRICKY], 1),
             _line(["--json", "push", "s1", "a b.txt", ""], 2, files={"a b.txt": "sha256:00"})]
    run = steplog.LogRun(1, "2026-01-01T00:00:00+00:00", "2026-01-01T00:00:00+00:00", None,
                         {"hardware": "L4", "shape": "Standard"}, lines)
    document, left_out, notes = replayfile.from_run("s1", run)
    path = tmp_path / "r.yaml"
    path.write_text(replayfile.dump_yaml(document), encoding="utf-8")
    loaded = replayfile.load(path)
    assert replayfile.apply(loaded.steps[0], "s9", 1) == ["run", "s9", "--cwd", "--", "--", *TRICKY]
    assert replayfile.apply(loaded.steps[1], "s9", 2) == ["push", "s9", "a b.txt", ""]
    assert loaded.steps[1].files == {"a b.txt": "sha256:00"} and loaded.machine == run.machine
    assert left_out == [] and notes == []


def test_the_shell_file_quotes_every_word_and_waits_for_jobs(tmp_path: Path) -> None:
    lines = [_line(["run", "s1", "--", "echo", "it's", "$HOME", "", "{name}"], 1),
             _line(["job", "start", "s1", "--", "sleep 1"], 2, command="job start"),
             _line(["job", "kill", "s1", "x"], 2, command="job kill"),
             _line(["run", "s1", "--", "false"], 1, ok=False)]
    run = steplog.LogRun(1, "k", "k", None, None, lines)
    document, left_out, _ = replayfile.from_run("s1", run)
    assert [note.split(" (")[0] for note in left_out] == ["log step 3", "log step 4"]
    text = replayfile.dump_shell(document)
    assert text.startswith("#!/usr/bin/env bash\n") and "set -euo pipefail\n" in text
    assert "secrets" in text and "schu-colab new NAME --gpu L4|G4" in text
    assert "schu-colab run \"$name\" -- echo 'it'\"'\"'s' '$HOME' '' '{name}'\n" in text
    assert 'id=$(schu-colab job start "$name" -- \'sleep 1\')\nschu-colab job wait "$name" "$id"\n' in text
    script = tmp_path / "r.sh"
    script.write_text(text, encoding="utf-8")
    assert subprocess.run(["bash", "-n", str(script)], check=False).returncode == 0
    words = shlex.split(text.splitlines()[-3].replace('"$name"', "s1"))
    assert words == ["schu-colab", "run", "s1", "--", "echo", "it's", "$HOME", "", "{name}"]
    assert len(replayfile.from_run("s1", run, failed=True)[0].steps) == 3


def test_interrupted_steps_and_resumed_training_are_noted() -> None:
    lines = [{"kind": "step", "argv": ["run", "s1", "--", "x"], "name_at": 1, "command": "run"},
             _line(["distill", "s1", "train", "--", "--out", "o", "--steps", "9"], 1, command="distill train",
                   job="t1", ok=None, interrupted="Ctrl-C"),
             _line(["distill", "s1", "train", "--", "--out", "p"], 1, command="distill train", ok=False),
             _line(["distill", "s1", "train", "--", "--out", "p", "--resume"], 1, command="distill train")]
    document, left_out, notes = replayfile.from_run("s1", steplog.LogRun(1, "k", "k", None, None, lines))
    assert left_out == ["log step 1 (run): interrupted before it started a job",
                        "log step 3 (distill train): it failed"]
    assert notes == ["log step 2 (distill train) was interrupted after it started job t1; it is kept",
                     "log step 4 (distill train) resumes the checkpoints of log step 3, which is left out"]
    assert len(document.steps) == 2


def test_a_step_selection_keeps_only_those_steps_and_their_rules() -> None:
    lines = [_line(["distill", "s1", "train", "--", "--out", "p"], 1, command="distill train"),
             _line(["run", "s1", "--", "a"], 1),
             _line(["run", "s1", "--", "b"], 1, ok=False),
             _line(["distill", "s1", "train", "--", "--out", "p", "--resume"], 1, command="distill train"),
             _line(["run", "s1", "--", "c"], 1)]
    run = steplog.LogRun(1, "k", "k", None, None, lines)
    document, left_out, notes = replayfile.from_run("s1", run, numbers={2, 3, 4})
    assert [step.command[-1] for step in document.steps] == ["a", "--resume"]
    assert left_out == ["log step 3 (run): it failed"]
    assert notes == ["log step 4 (distill train) resumes the checkpoints of log step 1, which is left out"]
    assert len(replayfile.from_run("s1", run, failed=True, numbers={3, 5})[0].steps) == 2


def test_log_save_steps_saves_the_chosen_steps_and_refuses_bad_lists(remote: list[Any], tmp_path: Path,
                                                                     monkeypatch: pytest.MonkeyPatch,
                                                                     capsys: pytest.CaptureFixture[str]) -> None:
    for word in ("a", "b", "c", "d"):
        assert cli.main(["run", "s1", "--", "echo", word]) == 0
    target = tmp_path / "part.yaml"
    capsys.readouterr()
    assert cli.main(["log", "s1", "--save", str(target), "--steps", "1,3-4", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["steps_saved"] == 3
    assert [step.command[-1] for step in replayfile.load(target).steps] == ["a", "c", "d"]
    shell = tmp_path / "part.sh"
    assert cli.main(["log", "s1", "--save", str(shell), "--steps", " 2 "]) == 0
    assert "echo b" in shell.read_text(encoding="utf-8") and "echo a" not in shell.read_text(encoding="utf-8")
    for bad, message in (("0", "has steps 1 to 4"), ("2-5", "has steps 1 to 4"), ("3-1", "runs backwards"),
                         ("1,,2", "is not a step number"), ("x", "is not a step number"), ("1-2-3", "a range"),
                         ("\u00b2", "is not a step number"), ("\u0662", "is not a step number")):
        assert cli.main(["log", "s1", "--save", str(tmp_path / "bad.yaml"), "--steps", bad]) == 2
        err = capsys.readouterr().err
        assert message in err and "next: schu-colab log s1 --run 1" in err
    assert not (tmp_path / "bad.yaml").exists()
    assert cli.main(["log", "s1", "--steps", "1"]) == 2
    assert "--steps chooses the steps --save writes" in capsys.readouterr().err
    assert cli.main(["log", "--steps", "1"]) == 2
    assert "--run, --save and --steps need a session NAME" in capsys.readouterr().err

    def no_listing(session: Any) -> list[Any]:
        raise AssertionError("the session was asked about a step that was not chosen")

    monkeypatch.setattr("schu_colab.jobs.jobs", no_listing)
    assert cli.main(["job", "start", "s1", "--id", "j1", "--", "sleep", "1"]) == 0
    assert cli.main(["log", "s1", "--save", str(tmp_path / "one.yaml"), "--steps", "1"]) == 0


@pytest.mark.parametrize("target", ["b.yaml", "b.py"])
def test_a_selection_whose_steps_are_all_left_out_says_why(tmp_path: Path, target: str) -> None:
    lines = [_line(["run", "s1", "--", "a"], 1, cwd="/x", vm_line="a"),
             _line(["run", "s1", "--", "b"], 1, cwd="/x", vm_line="b", ok=False),
             _line(["job", "kill", "s1", "j1"], 2, command="job kill")]
    run = steplog.LogRun(1, "k", "k", None, None, lines)
    path = tmp_path / target
    with pytest.raises(SchuColabError) as failed:
        logcommand.save("s1", run, path, steps="2")
    assert failed.value.message == ("the chosen log steps of run 1 of s1 were all left out: "
                                    "log step 2 (run): it failed")
    assert failed.value.next_command == f"schu-colab log s1 --run 1 --save {path} --steps 2 --failed"
    with pytest.raises(SchuColabError) as killed:
        logcommand.save("s1", run, path, steps="3")
    assert "log step 3 (job kill)" in killed.value.message and killed.value.next_command == "schu-colab log s1 --run 1"
    assert not path.exists()


def test_refresh_asks_only_about_the_chosen_steps(monkeypatch: pytest.MonkeyPatch) -> None:
    train = _line(["distill", "s1", "train", "--", *TRAIN], 1, command="distill train", id="t", job="tr1",
                  job_state="done", job_exit=0)
    run = steplog.LogRun(1, "k", "k", None, None, [train, _line(["run", "s1", "--", "a"], 1, id="r")])
    asked: list[str] = []
    monkeypatch.setattr(steplog, "current_run", lambda name: "k")
    monkeypatch.setattr("schu_colab.ssh.Session.connect", lambda self: None)  # SSH opens
    monkeypatch.setattr("schu_colab.jobs.jobs", lambda session: asked.append(session.name) or [])
    steplog.refresh("s1", run, {2})
    assert asked == []
    steplog.refresh("s1", run)
    assert asked == ["s1"]


@pytest.mark.parametrize("text, message", [
    ("steps:\n- {command: [run, '{name}'], bogus: 1}\n", "unknown keys bogus"),
    ("machine: L4\nsteps:\n- {command: [run, '{name}']}\n", "machine must be"),
    ("steps:\n- {command: [run, '{name}'], files: {a: 3}}\n", "files must map"),
    ("schu_colab: 3\nsteps:\n- {command: [run, '{name}']}\n", "schu_colab must be"),
])
def test_load_refuses_malformed_files(tmp_path: Path, text: str, message: str) -> None:
    path = tmp_path / "r.yaml"
    path.write_text("schu_colab_replay: 1\n" + text, encoding="utf-8")
    with pytest.raises(SchuColabError, match=message):
        replayfile.load(path)


def test_log_lists_sessions_and_runs_and_saves_with_care(remote: list[Any], tmp_path: Path,
                                                         capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["log"]) == 0
    assert capsys.readouterr().out.strip() == "no steps logged"
    cli.main(["run", "s1", "--", "echo", "hi"])
    capsys.readouterr()
    assert cli.main(["log", "--json"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert listed["sessions"][0]["name"] == "s1" and listed["sessions"][0]["runs"][0]["steps"] == 1
    assert cli.main(["log", "s1"]) == 0
    assert "schu-colab run s1 -- echo hi" in capsys.readouterr().out
    for bad in ("run.txt", "run"):
        assert cli.main(["log", "s1", "--save", str(tmp_path / bad)]) == 2
        assert ".yaml, .yml, .sh, .py" in capsys.readouterr().err
    target = tmp_path / "run.yml"
    assert cli.main(["log", "s1", "--save", str(target)]) == 0
    assert "secrets" in capsys.readouterr().out
    assert "replay only files you trust" in target.read_text(encoding="utf-8")
    assert cli.main(["log", "s1", "--save", str(target)]) == 2
    assert "--force" in capsys.readouterr().err
    target.chmod(0o644)
    assert cli.main(["log", "s1", "--save", str(target), "--force"]) == 0
    assert target.stat().st_mode & 0o777 == 0o600
    assert cli.main(["log", "s1", "--run", "2"]) == 2
    assert cli.main(["log", "nobody"]) == 2
    assert [step["command"] for step in _steps()] == ["run"]  # log itself is not logged


def test_a_step_over_the_kernel_route_is_logged_with_its_route_and_saved_without_it(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from schu_colab import kernel
    monkeypatch.setattr(kernel.KernelSession, "prepare", lambda self: None)
    monkeypatch.setattr(kernel.KernelSession, "run", lambda self, command, cwd=None, timeout=None, echo=False,
                        repeatable=False: Result(0, "", "", 0.1))
    assert cli.main(["run", "s1", "--route", "kernel", "--", "echo", "hi"]) == 0
    [step] = _steps()
    assert step["route"] == "kernel" and step["vm_line"] == "cd /content || exit 3; echo hi"
    capsys.readouterr()
    assert cli.main(["log", "s1"]) == 0
    assert "schu-colab run s1 --route kernel -- echo hi  (kernel route)" in capsys.readouterr().out
    for name in ("r.yaml", "r.sh", "r.py"):
        assert cli.main(["log", "s1", "--save", str(tmp_path / name)]) == 0
    assert yaml.safe_load((tmp_path / "r.yaml").read_text(encoding="utf-8"))["steps"][0]["command"] == \
        ["run", "{name}", "--", "echo", "hi"]
    shell = (tmp_path / "r.sh").read_text(encoding="utf-8")
    assert 'schu-colab run "$name" -- echo hi\n' in shell and "--route" not in shell.split("set -euo")[1]
    assert "(SCHU_COLAB_ROUTE, else auto: SSH, and colab exec when Colab refuses SSH with HTTP 403)" in shell
    assert "cd /content || exit 3; echo hi" in (tmp_path / "r.py").read_text(encoding="utf-8")
