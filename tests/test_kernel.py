"""The kernel route: cells, the lock, repeats, detached commands, ``run`` and ``job`` through ``colab exec``, and
the route choice. A fake ``colab exec`` runs each cell with this computer's Python (so the VM-side scripts run for
real, against ``tmp_path``)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from schu_colab import cli, jobs, kernel, routes, ssh
from schu_colab.errors import SchuColabError
from schu_colab.process import CommandResult


class LocalKernel:
    """A fake ``colab exec``: runs the cell file with this Python. ``drop`` lists tries (counted from 0) whose
    answer is lost after the cell ran; ``calls`` counts calls, ``overlaps`` calls that ran while another did."""

    def __init__(self) -> None:
        self.calls = 0
        self.drop: set[int] = set()
        self.running = 0
        self.overlaps = 0
        self.args: list[list[str]] = []
        self.printed: list[int] = []
        self.guard = threading.Lock()

    def run_command(self, args: list[str], timeout_seconds: float) -> CommandResult:
        assert args[1:3] == ["exec", "-s"] and "--timeout" in args
        self.args.append(args)
        with self.guard:
            call = self.calls
            self.calls += 1
            self.running += 1
            self.overlaps += self.running > 1
        try:
            done = subprocess.run([sys.executable, args[args.index("-f") + 1]], capture_output=True, text=True,
                                  timeout=timeout_seconds, check=False)
        finally:
            with self.guard:
                self.running -= 1
        if call in self.drop:
            return CommandResult(1, "RuntimeError: Connection was lost\n")
        self.printed.append(len(done.stdout + done.stderr))  # what the colab CLI would copy into its history file
        return CommandResult(done.returncode, done.stdout + done.stderr)


@pytest.fixture
def local(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> LocalKernel:
    fake = LocalKernel()
    monkeypatch.setattr(kernel, "run_command", fake.run_command)
    monkeypatch.setattr(kernel.sessions, "colab_program", lambda: "/usr/bin/colab")
    monkeypatch.setattr(kernel.sessions, "session_status", lambda name: None)
    monkeypatch.setattr(jobs, "RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setattr(jobs, "JOBS_DIR", str(tmp_path / "jobs"))
    monkeypatch.setattr(kernel, "DEFAULT_CWD", str(tmp_path))
    monkeypatch.setattr(jobs, "DEFAULT_CWD", str(tmp_path))
    monkeypatch.setattr(kernel, "FOLLOW_MAX_PAUSE", 0.2)
    return fake


def _no_pause(seconds: float) -> None:
    pass


def _session(**kwargs: Any) -> kernel.KernelSession:
    return kernel.KernelSession("sc4", say=lambda line: None, sleep=lambda seconds: time.sleep(min(seconds, 0.05)),
                                **kwargs)


# -- one cell ---------------------------------------------------------------------------------------

def test_a_snippet_returns_exit_stdout_and_stderr_and_binds_no_name(local: LocalKernel) -> None:
    answer = kernel.run_snippet("sc4", "echo out; echo err >&2; exit 6", 10.0, say=lambda line: None)
    assert answer == kernel.Answer(6, "out\n", "err\n")
    source = kernel.cell_source("x = 1", "t")
    assert "exec('x = 1', {'__name__': 'schu_colab_cell'})" in source
    assert local.args[0][-2:] == ["--timeout", f"{10.0 + 10.0 + kernel.IDLE_SLACK:g}"]


def test_a_snippet_past_its_limit_is_killed_with_124(local: LocalKernel) -> None:
    started = time.monotonic()
    answer = kernel.run_snippet("sc4", "echo a; sleep 30; echo b", 1.0, say=lambda line: None)
    assert answer.exit == 124 and answer.stdout == "a\n" and "timed out after 1 s" in answer.stderr
    assert time.monotonic() - started < 15


def test_a_cell_whose_marks_are_lost_is_sent_again_after_a_pause_without_the_lock(local: LocalKernel,
                                                                                   tmp_path: Path) -> None:
    local.drop = {0, 1}
    pauses: list[float] = []
    said: list[str] = []

    def pause(seconds: float) -> None:
        with kernel.session_lock("sc4", wait=0):  # free during the pause
            pauses.append(seconds)

    answer = kernel.run_snippet("sc4", f"echo once >> {tmp_path}/count; cat {tmp_path}/count", 10.0, say=said.append, sleep=pause)
    assert local.calls == 3 and pauses == list(kernel.RETRY_PAUSES[:2])
    assert answer.stdout.count("once") == 3  # the snippet ran three times: it must be safe to repeat
    assert "Connection was lost" in said[0]


def test_a_cell_that_never_answers_raises_with_the_last_reason(local: LocalKernel) -> None:
    local.drop = set(range(kernel.CELL_TRIES))
    with pytest.raises(SchuColabError) as error:
        kernel.run_snippet("sc4", "true", 10.0, say=lambda line: None, sleep=_no_pause)
    assert local.calls == kernel.CELL_TRIES
    assert "did not complete a cell in 4 colab exec calls" in error.value.message
    assert "Connection was lost" in error.value.message and error.value.next_command == "schu-colab status sc4"


def test_a_lost_session_and_a_raising_cell_are_not_repeated(monkeypatch: pytest.MonkeyPatch,
                                                            local: LocalKernel) -> None:
    with pytest.raises(SchuColabError, match="raised: ZeroDivisionError"):
        kernel.exec_cell("sc4", "1 / 0", 10.0, say=lambda line: None, sleep=_no_pause)
    assert local.calls == 1
    monkeypatch.setattr(kernel, "run_command", lambda args, timeout: CommandResult(
        1, "[colab] Session 'sc4' appears to be lost (404/401). Cleaning up.\n"))
    with pytest.raises(SchuColabError) as error:
        kernel.exec_cell("sc4", "pass", 10.0, say=lambda line: None, sleep=_no_pause)
    assert error.value.kind == kernel.GONE and error.value.next_command == "schu-colab list"


def test_every_call_has_a_time_limit_and_holds_the_lock_only_while_it_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[float] = []

    def run_command(args: list[str], timeout_seconds: float) -> CommandResult:
        with pytest.raises(SchuColabError) as busy:
            with kernel.session_lock("sc4", wait=0):
                pass
        assert busy.value.kind == kernel.BUSY
        seen.append(timeout_seconds)
        return CommandResult(124, "(timed out)")

    monkeypatch.setattr(kernel, "run_command", run_command)
    monkeypatch.setattr(kernel.sessions, "colab_program", lambda: "/usr/bin/colab")
    with pytest.raises(SchuColabError):
        kernel.exec_cell("sc4", "pass", 20.0, say=lambda line: None, sleep=_no_pause)
    assert seen == [20.0 + kernel.STARTUP_SECONDS] * kernel.CELL_TRIES
    with kernel.session_lock("sc4", wait=0):  # left free
        pass


def test_the_lock_records_its_holder_says_a_long_wait_and_names_it_when_busy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(kernel.sys, "argv", ["schu-colab", "run", "sc4"])
    now = [0.0]
    said: list[str] = []

    def sleep(seconds: float) -> None:
        now[0] += seconds

    with kernel.session_lock("sc4"):
        pid, command = kernel.lock_holder(kernel.lock_file("sc4"))
        assert (pid, command) == (os.getpid(), "schu-colab run sc4")
        with pytest.raises(SchuColabError) as busy:  # flock locks per open file: a second open waits like another process
            with kernel.session_lock("sc4", wait=8.0, say=said.append, sleep=sleep, clock=lambda: now[0]):
                pass
    assert said == [f"waiting for the colab exec lock of sc4, held by pid {os.getpid()} (schu-colab run sc4) "
                    "(up to 8 s)"]
    assert busy.value.kind == kernel.BUSY and busy.value.next_command == f"ps -o pid,etime,args -p {os.getpid()}"
    assert kernel.lock_holder(kernel.lock_file("sc4")) == (None, "")  # cleared on release


def test_a_waiting_caller_gets_its_turn_while_a_backlog_is_read(local: LocalKernel, monkeypatch: pytest.MonkeyPatch,
                                                                tmp_path: Path) -> None:
    monkeypatch.setattr(jobs, "KERNEL_LOG_CHUNK", 3072)
    monkeypatch.setattr(jobs, "KERNEL_BACKLOG_PAUSE", 0.3)
    runs = tmp_path / "runs"
    started = kernel.start_detached("sc4", "head -c 12000 /dev/zero | tr '\\0' x; echo", "run-000000-0000000c",
                                    str(tmp_path), str(runs), say=lambda line: None)
    assert started.exit == 0
    while not (runs / "run-000000-0000000c" / "exit").exists():
        time.sleep(0.02)
    ended: dict[str, float] = {}

    def reader() -> None:
        kernel.follow("sc4", "run-000000-0000000c", str(runs), say=lambda line: None)
        ended["reader"] = time.monotonic()

    thread = threading.Thread(target=reader)
    thread.start()
    while local.calls < 3:  # the reader is into its backlog of 4 reads
        time.sleep(0.01)
    kernel.run_snippet("sc4", "true", 10.0, say=lambda line: None)
    ended["other"] = time.monotonic()
    thread.join()
    assert ended["other"] < ended["reader"]


def test_two_callers_at_once_take_turns(local: LocalKernel) -> None:
    results: list[kernel.Answer] = []

    def call(word: str) -> None:
        results.append(kernel.run_snippet("sc4", f"sleep 0.3; echo {word}", 10.0, say=lambda line: None))

    threads = [threading.Thread(target=call, args=(word,)) for word in ("a", "b")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(result.stdout for result in results) == ["a\n", "b\n"] and local.overlaps == 0


# -- detached commands and run ----------------------------------------------------------------------

def test_run_streams_the_log_and_returns_the_exit_code(local: LocalKernel, capsys: pytest.CaptureFixture[str],
                                                       tmp_path: Path) -> None:
    result = _session().run("echo one; sleep 0.6; echo two >&2; exit 3", echo=True)
    assert (result.exit, result.stdout, result.stderr) == (3, "one\ntwo\n", "")
    assert capsys.readouterr().out == "one\ntwo\n"
    [folder] = (tmp_path / "runs").iterdir()
    assert folder.name.startswith("run-") and (folder / "exit").read_text(encoding="utf-8") == "3\n"


def test_a_repeated_start_cell_starts_nothing_twice(local: LocalKernel, tmp_path: Path) -> None:
    local.drop = {0}  # the start cell ran but its answer was lost
    result = _session().run(f"echo ran >> {tmp_path}/starts")  # ended before the repeat: only the mark saves it
    assert result.exit == 0 and local.calls >= 3
    assert (tmp_path / "starts").read_text(encoding="utf-8") == "ran\n"


def test_run_in_a_missing_folder_exits_3_and_a_timeout_names_the_command_that_stops_it(
        local: LocalKernel, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    missing = _session().run("true", cwd=str(tmp_path / "nowhere"))
    assert missing.exit == ssh.NO_CWD and "nowhere" in missing.stderr
    slow = _session().run("sleep 30", timeout=1.0)
    assert slow.exit == 124 and "goes on running on the VM" in slow.stderr
    [folder] = (tmp_path / "runs").iterdir()
    assert f"`schu-colab job kill sc4 {folder.name}` stops it" in slow.stderr
    assert cli.main(["job", "kill", "sc4", "--route", "kernel", folder.name]) == 0
    assert capsys.readouterr().out.startswith(f"{folder.name} done exit 143 killed")


def test_ctrl_c_names_the_command_that_stops_it(local: LocalKernel, monkeypatch: pytest.MonkeyPatch,
                                                capsys: pytest.CaptureFixture[str]) -> None:
    def interrupted(*args: Any, **kwargs: Any) -> Any:
        raise KeyboardInterrupt

    monkeypatch.setattr(kernel, "follow", interrupted)
    with pytest.raises(KeyboardInterrupt):
        _session().run("sleep 30")
    note = capsys.readouterr().err
    job_id = note.split("job kill sc4 ", 1)[1].split("`", 1)[0]
    assert "(interrupted; the command may go on running on the VM" in note
    assert jobs.kill(_session(), job_id).killed


def test_a_new_run_deletes_run_folders_that_ended_a_day_ago(local: LocalKernel, tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    old_day = time.time() - (jobs.RUN_KEEP_HOURS + 1) * 3600
    for name, ended in (("run-000000-0000000a", True), ("run-000000-0000000b", False)):
        (runs / name).mkdir(parents=True)
        if ended:
            (runs / name / "exit").write_text("0\n", encoding="utf-8")
        for path in (runs / name, *(runs / name).iterdir()):
            os.utime(path, (old_day, old_day))
    result = _session().run("true")
    assert result.exit == 0
    left = sorted(path.name for path in runs.iterdir())
    assert "run-000000-0000000a" not in left and "run-000000-0000000b" in left and len(left) == 2


def test_a_long_log_reaches_the_cells_gzip_compressed(local: LocalKernel) -> None:
    result = _session().run("for i in $(seq 4000); do echo step $i loss 0.25 lr 0.0001; done")
    assert result.exit == 0 and len(result.stdout) > 100_000
    assert sum(local.printed) < len(result.stdout) / 4


def test_a_repeatable_command_runs_in_one_cell(local: LocalKernel) -> None:
    result = _session().run(["echo", "a b"], repeatable=True)
    assert (result.exit, result.stdout) == (0, "a b\n") and local.calls == 1


def test_jobs_over_the_kernel_route_use_the_job_layout(local: LocalKernel) -> None:
    session = _session()
    job = jobs.start(session, "echo hello; sleep 0.2; exit 4", job_id="k1")
    assert job.state in ("running", "done")
    done = jobs.wait(session, "k1", sleep=lambda seconds: time.sleep(0.1))
    assert (done.state, done.exit_code) == ("done", 4)
    chunk = jobs.logs(session, "k1")
    assert chunk.text == "hello\n" and chunk.complete and chunk.exit_code == 4
    assert [found.id for found in jobs.jobs(session)] == ["k1"]
    long = jobs.start(session, "sleep 30", job_id="k2")
    assert long.running
    killed = jobs.kill(session, "k2")
    assert killed.state == "done" and killed.killed and killed.exit_code in (143, 137)
    with pytest.raises(SchuColabError, match="job k1 already exists"):  # a new start under a taken id
        jobs.start(session, "echo hello; sleep 0.5; exit 4", job_id="k1")


def test_a_retried_job_start_of_an_ended_job_is_not_refused(local: LocalKernel) -> None:
    local.drop = {0}  # the start cell ran (the job even ended) but its answer was lost
    job = jobs.start(_session(), "true", job_id="quick")
    assert job.id == "quick" and local.calls >= 2


# -- the route choice --------------------------------------------------------------------------------

def test_the_route_comes_from_the_option_then_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    assert routes.chosen_route(None) == "auto"
    monkeypatch.setenv(routes.ROUTE_ENV, "kernel")
    assert routes.chosen_route(None) == "kernel" and routes.chosen_route("ssh") == "ssh"
    monkeypatch.setenv(routes.ROUTE_ENV, "carrier-pigeon")
    with pytest.raises(SchuColabError, match="is not a route"):
        routes.chosen_route(None)


def test_auto_takes_the_kernel_route_only_after_a_403(monkeypatch: pytest.MonkeyPatch) -> None:
    said: list[str] = []
    outcome: dict[str, Any] = {"error": None}

    def connect(self: ssh.Session) -> None:
        if outcome["error"]:
            raise outcome["error"]

    monkeypatch.setattr(ssh.Session, "connect", connect)
    assert routes.open_session("sc4", None, said.append).route == "ssh" and said == []
    outcome["error"] = ssh.open_error("sc4", 255, "", "[colab] Forbidden (HTTP 403): the server refused this request")
    session = routes.open_session("sc4", "auto", said.append)
    assert isinstance(session, kernel.KernelSession) and session.listed
    assert said == ["route: kernel (colab exec) to sc4: Colab refuses SSH with HTTP 403"]
    outcome["error"] = SchuColabError("no session named 'sc4'", "schu-colab list")
    with pytest.raises(SchuColabError, match="no session named"):
        routes.open_session("sc4", "auto", said.append)
    outcome["error"] = ssh.open_error("sc4", 255, "", "[colab] Forbidden (HTTP 403)")
    assert routes.open_session("sc4", "ssh", said.append).route == "ssh"  # ssh does not connect here


def test_the_kernel_route_checks_the_listing_first(monkeypatch: pytest.MonkeyPatch) -> None:
    def unlisted(name: str) -> None:
        raise SchuColabError(f"no session named {name!r}", "schu-colab list")

    monkeypatch.setattr(kernel.sessions, "session_status", unlisted)
    monkeypatch.setattr(kernel, "run_command", lambda args, timeout: pytest.fail("colab exec before the listing check"))
    with pytest.raises(SchuColabError, match="no session named"):
        routes.open_session("sc4", "kernel", lambda line: None)


def test_cli_run_and_job_report_the_route(local: LocalKernel, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["run", "sc4", "--route", "kernel", "--json", "--", "echo hi; exit 3"]) == 3
    captured = capsys.readouterr()
    result = json.loads(captured.out)
    assert (result["route"], result["exit"], result["stdout"]) == ("kernel", 3, "hi\n")
    assert "route: kernel (colab exec) to sc4" in captured.err
    assert cli.main(["job", "start", "sc4", "--route", "kernel", "--id", "c1", "--json", "--", "true"]) == 0
    assert json.loads(capsys.readouterr().out)["route"] == "kernel"
    assert cli.main(["job", "wait", "sc4", "c1", "--route", "kernel"]) == 0
    assert capsys.readouterr().out.startswith("c1 done exit 0")
