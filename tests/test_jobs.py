"""Detached jobs: the shell snippets (checked as text and run by a local ``bash``), parsing, wait and the CLI."""

from __future__ import annotations

import base64
import gzip
import json
import os
import shlex
import subprocess
import time
from pathlib import Path
from typing import Any

import pytest

from schu_colab import JobStatus, Result, cli, jobs, sessions
from schu_colab.errors import SchuColabError
from schu_colab.sessions import SessionInfo
from schu_colab.ssh import remote_command


class LocalVm:
    """A stand-in for :class:`schu_colab.Session` whose ``run`` gives the line to a local ``bash``
    with pipes for stdout and stderr: a detached job that kept a pipe open would make ``run`` wait."""

    name = "sc5"
    route = "ssh"

    def __init__(self) -> None:
        self.lines: list[str] = []

    def run(self, command: str, cwd: str | None = None, timeout: float | None = None,
            repeatable: bool = False) -> Result:
        line = remote_command(command, cwd or jobs.DEFAULT_CWD)  # /content does not exist here
        self.lines.append(line)
        start = time.monotonic()
        done = subprocess.run(["bash", "-c", line], capture_output=True, text=True, timeout=timeout, check=False)
        return Result(done.returncode, done.stdout, done.stderr, time.monotonic() - start)


@pytest.fixture
def vm(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Any:
    monkeypatch.setattr(jobs, "JOBS_DIR", str(tmp_path / "jobs"))
    monkeypatch.setattr(jobs, "DEFAULT_CWD", str(tmp_path))
    monkeypatch.setattr(sessions, "list_sessions", lambda note_missing=True: [SessionInfo("sc5", "ep-sc5")])
    local = LocalVm()
    yield local
    for job in jobs.jobs(local):  # no job outlives its test
        if job.running:
            jobs.kill(local, job.id)


def _quick_sleep(seconds: float) -> None:
    time.sleep(0.02)


# -- the snippets as text ---------------------------------------------------------------------------

def test_start_script_detaches_every_fd_after_a_plain_line() -> None:
    script = jobs.start_script("j1", "echo it's $HOME; rm -rf x", "/content/.schu-colab/jobs")
    start = f"\nsetsid nohup bash -c {shlex.quote(jobs.RUNNER)} schu-colab-job \"$d\" > /dev/null 2>&1 < /dev/null &\n"
    assert start in script
    others = script.replace(start, "\n").splitlines()
    assert not [line for line in others if line.rstrip().endswith("&")]  # the only background start
    assert "&&" not in start
    assert "printf '%s\\n' 'echo it'\"'\"'s $HOME; rm -rf x' > \"$d/cmd\"" in script
    assert 'setsid bash "$d/cmd" > "$d/log" 2>&1 < /dev/null &' in jobs.RUNNER


def test_the_session_line_keeps_the_or_exit_shape() -> None:
    line = remote_command(jobs.start_script("j1", "true"), "/content/work")
    assert line.startswith("cd /content/work || exit 3; mkdir -p /content/.schu-colab/jobs || exit 4\n")


@pytest.mark.parametrize("bad", ["", "-x", "a b", "a/b", "x" * 65, "a;b", "..", ".hidden"])
def test_bad_ids_are_refused(bad: str) -> None:
    with pytest.raises(SchuColabError, match="bad job id"):
        jobs.check_id(bad)


def test_new_ids_are_short_and_valid() -> None:
    made = {jobs.new_id() for _ in range(20)}
    assert all(jobs.ID_PATTERN.fullmatch(job_id) and len(job_id) == 11 for job_id in made)
    assert len(made) > 1


# -- parsing ----------------------------------------------------------------------------------------

def _row(job_id: str, pid: str = "42", started: str = "100.0", ended: str = "", exit_code: str = "",
         runner: str = "41", alive: str = "1", killed: str = "0", command: str = "sleep 9") -> str:
    return "\t".join(["job", job_id, pid, started, ended, exit_code, runner, alive, killed, command])


def test_parse_status_states_and_run_times() -> None:
    output = "\n".join([
        _row("b-done", started="110.0", ended="117.5", exit_code="7", alive="0"),
        _row("a-run"),
        _row("c-lost", started="120.0", alive="0"),
        _row("d-new", pid="", started="", runner="", alive="0"),
        "now\t130.25",
    ])
    found = {job.id: job for job in jobs.parse_status(output)}
    assert [job.id for job in jobs.parse_status(output)] == ["a-run", "b-done", "c-lost", "d-new"]
    assert found["a-run"] == JobStatus("a-run", "running", None, 42, 100.0, None, 30.2, "sleep 9")
    assert (found["b-done"].state, found["b-done"].exit_code, found["b-done"].seconds) == ("done", 7, 7.5)
    assert found["c-lost"].state == "lost" and not found["c-lost"].running
    assert found["d-new"].state == "starting" and found["d-new"].running and found["d-new"].seconds is None


def test_parse_logs_holds_back_a_split_character() -> None:
    data = "aé".encode("utf-8")[:2]  # 'a' and the first byte of 'é'
    chunk = jobs.parse_logs("j", f"20 - running b64 10 1.0\n{base64.b64encode(data).decode()}\n")
    assert chunk is not None
    assert (chunk.text, chunk.next_offset, chunk.done, chunk.complete) == ("a", 11, False, False)
    ended = jobs.parse_logs("j", f"12 0 lost gz 10 1.0\n{base64.b64encode(gzip.compress(data)).decode()}\n")
    assert ended is not None and ended.next_offset == 12 and ended.complete and ended.runner == "lost"
    assert jobs.parse_logs("j", "gone\n") is None


@pytest.mark.parametrize(("text", "keep"), [("abc", 3), ("é", 2), ("€", 3), ("😀", 4), ("", 0)])
def test_complete_utf8(text: str, keep: int) -> None:
    data = text.encode("utf-8")
    assert jobs._complete_utf8(data) == keep
    if len(data) > 1 and not text.isascii():
        assert jobs._complete_utf8(data[:-1]) == 0


# -- the snippets run by a local bash ---------------------------------------------------------------

def test_start_returns_at_once_and_kill_records_the_exit(vm: LocalVm) -> None:
    started = time.monotonic()
    job = jobs.start(vm, "echo up; sleep 5; echo never", job_id="slow")
    assert time.monotonic() - started < 1.5  # the pipes closed although the job sleeps 5 s
    assert job.cmd == "echo up; sleep 5; echo never"
    assert job.state == "running" and job.pid and job.exit_code is None
    assert [listed.id for listed in jobs.jobs(vm)] == ["slow"]
    killed = jobs.kill(vm, "slow")
    assert (killed.state, killed.exit_code, killed.killed) == ("done", 143, True)
    assert jobs.logs(vm, "slow").text == "up\n"


def test_a_job_records_its_exit_code_log_and_cwd(vm: LocalVm, tmp_path: Path) -> None:
    (tmp_path / "work").mkdir()
    jobs.start(vm, ["sh", "-c", "pwd; echo 'two words' >&2; exit 7"], cwd=str(tmp_path / "work"), job_id="j7")
    job = jobs.wait(vm, "j7", timeout=10, sleep=_quick_sleep)
    assert (job.state, job.exit_code, job.killed) == ("done", 7, False)
    assert job.seconds is not None and job.seconds >= 0
    folder = Path(jobs.JOBS_DIR) / "j7"
    assert sorted(path.name for path in folder.iterdir()) == ["cmd", "ended", "exit", "log", "once", "pid",
                                                              "runner", "started"]
    whole = jobs.logs(vm, "j7")
    assert whole.text == f"{tmp_path / 'work'}\ntwo words\n" and whole.complete
    tail = jobs.logs(vm, "j7", whole.next_offset)
    assert (tail.text, tail.next_offset) == ("", whole.next_offset)
    middle = jobs.logs(vm, "j7", len(f"{tmp_path / 'work'}\n"))
    assert middle.text == "two words\n"


def test_logs_from_an_offset_while_running_then_follow(vm: LocalVm) -> None:
    jobs.start(vm, "echo one; while [ ! -e go ]; do sleep 0.02; done; echo two", job_id="f")
    first = jobs.logs(vm, "f")
    for _ in range(100):
        if first.text:
            break
        first = jobs.logs(vm, "f")
    assert (first.text, first.next_offset, first.done) == ("one\n", 4, False)
    (Path(jobs.DEFAULT_CWD) / "go").touch()
    pieces: list[str] = []
    last = jobs.follow(vm, "f", first.next_offset, pieces.append, sleep=_quick_sleep)
    assert "".join(pieces) == "two\n" and last.complete and last.next_offset == 8


def test_an_existing_id_and_a_missing_cwd_are_refused(vm: LocalVm, tmp_path: Path) -> None:
    jobs.start(vm, "true", job_id="once")
    with pytest.raises(SchuColabError, match="already exists"):
        jobs.start(vm, "true", job_id="once")
    with pytest.raises(SchuColabError, match="does not exist"):
        jobs.start(vm, "true", cwd=str(tmp_path / "nope"), job_id="two")


def test_a_retried_start_of_the_running_job_succeeds(vm: LocalVm) -> None:
    first = jobs.start(vm, "sleep 5", job_id="svc", files={"port": "8765"})
    again = jobs.start(vm, "sleep 5", job_id="svc", files={"port": "1"})  # what a reconnect retry does
    assert again.state == "running" and again.pid == first.pid
    assert (Path(jobs.JOBS_DIR) / "svc" / "port").read_text(encoding="utf-8") == "8765"
    with pytest.raises(SchuColabError, match="already exists"):
        jobs.start(vm, "sleep 6", job_id="svc")  # another command under a taken id


def _bash(script: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=30, check=False)


def test_a_start_cut_before_its_runner_is_completed_by_its_repeat(tmp_path: Path) -> None:
    root = tmp_path / "jobs"
    folder = root / "cut"
    folder.mkdir(parents=True)
    (folder / "once").write_text("m1", encoding="utf-8")  # the first try ended right after its mark
    script = jobs.start_script("cut", f"echo ran >> {tmp_path}/runs", str(root), once="m1")
    again = _bash(script)
    assert again.returncode == 0 and again.stdout.strip().isdigit()  # a pid: the runner really started
    for _ in range(250):
        if (folder / "exit").exists():
            break
        time.sleep(0.02)
    assert (tmp_path / "runs").read_text(encoding="utf-8") == "ran\n"
    third = _bash(script)  # one more repeat finds the pid and starts nothing
    assert third.returncode == 0 and third.stdout == again.stdout
    assert (tmp_path / "runs").read_text(encoding="utf-8") == "ran\n"


def test_a_start_from_a_command_file_writes_the_same_cmd_and_deletes_the_file(tmp_path: Path) -> None:
    command = f"echo 'it''s' >> {tmp_path}/runs"
    over_ssh = jobs.start_script("a", command, str(tmp_path / "jobs"), once="m1")
    assert _bash(over_ssh).returncode == 0
    upload = tmp_path / "commands" / "b.sh"
    upload.parent.mkdir()
    upload.write_text(f"{command}\n", encoding="utf-8")
    from_file = jobs.start_script("b", command, str(tmp_path / "jobs"), once="m2", command_file=str(upload))
    assert "it''s" not in from_file and "runs" not in from_file
    started = _bash(from_file)
    assert started.returncode == 0 and started.stdout.strip().isdigit() and not upload.exists()
    assert (tmp_path / "jobs" / "b" / "cmd").read_bytes() == (tmp_path / "jobs" / "a" / "cmd").read_bytes()
    assert _bash(from_file).stdout == started.stdout  # a repeated start cell needs the file no more
    old = tmp_path / "commands" / "old.sh"
    old.write_text("x", encoding="utf-8")
    os.utime(old, (time.time() - 25 * 3600,) * 2)
    fresh = tmp_path / "commands" / "fresh.sh"
    fresh.write_text("x", encoding="utf-8")
    assert _bash(jobs.commands_folder_script().replace(jobs.COMMANDS_DIR, str(tmp_path / "commands"))).returncode == 0
    assert sorted(path.name for path in (tmp_path / "commands").iterdir()) == ["fresh.sh"]


def test_a_runner_without_a_pid_is_a_failed_start(tmp_path: Path) -> None:
    folder = tmp_path / "jobs" / "slow"
    folder.mkdir(parents=True)
    (folder / "once").write_text("m1", encoding="utf-8")
    (folder / "started").write_text("1.0\n", encoding="utf-8")
    script = jobs.start_script("slow", "true", str(tmp_path / "jobs"), once="m1").replace("-lt 500", "-lt 5")
    done = _bash(script)
    assert done.returncode == jobs.NOT_STARTED and "wrote no pid" in done.stderr


def test_run_ids_are_kept_for_run_and_job_verbs_find_them(vm: LocalVm, monkeypatch: pytest.MonkeyPatch,
                                                         tmp_path: Path) -> None:
    with pytest.raises(SchuColabError, match="belong to `run`"):
        jobs.start(vm, "true", job_id="run-120000-0123abcd")
    monkeypatch.setattr(jobs, "RUNS_DIR", str(tmp_path / "runs"))
    assert jobs.root_of("run-120000-0123abcd") == str(tmp_path / "runs") and jobs.root_of("run-1") == jobs.JOBS_DIR
    _bash(jobs.start_script("run-120000-0123abcd", "sleep 30", str(tmp_path / "runs"), once="m"))
    killed = jobs.kill(vm, "run-120000-0123abcd")
    assert killed.state == "done" and killed.killed


def _ended_pid() -> int:
    child = subprocess.Popen(["true"])
    child.wait()
    return child.pid


def test_follow_ends_on_a_lost_job_after_its_log(vm: LocalVm) -> None:
    folder = Path(jobs.JOBS_DIR) / "gone-runner"
    folder.mkdir(parents=True)
    (folder / "runner").write_text(f"{_ended_pid()}\n", encoding="utf-8")
    (folder / "log").write_text("last words\n", encoding="utf-8")
    pieces: list[str] = []
    with pytest.raises(SchuColabError) as error:
        jobs.follow(vm, "gone-runner", 0, pieces.append, sleep=_quick_sleep)
    assert pieces == ["last words\n"] and error.value.kind == jobs.LOST
    assert error.value.next_command == "schu-colab job status sc5 gone-runner"


def test_follow_and_wait_end_on_a_job_that_never_started(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(jobs, "JOBS_DIR", str(tmp_path / "jobs"))
    monkeypatch.setattr(jobs, "DEFAULT_CWD", str(tmp_path))
    vm = LocalVm()
    (Path(jobs.JOBS_DIR) / "never").mkdir(parents=True)
    now = [0.0]

    def sleep(seconds: float) -> None:
        now[0] += seconds

    with pytest.raises(SchuColabError) as error:
        jobs.follow(vm, "never", sleep=sleep, clock=lambda: now[0])
    assert error.value.kind == jobs.NEVER_STARTED and jobs.NEVER_STARTED_SECONDS <= now[0] < 40
    now[0] = 0.0
    monkeypatch.setattr(jobs, "status", lambda session, job_id: JobStatus(job_id, "starting"))
    with pytest.raises(SchuColabError, match="no runner for 30 s"):
        jobs.wait(vm, "never", sleep=sleep, clock=lambda: now[0])


def test_gone_jobs(vm: LocalVm) -> None:
    assert jobs.status(vm, "nope") == JobStatus("nope", "gone")
    assert jobs.jobs(vm) == []
    for call in (jobs.logs, jobs.wait, jobs.kill):
        with pytest.raises(SchuColabError, match="no job nope on sc5"):
            call(vm, "nope")


# -- wait (mocked status) ---------------------------------------------------------------------------

def test_wait_times_out_with_growing_polls(monkeypatch: pytest.MonkeyPatch) -> None:
    now = [0.0]
    pauses: list[float] = []

    def sleep(seconds: float) -> None:
        pauses.append(seconds)
        now[0] += seconds

    monkeypatch.setattr(jobs, "status", lambda session, job_id: JobStatus(job_id, "running", seconds=now[0]))
    job = jobs.wait(LocalVm(), "j", timeout=4.0, sleep=sleep, clock=lambda: now[0])
    assert job.running and pauses == [0.5, 1.0, 2.0, 0.5]


def test_wait_raises_on_a_lost_job(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(jobs, "status", lambda session, job_id: JobStatus(job_id, "lost"))
    with pytest.raises(SchuColabError, match="without an exit code"):
        jobs.wait(LocalVm(), "j")


# -- CLI --------------------------------------------------------------------------------------------

@pytest.fixture
def ssh_opens(monkeypatch: pytest.MonkeyPatch) -> None:
    """The SSH connection opens (the job functions themselves are faked in each test)."""
    monkeypatch.setattr("schu_colab.ssh.Session.connect", lambda self: None)


@pytest.mark.usefixtures("ssh_opens")
def test_cli_start_prints_the_id(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    seen: dict[str, Any] = {}

    def start(session: Any, command: Any, cwd: Any, job_id: Any) -> JobStatus:
        seen.update(name=session.name, command=command, cwd=cwd, id=job_id)
        return JobStatus("143201-a3f9", "running", pid=9)

    monkeypatch.setattr(jobs, "start", start)
    assert cli.main(["job", "start", "sc5", "--cwd", "/content/w", "--", "echo", "a b"]) == 0
    assert capsys.readouterr().out == "143201-a3f9\n"
    assert seen == {"name": "sc5", "command": ["echo", "a b"], "cwd": "/content/w", "id": None}


@pytest.mark.parametrize(("job", "code"), [(JobStatus("j", "done", 7), 7), (JobStatus("j", "running"), 124),
                                           (JobStatus("j", "done", 0), 0)])
@pytest.mark.usefixtures("ssh_opens")
def test_cli_wait_exits_with_the_job_code(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
                                          job: JobStatus, code: int) -> None:
    monkeypatch.setattr(jobs, "wait", lambda session, job_id, timeout: job)
    assert cli.main(["--json", "job", "wait", "sc5", "j", "--timeout", "3"]) == code
    out = json.loads(capsys.readouterr().out)
    assert (out["command"], out["exit"], out["timed_out"]) == ("job wait", code, code == 124)


@pytest.mark.usefixtures("ssh_opens")
def test_cli_status_does_not_exit_with_the_job_code(monkeypatch: pytest.MonkeyPatch,
                                                    capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(jobs, "status", lambda session, job_id: JobStatus(job_id, "done", 7, seconds=20.1))
    assert cli.main(["job", "status", "sc5", "j"]) == 0
    assert capsys.readouterr().out == "j done exit 7 20.1 s\n"
    monkeypatch.setattr(jobs, "status", lambda session, job_id: JobStatus(job_id, "gone"))
    assert cli.main(["job", "status", "sc5", "j"]) == 1


@pytest.mark.usefixtures("ssh_opens")
def test_cli_logs_from_offset_json(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(jobs, "logs", lambda session, job_id, offset: jobs.LogChunk(job_id, "x\n", offset,
                                                                                   offset + 2, 9, False))
    assert cli.main(["--json", "job", "logs", "sc5", "j", "--from", "5"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert (out["text"], out["offset"], out["next_offset"], out["complete"]) == ("x\n", 5, 7, False)
    assert cli.main(["job", "logs", "sc5", "j"]) == 0
    captured = capsys.readouterr()
    assert captured.out == "x\n" and captured.err == "next: schu-colab job logs sc5 j --from 2\n"


def test_cli_job_needs_a_verb_and_only_start_takes_a_command(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["job"]) == 2
    assert cli.main(["job", "status", "sc5", "j", "--", "ls"]) == 2
    assert "unexpected words" in capsys.readouterr().err
