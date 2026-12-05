"""Job log copies on this computer (:mod:`schu_colab.joblogs`): what the commands that read a log keep, where, with
which modes and limits, ``job wait``'s log part in its status poll, and ``job logs`` of a session that has ended. The
kernel cases run the VM-side scripts for real through the fake ``colab exec`` (fixture ``local``)."""

from __future__ import annotations

import json
import os
import time
from datetime import timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from schu_colab import cli, jobs, joblogs, kernel, ledger, routes, watch

if TYPE_CHECKING:
    from conftest import LocalKernel

START = ledger.utc_now() - timedelta(hours=1)


def _created(name: str = "sc4", start: Any = None) -> None:
    ledger.record_new(name, "CPU", "Standard", f"ep-{name}", now=start or START)


def _mode(path: Path) -> int:
    return path.stat().st_mode & 0o777


def test_a_read_is_kept_from_byte_0_without_gaps_in_private_folders_named_by_session_start_and_job() -> None:
    _created()
    joblogs.keep("sc4", "j1", 0, b"one\n", 10, False, None)
    joblogs.keep("sc4", "j1", 2, b"e\ntwo\n", 10, False, None)  # overlaps: only bytes 4.. are new
    joblogs.keep("sc4", "j1", 20, b"far\n", 30, False, None)  # past the copy's end: a gap, nothing kept
    path = joblogs.COPY_DIR / "sc4" / START.strftime("%Y%m%dT%H%M%SZ") / "j1.log"
    assert path == joblogs.copy_path("sc4", "j1") and path.read_bytes() == b"one\ntwo\n"
    assert _mode(path) == 0o600 and _mode(path.with_suffix(".json")) == 0o600
    assert {_mode(folder) for folder in (joblogs.COPY_DIR, path.parent.parent, path.parent)} == {0o700}
    copy = joblogs.find("sc4", "j1")
    assert copy is not None and (copy.size, copy.vm_size, copy.done, copy.complete) == (8, 10, False, False)
    assert joblogs.wanted("sc4", "j1") == (8, None)
    joblogs.keep("sc4", "j1", 8, b"3\n", 10, True, 0)
    copy = joblogs.find("sc4", "j1")
    assert copy is not None and copy.complete and copy.exit_code == 0 and "whole log" in joblogs.describe(copy)
    assert joblogs.wanted("sc4", "j1") == (10, None)  # still asked: another run would be read from 0


def test_a_new_session_of_the_same_name_gets_a_folder_of_its_own_and_one_schu_colab_did_not_create_none() -> None:
    joblogs.keep("other", "j1", 0, b"x\n", 2, True, 0)
    assert not joblogs.COPY_DIR.exists() and joblogs.wanted("other", "j1") is None
    _created()
    joblogs.keep("sc4", "j1", 0, b"old\n", 4, True, 0)
    _created(start=START + timedelta(minutes=30))
    assert joblogs.find("sc4", "j1") is None
    joblogs.keep("sc4", "j1", 0, b"new\n", 4, True, 0)
    assert sorted(path.read_bytes() for path in joblogs.COPY_DIR.rglob("j1.log")) == [b"new\n", b"old\n"]


def test_the_per_job_cap_stops_a_copy_and_says_where(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(joblogs, "JOB_CAP", 6)
    _created()
    joblogs.keep("sc4", "j1", 0, b"0123456789", 10, False, None)
    copy = joblogs.find("sc4", "j1")
    assert copy is not None and copy.size == 6 and copy.capped and joblogs.wanted("sc4", "j1") == (6, None)
    assert "per-job cap" in joblogs.describe(copy) and "after byte 6 is lost" in joblogs.describe(copy)


def test_copies_over_the_total_cap_go_oldest_first(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(joblogs, "TOTAL_CAP", 25)
    _created()
    for number, job in enumerate(("a", "b", "c")):
        joblogs.keep("sc4", job, 0, b"x" * 10, 10, True, 0)
        path = joblogs.copy_path("sc4", job)
        assert path is not None
        os.utime(path, (1000 + number, 1000 + number))
    assert [job for job in "abc" if joblogs.find("sc4", job)] == ["b", "c"]
    assert not joblogs.copy_path("sc4", "a").with_suffix(".json").exists()  # type: ignore[union-attr]


def test_copies_can_be_turned_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(joblogs.OFF_ENV, "off")
    _created()
    joblogs.keep("sc4", "j1", 0, b"x\n", 2, True, 0)
    assert joblogs.find("sc4", "j1") is None and joblogs.wanted("sc4", "j1") is None


def test_a_copy_that_cannot_be_written_warns_once_and_never_raises(monkeypatch: pytest.MonkeyPatch,
                                                                    capsys: pytest.CaptureFixture[str]) -> None:
    _created()
    joblogs.COPY_DIR.parent.mkdir(parents=True, exist_ok=True)
    joblogs.COPY_DIR.write_text("a file where the folder should be", encoding="utf-8")
    monkeypatch.setattr(joblogs, "_warned", set())
    joblogs.keep("sc4", "j1", 0, b"x\n", 2, True, 0)
    joblogs.keep("sc4", "j1", 0, b"x\n", 2, True, 0)
    assert capsys.readouterr().err.count("warning: cannot keep the copy of a job log") == 1


# -- the commands that read a log --------------------------------------------------------------------

def _kernel_session() -> kernel.KernelSession:
    return kernel.KernelSession("sc4", say=lambda line: None, sleep=lambda seconds: time.sleep(min(seconds, 0.05)),
                                listed=True)


def test_job_wait_over_the_kernel_route_keeps_the_log_in_its_status_cells(local: LocalKernel) -> None:
    _created()
    session = _kernel_session()
    jobs.start(session, "for i in 1 2 3; do echo line $i; sleep 0.3; done", None, "w1")
    cells = local.calls
    job = jobs.wait(session, "w1", sleep=lambda seconds: time.sleep(min(seconds, 0.2)))
    assert job.exit_code == 0
    copy = joblogs.find("sc4", "w1")
    assert copy is not None and Path(copy.path).read_text(encoding="utf-8") == "line 1\nline 2\nline 3\n"
    polls = local.calls - cells
    assert all("schu-colab-log-part" in code for code in local.history[-2 * polls::2])  # no extra cell
    assert copy.complete


def test_job_logs_follow_and_run_over_the_kernel_route_keep_what_they_read(local: LocalKernel,
                                                                           capsys: pytest.CaptureFixture[str]) -> None:
    _created()
    session = _kernel_session()
    jobs.start(session, "printf 'a\\nb\\n'", None, "f1")
    chunk = jobs.follow(session, "f1", 0, None, sleep=lambda seconds: time.sleep(min(seconds, 0.05)))
    assert chunk.complete and Path(joblogs.find("sc4", "f1").path).read_bytes() == b"a\nb\n"  # type: ignore[union-attr]
    result = session.run("echo from-run")
    assert result.exit == 0
    [copy] = [path for path in joblogs.COPY_DIR.rglob("run-*.log")]
    assert copy.read_bytes() == b"from-run\n"


def test_job_wait_over_ssh_reads_the_log_in_the_same_call(monkeypatch: pytest.MonkeyPatch) -> None:
    _created("s1")
    scripts: list[str] = []

    class Ssh:
        name, route = "s1", "ssh"

        def run(self, script: str, **kwargs: Any) -> Any:
            scripts.append(script)
            log = "aGVsbG8K"  # "hello\n"
            out = (f"job\tw2\t7\t1.0\t2.0\t0\t5\t0\t0\techo hello\nnow\t3.0\n{jobs.POLL_SEPARATOR}\n6 0 lost b64 0 1.0\n{log}\n")
            return type("R", (), {"exit": 0, "ok": True, "stdout": out, "stderr": ""})()

    monkeypatch.setattr(watch.sessions, "list_sessions", lambda note_missing=True: [])
    job = jobs.wait(Ssh(), "w2")  # type: ignore[arg-type]
    assert job.exit_code == 0 and len(scripts) == 1 and "base64 -w0" in scripts[0] and "gzip" not in scripts[0]
    assert Path(joblogs.find("s1", "w2").path).read_bytes() == b"hello\n"  # type: ignore[union-attr]


# -- a session that has ended -------------------------------------------------------------------------

def _ended(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    def refuse(session_name: str, route: Any, say: Any = None) -> Any:
        raise watch.ended_error(session_name)

    monkeypatch.setattr(routes, "open_session", refuse)


def test_job_logs_of_an_ended_session_prints_the_copy_and_says_how_far_it_reaches(
        monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    _created()
    joblogs.keep("sc4", "j1", 0, b"step 1\nstep 2\n", 30, False, None)
    _ended(monkeypatch, "sc4")
    assert cli.main(["job", "logs", "sc4", "j1"]) == 0
    captured = capsys.readouterr()
    assert captured.out == "step 1\nstep 2\n"
    assert "the session sc4 has ended; this is the copy of the log of job j1 kept on this computer" in captured.err
    assert "bytes 0 to 14 of the log" in captured.err and "after byte 14 is lost" in captured.err
    assert cli.main(["job", "logs", "sc4", "j1", "--from", "7", "--json"]) == 0
    document = json.loads(capsys.readouterr().out)
    assert document["text"] == "step 2\n" and document["copy"]["size"] == 14 and document["session_error"]["kind"] == "gone"


def test_job_logs_of_an_ended_session_without_a_copy_keeps_the_error(monkeypatch: pytest.MonkeyPatch,
                                                                      capsys: pytest.CaptureFixture[str]) -> None:
    _created()
    _ended(monkeypatch, "sc4")
    assert cli.main(["job", "logs", "sc4", "j9"]) == watch.GONE_EXIT
    assert "has no copy of a job log of it" in capsys.readouterr().err


def test_the_gone_message_names_the_copy() -> None:
    _created()
    assert "has no copy of it on this computer" in watch.lost_files(jobs.job_dir("j1"), "sc4")
    joblogs.keep("sc4", "j1", 0, b"x\n", 2, True, 0)
    text = watch.lost_files(jobs.job_dir("j1"), "sc4")
    assert "keeps a copy of it on this computer" in text and "`schu-colab job logs sc4 j1` prints it" in text
    assert "copies of the 1 job log it read" in watch.ended_error("sc4").message


# -- review fixes: one copy per run of a job, the module never changes a command's result -----------------------

def _content(name: str, job: str) -> bytes:
    path = joblogs.copy_path(name, job)
    assert path is not None
    return path.read_bytes()


def test_a_second_run_under_the_same_id_replaces_the_copy_and_its_description() -> None:
    _created()
    joblogs.keep("sc4", "j1", 0, b"A" * 100, 100, True, 0, run="1.5")
    joblogs.keep("sc4", "j1", 0, b"B" * 40, 40, True, 1, run="9.5")
    copy = joblogs.find("sc4", "j1")
    assert _content("sc4", "j1") == b"B" * 40
    assert copy is not None and (copy.size, copy.vm_size, copy.exit_code, copy.run, copy.complete) == (40, 40, 1, "9.5", True)
    joblogs.keep("sc4", "j1", 0, b"C" * 70, 70, True, 0, run="20.5")  # a longer second log does not mix
    assert _content("sc4", "j1") == b"C" * 70
    assert joblogs.wanted("sc4", "j1") == (70, "20.5")  # a complete copy still asks: a new run is read from 0
    joblogs.keep("sc4", "j1", 0, b"", 0, False, None, run=None)  # a new run starting, no log yet: shorter than the copy
    copy = joblogs.find("sc4", "j1")
    assert copy is not None and copy.size == 0 and not copy.done and copy.run is None


def test_a_read_past_the_end_of_another_runs_copy_restarts_it_and_keeps_no_old_description() -> None:
    _created()
    joblogs.keep("sc4", "j1", 0, b"A" * 10, 10, True, 0, run="1.5")
    joblogs.keep("sc4", "j1", 30, b"B" * 5, 35, False, None, run="9.5")  # another run, from byte 30: a gap
    assert _content("sc4", "j1") == b"" and joblogs.find("sc4", "j1").exit_code is None  # type: ignore[union-attr]
    assert joblogs.wanted("sc4", "j1") == (0, None)


def test_an_older_read_never_takes_back_done_or_the_size_on_the_colab_machine() -> None:
    _created()
    joblogs.keep("sc4", "j1", 0, b"x" * 50, 80, False, None, run="1.5")  # writer A: running at 80 bytes
    joblogs.keep("sc4", "j1", 0, b"x" * 100, 100, True, 0, run="1.5")  # writer B: done at 100
    joblogs.keep("sc4", "j1", 50, b"x" * 30, 80, False, None, run="1.5")  # A's older read lands last
    copy = joblogs.find("sc4", "j1")
    assert copy is not None and (copy.size, copy.vm_size, copy.done, copy.exit_code) == (100, 100, True, 0)
    joblogs.keep("sc4", "j1", 0, b"x" * 100, 100, False, None, run="1.5")  # read before the exit was written
    copy = joblogs.find("sc4", "j1")
    assert copy is not None and copy.complete and copy.exit_code == 0
    joblogs.keep("sc4", "j2", 0, b"y" * 10, 200, False, None, run="2.5")  # a chunk of a 200-byte log
    joblogs.keep("sc4", "j2", 0, b"y" * 20, 20, False, None, run="2.5")  # an older read, at 20 bytes, lands last
    copy = joblogs.find("sc4", "j2")
    assert copy is not None and (copy.size, copy.vm_size) == (20, 200)


def test_job_wait_over_the_kernel_route_copies_a_second_run_under_the_same_id(local: LocalKernel) -> None:
    _created()
    session = _kernel_session()
    pause = lambda seconds: time.sleep(min(seconds, 0.2))  # noqa: E731
    jobs.start(session, "for i in 1 2 3 4 5 6; do echo first-run $i; done", None, "same")
    assert jobs.wait(session, "same", sleep=pause).exit_code == 0
    assert _content("sc4", "same").count(b"first-run") == 6
    assert jobs.remove(session, "same") == "removed"
    jobs.start(session, "echo second-run; exit 3", None, "same")
    assert jobs.wait(session, "same", sleep=pause).exit_code == 3
    copy = joblogs.find("sc4", "same")
    assert _content("sc4", "same") == b"second-run\n"
    assert copy is not None and copy.complete and copy.exit_code == 3 and copy.vm_size == 11 and copy.run


@pytest.mark.parametrize("breakage", ["mode-000", "file-in-place"])
def test_a_broken_copy_folder_never_changes_a_commands_result(monkeypatch: pytest.MonkeyPatch,
                                                              capsys: pytest.CaptureFixture[str],
                                                              breakage: str) -> None:
    _created()
    joblogs.keep("sc4", "j1", 0, b"x\n", 2, False, None, run="1.5")
    folder = joblogs.folder("sc4")
    assert folder is not None
    if breakage == "mode-000":
        folder.chmod(0)
    else:
        for item in folder.iterdir():
            item.unlink()
        folder.rmdir()
        folder.write_text("a file where the folder should be", encoding="utf-8")
    monkeypatch.setattr(joblogs, "_warned", set())
    try:
        assert joblogs.find("sc4", "j1") is None and joblogs.wanted("sc4", "j1") is None
        assert joblogs.count("sc4")[0] == 0 and joblogs.earlier("sc4", "j1") == []
        assert "has no copy of it" in watch.lost_files(jobs.job_dir("j1"), "sc4")
        assert watch.ended_error("sc4").kind == "gone"
        _ended(monkeypatch, "sc4")
        assert cli.main(["job", "logs", "sc4", "j1"]) == watch.GONE_EXIT
        assert capsys.readouterr().err.count("warning: cannot") == 1
    finally:
        if breakage == "mode-000":
            folder.chmod(0o700)


def test_job_wait_ends_with_the_jobs_exit_code_when_the_copy_folder_is_broken(monkeypatch: pytest.MonkeyPatch,
                                                                             capsys: pytest.CaptureFixture[str]) -> None:
    _created("s1")
    joblogs.COPY_DIR.mkdir(parents=True)
    joblogs.COPY_DIR.chmod(0)

    class Ssh:
        name, route = "s1", "ssh"

        def run(self, script: str, **kwargs: Any) -> Any:
            out = f"job\tw2\t7\t1.0\t2.0\t4\t5\t0\t0\techo hello\nnow\t3.0\n"
            return type("R", (), {"exit": 0, "ok": True, "stdout": out, "stderr": ""})()

    monkeypatch.setattr(watch.sessions, "list_sessions", lambda note_missing=True: [])
    monkeypatch.setattr(joblogs, "_warned", set())
    try:
        assert jobs.wait(Ssh(), "w2").exit_code == 4  # type: ignore[arg-type]
    finally:
        joblogs.COPY_DIR.chmod(0o700)
    assert "warning: cannot" in capsys.readouterr().err


def test_job_logs_of_an_ended_session_refuses_a_negative_offset_as_the_live_path_does(
        monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    _created()
    joblogs.keep("sc4", "j1", 0, b"step 1\n", 7, True, 0, run="1.5")
    _ended(monkeypatch, "sc4")
    assert cli.main(["job", "logs", "sc4", "j1", "--from", "-3"]) == 2
    assert "error: the log offset must be 0 or more" in capsys.readouterr().err


def test_job_wait_caps_the_log_part_of_a_poll_and_a_failed_combined_call_still_gives_the_status(
        monkeypatch: pytest.MonkeyPatch) -> None:
    _created("s1")
    scripts: list[str] = []

    class Ssh:
        name, route = "s1", "ssh"

        def run(self, script: str, **kwargs: Any) -> Any:
            scripts.append(script)
            if jobs.POLL_SEPARATOR in script:  # the call with the log part times out
                return type("R", (), {"exit": 124, "ok": False, "stdout": "", "stderr": "timed out"})()
            out = "job\tw2\t7\t1.0\t2.0\t0\t5\t0\t0\techo hello\nnow\t3.0\n"
            return type("R", (), {"exit": 0, "ok": True, "stdout": out, "stderr": ""})()

    monkeypatch.setattr(watch.sessions, "list_sessions", lambda note_missing=True: [])
    assert jobs.wait(Ssh(), "w2").exit_code == 0  # type: ignore[arg-type]
    assert len(scripts) == 2 and f"m={jobs.POLL_LOG_CHUNK}" in scripts[0] and jobs.POLL_LOG_CHUNK == 256 * 1024


def test_trim_spares_copies_changed_lately_and_clears_stale_temporaries(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(joblogs, "TOTAL_CAP", 15)
    _created()
    joblogs.keep("sc4", "a", 0, b"x" * 10, 10, True, 0, run="1.5")
    joblogs.keep("sc4", "b", 0, b"x" * 10, 10, True, 0, run="1.5")  # a changed seconds ago: kept
    assert joblogs.find("sc4", "a") is not None
    folder = joblogs.folder("sc4")
    assert folder is not None
    stale, fresh, other = folder / "a.json.123.tmp", folder / "b.json.456.tmp", folder / "notes.tmp"
    for item in (stale, fresh, other):
        item.write_text("{}", encoding="utf-8")
    old = time.time() - 2 * joblogs.SPARE_SECONDS
    os.utime(stale, (old, old))
    os.utime(other, (old, old))
    os.utime(folder / "a.log", (old, old))
    joblogs.keep("sc4", "c", 0, b"x" * 10, 10, True, 0, run="1.5")
    assert joblogs.find("sc4", "a") is None and joblogs.find("sc4", "b") is not None
    assert not stale.exists() and fresh.exists() and other.exists()


def test_a_copy_is_never_written_through_a_symbolic_link(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _created()
    path = joblogs.copy_path("sc4", "j1")
    assert path is not None
    path.parent.mkdir(parents=True)
    target = tmp_path / "elsewhere"
    target.write_bytes(b"")
    path.symlink_to(target)
    monkeypatch.setattr(joblogs, "_warned", set())
    joblogs.keep("sc4", "j1", 0, b"secret\n", 7, True, 0, run="1.5")
    assert target.read_bytes() == b""


def test_job_logs_reads_the_copy_of_an_earlier_session_of_the_name(monkeypatch: pytest.MonkeyPatch,
                                                                    capsys: pytest.CaptureFixture[str]) -> None:
    _created()
    joblogs.keep("sc4", "j1", 0, b"from the first machine\n", 23, True, 0, run="1.5")
    first = START.strftime("%Y%m%dT%H%M%SZ")
    _created(start=START + timedelta(minutes=30))

    class Session:
        name, route = "sc4", "ssh"

        def run(self, script: str, **kwargs: Any) -> Any:
            return type("R", (), {"exit": 0, "ok": True, "stdout": "gone\n", "stderr": ""})()

    monkeypatch.setattr(routes, "open_session", lambda name, route, say=None: Session())
    assert cli.main(["job", "logs", "sc4", "j1"]) == 2
    err = capsys.readouterr().err
    assert "error: no job j1 on sc4" in err and f"schu-colab job logs sc4 j1 --copy {first}" in err
    assert cli.main(["job", "logs", "sc4", "j1", "--copy", first]) == 0
    captured = capsys.readouterr()
    assert captured.out == "from the first machine\n" and f"started {first}" in captured.err
    assert cli.main(["job", "logs", "sc4", "j1", "--copy", "20000101T000000Z"]) == 2
    assert f"--copy {first}" in capsys.readouterr().err
