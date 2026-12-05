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
    assert joblogs.wanted_from("sc4", "j1") == 8
    joblogs.keep("sc4", "j1", 8, b"3\n", 10, True, 0)
    copy = joblogs.find("sc4", "j1")
    assert copy is not None and copy.complete and copy.exit_code == 0 and "whole log" in joblogs.describe(copy)
    assert joblogs.wanted_from("sc4", "j1") is None


def test_a_new_session_of_the_same_name_gets_a_folder_of_its_own_and_one_schu_colab_did_not_create_none() -> None:
    joblogs.keep("other", "j1", 0, b"x\n", 2, True, 0)
    assert not joblogs.COPY_DIR.exists() and joblogs.wanted_from("other", "j1") is None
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
    assert copy is not None and copy.size == 6 and copy.capped and joblogs.wanted_from("sc4", "j1") is None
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
    assert joblogs.find("sc4", "j1") is None and joblogs.wanted_from("sc4", "j1") is None


def test_a_copy_that_cannot_be_written_warns_once_and_never_raises(monkeypatch: pytest.MonkeyPatch,
                                                                    capsys: pytest.CaptureFixture[str]) -> None:
    _created()
    joblogs.COPY_DIR.parent.mkdir(parents=True, exist_ok=True)
    joblogs.COPY_DIR.write_text("a file where the folder should be", encoding="utf-8")
    monkeypatch.setattr(joblogs, "_warned", set())
    joblogs.keep("sc4", "j1", 0, b"x\n", 2, True, 0)
    joblogs.keep("sc4", "j1", 0, b"x\n", 2, True, 0)
    assert capsys.readouterr().err.count("cannot keep the copy of a job log") == 1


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
            out = (f"job\tw2\t7\t1.0\t2.0\t0\t5\t0\t0\techo hello\nnow\t3.0\n{jobs.POLL_SEPARATOR}\n6 0 lost b64\n{log}\n")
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
