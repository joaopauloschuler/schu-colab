"""A session that ends while schu-colab waits on it: ``watch.Presence`` in the waiting loops, ``watch NAME``, the
``missing`` event and "ended by Colab between T1 and T2" (all faked; the clock is fake, no real pause is long)."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from schu_colab import cli, costs, doctor, jobs, kernel, ledger, process, routes, services, sessions, watch
from schu_colab.errors import GONE, GONE_EXIT, SchuColabError
from schu_colab.jobs import JobStatus
from schu_colab.process import CommandResult

from conftest import LocalKernel

START = datetime(2026, 12, 4, 10, 0, tzinfo=timezone.utc)


class FakeColab:
    """``colab sessions`` from ``listed`` (name to endpoint), failing while ``fail``; any other colab call is an error.
    ``now`` is the fake wall clock (also ``ledger.utc_now``), moved by :meth:`sleep` as the monotonic clock is."""

    def __init__(self) -> None:
        self.listed = {"sx": "ep-1"}
        self.fail = False
        self.calls: list[list[str]] = []
        self.seconds = 0.0
        self.slept: list[float] = []
        self.queue: list[dict[str, str]] = []  # the next listings, before ``listed``
        self.raw: str | None = None  # printed by ``colab sessions`` (exit 0) in place of the listing
        self.on_stop: Any = None  # called during ``colab stop``
        self.stop_works = True

    def run_command(self, args: list[str], timeout_seconds: float) -> CommandResult:
        self.calls.append(args[1:])
        if args[1] == "stop":
            if self.on_stop is not None:
                self.on_stop()
            if self.stop_works:
                self.listed.pop(args[3], None)
            return CommandResult(0, "[colab] Session terminated.\n")
        assert args[1] == "sessions", f"unexpected colab call {args}"
        if self.fail:
            return CommandResult(1, "requests.exceptions.ConnectionError: Network is unreachable")
        if self.raw is not None:
            return CommandResult(0, self.raw)
        if self.queue:
            self.listed = self.queue.pop(0)
        return CommandResult(0, "".join(f"[{name}] {endpoint} | Hardware: L4 | Shape: Standard | Variant: GPU\n"
                                        for name, endpoint in self.listed.items())
                             or f"{sessions.EMPTY_LISTING}\n")

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.seconds += seconds

    def clock(self) -> float:
        return self.seconds

    def now(self) -> datetime:
        return START + timedelta(seconds=self.seconds)

    @property
    def listings(self) -> int:
        return sum(call == ["sessions"] for call in self.calls)


@pytest.fixture
def colab(monkeypatch: pytest.MonkeyPatch) -> FakeColab:
    fake = FakeColab()
    monkeypatch.setattr(sessions, "run_command", fake.run_command)
    monkeypatch.setattr(sessions, "find_program", lambda name: "/usr/bin/colab")
    monkeypatch.setattr(ledger, "utc_now", fake.now)
    ledger.record_new("sx", "L4", "Standard", "ep-1", now=START - timedelta(hours=2))
    return fake


def _events(kind: str) -> list[dict[str, Any]]:
    return [event for event in ledger.read() if event["event"] == kind]


def _presence(colab: FakeColab, said: list[str], files: str = "") -> watch.Presence:
    return watch.Presence("sx", files, said.append, colab.sleep, colab.clock)


def test_a_loop_reads_colab_sessions_once_a_minute_and_ends_when_the_session_left_it(colab: FakeColab) -> None:
    said: list[str] = []
    presence = _presence(colab, said, watch.lost_files("/content/.schu-colab/jobs/j1"))
    for _ in range(5):  # polls that answer within the first minute read nothing
        colab.sleep(10)
        presence.answered()
    assert colab.listings == 0
    colab.sleep(15)
    presence.answered()
    assert colab.listings == 1 and presence.endpoint == "ep-1"
    del colab.listed["sx"]
    colab.sleep(70)
    with pytest.raises(SchuColabError) as ended:
        presence.answered()
    error = ended.value
    assert colab.listings == 3 and colab.slept[-1] == sessions.CONFIRM_PAUSE  # confirmed by a second listing
    assert error.kind == GONE and error.next_command == "schu-colab cost sx"
    last = START + timedelta(seconds=135)  # the poll that answered; the first listing missing sx was at once after it
    assert error.details == {"session": "sx", "last_seen": ledger.stamp(last), "missing_since": ledger.stamp(last),
                             "stopped": None, "still_listed": False, "reason": ""}
    for part in ("the session sx has ended: Colab no longer lists it; it ended without `schu-colab stop` (Colab ended "
                 "it, or `colab stop` or the Colab web page did) between",
                 "(last seen answering)", "(first seen missing)",
                 "The log /content/.schu-colab/jobs/j1/log on the Colab machine is lost with it; schu-colab has no "
                 "copy of it on this computer", "`schu-colab cost sx`", "`schu-colab new sx --gpu L4`"):
        assert part in error.message
    assert len(_events("missing")) == 1 and _events("missing")[0]["endpoint"] == "ep-1"
    assert said == []


def test_a_failed_poll_reads_colab_sessions_at_once(colab: FakeColab) -> None:
    said: list[str] = []
    presence = _presence(colab, said)
    poll_error = SchuColabError("job status j1 on sx failed (exit 124): (timed out after 60 s)", "schu-colab doctor sx")
    with pytest.raises(SchuColabError) as same:
        presence.failed(poll_error)
    assert same.value is poll_error and colab.listings == 1  # still listed: the poll's own error
    del colab.listed["sx"]
    with pytest.raises(SchuColabError) as ended:
        presence.failed(poll_error)
    assert ended.value.kind == GONE and ended.value.__cause__ is poll_error


def test_another_machine_under_the_name_is_an_end(colab: FakeColab) -> None:
    presence = _presence(colab, [])
    assert presence.check() and presence.endpoint == "ep-1"
    colab.listed["sx"] = "ep-2"
    with pytest.raises(SchuColabError) as ended:
        presence.check()
    assert ended.value.kind == GONE
    assert "Colab lists another machine under the name sx (ep-2, not ep-1)" in ended.value.message
    assert len(_events("missing")) == 1


def test_when_colab_sessions_fails_the_loop_goes_on_says_so_once_and_gives_up_after_its_limit(
        colab: FakeColab) -> None:
    said: list[str] = []
    presence = _presence(colab, said)
    colab.fail = True
    poll_error = SchuColabError("cannot open an SSH connection to sx: Network is unreachable", "schu-colab status sx")
    presence.failed(poll_error)  # not known to have ended: returns after a pause, the caller polls again
    assert colab.slept == [watch.UNREACHABLE_PAUSE] and len(said) == 1
    assert "it is not known to have ended, so this goes on waiting, for up to 30 min" in said[0]
    while colab.seconds < watch.UNREACHABLE_SECONDS:
        presence.failed(poll_error)
    assert len(said) == 1
    with pytest.raises(SchuColabError) as given_up:
        presence.failed(poll_error)
    assert given_up.value.kind == watch.UNREACHABLE and "is this computer's network down?" in given_up.value.message
    colab.fail = False
    presence.answered()  # a poll answered: the limit starts again; colab sessions is read on its period
    assert presence.unreachable_since is None and len(said) == 1
    colab.sleep(watch.CHECK_EVERY)
    presence.answered()
    assert said[-1] == "`colab sessions` answers again and lists sx"


def test_colab_exec_saying_lost_ends_also_while_colab_sessions_fails_or_still_lists_it(colab: FakeColab) -> None:
    lost = SchuColabError("colab exec says: [colab] Session 'sx' appears to be lost (404/401)", "x", kind=GONE)
    colab.fail = True
    with pytest.raises(SchuColabError) as ended:
        _presence(colab, []).failed(lost)
    assert ended.value.kind == GONE and "could not be read" in ended.value.message
    colab.fail = False
    with pytest.raises(SchuColabError) as listed:
        _presence(colab, []).failed(lost)
    assert listed.value.details["still_listed"] is True and "although Colab still lists it" in listed.value.message


def test_a_stop_by_schu_colab_is_named(colab: FakeColab) -> None:
    ledger.record_stop("sx", now=START)
    error = watch.ended_error("sx")
    assert "`schu-colab stop sx` stopped it at" in error.message and error.details["stopped"] == ledger.stamp(START)
    assert error.details["missing_since"] is None


# -- the loops ------------------------------------------------------------------------------------------------

def _fast(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sessions, "CONFIRM_PAUSE", 0.0)
    monkeypatch.setattr(jobs, "WAIT_POLLS", (0.001,))


class FakeVm:
    """A session whose job runs for ``polls`` status calls; after them, every call fails as an SSH call to a
    machine that is gone does (the reconnect finds no master)."""

    route = "ssh"

    def __init__(self, colab: FakeColab, polls: int) -> None:
        self.name = "sx"
        self.colab = colab
        self.polls = polls


def test_job_wait_ends_with_exit_69_when_the_session_is_gone(monkeypatch: pytest.MonkeyPatch, colab: FakeColab,
                                                             capsys: pytest.CaptureFixture[str]) -> None:
    _fast(monkeypatch)
    vm = FakeVm(colab, 3)

    def status(session: Any, job_id: str) -> JobStatus:
        if vm.polls == 0:
            colab.listed.clear()
            raise SchuColabError("ssh to sx dropped; cannot open an SSH connection to sx", "schu-colab status sx")
        vm.polls -= 1
        return JobStatus(job_id, "running")

    monkeypatch.setattr(jobs, "status", status)
    monkeypatch.setattr(jobs, "poll", status)
    monkeypatch.setattr(routes, "open_session", lambda name, route, say=None: vm)
    assert cli.main(["job", "wait", "sx", "j1"]) == GONE_EXIT
    err = capsys.readouterr().err
    assert err.startswith("error: the session sx has ended: Colab no longer lists it")
    assert "The log /content/.schu-colab/jobs/j1/log on the Colab machine is lost" in err
    assert err.rstrip().endswith("next: schu-colab cost sx")
    vm.polls = 1
    colab.listed["sx"] = "ep-1"
    assert cli.main(["job", "wait", "sx", "j1", "--json"]) == GONE_EXIT
    document = json.loads(capsys.readouterr().out)
    assert document["ok"] is False and document["kind"] == GONE and document["session"] == "sx"
    assert document["missing_since"] and document["last_seen"] and document["next"] == "schu-colab cost sx"


def test_job_wait_and_run_over_the_kernel_route_end_when_colab_exec_says_lost(
        monkeypatch: pytest.MonkeyPatch, local: LocalKernel, tmp_path: Path) -> None:
    monkeypatch.setattr(sessions, "CONFIRM_PAUSE", 0.0)
    session = kernel.KernelSession("sk", say=lambda line: None, listed=True)
    started = jobs.start(session, "sleep 2", job_id="j1")
    assert started.state == "running"
    local.ended.add("sk")
    before = len(local.args)
    with pytest.raises(SchuColabError) as ended:
        jobs.wait(session, "j1", sleep=lambda seconds: None)
    assert ended.value.kind == GONE and len(local.args) == before + 1  # one cell: no repeat after "appears to be lost"
    assert f"The log {tmp_path}/jobs/j1/log on the Colab machine is lost" in ended.value.message
    with pytest.raises(SchuColabError) as followed:
        kernel.follow("sk", "j1", jobs.JOBS_DIR, sleep=lambda seconds: None)
    assert followed.value.kind == GONE
    with pytest.raises(SchuColabError) as ran:
        session.run("echo hi")
    assert ran.value.kind == GONE


def test_a_kernel_cell_that_hangs_is_not_repeated_once_colab_no_longer_lists_the_session(
        monkeypatch: pytest.MonkeyPatch, local: LocalKernel) -> None:
    monkeypatch.setattr(sessions, "CONFIRM_PAUSE", 0.0)
    calls: list[str] = []

    def hung(args: list[str], timeout: float) -> CommandResult:
        calls.append(args[1])
        local.names.add(args[3])
        local.ended.add(args[3])
        return CommandResult(124, "(timed out after 160 s)")

    monkeypatch.setattr(kernel, "run_command", hung)
    with pytest.raises(SchuColabError) as ended:
        kernel.run_snippet("sk", "true", say=lambda line: None, sleep=lambda seconds: None)
    assert ended.value.kind == GONE and calls == ["exec"] and local.listings == 2


def test_serve_ends_when_the_session_is_gone_while_it_waits_for_the_port(monkeypatch: pytest.MonkeyPatch,
                                                                          colab: FakeColab) -> None:
    _fast(monkeypatch)
    monkeypatch.setattr(jobs, "remove", lambda session, name: "gone")
    monkeypatch.setattr(jobs, "start", lambda *args, **kwargs: JobStatus("svc-8000", "running"))
    polls = [2]

    def probe(session: Any, name: str, port: int) -> services.Service:
        if polls[0] == 0:
            colab.listed.clear()
            raise SchuColabError("probing svc-8000 on sx failed (exit 255)", "schu-colab doctor sx")
        polls[0] -= 1
        return services.Service(name, port, False, JobStatus(name, "running"))

    monkeypatch.setattr(services, "probe", probe)
    with pytest.raises(SchuColabError) as ended:
        services.serve(FakeVm(colab, 0), "python3 -m http.server 8000", 8000, sleep=colab.sleep, clock=colab.clock)
    assert ended.value.kind == GONE and "svc-8000/log on the Colab machine is lost" in ended.value.message


# -- watch NAME -----------------------------------------------------------------------------------------------

def test_watch_reads_only_colab_sessions_and_exits_69_when_the_session_leaves_the_list(
        monkeypatch: pytest.MonkeyPatch, colab: FakeColab) -> None:
    def sleep(seconds: float) -> None:
        colab.sleep(seconds)
        if colab.seconds >= 180:
            colab.listed.clear()

    with pytest.raises(SchuColabError) as ended:
        watch.watch("sx", every=60, say=lambda line: None, sleep=sleep, clock=colab.clock)
    assert ended.value.kind == GONE and "Every file on the Colab machine is lost with it" in ended.value.message
    assert {tuple(call) for call in colab.calls} == {("sessions",)}  # no cell, no other colab call
    assert colab.slept == [60, 60, 60, sessions.CONFIRM_PAUSE]


def test_watch_timeout_json_and_its_refusals(monkeypatch: pytest.MonkeyPatch, colab: FakeColab,
                                             capsys: pytest.CaptureFixture[str]) -> None:
    result = watch.watch("sx", every=60, timeout=150, say=lambda line: None, sleep=colab.sleep, clock=colab.clock)
    assert (result["timed_out"], result["exit"], result["checks"]) == (True, watch.WATCH_TIMED_OUT, 4)
    assert colab.slept == [60, 60, 30]
    assert cli.main(["watch", "sx", "--every", "5s"]) == 2
    assert "--every 5 s is under 10 s" in capsys.readouterr().err
    colab.listed.clear()
    assert cli.main(["watch", "sx", "--json"]) == GONE_EXIT  # gone before the first wait: same error, at once
    document = json.loads(capsys.readouterr().out)
    assert document["kind"] == GONE and document["session"] == "sx" and document["next"] == "schu-colab cost sx"


def test_watch_help_says_it_runs_no_cell_and_does_not_extend_billing(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        cli.main(["watch", "--help"])
    text = " ".join(capsys.readouterr().out.split())
    assert "runs no cell on the Colab machine" in text and "neither keeps the session from being ended nor extends" \
           " its billing" in text


# -- the ledger, cost, list and status ------------------------------------------------------------------------

def test_missing_is_recorded_once_never_for_a_stopped_session_and_undone_by_a_later_answer(colab: FakeColab) -> None:
    ledger.record_new("st", "CPU", "Standard", "ep-s", now=START - timedelta(hours=1))
    ledger.record_stop("st", now=START - timedelta(minutes=30))
    colab.listed = {}
    sessions.list_sessions(note_missing=False)
    assert _events("missing") == []
    sessions.list_sessions()
    sessions.list_sessions()
    assert [event["name"] for event in _events("missing")] == ["sx"]
    [run] = [run for run in ledger.runs(ledger.read()) if run.name == "sx"]
    assert run.missing == START
    colab.sleep(120)
    colab.listed = {"sx": "ep-1"}  # a listing that missed it: the session answers again
    sessions.list_sessions()
    assert ledger.latest_runs(ledger.read())["sx"].missing is None


def test_cost_list_and_status_say_ended_by_colab_between_t1_and_t2(colab: FakeColab,
                                                                    capsys: pytest.CaptureFixture[str],
                                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(costs, "account_usage", lambda seconds=None: (None, "no usage in this test"))
    ledger.record_seen({"sx": "ep-1"}, now=START - timedelta(minutes=30))
    colab.listed = {}
    colab.sleep(600)  # T2 = START + 10 min, the first listing that misses sx
    report = costs.cost("sx")
    [item] = report.sessions
    assert (item.state, item.last_seen, item.missing_since) == (
        costs.ENDED_BY_COLAB, ledger.stamp(START - timedelta(minutes=30)), ledger.stamp(START + timedelta(minutes=10)))
    assert item.hours == 1.5 and item.end == item.last_seen  # counted to T1, as before missing events existed
    text = costs.format_report(report.as_dict())
    t1 = ledger.stamp(START - timedelta(minutes=30))
    t2 = ledger.stamp(START + timedelta(minutes=10))
    between = f"ended by Colab between {costs._when(t1)} and {costs._when(t2)}"
    assert between in text and "counted to the first" in text
    assert cli.main(["list"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("no sessions\n") and between in out and "(no longer listed) | 1.50 h, 4.09 units" in out
    assert cli.main(["status", "sx"]) == GONE_EXIT
    assert "it ended without `schu-colab stop` (Colab ended it, or `colab stop` or the Colab web page did) between" \
           in capsys.readouterr().err
    colab.sleep(25 * 3600)  # last seen more than a day ago: list leaves it out, cost keeps it
    assert cli.main(["list", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["ended"] == []


def test_an_old_ledger_without_missing_events_still_reads(colab: FakeColab) -> None:
    events = [{"event": "new", "name": "old", "hardware": "L4", "shape": "Standard", "endpoint": "e",
               "time": ledger.stamp(START - timedelta(hours=3))},
              {"event": "seen", "name": "old", "time": ledger.stamp(START - timedelta(hours=2))}]
    [item] = costs.build_report(events, [], START, "old").sessions
    assert item.missing_since is None and item.hours == 1.0
    assert costs.ended_text(costs.asdict(item)).startswith("ended by Colab after ")


# -- redaction ------------------------------------------------------------------------------------------------

URL = ("https://8080-gpu-l4-s-abc.prod.colab.dev/api/contents/content/a?authuser=0&"
       "colab-runtime-proxy-token=ya29.SECRET-value_1&access_token=AnotherSecret")


def test_tokens_in_colab_output_are_redacted_in_errors_and_retry_lines(monkeypatch: pytest.MonkeyPatch,
                                                                       colab: FakeColab) -> None:
    assert process.redact(f"PUT {URL} failed") == (
        "PUT https://8080-gpu-l4-s-abc.prod.colab.dev/api/contents/content/a?authuser=0&"
        "colab-runtime-proxy-token=REDACTED&access_token=REDACTED failed")
    monkeypatch.setattr(kernel, "run_command", lambda args, timeout: CommandResult(
        1, f"[colab] Upload failed: 500 Server Error for url: {URL}\n"))
    said: list[str] = []
    with pytest.raises(SchuColabError) as failed:
        kernel.copy_file("sx", "upload", "a", "/content/a", 30.0, say=said.append, sleep=lambda seconds: None)
    shown = failed.value.message + " ".join(said)
    assert "SECRET" not in shown and "AnotherSecret" not in shown and shown.count("token=REDACTED") == 8


# -- a session listed without its name, unreadable listings, a confirmed missing, stop and stopped -------------

def test_a_session_listed_as_question_mark_on_its_machine_has_not_ended(
        colab: FakeColab, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(costs, "account_usage", lambda seconds=None: (None, "no usage in this test"))
    colab.listed = {"?": "ep-1"}  # the colab CLI dropped its record of sx; Colab still lists its machine
    poll_error = SchuColabError("colab exec says: [colab] Session 'sx' not found.", "schu-colab status sx")
    with pytest.raises(SchuColabError) as unnamed:
        _presence(colab, []).failed(poll_error)
    error = unnamed.value
    assert error.kind == watch.UNNAMED and error.next_command == "schu-colab list"
    assert "still listed by Colab without its name (it may still bill)" in error.message
    assert "[?] ep-1" in error.message and "Runtime > Manage sessions" in error.message
    _presence(colab, []).answered()  # a poll that answered (over SSH) goes on
    with pytest.raises(SchuColabError) as watched:
        watch.watch("sx", every=60, say=lambda line: None, sleep=colab.sleep, clock=colab.clock)
    assert watched.value.kind == watch.UNNAMED
    assert cli.main(["status", "sx"]) == 2
    assert "without its name" in capsys.readouterr().err
    assert _events("missing") == []
    seen = _events("seen")
    assert seen and all(event["name"] in ("sx", "?") for event in seen)
    assert any(event["name"] == "sx" and event["endpoint"] == "ep-1" for event in seen)
    [item] = costs.cost("sx").sessions
    assert item.state == costs.RUNNING
    assert cli.main(["list"]) == 0
    assert "created as sx; listed without its name" in capsys.readouterr().out


def test_an_exit_0_listing_without_sessions_or_the_empty_line_cannot_tell(colab: FakeColab,
                                                                           monkeypatch: pytest.MonkeyPatch) -> None:
    assert sessions.read_listing(f"{sessions.EMPTY_LISTING}\n") == []
    assert sessions.read_listing("[colab] Pruned 1 stale local session(s).\n[sx] ep-1 | Hardware: L4\n")[0].name == "sx"
    for text in ("", "Warning: something\n", "[colab] Pruned 1 stale local session(s).\n"):
        assert sessions.read_listing(text) is None
        colab.raw = text
        with pytest.raises(SchuColabError) as failed:
            sessions.list_sessions()
        assert failed.value.kind == sessions.LISTING_FAILED and "cannot be told" in failed.value.message
    said: list[str] = []
    presence = _presence(colab, said)
    presence.failed(SchuColabError("job status j1 on sx failed (exit 124)", "x"))  # goes on waiting
    assert colab.slept == [watch.UNREACHABLE_PAUSE] and "it is not known to have ended" in said[0]
    assert _events("missing") == []
    with pytest.raises(SchuColabError) as refused:
        sessions.new_session("sx", "L4")
    assert refused.value.kind == sessions.LISTING_FAILED
    monkeypatch.setattr(doctor, "run_command", colab.run_command)
    monkeypatch.setattr(doctor, "find_program", lambda name: "/usr/bin/colab")
    assert doctor.check_signed_in().ok is False


def test_missing_is_written_only_after_a_second_listing_and_a_reappearance_soon_after_undoes_it(
        colab: FakeColab) -> None:
    colab.queue = [{}, {"sx": "ep-1"}]  # missed once, listed again by the confirming listing
    assert [session.name for session in sessions.list_sessions()] == ["sx"]
    assert _events("missing") == []
    colab.listed = {}
    colab.sleep(30)
    sessions.list_sessions()  # missed twice: missing at START + 30 s, 30 s after the last seen
    assert len(_events("missing")) == 1
    colab.sleep(15)  # listed again 15 s later: the seen is written although one was written 45 s ago
    colab.listed = {"sx": "ep-1"}
    sessions.list_sessions()
    assert ledger.latest_runs(ledger.read())["sx"].missing is None
    assert ledger.current()["sx"].missing is None


def _stop_events() -> list[str]:
    return [event["event"] for event in ledger.read() if event["event"] in ("stopping", "stop", "stop-failed",
                                                                              "missing")]


def test_a_stop_in_progress_is_named_by_another_process_and_writes_no_missing(
        colab: FakeColab, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("schu_colab.ssh.end_master", lambda name: False)
    seen_during: list[SchuColabError] = []

    def other_process() -> None:
        colab.listed.pop("sx")  # Colab no longer lists it, the stop has not recorded its end yet
        sessions.list_sessions()
        seen_during.append(watch.ended_error("sx"))
        colab.listed["sx"] = "ep-1"

    colab.on_stop = other_process
    assert sessions.stop_session("sx")["ok"] is True
    [error] = seen_during
    assert error.kind == watch.STOPPED and "`schu-colab stop sx` began stopping it at" in error.message
    assert _stop_events() == ["stopping", "stop"]
    assert cli.main(["status", "sx"]) == 2  # stopped by schu-colab: exit 2, not 69
    err = capsys.readouterr().err
    assert "the session sx was stopped: `schu-colab stop sx` stopped it at" in err
    assert err.rstrip().endswith("next: schu-colab new sx --gpu L4")
    assert cli.main(["stop", "sx"]) == 2


def test_a_stop_that_fails_records_stop_failed_and_a_later_end_counts_again(colab: FakeColab,
                                                                             monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("schu_colab.ssh.end_master", lambda name: False)
    colab.stop_works = False
    with pytest.raises(SchuColabError) as failed:
        sessions.stop_session("sx")
    assert "still listed after `colab stop`" in failed.value.message
    assert _stop_events() == ["stopping", "stop-failed"]
    run = ledger.current()["sx"]
    assert run.stop is None and run.stopping is None
    colab.listed = {}
    sessions.list_sessions()
    assert _stop_events() == ["stopping", "stop-failed", "missing"]
    assert watch.ended_error("sx").kind == GONE


def test_job_wait_keeps_a_no_job_answer_while_colab_sessions_fails(monkeypatch: pytest.MonkeyPatch,
                                                                    colab: FakeColab) -> None:
    polls = []

    def status(session: Any, job_id: str) -> JobStatus:
        polls.append(job_id)
        assert len(polls) == 1, "polled again after the session answered that it has no such job"
        return JobStatus(job_id, "gone")

    monkeypatch.setattr(jobs, "status", status)
    monkeypatch.setattr(jobs, "poll", status)
    colab.fail = True
    with pytest.raises(SchuColabError) as no_job:
        jobs.wait(FakeVm(colab, 0), "j1", sleep=colab.sleep, clock=colab.clock)
    assert no_job.value.message == "no job j1 on sx" and colab.slept == []


def test_watch_tolerates_colab_sessions_failing_at_the_start_and_refuses_a_bare_number(
        colab: FakeColab, capsys: pytest.CaptureFixture[str]) -> None:
    colab.fail = True
    said: list[str] = []

    def sleep(seconds: float) -> None:
        colab.sleep(seconds)
        if colab.seconds >= 2 * watch.UNREACHABLE_PAUSE:
            colab.fail = False

    result = watch.watch("sx", every=60, timeout=300, say=said.append, sleep=sleep, clock=colab.clock)
    assert result["timed_out"] and "goes on waiting" in said[0] and said[1:] == ["`colab sessions` answers again and lists sx"]
    assert colab.slept[:2] == [watch.UNREACHABLE_PAUSE, watch.UNREACHABLE_PAUSE]
    for flags in (["--timeout", "3600"], ["--every", "2"]):
        assert cli.main(["watch", "sx", *flags]) == 2
        assert "with its unit" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        cli.main(["job", "wait", "--help"])
    assert "a number of seconds" in " ".join(capsys.readouterr().out.split())


def test_only_the_colab_cli_message_for_a_missing_session_counts_as_lost(monkeypatch: pytest.MonkeyPatch,
                                                                         local: LocalKernel) -> None:
    assert kernel.lost_marks("sk") == ("[colab] Session 'sk' appears to be lost", "[colab] Session 'sk' not found.")
    real = local.run_command
    calls: list[int] = []

    def once_not_found(args: list[str], timeout: float) -> CommandResult:
        calls.append(1)
        local.names.add(args[3])
        if len(calls) == 1:
            return CommandResult(1, "[colab] Requirements file 'r.txt' not found locally.\n")
        return real(args, timeout)

    monkeypatch.setattr(kernel, "run_command", once_not_found)
    answer = kernel.run_snippet("sk", "echo hi", 10.0, say=lambda line: None, sleep=lambda seconds: None)
    assert "hi" in str(answer) and len(calls) == 2


def test_redaction_covers_headers_json_quoted_and_url_encoded_tokens() -> None:
    cases = {
        "Authorization: Bearer ya29.SECRET": "Authorization: Bearer REDACTED",
        "{'Authorization': 'Bearer SECRET'}": "{'Authorization': 'Bearer REDACTED'}",
        '{"token": "SECRET value", "n": 1}': '{"token": "REDACTED", "n": 1}',
        '"access_token":"SECRET"': '"access_token":"REDACTED"',
        "token: SECRET": "token: REDACTED",
        "x-colab-runtime-proxy-token: SECRET": "x-colab-runtime-proxy-token: REDACTED",
        "a?u=1&token%3DSE%2FCRET%26b=2": "a?u=1&token%3DREDACTED%26b=2",
        "token='SECRET value'": "token='REDACTED'",
        "max_new_tokens=512 tokenizer=gpt2": "max_new_tokens=512 tokenizer=gpt2",
    }
    for text, shown in cases.items():
        assert process.redact(text) == shown


def test_the_ledger_index_follows_appends_and_is_rebuilt_when_the_ledger_changes(colab: FakeColab) -> None:
    ledger.record_seen({"sx": "ep-1"}, now=START)
    assert ledger.current()["sx"].last_seen == START
    index = ledger.LEDGER.with_name(ledger.LEDGER.name + ".runs.json")
    assert index.exists()
    ledger.record_new("sy", "CPU", "Standard", "ep-y", now=START)
    ledger.record_stopping("sy", now=START + timedelta(minutes=1))
    assert ledger.current()["sy"].stopping == START + timedelta(minutes=1)
    ledger.record_stop("sy", now=START + timedelta(minutes=2))
    ledger.append({"event": "missing", "name": "sx", "endpoint": "ep-1", "time": ledger.stamp(START)})

    def fields(run: ledger.Run) -> tuple[Any, ...]:
        return (run.name, run.endpoint, run.start, run.stop, run.stopping, run.last_seen, run.missing)

    full = {name: fields(run) for name, run in ledger.latest_runs(ledger.read()).items()}
    assert {name: fields(run) for name, run in ledger.current().items()} == full
    ledger.LEDGER.write_text(ledger.LEDGER.read_text(encoding="utf-8").replace('"sy"', '"sz"'), encoding="utf-8")
    assert set(ledger.current()) == {"sx", "sz"}  # same size, other bytes: rebuilt


def test_cost_help_says_what_ended_by_colab_covers(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        cli.main(["cost", "--help"])
    text = " ".join(capsys.readouterr().out.split())
    assert "'ended by Colab' means ended without `schu-colab stop`: by Colab, or by `colab stop` or the Colab web page" \
           in text
