"""The cost ledger and ``schu-colab cost``: writes (also from 2 processes at once), hours, the unknown-start and
ended-by-Colab cases, ``--since``, and the ledger lines that ``new``/``stop``/``list``/``run``/jobs write (all faked)."""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from schu_colab import cli, costs, jobs, ledger, sessions
from schu_colab.process import CommandResult
from schu_colab.sessions import SessionInfo

from tests.test_sessions import FakeColab

T0 = datetime(2026, 11, 25, 10, 0, tzinfo=timezone.utc)
L4_LINE = "[gpu1] gpu-l4-s-aaa | Hardware: L4 | Shape: Standard | Variant: GPU"
L4 = SessionInfo("gpu1", "gpu-l4-s-aaa", {"Hardware": "L4", "Shape": "Standard", "Variant": "GPU"})
USAGE = "Current balance: 1768.30 compute units\nUsage rate: 1.94/hr\nActive assignments: 1\n"


def _at(minutes: float) -> datetime:
    return T0 + timedelta(minutes=minutes)


def _event(kind: str, name: str, minutes: float, **extra: Any) -> dict[str, Any]:
    return {"event": kind, "name": name, "time": ledger.stamp(_at(minutes)), **extra}


def _new(name: str, minutes: float, hardware: str = "L4", shape: str = "Standard", endpoint: str = "gpu-l4-s-aaa"
         ) -> dict[str, Any]:
    return _event("new", name, minutes, hardware=hardware, shape=shape, endpoint=endpoint)


def test_append_and_read(tmp_path: Path) -> None:
    path = tmp_path / "deep" / "ledger.jsonl"
    ledger.append({"event": "stop", "name": "a", "time": "2026-11-25T10:00:00+00:00"}, path)
    path.open("a", encoding="utf-8").write("not json\n{\"x\": 1}\n")
    ledger.append({"event": "stop", "name": "b", "time": "2026-11-25T10:01:00+00:00"}, path)
    assert [event["name"] for event in ledger.read(path)] == ["a", "b"]
    assert ledger.read(tmp_path / "missing.jsonl") == []


def test_recent_drops_the_cut_first_line(tmp_path: Path) -> None:
    path = tmp_path / "ledger.jsonl"
    for index in range(50):
        ledger.append({"event": "seen", "name": f"s{index}", "time": "2026-11-25T10:00:00+00:00"}, path)
    found = ledger.recent(path, size=200)
    assert found and found[-1]["name"] == "s49" and len(found) < 50


def test_unwritable_ledger_warns(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("", encoding="utf-8")
    ledger.append({"event": "stop", "name": "a", "time": "x"}, blocker / "ledger.jsonl")
    assert "cannot write the cost ledger" in capsys.readouterr().err


def test_two_processes_append_at_once(tmp_path: Path) -> None:
    path = tmp_path / "ledger.jsonl"
    script = ("import sys; from pathlib import Path; from schu_colab import ledger\n"
              "for i in range(300): ledger.append({'event': 'seen', 'name': sys.argv[2], 'i': i, 'pad': 'x' * 500, "
              "'time': '2026-11-25T10:00:00+00:00'}, Path(sys.argv[1]))\n")
    writers = [subprocess.Popen([sys.executable, "-c", script, str(path), name]) for name in ("p1", "p2")]
    assert [writer.wait(timeout=60) for writer in writers] == [0, 0]
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 600
    events = [json.loads(line) for line in lines]  # every line whole
    for name in ("p1", "p2"):
        assert [event["i"] for event in events if event["name"] == name] == list(range(300))


def test_seen_is_written_at_most_once_a_minute() -> None:
    ledger.record_new("gpu1", "L4", "Standard", "gpu-l4-s-aaa", now=_at(0))
    ledger.record_seen({"gpu1": "gpu-l4-s-aaa", "other": ""}, now=_at(0.5))
    ledger.record_seen({"gpu1": "gpu-l4-s-aaa", "other": ""}, now=_at(0.9))
    ledger.record_seen({"gpu1": "gpu-l4-s-aaa"}, now=_at(1.0))
    seen = [(event["name"], event["time"]) for event in ledger.read() if event["event"] == "seen"]
    assert seen == [("other", ledger.stamp(_at(0.5))), ("gpu1", ledger.stamp(_at(1.0)))]


def test_jobs_are_recorded_once() -> None:
    ledger.record_jobs("gpu1", [("j1", 20.0, 100.0), ("j2", 5.0, 200.0)], now=_at(3))
    ledger.record_jobs("gpu1", [("j1", 20.0, 100.0), ("j1", 7.0, 900.0)], now=_at(4))  # id used again later
    assert [(event["id"], event["seconds"]) for event in ledger.read()] == [("j1", 20.0), ("j2", 5.0), ("j1", 7.0)]


def test_stopped_session_hours_units_and_jobs() -> None:
    events = [_new("gpu1", 0), _event("job", "gpu1", 20, id="j1", seconds=600.0, started=1.0),
              _event("stop", "gpu1", 90)]
    report = costs.build_report(events, [], _at(200))
    [item] = report.sessions
    assert (item.state, item.hours, item.units, item.approximate) == ("stopped", 1.5, 4.095, False)
    assert item.jobs == [costs.JobCost("j1", 600.0)]
    assert (report.total_hours, report.total_units) == (1.5, 4.095)


def test_running_session_counts_to_now_and_approximate_rate() -> None:
    events = [_new("t1", 0, "T4", "High-RAM", "gpu-t4-hm-x")]
    listed = [SessionInfo("t1", "gpu-t4-hm-x", {"Hardware": "T4", "Shape": "High-RAM", "Variant": "GPU"})]
    [item] = costs.build_report(events, listed, _at(30)).sessions
    assert (item.state, item.hours, item.units, item.approximate) == ("running", 0.5, 0.95, True)


def test_ended_by_colab_counts_to_last_seen() -> None:
    events = [_new("gpu1", 0), _event("seen", "gpu1", 30, endpoint="gpu-l4-s-aaa"), _event("seen", "gpu1", 45)]
    [item] = costs.build_report(events, [], _at(300)).sessions
    assert (item.state, item.hours, item.end) == (costs.ENDED_BY_COLAB, 0.75, ledger.stamp(_at(45)))


def test_unknown_start_is_listed_without_hours() -> None:
    report = costs.build_report([], [L4], _at(10))
    [item] = report.sessions
    assert (item.state, item.hours, item.units, item.units_per_hour) == (costs.UNKNOWN_START, None, None, 2.73)
    assert report.total_hours == 0.0


def test_same_name_on_another_vm_is_not_ours() -> None:
    events = [_new("gpu1", 0, endpoint="gpu-l4-s-old"), _event("seen", "gpu1", 10, endpoint="gpu-l4-s-old"),
              _event("seen", "gpu1", 50, endpoint="gpu-l4-s-aaa")]
    report = costs.build_report(events, [L4], _at(60))
    assert [(item.state, item.hours) for item in report.sessions] == [(costs.ENDED_BY_COLAB, round(10 / 60, 3)),
                                                                     (costs.UNKNOWN_START, None)]


def test_reused_name_after_stop_is_a_new_run() -> None:
    events = [_new("gpu1", 0), _event("stop", "gpu1", 60), _event("seen", "gpu1", 70), _new("gpu1", 120),
              _event("stop", "gpu1", 150)]
    report = costs.build_report(events, [], _at(200))
    assert [item.hours for item in report.sessions] == [1.0, 0.5]
    assert report.total_hours == 1.5


def test_since_and_name() -> None:
    events = [_new("a", 0), _event("stop", "a", 60), _new("b", 90, "CPU", "Standard", "m-b"),
              _event("job", "b", 100, id="early", seconds=1.0, started=1.0),
              _event("job", "b", 200, id="late", seconds=2.0, started=2.0), _event("stop", "b", 210)]
    report = costs.build_report(events, [], _at(300), since=_at(120))
    [item] = report.sessions  # a ended before --since
    assert (item.name, item.hours, [job.id for job in item.jobs]) == ("b", 1.5, ["late"])
    assert report.since == ledger.stamp(_at(120))
    assert [item.name for item in costs.build_report(events, [], _at(300), name="a").sessions] == ["a"]


def test_parse_usage() -> None:
    assert costs.parse_usage(USAGE) == costs.Usage(1768.3, 1.94, 1)
    assert costs.parse_usage("Error: not signed in") is None


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> FakeColab:
    colab = FakeColab([L4_LINE], [("created", "[cpu9] m-s-9 | Hardware: CPU | Shape: Standard | Variant: DEFAULT")])
    real = colab.__call__

    def answer(args: list[str], timeout_seconds: float) -> CommandResult:
        if args[1] == "usage":
            return CommandResult(0, USAGE)
        return real(args, timeout_seconds)

    for module in (sessions, costs):
        monkeypatch.setattr(module, "run_command", answer)
        monkeypatch.setattr(module, "find_program", lambda name: "/usr/bin/colab")
    monkeypatch.setattr("schu_colab.ssh.end_master", lambda name: False)
    return colab


def test_new_list_stop_write_the_ledger(fake: FakeColab, capsys: pytest.CaptureFixture[str]) -> None:
    sessions.new_session("cpu9", "CPU", say=lambda line: None)
    assert cli.main(["--json", "list"]) == 0
    listed = {item["name"]: item for item in json.loads(capsys.readouterr().out)["sessions"]}
    assert listed["cpu9"]["hours"] is not None and listed["cpu9"]["units"] is not None
    assert listed["gpu1"]["hours"] is None and listed["gpu1"]["gpu"] is True
    assert cli.main(["list"]) == 0
    text = capsys.readouterr().out
    assert "units so far" in text and "unknown start, age unknown" in text and "⚠" in text
    sessions.stop_session("cpu9")
    kinds = [(event["event"], event["name"]) for event in ledger.read()]
    assert ("new", "cpu9") in kinds and kinds[-1] == ("stop", "cpu9") and ("seen", "gpu1") in kinds


def test_cost_command_text_and_json(fake: FakeColab, capsys: pytest.CaptureFixture[str]) -> None:
    for event in (_new("old", 0), _event("stop", "old", 30)):
        ledger.append(event)
    assert cli.main(["cost", "--json"]) == 0
    document = json.loads(capsys.readouterr().out)
    assert document["ok"] and document["usage"]["balance"] == 1768.3 and document["total_hours"] == 0.5
    assert [item["state"] for item in document["sessions"]] == ["stopped", "unknown start"]
    assert cli.main(["cost", "old", "--since", "2026-11-25"]) == 0
    text = capsys.readouterr().out
    assert "old" in text and "gpu1" not in text and "balance 1768.30 units" in text
    assert cli.main(["cost", "--since", "yesterday"]) == 2
    assert "bad --since" in capsys.readouterr().err


def test_cost_api_without_usage(fake: FakeColab, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(costs, "run_command", lambda args, timeout: CommandResult(1, "boom"))
    import schu_colab

    report = schu_colab.cost()
    assert report.usage is None and "colab usage" in report.notes[0]
    assert [item.state for item in report.sessions] == [costs.UNKNOWN_START]


class _FakeSession:
    name = "gpu1"


def test_job_status_records_ended_jobs(monkeypatch: pytest.MonkeyPatch) -> None:
    output = ("now\t200\n"
              "job\tj1\t11\t100\t120\t0\t12\t0\t0\techo hi\n"
              "job\tj2\t13\t150\t\t\t14\t1\t0\tsleep 9\n")
    monkeypatch.setattr(jobs, "run_script", lambda session, script, what, cwd=None: output)
    jobs.jobs(_FakeSession())  # type: ignore[arg-type]
    jobs.jobs(_FakeSession())  # type: ignore[arg-type]
    assert [(event["id"], event["seconds"]) for event in ledger.read()] == [("j1", 20.0)]


def test_the_one_running_session_is_charged_at_the_rate_colab_reports_and_shows_its_age() -> None:
    events = [_new("gpu1", 0), _new("old", -300, endpoint="gpu-l4-s-old"), _event("stop", "old", -180)]
    usage = costs.Usage(1220.0, 2.81, 1)
    report = costs.build_report(events, [L4], _at(120), usage=usage)
    running = next(item for item in report.sessions if item.name == "gpu1")
    old = next(item for item in report.sessions if item.name == "old")
    assert (running.units_per_hour, running.units, running.rate_source) == (2.81, 5.62, sessions.REPORTED)
    assert (running.age_hours, running.limit_hours, running.hours_left) == (2.0, 24.0, 22.0)
    assert (old.units_per_hour, old.units, old.rate_source, old.age_hours) == (2.73, 5.46, "table", None)
    text = costs.format_report({"command": "cost", "ok": True, **report.as_dict()})
    assert "running, age 2.00 h, 22.00 h left of 24 h" in text and "5.62 units at 2.81 units/h (colab usage)" in text
    two = costs.build_report(events, [L4, SessionInfo("x", "m-s-x", {"Hardware": "CPU"})], _at(120),
                             usage=costs.Usage(1220.0, 2.89, 2))
    assert next(item for item in two.sessions if item.name == "gpu1").units_per_hour == 2.73


def test_the_l4_rate_follows_the_balance_of_2026_12_04() -> None:
    hours = 2.33  # qg-l4c, 09:53 to 12:13 local time, the only session then: 1227.51 before, 1221.16 after
    assert round((1227.51 - 1221.16) / hours, 2) == costs.rate("L4", "Standard")[0] == 2.73
