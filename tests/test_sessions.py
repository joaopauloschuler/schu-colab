"""Sessions: parsing ``colab sessions``, ``new`` (retries, refusal, arguments), ``status`` and ``stop`` (all faked)."""

from __future__ import annotations

import json
from datetime import timedelta
from typing import Any

import pytest

from schu_colab import cli, costs, ledger, sessions
from schu_colab.errors import SchuColabError
from schu_colab.process import CommandResult

LTX = "[ltx] gpu-l4-s-ass1a1-2kplqnxw0eyqp | Hardware: L4 | Shape: Standard | Variant: GPU"
SC2 = "[sc2] m-hm-use4b0-3hgc0ystwy658 | Hardware: CPU | Shape: High-RAM | Variant: DEFAULT"
EMPTY = "[colab] No active sessions found on server."
BUSY = "Error: 503 Service Unavailable"


class FakeColab:
    """A fake ``run_command``: ``colab sessions`` answers from ``listed``; ``new``/``stop`` follow scripts."""

    def __init__(self, listed: list[str], new_outcomes: list[tuple[str, str | None]] | None = None,
                 stop_removes: bool = True) -> None:
        self.listed = listed
        self.new_outcomes = list(new_outcomes or [])
        self.stop_removes = stop_removes
        self.calls: list[list[str]] = []

    def __call__(self, args: list[str], timeout_seconds: float) -> CommandResult:
        self.calls.append(args)
        verb = args[1]
        if verb == "sessions":
            return CommandResult(0, "\n".join(self.listed) if self.listed else EMPTY)
        if verb == "new":
            output, line = self.new_outcomes.pop(0)
            if line is not None:
                self.listed.append(line)
            return CommandResult(0 if line else 1, output)
        if verb == "stop":
            name = args[args.index("-s") + 1]
            if self.stop_removes:
                self.listed = [line for line in self.listed if not line.startswith(f"[{name}]")]
            return CommandResult(0, f"Session {name} stopped")
        raise AssertionError(f"unexpected colab call {args}")

    def verbs(self) -> list[str]:
        return [call[1] for call in self.calls]


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> FakeColab:
    colab = FakeColab([LTX])
    monkeypatch.setattr(sessions, "run_command", colab)
    monkeypatch.setattr(sessions, "find_program", lambda name: "/usr/bin/colab")
    monkeypatch.setattr("schu_colab.ssh.end_master", lambda name: colab.calls.append(["end_master", name]) or False)
    return colab


def _quiet_new(*args: Any, **kwargs: Any) -> tuple[dict[str, Any], list[str], list[float]]:
    said: list[str] = []
    slept: list[float] = []
    result = sessions.new_session(*args, say=said.append, sleep=slept.append, **kwargs)
    return result, said, slept


def test_parse_real_line() -> None:
    [session] = sessions.parse_sessions(LTX)
    assert (session.name, session.endpoint, session.hardware, session.shape) == (
        "ltx", "gpu-l4-s-ass1a1-2kplqnxw0eyqp", "L4", "Standard")
    assert session.gpu is True
    document = session.as_dict()
    assert document["units_per_hour"] == 2.73 and document["cost_source"] == "measured"
    assert "uptime" not in document


def test_parse_empty_output() -> None:
    assert sessions.parse_sessions(EMPTY) == []
    assert sessions.parse_sessions("") == []


def test_parse_cpu_and_uptime() -> None:
    [session] = sessions.parse_sessions(SC2 + " | Uptime: 0:05:00")
    document = session.as_dict()
    assert document["gpu"] is False and document["uptime"] == "0:05:00"
    assert (document["units_per_hour"], document["cost_source"]) == (0.26, "measured")


def test_unknown_cost_is_none() -> None:
    [session] = sessions.parse_sessions("[g] gpu-g4-x | Hardware: G4 | Shape: Standard | Variant: GPU")
    assert session.as_dict()["units_per_hour"] is None


@pytest.mark.parametrize(("hardware", "high_mem", "tail"), [
    ("CPU", False, []), ("CPU", True, ["--high-mem"]), ("L4", False, ["--gpu", "L4"]),
    ("A100", True, ["--gpu", "A100", "--high-mem"])])
def test_new_args(hardware: str, high_mem: bool, tail: list[str]) -> None:
    assert sessions.new_args("colab", "x", hardware, high_mem) == ["colab", "new", "-s", "x", *tail]


def test_new_creates(fake: FakeColab) -> None:
    fake.new_outcomes = [("created", SC2)]
    result, said, slept = _quiet_new("sc2", "cpu", high_mem=True)
    assert result["created"] is True and result["session"]["name"] == "sc2" and result["notes"] == []
    assert fake.calls[1] == ["/usr/bin/colab", "new", "-s", "sc2", "--high-mem"]
    assert slept == [] and "try 1/4" in said[0]


def test_new_retries_on_503(fake: FakeColab) -> None:
    fake.new_outcomes = [(BUSY, None), (BUSY, None), ("ok", "[a] gpu-a100-x | Hardware: A100 | Shape: Standard")]
    result, said, slept = _quiet_new("a", "A100")
    assert result["created"] is True
    assert slept == list(sessions.RETRY_PAUSES[:2])
    assert sum("try " in line for line in said) == 3 and "HTTP 503" in said[1]


def test_new_gives_up_after_four_503s(fake: FakeColab) -> None:
    fake.new_outcomes = [(BUSY, None)] * 4
    with pytest.raises(SchuColabError, match="after 4 tries: no L4 capacity"):
        _quiet_new("b", "L4")
    assert fake.verbs().count("new") == 4


def test_new_does_not_retry_other_failures(fake: FakeColab) -> None:
    fake.new_outcomes = [("Error: not entitled to A100", None)]
    with pytest.raises(SchuColabError, match="after 1 try: Error: not entitled"):
        _quiet_new("c", "A100")
    assert fake.verbs().count("new") == 1


def test_new_refuses_an_existing_name(fake: FakeColab) -> None:
    with pytest.raises(SchuColabError, match="already exists") as error:
        _quiet_new("ltx", "L4")
    assert "--reuse" in error.value.next_command
    assert "new" not in fake.verbs()


def test_new_reuse(fake: FakeColab) -> None:
    result, _, _ = _quiet_new("ltx", "L4", reuse=True)
    assert result["created"] is False and result["session"]["hardware"] == "L4"
    with pytest.raises(SchuColabError, match="not CPU"):
        _quiet_new("ltx", "CPU", reuse=True)
    assert "new" not in fake.verbs()


def test_high_mem_on_l4_notes_it(fake: FakeColab) -> None:
    fake.new_outcomes = [("ok", "[d] gpu-l4-y | Hardware: L4 | Shape: Standard | Variant: GPU")]
    result, said, _ = _quiet_new("d", "L4", high_mem=True)
    assert result["notes"] == ["--high-mem is ignored for L4 (Colab offers it in one shape only)"]
    assert said[0].startswith("note: --high-mem is ignored")


def test_bad_name_creates_nothing(fake: FakeColab) -> None:
    with pytest.raises(SchuColabError, match="bad session name"):
        _quiet_new("a b", "CPU")
    assert fake.calls == []


def test_status_missing_names_list(fake: FakeColab) -> None:
    with pytest.raises(SchuColabError, match="no session named 'nope'") as error:
        sessions.session_status("nope")
    assert error.value.next_command == "schu-colab list"


def test_stop_confirms(fake: FakeColab) -> None:
    fake.listed.append(SC2)
    result = sessions.stop_session("sc2")
    assert result["stopped"]["name"] == "sc2"
    assert fake.calls[1:3] == [["end_master", "sc2"], ["/usr/bin/colab", "stop", "-s", "sc2"]]
    assert fake.verbs() == ["sessions", "sc2", "stop", "sessions"]
    assert fake.listed == [LTX]


def test_stop_still_listed_is_an_error(fake: FakeColab) -> None:
    fake.listed.append(SC2)
    fake.stop_removes = False
    with pytest.raises(SchuColabError, match="still listed"):
        sessions.stop_session("sc2")


def test_stop_unknown_stops_nothing(fake: FakeColab) -> None:
    with pytest.raises(SchuColabError, match="no session named"):
        sessions.stop_session("sc2")
    assert "stop" not in fake.verbs()


def test_stop_needs_a_name(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["stop"]) == 2
    assert "NAME" in capsys.readouterr().err


def test_list_cli_text_and_json(fake: FakeColab, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["list"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("⚠ ltx") and "L4 | Standard | 2.73 units/h" in out
    assert cli.main(["list", "--json"]) == 0
    document = json.loads(capsys.readouterr().out)
    assert document["ok"] is True and document["sessions"][0]["gpu"] is True
    assert fake.verbs() == ["sessions", "sessions"]


def test_list_empty(fake: FakeColab, capsys: pytest.CaptureFixture[str]) -> None:
    fake.listed = []
    assert cli.main(["list"]) == 0
    assert capsys.readouterr().out.strip() == "no sessions"


def test_new_cli_requires_gpu(fake: FakeColab, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["new", "x"]) == 2
    assert "--gpu" in capsys.readouterr().err
    assert fake.calls == []


# -- age, time left, the rate Colab reports, a machine listed without its name --------------------------

def test_list_and_status_show_the_age_and_for_an_l4_the_hours_left(fake: FakeColab, capsys: pytest.CaptureFixture[str]
                                                                   ) -> None:
    fake.listed = [LTX, SC2]
    now = ledger.utc_now()
    ledger.record_new("ltx", "L4", "Standard", "gpu-l4-s-ass1a1-2kplqnxw0eyqp", now=now - timedelta(hours=20))
    ledger.record_new("sc2", "CPU", "High-RAM", "m-hm-use4b0-3hgc0ystwy658", now=now - timedelta(hours=3))
    assert cli.main(["list"]) == 0
    out = capsys.readouterr().out
    assert "age 20.00 h, 54.60 units so far, 4.00 h left of 24 h" in out
    [cpu] = [line for line in out.splitlines() if "sc2" in line]
    assert "age 3.00 h" in cpu and "left" not in cpu
    assert cli.main(["status", "sc2", "--json"]) == 0
    session = json.loads(capsys.readouterr().out)["session"]
    assert (session["age_hours"], session["limit_hours"], session["hours_left"]) == (3.0, None, None)


def test_a_session_schu_colab_did_not_create_has_an_unknown_age(fake: FakeColab, capsys: pytest.CaptureFixture[str]
                                                                ) -> None:
    assert cli.main(["status", "ltx"]) == 0
    assert "unknown start, age unknown" in capsys.readouterr().out


def test_one_session_gets_the_rate_colab_reports_when_it_is_the_one_active(
        fake: FakeColab, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    usage = {"active": 1}
    monkeypatch.setattr(costs, "account_usage",
                        lambda seconds=None: (costs.Usage(1220.0, 2.81, usage["active"]), ""))
    ledger.record_new("ltx", "L4", "Standard", "gpu-l4-s-ass1a1-2kplqnxw0eyqp",
                      now=ledger.utc_now() - timedelta(hours=1))
    assert cli.main(["status", "ltx"]) == 0
    out = capsys.readouterr().out
    assert "2.81 units/h (colab usage)" in out and "age 1.00 h, 2.81 units so far" in out
    usage["active"] = 2  # another session on the account: its rate cannot be told apart
    assert cli.main(["status", "ltx"]) == 0
    assert "2.73 units/h" in capsys.readouterr().out
    fake.listed = [LTX, SC2]
    monkeypatch.setattr(costs, "account_usage",
                        lambda seconds=None: pytest.fail("two sessions listed: colab usage is not read"))
    assert cli.main(["list"]) == 0
    assert cli.main(["status", "ltx"]) == 0  # status of one of two listed sessions: not read either


def test_new_and_status_take_colabs_rate_only_when_the_listing_has_one_session(
        fake: FakeColab, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    asked: list[float | None] = []

    def usage(seconds: float | None = None) -> Any:
        asked.append(seconds)
        return costs.Usage(1220.0, 2.73, 1), ""

    monkeypatch.setattr(costs, "account_usage", usage)
    fake.listed = [LTX]  # an L4 Colab counts as the one active session
    fake.new_outcomes = [("created", SC2)]
    result, _, _ = _quiet_new("sc2", "CPU", high_mem=True)
    assert result["session"]["cost_source"] == "measured" and result["session"]["units_per_hour"] == 0.26
    assert cli.main(["status", "sc2"]) == 0
    assert "(colab usage)" not in capsys.readouterr().out
    assert asked == []
    fake.listed = [LTX]
    assert cli.main(["status", "ltx"]) == 0
    assert "2.73 units/h (colab usage)" in capsys.readouterr().out
    assert asked == [costs.RATE_SECONDS] and costs.RATE_SECONDS == 15.0


def test_the_hours_past_the_limit_are_worded_as_past(fake: FakeColab, capsys: pytest.CaptureFixture[str]) -> None:
    ledger.record_new("ltx", "L4", "Standard", "gpu-l4-s-ass1a1-2kplqnxw0eyqp",
                      now=ledger.utc_now() - timedelta(hours=25.5))
    assert cli.main(["status", "ltx"]) == 0
    out = capsys.readouterr().out
    assert "1.50 h past the 24 h observed for an L4" in out and "-1.50" not in out


def test_new_refuses_a_name_whose_machine_is_listed_without_it(fake: FakeColab) -> None:
    ledger.record_new("ltx", "L4", "Standard", "gpu-l4-s-ass1a1-2kplqnxw0eyqp")
    fake.listed = [LTX.replace("[ltx]", "[?]")]
    for reuse in (False, True):
        with pytest.raises(SchuColabError) as refused:
            _quiet_new("ltx", "L4", reuse=reuse)
        assert refused.value.kind == "listed-without-name" and "second machine" in refused.value.message
        assert "--another-machine" in refused.value.next_command
    assert "new" not in fake.verbs()
    fake.new_outcomes = [("created", "[ltx] gpu-l4-s-other | Hardware: L4 | Shape: Standard | Variant: GPU")]
    result, _, _ = _quiet_new("ltx", "L4", another_machine=True)
    assert result["created"] is True and fake.verbs().count("new") == 1


def test_new_reuse_warns_near_the_l4_limit_without_refusing(fake: FakeColab) -> None:
    ledger.record_new("ltx", "L4", "Standard", "gpu-l4-s-ass1a1-2kplqnxw0eyqp",
                      now=ledger.utc_now() - timedelta(hours=23))
    result, said, _ = _quiet_new("ltx", "L4", reuse=True)
    assert result["created"] is False
    assert any(line.startswith("warning: the session ltx (L4) has run 23.00 h") and "1.00 h are left" in line
               for line in said)
