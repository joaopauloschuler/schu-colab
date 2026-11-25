"""Sessions: parsing ``colab sessions``, ``new`` (retries, refusal, arguments), ``status`` and ``stop`` (all faked)."""

from __future__ import annotations

import json
from typing import Any

import pytest

from schu_colab import cli, sessions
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
    assert document["units_per_hour"] == 1.94 and document["cost_source"] == "measured"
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
    assert out.startswith("⚠ ltx") and "L4 | Standard | 1.94 units/h" in out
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
