"""Colab's limit on continuous run (:mod:`schu_colab.runlimit`): the table, the age and the warnings of ``job start``
and ``setup`` (never a refusal)."""

from __future__ import annotations

from datetime import timedelta
from typing import Any

import pytest

from schu_colab import cli, jobs, ledger, routes, runlimit
from schu_colab.jobs import JobStatus


def test_only_the_l4_has_a_limit_and_the_texts_say_where_it_comes_from() -> None:
    assert runlimit.RUN_LIMIT_HOURS == {"L4": 24.0} and runlimit.limit_hours("cpu") is None
    assert "24 h for an L4 as observed" in runlimit.LIMIT_SOURCE and "12.56 h" in runlimit.NOT_GUARANTEED
    past = {"hardware": "L4", **runlimit.fields("L4", 25.5)}  # a cost item or a listed session: it has its hardware
    assert runlimit.text(past) == "age 25.50 h, 1.50 h past the 24 h observed for an L4"
    assert runlimit.text(runlimit.fields("L4", 22.0)) == "age 22.00 h, 2.00 h left of 24 h"
    assert runlimit.text(runlimit.fields("CPU", 1.0)) == "age 1.00 h"
    assert runlimit.text(runlimit.fields("L4", None)) == "age unknown (not created by schu-colab)"


@pytest.mark.parametrize(("hardware", "hours", "warned"), [("L4", 22.5, True), ("L4", 21.5, False),
                                                            ("L4", 25.0, True), ("CPU", 30.0, False)])
def test_the_warning_comes_only_within_the_margin_of_a_known_limit(hardware: str, hours: float, warned: bool) -> None:
    ledger.record_new("s1", hardware, "Standard", "ep", now=ledger.utc_now() - timedelta(hours=hours))
    said: list[str] = []
    assert (runlimit.warn_near_limit("s1", said.append) is not None) == warned == bool(said)
    if warned and hours > 24:
        assert "past it" in said[0]


def test_no_warning_for_a_stopped_or_unknown_session() -> None:
    assert runlimit.warn_near_limit("nobody", pytest.fail) is None
    ledger.record_new("s1", "L4", "Standard", "ep", now=ledger.utc_now() - timedelta(hours=23))
    ledger.record_stop("s1")
    assert runlimit.warn_near_limit("s1", pytest.fail) is None


def test_job_start_warns_on_stderr_and_still_starts(monkeypatch: pytest.MonkeyPatch,
                                                    capsys: pytest.CaptureFixture[str]) -> None:
    ledger.record_new("s1", "L4", "Standard", "ep", now=ledger.utc_now() - timedelta(hours=23.5))

    class Fake:
        name, route = "s1", "ssh"

        @staticmethod
        def say(line: str) -> None:
            print(line, file=__import__("sys").stderr)

    monkeypatch.setattr(routes, "open_session", lambda name, route, say=None: Fake())
    started: list[Any] = []
    monkeypatch.setattr(jobs, "start", lambda session, command, cwd, job_id: started.append(command) or
                        JobStatus("j1", "running"))
    assert cli.main(["job", "start", "s1", "--", "true"]) == 0
    captured = capsys.readouterr()
    assert started == ["true"] and "warning: the session s1 (L4) has run 23.50 h" in captured.err
    assert "0.50 h are left" in captured.err
