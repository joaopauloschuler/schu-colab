"""Services: the probe snippets (run by a local ``bash`` against a local socket), the ready-wait loop and the CLI."""

from __future__ import annotations

import json
import os
import socket
import subprocess
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from schu_colab import JobStatus, Service, cli, forwards, jobs, services
from schu_colab.errors import SchuColabError
from schu_colab.forwards import Forward


def _bash(script: str) -> str:
    return subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=30, check=True).stdout


@pytest.fixture
def listening() -> Iterator[int]:
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen()
        yield server.getsockname()[1]


def _closed_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


# -- the snippets -----------------------------------------------------------------------------------

def test_ready_script_probes_the_port_and_reads_the_job(tmp_path: Path, listening: int) -> None:
    folder = tmp_path / "jobs" / "web"
    folder.mkdir(parents=True)
    (folder / "runner").write_text(f"{os.getpid()}\n", encoding="utf-8")  # a live pid
    (folder / "started").write_text("100.0\n", encoding="utf-8")
    found = services.parse_services(_bash(services.ready_script("web", listening, str(tmp_path / "jobs"))))
    assert [(item.name, item.port, item.answers, item.job.state) for item in found] == \
        [("web", listening, True, "running")]
    silent = services.parse_services(_bash(services.ready_script("web", _closed_port(), str(tmp_path / "jobs"))))
    assert silent[0].answers is False


def test_services_script_lists_only_jobs_with_a_port(tmp_path: Path, listening: int) -> None:
    root = tmp_path / "jobs"
    for name, port in (("svc-a", str(listening)), ("svc-b", str(_closed_port())), ("plain", None)):
        (root / name).mkdir(parents=True)
        (root / name / "exit").write_text("0\n", encoding="utf-8")
        if port:
            (root / name / "port").write_text(port, encoding="utf-8")
    found = {item.name: item for item in services.parse_services(_bash(services.services_script(str(root))))}
    assert sorted(found) == ["svc-a", "svc-b"]
    assert found["svc-a"].answers and not found["svc-b"].answers and found["svc-a"].job.state == "done"
    assert services.parse_services(_bash(services.services_script(str(tmp_path / "none")))) == []


def test_tail_script_prints_the_last_lines(tmp_path: Path) -> None:
    (tmp_path / "web").mkdir()
    (tmp_path / "web" / "log").write_text("".join(f"{n}\n" for n in range(30)), encoding="utf-8")
    assert _bash(services.tail_script("web", 3, str(tmp_path))) == "27\n28\n29\n"
    assert _bash(services.tail_script("nope", 3, str(tmp_path))) == ""


def test_service_names() -> None:
    assert services.service_name(8188) == "svc-8188"
    assert services.service_name(8188, "comfy") == "comfy"
    with pytest.raises(SchuColabError, match="bad job id"):
        services.service_name(8188, "a b")


# -- the ready-wait loop (start and probe mocked) ---------------------------------------------------

class Clock:
    def __init__(self) -> None:
        self.now = 0.0
        self.pauses: list[float] = []

    def sleep(self, seconds: float) -> None:
        self.pauses.append(seconds)
        self.now += seconds


class Vm:
    name = "sc6"

    def __init__(self) -> None:
        self.said: list[str] = []

    def say(self, line: str) -> None:
        self.said.append(line)


@pytest.fixture
def started(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []

    def start(session: Any, command: Any, cwd: Any, job_id: Any, files: Any = None) -> JobStatus:
        calls.append({"command": command, "cwd": cwd, "id": job_id, "files": files})
        return JobStatus(job_id, "running")

    monkeypatch.setattr(jobs, "start", start)
    monkeypatch.setattr(jobs, "remove", lambda session, job_id: calls.append({"removed": job_id}) or "removed")
    return calls


def _probes(monkeypatch: pytest.MonkeyPatch, clock: Clock, answers: list[tuple[bool, str]]) -> None:
    def probe(session: Any, name: str, port: int) -> Service:
        clock.now += 0.3  # one ssh call
        ok, state = answers.pop(0)
        return Service(name, port, ok, JobStatus(name, state, 1 if state == "done" else None))

    monkeypatch.setattr(services, "probe", probe)


def test_serve_waits_until_the_port_answers(monkeypatch: pytest.MonkeyPatch, started: list[dict[str, Any]]) -> None:
    clock = Clock()
    _probes(monkeypatch, clock, [(False, "starting"), (False, "running"), (False, "running"), (True, "running")])
    service = services.serve(Vm(), ["python3", "-m", "http.server", "8765"], 8765, sleep=clock.sleep,
                             clock=lambda: clock.now)
    assert started == [{"removed": "svc-8765"},  # an ended job of the name gives way (a running one is kept)
                       {"command": ["python3", "-m", "http.server", "8765"], "cwd": None, "id": "svc-8765",
                        "files": {"port": "8765"}}]
    assert service.answers and service.name == "svc-8765" and clock.pauses == [0.5, 1.0, 2.0]
    assert service.seconds == 4.7


def test_serve_fails_with_the_log_when_the_job_dies(monkeypatch: pytest.MonkeyPatch,
                                                     started: list[dict[str, Any]]) -> None:
    clock = Clock()
    _probes(monkeypatch, clock, [(False, "running"), (False, "done")])
    monkeypatch.setattr(jobs, "run_script", lambda session, script, what: "Traceback\nOSError: port in use\n")
    with pytest.raises(SchuColabError, match="exited with code 1 before port 8188 answered") as caught:
        services.serve(Vm(), "python3 main.py", 8188, name="comfy", sleep=clock.sleep, clock=lambda: clock.now)
    assert caught.value.message.endswith("its last log lines:\nTraceback\nOSError: port in use")
    assert caught.value.next_command == "schu-colab job logs sc6 comfy"


def test_serve_gives_up_after_wait_and_says_it_is_waiting(monkeypatch: pytest.MonkeyPatch,
                                                          started: list[dict[str, Any]]) -> None:
    clock = Clock()
    _probes(monkeypatch, clock, [(False, "running")] * 100)
    vm = Vm()
    with pytest.raises(SchuColabError, match="did not answer within 40 s; service svc-1 goes on running"):
        services.serve(vm, "sleep 99", 1, wait=40, sleep=clock.sleep, clock=lambda: clock.now)
    assert len(vm.said) == 2 and "waiting for port 1 of sc6" in vm.said[0]
    assert 40 <= clock.now < 41


def test_serve_refuses_a_bad_port(started: list[dict[str, Any]]) -> None:
    with pytest.raises(SchuColabError, match="not between 1 and 65535"):
        services.serve(Vm(), "x", 70000)
    assert started == []


def test_services_adds_the_local_forward(monkeypatch: pytest.MonkeyPatch) -> None:
    output = "svc\tsvc-8765\t8765\t1\nsvc\tcomfy\t8188\t0\n" + "\t".join(
        ["job", "comfy", "9", "100.0", "", "", "8", "1", "0", "python3 main.py"]) + "\nnow\t130.0\n"
    monkeypatch.setattr(jobs, "run_script", lambda session, script, what: output)
    monkeypatch.setattr(forwards, "forwards", lambda session: [Forward(8766, 8765)])
    found = services.services(Vm())  # type: ignore[arg-type]
    assert [(item.name, item.answers, item.job.state, item.local) for item in found] == \
        [("comfy", False, "running", None), ("svc-8765", True, "gone", 8766)]
    assert services.format_service(found[1].as_dict()) == "svc-8765 port 8765 gone answers forwarded to 127.0.0.1:8766"


# -- CLI --------------------------------------------------------------------------------------------

def test_cli_serve(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    seen: dict[str, Any] = {}

    def serve(session: Any, command: Any, port: int, name: Any, cwd: Any, wait: Any, forward: bool = False,
              bind: str = "127.0.0.1") -> Service:
        assert (forward, bind) == (False, "127.0.0.1")
        seen.update(session=session.name, command=command, port=port, name=name, cwd=cwd, wait=wait)
        return Service("svc-8765", port, True, JobStatus("svc-8765", "running"), 3.2)

    monkeypatch.setattr(services, "serve", serve)
    assert cli.main(["serve", "sc6", "--port", "8765", "--wait", "60", "--", "python3", "-m", "http.server"]) == 0
    assert capsys.readouterr().out == ("svc-8765 answers on port 8765 of sc6 after 3.2 s\n"
                                       "next: schu-colab forward sc6 8765\n")
    assert seen == {"session": "sc6", "command": ["python3", "-m", "http.server"], "port": 8765, "name": None,
                    "cwd": None, "wait": 60.0}
    assert cli.main(["--json", "serve", "sc6", "--port", "8765", "--name", "web", "--", "x"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert (out["command"], out["answers"], out["seconds"], seen["name"], seen["command"]) == \
        ("serve", True, 3.2, "web", "x")


def test_cli_services_empty(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(services, "services", lambda session: [])
    assert cli.main(["services", "sc6"]) == 0
    assert capsys.readouterr().out == "no services\n"


# -- serve with a forward ---------------------------------------------------------------------------

def test_serve_forwards_on_the_bind_address_once_the_port_answers(monkeypatch: pytest.MonkeyPatch,
                                                                    started: list[dict[str, Any]]) -> None:
    clock = Clock()
    _probes(monkeypatch, clock, [(False, "running"), (True, "running")] * 2)
    made: list[tuple[int, Any, str]] = []
    monkeypatch.setattr(forwards, "port_free", lambda port, bind: True)
    monkeypatch.setattr(forwards, "forward", lambda session, port, local, bind: made.append((port, local, bind)) or 8189)
    plain = services.serve(Vm(), "x", 8188, sleep=clock.sleep, clock=lambda: clock.now)
    assert (plain.local, plain.bind, made) == (None, None, [])
    service = services.serve(Vm(), "x", 8188, forward=True, bind="0.0.0.0", sleep=clock.sleep, clock=lambda: clock.now)
    assert (service.local, service.bind, made) == (8189, "0.0.0.0", [(8188, None, "0.0.0.0")])
    assert service.as_dict()["bind"] == "0.0.0.0"


def test_serve_checks_the_bind_before_starting(monkeypatch: pytest.MonkeyPatch, started: list[dict[str, Any]]) -> None:
    with pytest.raises(SchuColabError, match="is not an IPv4 address"):
        services.serve(Vm(), "x", 8188, forward=True, bind="my-pc")
    with pytest.raises(SchuColabError, match="bind='0.0.0.0' needs forward=True"):
        services.serve(Vm(), "x", 8188, bind="0.0.0.0")
    probed: list[tuple[int, str]] = []

    def not_here(port: int, bind: str) -> bool:
        probed.append((port, bind))
        raise SchuColabError(f"{bind} is not an address of this computer", "ip -4 addr")

    monkeypatch.setattr(forwards, "port_free", not_here)
    with pytest.raises(SchuColabError, match="192.168.9.9 is not an address of this computer"):
        services.serve(Vm(), "x", 8188, forward=True, bind="192.168.9.9")
    assert probed == [(0, "192.168.9.9")] and started == []


def test_a_forward_that_fails_after_the_service_is_up_says_it_runs(monkeypatch: pytest.MonkeyPatch,
                                                                   started: list[dict[str, Any]]) -> None:
    clock = Clock()
    _probes(monkeypatch, clock, [(True, "running")])
    monkeypatch.setattr(forwards, "port_free", lambda port, bind: True)

    def refused(session: Any, port: int, local: Any, bind: str) -> int:
        raise SchuColabError("cannot forward 0.0.0.0:8188:127.0.0.1:8188 over the master of sc6: refused",
                             "schu-colab forward sc6 --list")

    monkeypatch.setattr(forwards, "forward", refused)
    with pytest.raises(SchuColabError, match="service svc-8188 answers on port 8188 of sc6 and goes on running, but the "
                                             "forward failed: cannot forward .*`schu-colab job kill sc6 svc-8188` "
                                             "stops the service") as error:
        services.serve(Vm(), "x", 8188, forward=True, bind="0.0.0.0", sleep=clock.sleep, clock=lambda: clock.now)
    assert error.value.next_command == "schu-colab forward sc6 --list"


def test_serve_with_forward_makes_no_forward_when_the_port_never_answers(
        monkeypatch: pytest.MonkeyPatch, started: list[dict[str, Any]]) -> None:
    clock = Clock()
    _probes(monkeypatch, clock, [(False, "running")] * 100)
    monkeypatch.setattr(forwards, "port_free", lambda port, bind: True)
    made: list[int] = []
    monkeypatch.setattr(forwards, "forward", lambda *args: made.append(1) or 1)
    with pytest.raises(SchuColabError, match="did not answer within 5 s"):
        services.serve(Vm(), "x", 8188, wait=5, forward=True, bind="0.0.0.0", sleep=clock.sleep, clock=lambda: clock.now)
    _probes(monkeypatch, clock, [(False, "done")])
    monkeypatch.setattr(jobs, "run_script", lambda session, script, what: "")
    with pytest.raises(SchuColabError, match="before port 8188 answered"):
        services.serve(Vm(), "x", 8188, forward=True, sleep=clock.sleep, clock=lambda: clock.now)
    assert made == []


def test_cli_serve_bind(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    seen: list[tuple[bool, str]] = []

    def serve(session: Any, command: Any, port: int, name: Any, cwd: Any, wait: Any, forward: bool = False,
              bind: str = "127.0.0.1") -> Service:
        seen.append((forward, bind))
        return Service("svc-8188", port, True, JobStatus("svc-8188", "running"), 2.0,
                       8188 if forward else None, bind if forward else None)

    monkeypatch.setattr(services, "serve", serve)
    monkeypatch.setattr(forwards, "local_ipv4", lambda: [("eth0", "192.168.1.20")])
    assert cli.main(["serve", "sc6", "--port", "8188", "--bind", "0.0.0.0", "--", "x"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[:2] == ["svc-8188 answers on port 8188 of sc6 after 2 s", "forwarded 0.0.0.0:8188 -> VM 127.0.0.1:8188"]
    assert "  http://192.168.1.20:8188/ (eth0)" in out and out[-1].startswith("WARNING: ")
    assert cli.main(["--json", "serve", "sc6", "--port", "8188", "--forward", "--", "x"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert (result["local"], result["bind"], result["url"], result["warning"]) == (
        8188, "127.0.0.1", "http://127.0.0.1:8188/", None)
    assert cli.main(["--json", "serve", "sc6", "--port", "8188", "--bind", "192.168.1.20", "--", "x"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["url"] == "http://192.168.1.20:8188/" and "ComfyUI has no login" in result["warning"]
    assert seen == [(True, "0.0.0.0"), (True, "127.0.0.1"), (True, "192.168.1.20")]
    assert cli.main(["serve", "sc6", "--port", "8188", "--bind", "::", "--", "x"]) == 2
    assert "only IPv4 addresses" in capsys.readouterr().err and len(seen) == 3


def test_services_shows_the_bind_of_the_forward(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(jobs, "run_script", lambda session, script, what: "svc\tsvc-8188\t8188\t1\n")
    monkeypatch.setattr(forwards, "forwards", lambda session: [Forward(8188, 8188, "0.0.0.0")])
    found = services.services(Vm())  # type: ignore[arg-type]
    assert (found[0].local, found[0].bind) == (8188, "0.0.0.0")
    assert services.format_service(found[0].as_dict()).endswith("forwarded to 0.0.0.0:8188")
