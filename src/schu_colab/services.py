"""Services on a Colab VM: a detached job (:mod:`schu_colab.jobs`) that listens on a port of the VM.

- **serve**: starts the command as a job whose id is the service name (default ``svc-<port>``),
  with a ``port`` file in its job folder, then polls until ``127.0.0.1:PORT`` on the VM accepts a
  TCP connection. One ssh call per poll carries the probe and the job's status. A job that ends
  before its port answers fails with its last log lines; one still starting after ``wait`` seconds
  fails and keeps running.
- **services**: every job with a ``port`` file, its state and whether the port answers now.

Reaching a VM port from this computer is :mod:`schu_colab.forwards`.
"""

from __future__ import annotations

import argparse
import shlex
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from schu_colab import forwards, jobs
from schu_colab.errors import SchuColabError
from schu_colab.jobs import JobStatus

if TYPE_CHECKING:
    from schu_colab.ssh import Session

#: How long ``serve`` waits for the port unless ``wait`` says otherwise (ComfyUI takes 35 s to 2 min).
WAIT_SECONDS = 300.0
#: Seconds between probes, growing from the first to the last.
POLLS = (0.5, 1.0, 2.0)
#: How often ``serve`` says it is still waiting.
PROGRESS_SECONDS = 15.0
#: How many log lines a failed ``serve`` shows.
TAIL_LINES = 20
#: Run on the VM as ``python3 -c PROBE PORT``: exit 0 when ``127.0.0.1:PORT`` accepts a TCP connection.
PROBE = ("import socket, sys\n"
         "try:\n"
         "    socket.create_connection(('127.0.0.1', int(sys.argv[1])), 2).close()\n"
         "except (OSError, ValueError):\n"
         "    sys.exit(1)\n")


@dataclass(frozen=True)
class Service:
    """A service: its ``name`` (the job id), VM ``port``, whether the port ``answers``, its ``job``,
    the ``seconds`` from start to the first answer (``serve`` only) and the ``local`` port forwarded to it."""

    name: str
    port: int
    answers: bool
    job: JobStatus
    seconds: float | None = None
    local: int | None = None

    def as_dict(self) -> dict[str, Any]:
        return {"name": self.name, "port": self.port, "answers": self.answers, "state": self.job.state,
                "seconds": self.seconds, "local": self.local, "job": self.job.as_dict()}


def service_name(port: int, name: str | None = None) -> str:
    """``name`` checked as a job id, or ``svc-<port>``."""
    return jobs.check_id(name) if name else f"svc-{port}"


def _probe_line(port_word: str) -> str:
    """Set ``a`` to 1 when the VM port in the shell word ``port_word`` answers, else 0."""
    return f"a=0; python3 -c {shlex.quote(PROBE)} {port_word} 2>/dev/null && a=1"


_PROBE_PORT = _probe_line('"$p"')
_PROBE_ROW = "printf 'svc\\t%s\\t%s\\t%s\\n' \"$j\" \"$p\" \"$a\""


def ready_script(name: str, port: int, root: str = jobs.JOBS_DIR) -> str:
    """The shell lines that print one ``svc`` row (name, port, answers 0/1) and the job's status lines."""
    return "\n".join([f"j={shlex.quote(name)}; p={port}", _PROBE_PORT, _PROBE_ROW,
                      jobs.status_script([name], root)])


def services_script(root: str = jobs.JOBS_DIR) -> str:
    """The shell lines that print one ``svc`` row per job folder with a ``port`` file, then every job's status."""
    return "\n".join([
        f"for f in {shlex.quote(root)}/*/port; do",
        '  [ -f "$f" ] || continue',
        '  j=${f%/port}; j=${j##*/}; p=$(cat "$f")',
        f"  {_PROBE_PORT}",
        f"  {_PROBE_ROW}",
        "done",
        jobs.status_script((), root),
    ])


def tail_script(name: str, lines: int = TAIL_LINES, root: str = jobs.JOBS_DIR) -> str:
    """The shell line that prints the last ``lines`` lines of the job's log."""
    return f"tail -n {lines} {shlex.quote(jobs.job_dir(name, root) + '/log')} 2>/dev/null; true"


def parse_services(output: str) -> list[Service]:
    """The services in :func:`ready_script`'s or :func:`services_script`'s output, oldest first."""
    probes: dict[str, tuple[int, bool]] = {}
    for line in output.splitlines():
        fields = line.split("\t")
        if fields[0] == "svc" and len(fields) == 4 and fields[2].strip().isdigit():
            probes[fields[1]] = (int(fields[2]), fields[3].strip() == "1")
    found = {job.id: job for job in jobs.parse_status(output)}
    order = [job_id for job_id in found if job_id in probes] + [job_id for job_id in probes if job_id not in found]
    return [Service(job_id, *probes[job_id], found.get(job_id, JobStatus(job_id, "gone"))) for job_id in order]


def probe(session: Session, name: str, port: int) -> Service:
    """Whether the service ``name`` answers on ``port`` now, with its job status (one ssh call)."""
    found = parse_services(jobs.run_script(session, ready_script(name, port, jobs.JOBS_DIR), f"probing {name}"))
    return found[0] if found else Service(name, port, False, JobStatus(name, "gone"))


def _ended(session: Session, service: Service) -> SchuColabError:
    job = service.job
    how = {"done": f"exited with code {job.exit_code}", "lost": "ended without an exit code",
           "gone": "has no job folder"}.get(job.state, job.state)
    tail = jobs.run_script(session, tail_script(service.name, TAIL_LINES, jobs.JOBS_DIR), "reading the log").rstrip()
    shown = f"; its last log lines:\n{tail}" if tail else "; its log is empty"
    return SchuColabError(f"service {service.name} on {session.name} {how} before port {service.port} answered{shown}",
                          f"schu-colab job logs {session.name} {service.name}")


def serve(session: Session, command: str | Sequence[str], port: int, name: str | None = None,
          cwd: str | None = None, wait: float | None = None, sleep: Callable[[float], None] = time.sleep,
          clock: Callable[[], float] = time.monotonic) -> Service:
    """Start ``command`` detached as the service ``name`` (default ``svc-<port>``) in ``cwd`` and wait up
    to ``wait`` seconds (default :data:`WAIT_SECONDS`) until ``127.0.0.1:port`` on the VM answers.

    The same command under a name whose job still runs is not started again. A job that ends first,
    or a port still silent after ``wait``, raises :class:`SchuColabError` (the job then goes on).
    """
    forwards.check_port(port)
    name = service_name(port, name)
    limit = WAIT_SECONDS if wait is None else wait
    began = clock()
    jobs.start(session, command, cwd, name, files={"port": str(port)})
    polls = 0
    next_note = began + PROGRESS_SECONDS
    while True:
        service = probe(session, name, port)
        if service.answers:
            return replace(service, seconds=round(clock() - began, 1))
        if not service.job.running:
            raise _ended(session, service)
        now = clock()
        if now - began >= limit:
            raise SchuColabError(f"port {port} of {session.name} did not answer within {limit:g} s; "
                                 f"service {name} goes on running", f"schu-colab job logs {session.name} {name}")
        if now >= next_note:
            session.say(f"waiting for port {port} of {session.name} ({name} {service.job.state}, {now - began:.0f} s)")
            next_note += PROGRESS_SECONDS
        sleep(min(POLLS[min(polls, len(POLLS) - 1)], limit - (now - began)))
        polls += 1


def services(session: Session) -> list[Service]:
    """Every service on the session (oldest first), whether its port answers now and its local forward."""
    found = parse_services(jobs.run_script(session, services_script(jobs.JOBS_DIR), "listing services"))
    local = {item.remote: item.local for item in forwards.forwards(session)}
    return [replace(service, local=local.get(service.port)) for service in found]


# -- commands ---------------------------------------------------------------------------------------

def format_service(service: dict[str, Any]) -> str:
    """One line for a service: name, port, job state, whether it answers and its local forward."""
    parts = [service["name"], f"port {service['port']}", service["state"],
             "answers" if service["answers"] else "silent"]
    if service["local"] is not None:
        parts.append(f"forwarded to 127.0.0.1:{service['local']}")
    return " ".join(parts)


def _session(args: argparse.Namespace) -> Session:
    from schu_colab.ssh import Session
    return Session(args.name)


def _run_serve(args: argparse.Namespace) -> dict[str, Any]:
    words = args.passed
    command: str | list[str] = words[0] if len(words) == 1 else words
    service = serve(_session(args), command, args.port, args.svc, args.cwd, args.wait)
    return {"command": "serve", "ok": True, "session": args.name, **service.as_dict()}


def _render_serve(result: dict[str, Any]) -> str:
    return (f"{result['name']} answers on port {result['port']} of {result['session']} after {result['seconds']:g} s\n"
            f"next: schu-colab forward {result['session']} {result['port']}")


def _run_services(args: argparse.Namespace) -> dict[str, Any]:
    found = services(_session(args))
    return {"command": "services", "ok": True, "session": args.name, "services": [item.as_dict() for item in found]}


def add_parser(subparsers: argparse._SubParsersAction, parent: argparse.ArgumentParser) -> None:
    """Register ``schu-colab serve`` and ``schu-colab services``."""
    serve_parser = subparsers.add_parser(
        "serve", parents=[parent], help="start a server as a detached job and wait until its port answers",
        usage="schu-colab serve NAME --port PORT [--name SVC] [--cwd DIR] [--wait SECONDS] [--json] -- COMMAND...",
        description="Start COMMAND on the session NAME as a detached job whose id is SVC (default svc-PORT), then "
                    "wait until 127.0.0.1:PORT on the VM accepts a TCP connection and print the time it took. A job "
                    "that ends first fails with its last log lines. The same command under a running SVC is not "
                    "started again. Then `schu-colab forward NAME PORT` reaches it from here.")
    serve_parser.add_argument("name", metavar="NAME")
    serve_parser.add_argument("--port", type=int, required=True, help="the port the server listens on (VM side)")
    serve_parser.add_argument("--name", dest="svc", metavar="SVC", help="the service name (default svc-PORT)")
    serve_parser.add_argument("--cwd", metavar="DIR", help=f"the folder on the VM (default {jobs.DEFAULT_CWD})")
    serve_parser.add_argument("--wait", type=float, metavar="SECONDS",
                              help=f"give up waiting after this long (default {WAIT_SECONDS:g}); the job goes on")
    serve_parser.set_defaults(handler=_run_serve, render=_render_serve, takes_command=True)
    services_parser = subparsers.add_parser(
        "services", parents=[parent], help="the services on a session, their state and whether they answer",
        description="List the services started with `serve` on the session NAME: port, job state, whether the "
                    "port answers now, and the local port forwarded to it.")
    services_parser.add_argument("name", metavar="NAME")
    services_parser.set_defaults(handler=_run_services,
                                 render=lambda result: "\n".join(map(format_service, result["services"]))
                                 or "no services")
