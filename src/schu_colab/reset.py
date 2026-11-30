"""``schu-colab ssh NAME --reset``: end what is left of earlier SSH connections to a session, then open a new one.

- **How ``colab ssh`` reaches the VM**: the local ``colab ssh --proxy-mode`` opens a WebSocket to the VM's web server
  (node, ``/datalab/web/websocket_to_ssh.js``), which bridges it to sshd on ``127.0.0.1:2222``; sshd forks one
  process per connection (titled ``sshd: root@notty``, or ``sshd: root`` with no channel open). node keeps one SSH slot and answers every other ``colab ssh`` with
  HTTP 429 until one side of its bridge closes. sshd runs without ``ClientAliveInterval``, so a connection whose
  network path died keeps its sshd process and the slot.
- **Order**: the VM side first, while the commands of each connection still run under its sshd; then the local
  side; then a new master. The session's open lock is held throughout.
- **Local side**: the master of NAME is ended (``ssh -O exit``), a socket left without a master is removed, and this
  user's ``colab ssh --proxy-mode -s NAME`` processes and ssh processes on NAME's ControlPath get SIGTERM, then
  SIGKILL after :data:`SIGNAL_WAIT` seconds.
- **VM side**: :data:`VM_SCRIPT`, run in the kernel by ``colab exec`` (which needs no SSH), ends each sshd process
  forked by a listening sshd and the commands in its SSH sessions; a process in a session of its own (``setsid``:
  detached jobs and services) keeps running. Ending sshd closes node's bridge; Colab can go on refusing new
  connections for a while after that, so the new connection is tried for up to :data:`RELEASE_SECONDS`.
"""

from __future__ import annotations

import json
import os
import signal
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from schu_colab import forwards, sessions
from schu_colab.errors import SchuColabError
from schu_colab.process import last_line, run_command
from schu_colab.ssh import ALREADY_CONNECTED, LOCALHOST, Say, Session, end_master

#: ``colab exec --timeout`` (seconds without output), the local cut of one call (a call can hang while it starts
#: the kernel client, before that timeout applies) and how many calls are made when one gives no result.
VM_IDLE_SECONDS = 30
VM_SECONDS = 60.0
VM_TRIES = 2
#: How long a local process has to end after SIGTERM before it gets SIGKILL.
SIGNAL_WAIT = 3.0
#: How long the new connection is tried while Colab still refuses it (HTTP 429), and the pause between tries.
RELEASE_SECONDS = 60.0
RETRY_PAUSE = 5.0
#: The VM script's result line starts with this word.
MARK = "schu-colab-ssh-reset"
#: What ends; said before anything is done.
INTERRUPTS = ("commands running over SSH end on the VM; a schu-colab run, push, pull or sync still running waits for "
              "the new connection and starts its call once more, and `job logs --follow` reads on; port forwards end; "
              "detached jobs and services keep running")

#: Run on the VM in the kernel. ``choose`` picks the processes from a process table; the rest reads /proc,
#: signals and prints one line: MARK and a JSON object.
VM_SCRIPT = """\
import json, os, signal, time
MARK = %r
SSHD = {"sshd", "sshd-session"}


def table():
    with open("/proc/uptime", encoding="utf-8") as handle:
        uptime = float(handle.read().split()[0])
    ticks = os.sysconf("SC_CLK_TCK")
    found = {}
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            with open("/proc/%%s/stat" %% entry, "rb") as handle:
                text = handle.read().decode("utf-8", "replace")
            fields = text[text.rindex(")") + 2:].split()
            exe = os.path.basename(os.readlink("/proc/%%s/exe" %% entry))
            with open("/proc/%%s/cmdline" %% entry, "rb") as handle:
                cmd = handle.read().replace(b"\\0", b" ").decode("utf-8", "replace").strip()
        except (OSError, ValueError, IndexError):
            continue
        found[int(entry)] = {"ppid": int(fields[1]), "sid": int(fields[3]), "exe": exe, "cmd": cmd[:120],
                             "age": round(uptime - int(fields[19]) / ticks)}
    return found


def choose(procs, me):
    children = {}
    for pid, row in procs.items():
        children.setdefault(row["ppid"], []).append(pid)
    listeners = sorted(pid for pid, row in procs.items()
                       if row["exe"] in SSHD and procs.get(row["ppid"], {}).get("exe") not in SSHD)
    connections = sorted(pid for listener in listeners for pid in children.get(listener, [])
                         if procs[pid]["exe"] in SSHD)
    tree, stack = [], list(connections)
    while stack:
        pid = stack.pop()
        tree.append(pid)
        stack.extend(children.get(pid, []))
    ssh_sessions = {procs[pid]["sid"] for pid in tree
                    if procs[pid]["exe"] not in SSHD and procs[procs[pid]["ppid"]]["exe"] in SSHD}
    foreground = sorted(pid for pid in tree if procs[pid]["exe"] not in SSHD and procs[pid]["sid"] in ssh_sessions
                        and pid != me)
    return listeners, connections, foreground


def alive(pid):
    try:
        with open("/proc/%%s/stat" %% pid, "rb") as handle:
            return handle.read().rsplit(b")", 1)[1].split()[0] != b"Z"
    except (OSError, IndexError):
        return False


def main():
    procs = table()
    listeners, connections, foreground = choose(procs, os.getpid())
    targets = foreground + connections
    for pid in targets:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and any(alive(pid) for pid in targets):
        time.sleep(0.2)
    killed = [pid for pid in targets if alive(pid)]
    for pid in killed:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass
    time.sleep(0.5)
    print(MARK, json.dumps({
        "listeners": listeners,
        "connections": [{"pid": pid, "age": procs[pid]["age"], "cmd": procs[pid]["cmd"]} for pid in connections],
        "foreground": [{"pid": pid, "cmd": procs[pid]["cmd"]} for pid in foreground],
        "killed": killed, "left": [pid for pid in targets if alive(pid)]}))


if __name__ == "__main__":
    main()
""" % MARK


# -- local side ---------------------------------------------------------------------------------------

def list_processes() -> list[tuple[int, list[str]]]:
    """This user's processes as ``(pid, argument list)``, this process left out."""
    found = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit() or int(entry.name) == os.getpid():
            continue
        try:
            if entry.stat().st_uid != os.getuid():
                continue
            words = (entry / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        found.append((int(entry.name), [os.fsdecode(word) for word in words if word]))
    return found


def signal_process(pid: int, number: int) -> bool:
    """Send signal ``number`` to ``pid``; False when it no longer exists."""
    try:
        os.kill(pid, number)
    except ProcessLookupError:
        return False
    return True


def process_alive(pid: int) -> bool:
    """Whether ``pid`` exists and is not a zombie."""
    try:
        return Path(f"/proc/{pid}/stat").read_bytes().rsplit(b")", 1)[1].split()[0] != b"Z"
    except (OSError, IndexError):
        return False


def is_proxy(words: list[str], name: str) -> bool:
    """Whether ``words`` run ``colab ssh --proxy-mode`` for session ``name`` exactly (``-s NAME``, ``--session NAME`` or
    ``--session=NAME``)."""
    start = next((index for index, word in enumerate(words[:2]) if Path(word).name == "colab"), None)
    if start is None or words[start + 1:start + 2] != ["ssh"]:
        return False
    rest = words[start + 2:]
    if "--proxy-mode" not in rest:
        return False
    pairs = zip(rest, rest[1:])
    return f"--session={name}" in rest or any(flag in ("-s", "--session") and value == name for flag, value in pairs)


def is_client(words: list[str], control: Path) -> bool:
    """Whether ``words`` run ``ssh`` on the ControlPath ``control`` (the master or a call through it)."""
    return bool(words) and Path(words[0]).name == "ssh" and f"ControlPath={control}" in words


def local_leftovers(name: str) -> list[dict[str, Any]]:
    """This user's processes of an SSH connection to ``name``: ``{"pid", "kind" (proxy or ssh), "args"}``."""
    control = Session(name).control_path
    found = []
    for pid, words in list_processes():
        kind = "proxy" if is_proxy(words, name) else "ssh" if is_client(words, control) else None
        if kind:
            found.append({"pid": pid, "kind": kind, "args": " ".join(words)[:200]})
    return found


def end_local(name: str, sleep: Callable[[float], None] = time.sleep,
              clock: Callable[[], float] = time.monotonic) -> dict[str, Any]:
    """End the master of ``name``, remove a socket left without one, and end this user's leftover connection processes
    (SIGTERM, then SIGKILL)."""
    session = Session(name)
    master_ended = end_master(name)
    socket_removed = False
    if session.control_path.exists() and not session.master_up():
        session.control_path.unlink(missing_ok=True)
        socket_removed = True
    found = local_leftovers(name)
    for item in found:
        signal_process(item["pid"], signal.SIGTERM)
        signal_process(item["pid"], signal.SIGCONT)  # a stopped process acts on SIGTERM only once it runs
    deadline = clock() + SIGNAL_WAIT
    while clock() < deadline and any(process_alive(item["pid"]) for item in found):
        sleep(0.2)
    killed = [item["pid"] for item in found if process_alive(item["pid"])]
    for pid in killed:
        signal_process(pid, signal.SIGKILL)
    return {"master_ended": master_ended, "socket_removed": socket_removed, "processes": found, "killed": killed,
            "left": [item["pid"] for item in found if process_alive(item["pid"])]}


# -- VM side ------------------------------------------------------------------------------------------

def parse_vm_output(output: str) -> dict[str, Any] | None:
    """The VM script's result from ``colab exec`` output, or None when no well-formed result line is in it."""
    for line in reversed(output.splitlines()):
        head, _, body = line.strip().partition(" ")
        if head != MARK:
            continue
        try:
            found = json.loads(body)
        except ValueError:
            return None
        if not isinstance(found, dict):
            return None
        lists = {key: found.get(key) for key in ("listeners", "connections", "foreground", "killed", "left")}
        if not all(isinstance(value, list) for value in lists.values()):
            return None
        if not all(isinstance(item, dict) and isinstance(item.get("pid"), int)
                   for item in lists["connections"] + lists["foreground"]):
            return None
        if not all(isinstance(pid, int) for pid in lists["listeners"] + lists["killed"] + lists["left"]):
            return None
        return lists
    return None


def end_on_vm(name: str) -> dict[str, Any]:
    """Run :data:`VM_SCRIPT` on ``name`` with ``colab exec`` (up to :data:`VM_TRIES` calls): ``{"ok": True, "tries":
    N, ...the script's lists}``, or ``{"ok": False, "tries": N, "error": ...}`` when no call printed a result."""
    errors = []
    with tempfile.TemporaryDirectory(prefix="schu-colab-reset-") as folder:
        script = Path(folder) / "reset.py"
        script.write_text(VM_SCRIPT, encoding="utf-8")
        for attempt in range(1, VM_TRIES + 1):
            result = run_command([sessions.colab_program(), "exec", "-s", name, "--timeout", str(VM_IDLE_SECONDS),
                                  "-f", str(script)], VM_SECONDS)
            found = parse_vm_output(result.output)
            if found is not None:
                return {"ok": True, "tries": attempt, **found}
            if result.returncode == 124:
                errors.append(f"`colab exec` gave no result within {VM_SECONDS:g} s")
            else:
                errors.append(f"`colab exec` exited {result.returncode}: {last_line(result.output) or 'no output'}")
    return {"ok": False, "tries": VM_TRIES, "error": "; ".join(errors)}


# -- the command ----------------------------------------------------------------------------------------

def _refused(error: SchuColabError) -> bool:
    return any(mark in error.message for mark in ALREADY_CONNECTED)


def open_again(session: Session, sleep: Callable[[float], None] = time.sleep,
               clock: Callable[[], float] = time.monotonic) -> tuple[bool, str, float]:
    """Open a new master for ``session`` (the caller holds its open lock); while Colab refuses it (HTTP 429), try
    again every :data:`RETRY_PAUSE` seconds for up to :data:`RELEASE_SECONDS`. Returns (opened, the last refusal or
    error, seconds taken)."""
    start = clock()
    while True:
        try:
            session.open_master()
            return True, "", round(clock() - start, 1)
        except SchuColabError as error:
            if not _refused(error) or clock() - start + RETRY_PAUSE > RELEASE_SECONDS:
                return False, error.message, round(clock() - start, 1)
        sleep(RETRY_PAUSE)


def reset(name: str, force: bool = False, say: Say | None = None, sleep: Callable[[float], None] = time.sleep,
          clock: Callable[[], float] = time.monotonic) -> dict[str, Any]:
    """End what is left of earlier SSH connections to ``name`` here and on the VM, then open a new one (see the module
    docstring). Refuses when the current master answers, unless ``force``. Holds the session's open lock throughout,
    so schu-colab commands that reconnect meanwhile wait for the new connection."""
    session = Session(name, say) if say else Session(name)
    session.prepare()  # raises when Colab does not list it: nothing here may create a session
    if not force and session.master_up() and session.answers():
        raise SchuColabError(f"the SSH connection to {name} answers: there is nothing to reset, and a reset would "
                             f"cut work in flight ({INTERRUPTS}). Add --force to reset it anyway",
                             f"schu-colab run {name} -- true")
    session.say(f"resetting SSH to {name}: {INTERRUPTS}")
    recorded = forwards.read_state(session.forwards_file)
    with session.open_lock():
        vm = end_on_vm(name)  # first: the commands of a connection still run under its sshd and end with it
        local = end_local(name, sleep, clock)
        opened, reason, seconds = open_again(session, sleep, clock)
    result: dict[str, Any] = {
        "command": "ssh", "ok": opened, "session": name, "reset": True, "interrupts": INTERRUPTS, "local": local,
        "vm": vm, "forwards_ended": [{**item.as_dict(), "again": forward_line(name, item)} for item in recorded],
        "opened": opened, "open_seconds": seconds, "reason": reason,
    }
    if opened:
        result["next"] = forward_line(name, recorded[0]) if recorded else f"schu-colab run {name} -- true"
    elif reason and not any(mark in reason for mark in ALREADY_CONNECTED):
        result["next"] = f"schu-colab status {name}"
    else:
        result["reason"] = (f"Colab still refuses a new SSH connection to {name} (HTTP 429) after {seconds:g} s of tries: "
                            "it still counts an old connection. Waiting may clear it; the remaining way is to stop the "
                            "session and create a new one")
        result["next"] = f"schu-colab ssh {name} --reset   (later; else schu-colab stop {name}, then schu-colab new)"
    return result


def forward_line(name: str, item: forwards.Forward) -> str:
    """The ``schu-colab forward`` line that starts the forward ``item`` again."""
    line = f"schu-colab forward {name} {item.remote}"
    if item.local != item.remote:
        line += f" --local {item.local}"
    return line if item.bind == LOCALHOST else f"{line} --bind {item.bind}"


def format_reset(result: dict[str, Any]) -> str:
    """The reset as text: what ended on each side, the forwards ended, whether SSH opens, and the next command."""
    local, vm = result["local"], result["vm"]
    lines = [f"reset SSH to {result['session']}: {result['interrupts']}"]
    parts = (["master ended"] if local["master_ended"] else []) + (
        ["dead socket removed"] if local["socket_removed"] else []) + [
        f"ended {item['kind']} {item['pid']}" for item in local["processes"]] + (
        [f"needed SIGKILL: {local['killed']}"] if local["killed"] else []) + (
        [f"STILL RUNNING: {local['left']}"] if local["left"] else [])
    lines.append(f"local computer: {', '.join(parts) or 'nothing left over'}")
    if not vm["ok"]:
        lines.append(f"VM: not reached: {vm['error']}")
    elif not vm["listeners"]:
        lines.append("VM: no listening sshd found")
    else:
        ended = [f"{item['pid']} ({item.get('cmd', '?')}, {item.get('age', '?')} s old)" for item in vm["connections"]]
        lines.append(f"VM: {len(ended)} SSH connection process(es) ended{': ' + '; '.join(ended) if ended else ''}, "
                     f"{len(vm['foreground'])} command(s) in them" + (f"; STILL RUNNING: {vm['left']}" if vm["left"] else ""))
    for item in result["forwards_ended"]:
        lines.append(f"forward ended: {item['bind']}:{item['local']} -> VM port {item['remote']} "
                     f"(start it again: {item['again']})")
    lines.append(f"SSH opens again ({result['open_seconds']:g} s)" if result["opened"]
                 else f"SSH does not open: {result['reason']}")
    lines.append(f"next: {result['next']}")
    return "\n".join(lines)
