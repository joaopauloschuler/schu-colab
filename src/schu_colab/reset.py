"""``schu-colab ssh NAME --reset``: when Colab refuses every new SSH connection to a session (HTTP 429), end what is
left of the old ones and open a new one.

- **How ``colab ssh`` reaches the VM**: the local ``colab ssh --proxy-mode`` opens a WebSocket to the VM's web server
  (node, ``/datalab/web/websocket_to_ssh.js``), which bridges it to the sshd listening on ``127.0.0.1:2222``
  (:data:`SSHD_PORT`); that sshd forks one process per connection (titled ``sshd: root@notty``, or ``sshd: root``
  with no channel open). node keeps one SSH slot and answers every other ``colab ssh`` with HTTP 429 until one side
  of its bridge closes. sshd runs without ``ClientAliveInterval``, so a connection whose network path died keeps
  its sshd process and the slot.
- **Flow** (under the session's open lock, waited for at most :data:`LOCK_SECONDS`): a master that answers is
  refused without ``force``; otherwise a new master is tried first, and when it opens nothing was stuck and
  nothing ends. Only after a 429 refusal (or with ``force``): the VM side, then the local side, then a new master,
  tried again while Colab still refuses it, for up to :data:`RELEASE_SECONDS`. Colab must list the session before
  every open: ``colab ssh --proxy-mode`` creates a missing one.
- **VM side**: :data:`VM_SCRIPT`, sent with ``colab exec`` (the kernel channel, no SSH) inside one ``exec`` call
  with a namespace of its own, so it binds no name in the notebook. It finds the sshd that owns the listening socket
  on ``127.0.0.1:SSHD_PORT`` (none found: it ends nothing), ends that sshd's per-connection processes and the
  processes under them that are still in their connection's SSH sessions (``setsid`` ones, detached jobs and
  services, keep running; so do processes already reparented away). A call that times out may leave the script
  queued behind a cell that keeps the kernel busy, so it carries a deadline: the time this computer stops waiting
  for that call, less :data:`DEADLINE_SLACK`; run later, it signals nothing. This assumes the VM clock is not
  behind this computer's by more than :data:`DEADLINE_SLACK` seconds (the result reports the offset seen).
- **Local side**: the master of NAME is ended (``ssh -O exit``); then this user's ``colab ssh --proxy-mode -s NAME``
  processes and the master processes on NAME's ControlPath get SIGTERM. Calls through the master end with ssh's
  255 when it goes, so a schu-colab command in flight reconnects; only a call still running after
  :data:`SIGNAL_WAIT` seconds gets SIGTERM, and anything left after another :data:`SIGNAL_WAIT`, SIGKILL.
"""

from __future__ import annotations

import fcntl
import json
import os
import signal
import tempfile
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from schu_colab import forwards, sessions
from schu_colab.errors import SchuColabError
from schu_colab.process import last_line, run_command
from schu_colab.ssh import LOCALHOST, REFUSED, Say, Session, end_master

#: The port of the sshd that ``colab ssh`` reaches on the VM (bound to 127.0.0.1).
SSHD_PORT = 2222
#: ``colab exec --timeout`` (seconds without output), the local cut of one call (a call can hang before the script is
#: sent, where that timeout does not apply) and how many calls are made when one gives no result.
VM_IDLE_SECONDS = 30
VM_SECONDS = 60.0
VM_TRIES = 2
#: The script's deadline is this long before the local cut: its run takes at most about 6 s.
DEADLINE_SLACK = 10.0
#: How long a local process has to end after the master goes, and again after SIGTERM.
SIGNAL_WAIT = 3.0
#: How long the new connection is tried while Colab still refuses it (HTTP 429), and the pause between tries.
RELEASE_SECONDS = 60.0
RETRY_PAUSE = 5.0
#: How long the reset waits for another schu-colab command that is opening a connection to the session.
LOCK_SECONDS = 150.0
#: The VM script's result line starts with this word.
MARK = "schu-colab-ssh-reset"
#: What a reset ends; said before it ends anything.
INTERRUPTS = ("on the VM, the SSH connections' sshd processes end with the commands still under them in their SSH "
              "sessions; a schu-colab run, push, pull or sync in flight waits for the new connection and starts its "
              "call once more from the start (so do not reset while a command that is not safe to repeat is in "
              "flight); `job logs --follow` reads on; port forwards end; detached jobs, services and commands "
              "already reparented away from their sshd keep running")

#: Run on the VM by :func:`vm_payload` with MARK, DEADLINE, PORT and RUN set in its own namespace. Tests run it only
#: with RUN false (its functions, nothing done) or with a deadline already past (it prints and returns): run for real,
#: it signals processes of the computer it runs on.
VM_SCRIPT = r"""
import json, os, signal, time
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
            with open("/proc/%s/stat" % entry, "rb") as handle:
                text = handle.read().decode("utf-8", "replace")
            fields = text[text.rindex(")") + 2:].split()
            exe = os.path.basename(os.readlink("/proc/%s/exe" % entry))
            with open("/proc/%s/cmdline" % entry, "rb") as handle:
                cmd = handle.read().replace(b"\0", b" ").decode("utf-8", "replace").strip()
        except (OSError, ValueError, IndexError):
            continue
        found[int(entry)] = {"ppid": int(fields[1]), "sid": int(fields[3]), "exe": exe, "cmd": cmd[:120],
                             "age": round(uptime - int(fields[19]) / ticks)}
    return found


def listening_inodes(text, port):
    address = "0100007F:%04X" % port
    found = set()
    for line in text.splitlines()[1:]:
        fields = line.split()
        if len(fields) > 9 and fields[1].upper() == address and fields[3] == "0A":
            found.add(fields[9])
    return found


def socket_inodes(pid):
    found = set()
    try:
        for fd in os.listdir("/proc/%s/fd" % pid):
            try:
                link = os.readlink("/proc/%s/fd/%s" % (pid, fd))
            except OSError:
                continue
            if link.startswith("socket:["):
                found.add(link[8:-1])
    except OSError:
        pass
    return found


def listeners_of(procs, inodes, sockets):
    return sorted(pid for pid, row in procs.items()
                  if row["exe"] in SSHD and procs.get(row["ppid"], {}).get("exe") not in SSHD
                  and inodes & sockets(pid))


def choose(procs, me, listeners):
    children = {}
    for pid, row in procs.items():
        children.setdefault(row["ppid"], []).append(pid)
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
    return connections, foreground


def alive(pid):
    try:
        with open("/proc/%s/stat" % pid, "rb") as handle:
            return handle.read().rsplit(b")", 1)[1].split()[0] != b"Z"
    except (OSError, IndexError):
        return False


def main():
    if time.time() > DEADLINE:
        print(MARK, json.dumps({"expired": True, "vm_time": time.time()}))
        return
    procs = table()
    with open("/proc/net/tcp", encoding="utf-8") as handle:
        inodes = listening_inodes(handle.read(), PORT)
    listeners = listeners_of(procs, inodes, socket_inodes)
    connections, foreground = choose(procs, os.getpid(), listeners) if listeners else ([], [])
    targets = foreground + connections
    for pid in targets:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and any(alive(pid) for pid in targets):
        time.sleep(0.2)
    stubborn = [pid for pid in targets if alive(pid)]
    for pid in stubborn:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass
    time.sleep(0.5)
    print(MARK, json.dumps({
        "vm_time": time.time(), "listeners": listeners,
        "connections": [{"pid": pid, "age": procs[pid]["age"], "cmd": procs[pid]["cmd"]} for pid in connections],
        "foreground": [{"pid": pid, "cmd": procs[pid]["cmd"]} for pid in foreground],
        "needed_sigkill": stubborn, "still_alive": [pid for pid in targets if alive(pid)]}))


if RUN:
    main()
"""


def vm_payload(deadline: float) -> str:
    """The code ``colab exec`` sends: one ``exec`` of :data:`VM_SCRIPT` in a namespace of its own (nothing is bound in
    the notebook), signalling nothing after ``deadline`` (epoch seconds)."""
    names = {"__name__": "schu_colab_ssh_reset", "MARK": MARK, "DEADLINE": deadline, "PORT": SSHD_PORT, "RUN": True}
    return f"exec({VM_SCRIPT!r}, {names!r})\n"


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
    """Send signal ``number`` to ``pid``; False when it no longer exists or is not this user's."""
    try:
        os.kill(pid, number)
    except (ProcessLookupError, PermissionError):
        return False
    return True


def process_alive(pid: int) -> bool:
    """Whether ``pid`` exists and is not a zombie."""
    try:
        return Path(f"/proc/{pid}/stat").read_bytes().rsplit(b")", 1)[1].split()[0] != b"Z"
    except (OSError, IndexError):
        return False


def is_proxy(words: list[str], name: str) -> bool:
    """Whether ``words`` run ``colab ssh --proxy-mode`` for session ``name`` exactly (``-s NAME``, ``-sNAME``,
    ``--session NAME`` or ``--session=NAME``)."""
    start = next((index for index, word in enumerate(words[:2]) if Path(word).name == "colab"), None)
    if start is None or words[start + 1:start + 2] != ["ssh"]:
        return False
    rest = words[start + 2:]
    if "--proxy-mode" not in rest:
        return False
    pairs = zip(rest, rest[1:])
    return (f"--session={name}" in rest or f"-s{name}" in rest
            or any(flag in ("-s", "--session") and value == name for flag, value in pairs))


def ssh_kind(words: list[str], control: Path) -> str | None:
    """``master`` or ``client`` for ``ssh`` on the ControlPath ``control``, else None."""
    if not words or Path(words[0]).name != "ssh" or f"ControlPath={control}" not in words:
        return None
    return "master" if "ControlMaster=yes" in words else "client"


def local_leftovers(name: str) -> list[dict[str, Any]]:
    """This user's processes of an SSH connection to ``name``: ``{"pid", "kind" (proxy, master or client), "args"}``."""
    control = Session(name).control_path
    found = []
    for pid, words in list_processes():
        kind = "proxy" if is_proxy(words, name) else ssh_kind(words, control)
        if kind:
            found.append({"pid": pid, "kind": kind, "args": " ".join(words)[:200]})
    return found


def _wait_gone(pids: list[int], sleep: Callable[[float], None], clock: Callable[[], float]) -> list[int]:
    deadline = clock() + SIGNAL_WAIT
    while clock() < deadline and any(process_alive(pid) for pid in pids):
        sleep(0.2)
    return [pid for pid in pids if process_alive(pid)]


def end_local(name: str, sleep: Callable[[float], None] = time.sleep,
              clock: Callable[[], float] = time.monotonic) -> dict[str, Any]:
    """End the master of ``name`` and this user's leftover proxies and masters for it; calls through the master end
    with it (a schu-colab command then reconnects), and only those still running after :data:`SIGNAL_WAIT` get
    SIGTERM; SIGKILL for anything left after another :data:`SIGNAL_WAIT`."""
    master_ended = end_master(name)
    found = local_leftovers(name)
    pids = [item["pid"] for item in found]
    for item in found:
        if item["kind"] != "client":
            signal_process(item["pid"], signal.SIGTERM)
            signal_process(item["pid"], signal.SIGCONT)  # a stopped process acts on SIGTERM only once it runs
    stuck = _wait_gone(pids, sleep, clock)
    for pid in stuck:
        signal_process(pid, signal.SIGTERM)
        signal_process(pid, signal.SIGCONT)
    stubborn = _wait_gone(stuck, sleep, clock)
    for pid in stubborn:
        signal_process(pid, signal.SIGKILL)
    return {"master_ended": master_ended, "processes": found, "needed_sigterm": stuck, "needed_sigkill": stubborn,
            "still_alive": [pid for pid in pids if process_alive(pid)]}


# -- VM side ------------------------------------------------------------------------------------------

_BOX = "│╭╮╰╯─ \t"
_LISTS = ("listeners", "connections", "foreground", "needed_sigkill", "still_alive")


def _read_result(body: str) -> dict[str, Any] | None:
    try:
        found = json.loads(body)
    except ValueError:
        return None
    if not isinstance(found, dict) or not isinstance(found.get("vm_time"), (int, float)):
        return None
    if found.get("expired") is True:
        return {"expired": True, "vm_time": found["vm_time"]}
    lists = {key: found.get(key) for key in _LISTS}
    if not all(isinstance(value, list) for value in lists.values()):
        return None
    if not all(isinstance(item, dict) and isinstance(item.get("pid"), int)
               for item in lists["connections"] + lists["foreground"]):
        return None
    if not all(isinstance(pid, int) for pid in lists["listeners"] + lists["needed_sigkill"] + lists["still_alive"]):
        return None
    return {"expired": False, "vm_time": found["vm_time"], **lists}


def parse_vm_output(output: str) -> dict[str, Any] | None:
    """The VM script's result in ``colab exec`` output (the last well-formed MARK line, box drawing stripped), or
    None."""
    for line in reversed(output.splitlines()):
        head, _, body = line.strip(_BOX).partition(" ")
        if head == MARK and (found := _read_result(body.strip(_BOX))) is not None:
            return found
    return None


def end_on_vm(name: str, wall: Callable[[], float] = time.time) -> dict[str, Any]:
    """Send :func:`vm_payload` to ``name`` with ``colab exec`` (up to :data:`VM_TRIES` calls, each with its own
    deadline): ``{"ok": True, "tries", "clock_offset_seconds", ...the script's lists}``; ``{"ok": False, "tries",
    "error"}`` when no call printed a result or the script ran after its deadline."""
    errors = []
    with tempfile.TemporaryDirectory(prefix="schu-colab-reset-") as folder:
        script = Path(folder) / "reset.py"
        for attempt in range(1, VM_TRIES + 1):
            sent = wall()
            script.write_text(vm_payload(sent + VM_SECONDS - DEADLINE_SLACK), encoding="utf-8")
            result = run_command([sessions.colab_program(), "exec", "-s", name, "--timeout", str(VM_IDLE_SECONDS),
                                  "-f", str(script)], VM_SECONDS)
            found = parse_vm_output(result.output)
            if found is not None and found["expired"]:
                errors.append("the script ran after its deadline and ended nothing (the kernel was busy running a cell)")
            elif found is not None:
                offset = round(found.pop("vm_time") - (sent + wall()) / 2, 1)
                del found["expired"]
                return {"ok": True, "tries": attempt, "clock_offset_seconds": offset, **found}
            elif result.returncode == 124:
                errors.append(f"`colab exec` gave no result within {VM_SECONDS:g} s (the kernel may be busy running a "
                              "cell; if the script runs later it ends nothing)")
            else:
                errors.append(f"`colab exec` exited {result.returncode}: {last_line(result.output) or 'no output'}")
    return {"ok": False, "tries": VM_TRIES, "error": "; ".join(errors)}


# -- the command ----------------------------------------------------------------------------------------

def lock_holders(path: Path) -> list[str]:
    """The processes holding a lock on ``path`` (``PID ARGS``, from /proc/locks); empty when none is found."""
    try:
        inode = path.stat().st_ino
        lines = Path("/proc/locks").read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    holders = []
    for line in lines:
        fields = line.split()
        if len(fields) > 5 and fields[5].rsplit(":", 1)[-1] == str(inode) and fields[4].isdigit():
            try:
                words = Path(f"/proc/{fields[4]}/cmdline").read_bytes().split(b"\0")
            except OSError:
                words = []
            holders.append(f"{fields[4]} {' '.join(os.fsdecode(word) for word in words if word)[:120]}".strip())
    return holders


@contextmanager
def hold_lock(session: Session, sleep: Callable[[float], None], clock: Callable[[], float]) -> Iterator[None]:
    """Hold the session's open lock, waiting for at most :data:`LOCK_SECONDS` (said once when it has to wait)."""
    with session.lock_file.open("a", encoding="utf-8") as handle:
        start, told = clock(), False
        while True:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if clock() - start >= LOCK_SECONDS:
                    holders = "; ".join(lock_holders(session.lock_file)) or "a process not found in /proc/locks"
                    raise SchuColabError(f"another schu-colab command has been opening a connection to {session.name} "
                                         f"for {LOCK_SECONDS:g} s and still holds its lock: {holders}",
                                         f"schu-colab ssh {session.name} --reset   (once that command ends)") from None
                if not told:
                    session.say(f"waiting for another schu-colab command that is opening a connection to "
                                f"{session.name} (at most {LOCK_SECONDS:g} s)")
                    told = True
                sleep(1.0)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def try_open(session: Session) -> SchuColabError | None:
    """Open a new master once, after checking Colab still lists the session; the error, or None when it opened."""
    try:
        sessions.session_status(session.name)
    except SchuColabError as error:
        return SchuColabError(error.message, "schu-colab list", kind="gone")
    try:
        session.open_master()
    except SchuColabError as error:
        return error
    return None


def open_again(session: Session, sleep: Callable[[float], None] = time.sleep,
               clock: Callable[[], float] = time.monotonic) -> tuple[SchuColabError | None, float]:
    """Open a new master for ``session`` (the caller holds its open lock); while Colab refuses it (HTTP 429), try
    again every :data:`RETRY_PAUSE` seconds for up to :data:`RELEASE_SECONDS`. Returns the last error (None when it
    opened) and the seconds taken."""
    start = clock()
    while True:
        error = try_open(session)
        if error is None or error.kind != REFUSED or clock() - start + RETRY_PAUSE > RELEASE_SECONDS:
            return error, round(clock() - start, 1)
        sleep(RETRY_PAUSE)


def _failure(result: dict[str, Any], name: str, error: SchuColabError, seconds: float) -> dict[str, Any]:
    if error.kind == REFUSED:
        result["reason"] = (f"Colab still refuses a new SSH connection to {name} (HTTP 429) after {seconds:g} s of "
                            "tries: it still counts an old connection. Waiting may clear it; the remaining way is to "
                            "stop the session and create a new one")
        result["next"] = f"schu-colab ssh {name} --reset   (later; else schu-colab stop {name}, then schu-colab new)"
    else:
        result["reason"], result["next"] = error.message, error.next_command
    return result


def reset(name: str, force: bool = False, say: Say | None = None, sleep: Callable[[float], None] = time.sleep,
          clock: Callable[[], float] = time.monotonic) -> dict[str, Any]:
    """Reset the SSH connection to ``name`` (see the module docstring): ``ok`` when SSH opens; ``reset`` false when
    nothing was stuck and nothing was ended."""
    session = Session(name, say) if say else Session(name)
    session.prepare()  # raises when Colab does not list it: nothing here may create a session
    recorded = forwards.read_state(session.forwards_file)
    result: dict[str, Any] = {"command": "ssh", "ok": False, "session": name, "reset": False, "opened": False,
                              "reason": "", "next": ""}
    with hold_lock(session, sleep, clock):
        session.say(f"checking the current SSH connection to {name}")
        if session.master_up() and session.answers():
            if not force:
                raise SchuColabError(f"the SSH connection to {name} answers: there is nothing to reset. With --force "
                                     f"it is reset anyway: {INTERRUPTS}", f"schu-colab run {name} -- true")
        elif not force:
            session.say(f"trying a new SSH connection to {name}")
            error = try_open(session)
            if error is None:
                return {**result, "ok": True, "opened": True, "open_seconds": 0.0,
                        "reason": "nothing was stuck: a new SSH connection opened, and nothing was ended",
                        "next": f"schu-colab run {name} -- true"}
            if error.kind != REFUSED:
                return _failure(result, name, error, 0.0)
            session.say(f"Colab refuses it (HTTP 429): resetting. {INTERRUPTS}")
        else:
            session.say(f"resetting (--force). {INTERRUPTS}")
        session.say(f"ending the SSH connections on the VM through colab exec (up to {VM_TRIES} x {VM_SECONDS:g} s)")
        vm = end_on_vm(name)
        session.say("ending leftover SSH processes on the local computer")
        local = end_local(name, sleep, clock)
        session.say(f"opening a new SSH connection (retried for up to {RELEASE_SECONDS:g} s while Colab refuses it)")
        error, seconds = open_again(session, sleep, clock)
    result.update({"reset": True, "interrupts": INTERRUPTS, "vm": vm, "local": local, "open_seconds": seconds,
                   "forwards_ended": [{**item.as_dict(), "again": forward_line(name, item)} for item in recorded]})
    if error is not None:
        return _failure(result, name, error, seconds)
    result.update({"ok": True, "opened": True,
                   "next": forward_line(name, recorded[0]) if recorded else f"schu-colab run {name} -- true"})
    return result


def forward_line(name: str, item: forwards.Forward) -> str:
    """The ``schu-colab forward`` line that starts the forward ``item`` again."""
    line = f"schu-colab forward {name} {item.remote}"
    if item.local != item.remote:
        line += f" --local {item.local}"
    return line if item.bind == LOCALHOST else f"{line} --bind {item.bind}"


def format_reset(result: dict[str, Any]) -> str:
    """The reset as text: what ended on each side, the forwards ended, whether SSH opens, and the next command."""
    if not result["reset"]:
        return "\n".join([result["reason"] if result["ok"] else f"SSH does not open: {result['reason']}",
                          f"next: {result['next']}"])
    local, vm = result["local"], result["vm"]
    lines = [f"reset SSH to {result['session']}: {result['interrupts']}"]
    parts = (["master ended"] if local["master_ended"] else []) + [
        f"ended {item['kind']} {item['pid']}" for item in local["processes"]] + (
        [f"SIGTERM needed for calls still running: {local['needed_sigterm']}"] if local["needed_sigterm"] else []) + (
        [f"SIGKILL needed: {local['needed_sigkill']}"] if local["needed_sigkill"] else []) + (
        [f"still alive: {local['still_alive']}"] if local["still_alive"] else [])
    lines.append(f"local computer: {', '.join(parts) or 'nothing left over'}")
    if not vm["ok"]:
        lines.append(f"VM: not reached: {vm['error']}")
    elif not vm["listeners"]:
        lines.append(f"VM: no sshd listening on 127.0.0.1:{SSHD_PORT} found; nothing ended there")
    else:
        ended = [f"{item['pid']} ({item.get('cmd', '?')}, {item.get('age', '?')} s old)" for item in vm["connections"]]
        lines.append(f"VM: {len(ended)} SSH connection process(es) ended{': ' + '; '.join(ended) if ended else ''}, "
                     f"{len(vm['foreground'])} command process(es) under them"
                     + (f"; SIGKILL needed: {vm['needed_sigkill']}" if vm["needed_sigkill"] else "")
                     + (f"; still alive: {vm['still_alive']}" if vm["still_alive"] else ""))
    for item in result["forwards_ended"]:
        lines.append(f"forward ended: {item['bind']}:{item['local']} -> VM port {item['remote']} "
                     f"(start it again: {item['again']})")
    lines.append(f"SSH opens again ({result['open_seconds']:g} s)" if result["opened"]
                 else f"SSH does not open: {result['reason']}")
    lines.append(f"next: {result['next']}")
    return "\n".join(lines)
