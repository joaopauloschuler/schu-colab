# -- the runner (standard library only) ------------------------------------------------------------------------------
# `schu-colab log NAME --save FILE.py` puts this code between the steps above and the embedded files below, and the
# part after "the entry point" at the very end; it uses TITLE, RECORDED, STEPS, SCRIPT_SETS, FILES, FROM and CONTENT.

import argparse
import base64
import codecs
import hashlib
import os
import re
import signal
import socket
import subprocess
import sys
import time

#: Where the recorded steps put their files and ran.
RECORDED_CONTENT = "/content"
#: A path word that starts with /content: not /contents, /content.x or /content-x, not x/content.
_CONTENT_WORD = re.compile(r"(?<![\w./~])/content(?![\w.-])")
#: A folder --content may name: an absolute path without spaces or shell characters.
_SAFE_ROOT = re.compile(r"/[A-Za-z0-9._+/-]*")
#: The substring nvidia-smi shows for each hardware word of a Colab machine (others are not compared).
_GPU_NAMES = {"L4": "L4", "T4": "T4", "A100": "A100", "H100": "H100"}
#: Seconds between the port checks of a server step, and between the reads of a step's output.
_PORT_POLLS = (0.5, 1.0, 2.0)
_READ_POLL = 0.2
#: Seconds a step's process group has to end after TERM before it gets KILL.
_STOP_SECONDS = 5.0
#: The exit code of a `run` step stopped by its --timeout (as `schu-colab run` gives).
_TIMED_OUT = 124
#: How many log lines a failed server step shows.
_TAIL_LINES = 20
#: The servers this run of the file started, by name (so stopping one also reaps it).
_STARTED: dict = {}
#: The embedded files already found edited (each is said once).
_EDITED: set[str] = set()


class StepFailed(Exception):
    """A step failed: the run stops there."""


class _Stopped(BaseException):
    """SIGTERM or SIGHUP arrived while the file runs as a script."""

    def __init__(self, signum: int) -> None:
        super().__init__(signum)
        self.signum = signum


def _say(text: str) -> None:
    sys.stdout.write(text + "\n")
    sys.stdout.flush()


def _moved(text: str, root: str) -> str:
    """``text`` with every path word that starts with /content moved under ``root``."""
    if root == RECORDED_CONTENT:
        return text
    return _CONTENT_WORD.sub(lambda match: root, text)


def _text(literal: str) -> bytes:
    return literal.encode("utf-8")


def _binary(literal: str) -> bytes:
    return base64.b64decode(literal)


def _data(sha: str, what: str) -> bytes:
    data = FILES[sha]
    if hashlib.sha256(data).hexdigest() != sha and sha not in _EDITED:
        _EDITED.add(sha)
        _say(f"warning: the embedded {what} differs from the recorded one (edited in this file?); using it as it is")
    return data


def _write_file(path: str, data: bytes, executable: bool) -> None:
    folder = os.path.dirname(path) or "."
    os.makedirs(folder, exist_ok=True)
    temporary = os.path.join(folder, f".{os.path.basename(path)}.{os.getpid()}.part")
    with open(temporary, "wb") as handle:
        handle.write(data)
    os.chmod(temporary, 0o755 if executable else 0o644)
    os.replace(temporary, path)


def _group_alive(group: int) -> bool:
    try:
        os.killpg(group, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _stop(group: int, process: subprocess.Popen | None = None) -> None:
    """TERM the process group ``group``, KILL it when any member is left after a few seconds."""
    for sent in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(group, sent)
        except (ProcessLookupError, PermissionError):
            return
        deadline = time.monotonic() + _STOP_SECONDS
        while time.monotonic() < deadline:
            if process is not None:
                process.poll()  # reap the leader, so a dead leader does not count as a member
            if not _group_alive(group):
                return
            time.sleep(0.05)


def _home() -> str:
    """The folder a command starts in over SSH (root's home on Colab): relative folders are read from it."""
    return os.path.expanduser("~")


def _stream(words: list[str], cwd: str, log_path: str, timeout: float | None = None) -> int:
    """Run ``words`` in ``cwd`` in a process group of its own with stdout and stderr in ``log_path`` (as the job runner
    does), showing the log as it grows; return the exit code once the process has exited (background children it
    left are not waited for), or :data:`_TIMED_OUT` after stopping its group when ``timeout`` seconds pass."""
    decoder = codecs.getincrementaldecoder("utf-8")("replace")
    with open(log_path, "ab") as log:
        start = log.tell()
        process = subprocess.Popen(words, cwd=cwd, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
    began = time.monotonic()
    try:
        with open(log_path, "rb") as reader:
            reader.seek(start)
            while True:
                code = process.poll()
                chunk = reader.read()
                if chunk:
                    sys.stdout.write(decoder.decode(chunk))
                    sys.stdout.flush()
                if code is not None:
                    return code
                if timeout is not None and time.monotonic() - began >= timeout:
                    _stop(process.pid, process)
                    _say(f"stopped after --timeout {timeout:g} s")
                    return _TIMED_OUT
                time.sleep(_READ_POLL)
    except BaseException:
        _stop(process.pid, process)
        raise


def _folder(number: int, cwd: str) -> str:
    folder = os.path.join(_home(), cwd)
    if not os.path.isdir(folder):
        raise StepFailed(f"step {number}: the folder {folder} does not exist")
    return folder


def _command_file(run_dir: str, name: str, text: str) -> str:
    path = os.path.join(run_dir, name + ".cmd")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text if text.endswith("\n") else text + "\n")
    return path


def _exit_check(number: int, code: int, log_path: str) -> None:
    if code != 0:
        raise StepFailed(f"step {number} failed (exit {code}); its output: {log_path}")


def _tail(path: str) -> str:
    with open(path, "rb") as handle:
        lines = handle.read().decode("utf-8", "replace").splitlines()
    return "\n".join(lines[-_TAIL_LINES:])


def _answers(port: int) -> bool:
    try:
        socket.create_connection(("127.0.0.1", port), 2).close()
        return True
    except OSError:
        return False


def _files_step(number: int, step: dict, root: str) -> None:
    dest = _moved(step["dest"], root)
    if step.get("into_folder") and os.path.isdir(dest):
        dest = os.path.join(dest, step["into_folder"])
    missing = step.get("missing")
    if missing:  # checked before anything is written, so nothing made here counts as found
        paths = missing["paths"]
        absent = ([rel for rel in paths if not os.path.exists(dest if rel == "." else os.path.join(dest, rel))]
                  if paths is not None else [] if os.path.exists(dest) else ["."])
        if absent:
            shown = "" if absent == ["."] else f" (missing there: {', '.join(absent[:5])}{' ...' if len(absent) > 5 else ''})"
            raise StepFailed(f"step {number}: {missing['what']} not in this script: put them in {dest}{shown}, then "
                             f"run again from step {number}")
        _say(f"WARNING: {missing['what']} not in this script; "
             f"{'they are' if paths is not None else dest + ' is'} already on this VM and used as found")
    for rel, sha, executable in step["files"]:
        path = dest if rel == "." else os.path.join(dest, rel)
        _write_file(path, _data(sha, path), executable)
    if step["files"]:
        _say(f"wrote {len(step['files'])} file(s) to {dest}")
    elif step.get("folder"):
        os.makedirs(dest, exist_ok=True)
    if step.get("note"):
        _say(f"note: {step['note']}")


def _job_step(number: int, step: dict, root: str, run_dir: str, name: str) -> None:
    if step.get("scripts") is not None:
        for rel, sha in SCRIPT_SETS[step["scripts"]].items():
            path = _moved(f"{RECORDED_CONTENT}/.schu-colab/{rel}", root)
            _write_file(path, _data(sha, path), False)
    cwd = _folder(number, _moved(step["cwd"], root))
    line = _data(step["script"], "setup script").decode("utf-8") if "script" in step else step["line"]
    command = _command_file(run_dir, name, _moved(line, root))
    log_path = os.path.join(run_dir, name + ".log")
    _exit_check(number, _stream(["bash", command], cwd, log_path), log_path)


def _server_file(root: str, label: str) -> str:
    """Where the process group of the server ``label`` this file started is kept (across runs of the file)."""
    folder = os.path.join(_moved(f"{RECORDED_CONTENT}/.schu-colab/runs", root), TITLE, "servers")
    os.makedirs(folder, exist_ok=True)
    return os.path.join(folder, label)


def _own_server(root: str, label: str) -> int | None:
    """The process group of the server ``label`` this file started, when it still runs."""
    try:
        with open(_server_file(root, label), encoding="utf-8") as handle:
            group = int(handle.read().strip())
    except (OSError, ValueError):
        return None
    return group if _group_alive(group) else None


def _serve_step(number: int, step: dict, root: str, run_dir: str, name: str) -> None:
    port, label = step["port"], step["label"]
    group = _own_server(root, label)
    if group is not None:
        _say(f"stopping server {label} (process group {group}) that an earlier run of this file started")
        _stop(group, _STARTED.get(label))
    if _answers(port):
        raise StepFailed(f"step {number}: port {port} already answers and this file did not start that server: stop "
                         f"it, then run again from step {number}")
    cwd = _folder(number, _moved(step["cwd"], root))
    command = _command_file(run_dir, name, _moved(step["line"], root))
    log_path = os.path.join(run_dir, name + ".log")
    with open(log_path, "ab") as log:
        process = subprocess.Popen(["bash", command], cwd=cwd, stdin=subprocess.DEVNULL, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
    _STARTED[label] = process
    with open(_server_file(root, label), "w", encoding="utf-8") as handle:
        handle.write(f"{process.pid}\n")
    began, polls = time.monotonic(), 0
    try:
        while not _answers(port):
            if process.poll() is not None:
                raise StepFailed(f"step {number}: the server exited with code {process.returncode} before port "
                                 f"{port} answered; its output: {log_path}\n{_tail(log_path)}")
            if time.monotonic() - began >= step["wait"]:
                raise StepFailed(f"step {number}: port {port} did not answer within {step['wait']:g} s; the server "
                                 f"goes on (process group {process.pid}); its output: {log_path}")
            time.sleep(_PORT_POLLS[min(polls, len(_PORT_POLLS) - 1)])
            polls += 1
    except (KeyboardInterrupt, _Stopped):
        _stop(process.pid, process)
        raise
    _say(f"port {port} answers after {time.monotonic() - began:.1f} s; the server goes on (process group "
         f"{process.pid}, `kill -- -{process.pid}` stops it); its output: {log_path}")


def _kill_step(step: dict, root: str) -> None:
    group = _own_server(root, step["label"])
    if group is None:
        _say(f"server {step['label']} is not running: nothing to stop")
        return
    _stop(group, _STARTED.get(step["label"]))
    _say(f"stopped server {step['label']} (process group {group})")


def _check_machine() -> None:
    machine = RECORDED["machine"]
    _say(f"recorded on {machine or 'an unknown machine'} with schu-colab {RECORDED['schu_colab']}")
    if not machine:
        return
    hardware = machine.split()[0].upper()
    try:
        found = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                               text=True, timeout=60).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        found = ""
    if hardware == "CPU":
        if found:
            _say(f"warning: the run was recorded without a GPU; this VM has {found}")
    elif not found:
        _say(f"warning: the run was recorded on {hardware}; nvidia-smi finds no GPU here")
    elif hardware in _GPU_NAMES and _GPU_NAMES[hardware] not in found.upper():
        _say(f"warning: the run was recorded on {hardware}; this VM has {found}")


def _run_dir(root: str) -> str:
    base = os.path.join(_moved(f"{RECORDED_CONTENT}/.schu-colab/runs", root), TITLE)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    for attempt in range(1, 1000):
        path = os.path.join(base, stamp if attempt == 1 else f"{stamp}-{attempt}")
        try:
            os.makedirs(path)
            return path
        except FileExistsError:
            continue
        except OSError as error:
            raise StepFailed(f"cannot make the step output folder {path}: {error}") from None
    raise StepFailed(f"cannot make a new folder under {base}")


def main(start: int = 1, root: str = RECORDED_CONTENT) -> None:
    """Run the steps from ``start`` (1 = the first) with /content moved to ``root``; raise :class:`StepFailed` at the
    first failing step."""
    if isinstance(start, bool) or not isinstance(start, int) or not 1 <= start <= len(STEPS):
        raise StepFailed(f"FROM must be a whole number from 1 to {len(STEPS)}, not {start!r}")
    if not isinstance(root, str) or not _SAFE_ROOT.fullmatch(root) or "/../" in root + "/":
        raise StepFailed(f"CONTENT must be an absolute folder of letters, digits and . _ + - / only, not {root!r}")
    root = os.path.normpath(root)
    if root == RECORDED_CONTENT and not os.path.isdir(root):
        raise StepFailed(f"{RECORDED_CONTENT} does not exist: this file runs inside a Colab VM; elsewhere, "
                         "--content DIR (or CONTENT) runs it under DIR")
    _check_machine()
    if root != RECORDED_CONTENT:
        _say(f"paths under {RECORDED_CONTENT} are moved to {root}")
    run_dir = _run_dir(root)
    _say(f"step outputs: {run_dir}")
    for number, step in enumerate(STEPS, 1):
        if number < start:
            continue
        name = f"{number:02d}-{re.sub(r'[^A-Za-z0-9._-]+', '-', step.get('label') or step['kind'])}"
        _say(f"=== step {number} of {len(STEPS)}: {step['was']}")
        began = time.monotonic()
        try:
            if step["kind"] == "files":
                _files_step(number, step, root)
            elif step["kind"] == "run":
                log_path = os.path.join(run_dir, name + ".log")
                code = _stream(["bash", "-c", _moved(step["line"], root)], _home(), log_path, step.get("timeout"))
                _exit_check(number, code, log_path)
            elif step["kind"] == "serve":
                _serve_step(number, step, root, run_dir, name)
            elif step["kind"] == "kill":
                _kill_step(step, root)
            else:
                _job_step(number, step, root, run_dir, name)
        except (KeyboardInterrupt, _Stopped):
            _say(f"interrupted at step {number}; its processes are stopped; to go on from there: FROM = {number} "
                 f"(--from {number})")
            raise
        except OSError as error:
            raise StepFailed(f"step {number}: {error}") from None
        _say(f"=== step {number} done in {time.monotonic() - began:.1f} s")
    _say(f"all {len(STEPS)} steps done; step outputs: {run_dir}")


def _in_notebook() -> bool:
    return "ipykernel" in sys.modules


def _options(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=f"Run the steps recorded as {TITLE} on this VM, in order.")
    parser.add_argument("--from", dest="start", type=int, default=FROM, metavar="N",
                        help="start at step N (default %(default)s)")
    parser.add_argument("--content", default=CONTENT, metavar="DIR",
                        help="put what the steps write under /content under DIR instead (paths and command lines that "
                             "start with /content are rewritten; embedded file contents are not)")
    return parser.parse_args(argv)


def _raise_stopped(signum: int, frame: object) -> None:
    raise _Stopped(signum)


# -- the entry point
if __name__ == "__main__":
    if _in_notebook():  # a pasted cell, or %run FILE [--from N] (which sets __file__ and sys.argv)
        _chosen = _options(sys.argv[1:]) if "__file__" in globals() else argparse.Namespace(start=FROM, content=CONTENT)
        try:
            main(_chosen.start, _chosen.content)
        except StepFailed as _error:
            raise StepFailed(str(_error)) from None  # stops the cell with one short message
    else:
        _chosen = _options(sys.argv[1:])
        for _signal in (signal.SIGTERM, signal.SIGHUP):
            signal.signal(_signal, _raise_stopped)
        signal.signal(signal.SIGINT, signal.default_int_handler)  # also when started with SIGINT ignored (a job)
        try:
            main(_chosen.start, _chosen.content)
        except StepFailed as _error:
            print(f"error: {_error}", file=sys.stderr)
            sys.exit(1)
        except KeyboardInterrupt:
            sys.exit(130)
        except _Stopped as _stop_signal:
            sys.exit(128 + _stop_signal.signum)
