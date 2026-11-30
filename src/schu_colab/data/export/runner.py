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
#: A path word that starts with /content (not /contents, not x/content).
_CONTENT_WORD = re.compile(r"(?<![\w.~/-])/content(?=$|[/\s'\"`;:|&<>)])")
#: Seconds between the port checks of a server step.
_PORT_POLLS = (0.5, 1.0, 2.0)
#: How many log lines a failed server step shows.
_TAIL_LINES = 20
#: The embedded files already found edited (each is said once).
_EDITED = set()


class StepFailed(Exception):
    """A step failed: the run stops there."""


def _say(text):
    sys.stdout.write(text + "\n")
    sys.stdout.flush()


def _moved(text, root):
    """``text`` with every path word that starts with /content moved under ``root``."""
    if root == RECORDED_CONTENT:
        return text
    return _CONTENT_WORD.sub(lambda match: root, text)


def _text(literal):
    return literal.encode("utf-8")


def _binary(literal):
    return base64.b64decode(literal)


def _data(sha, what):
    data = FILES[sha]
    if hashlib.sha256(data).hexdigest() != sha and sha not in _EDITED:
        _EDITED.add(sha)
        _say(f"warning: the embedded {what} differs from the recorded one (edited in this file?); using it as it is")
    return data


def _write_file(path, data, executable):
    folder = os.path.dirname(path) or "."
    os.makedirs(folder, exist_ok=True)
    temporary = os.path.join(folder, f".{os.path.basename(path)}.{os.getpid()}.part")
    with open(temporary, "wb") as handle:
        handle.write(data)
    os.chmod(temporary, 0o755 if executable else 0o644)
    os.replace(temporary, path)


def _stop(process):
    """TERM the step's process group, KILL it after 5 s."""
    for sent in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(process.pid, sent)
        except (ProcessLookupError, PermissionError):
            return
        try:
            process.wait(timeout=5)
            return
        except subprocess.TimeoutExpired:
            continue


def _stream(words, cwd, log_path):
    """Run ``words`` in ``cwd`` in a process group of its own, its output (stdout and stderr) both shown and appended
    to ``log_path``; return its exit code."""
    decoder = codecs.getincrementaldecoder("utf-8")("replace")
    with open(log_path, "ab") as log:
        process = subprocess.Popen(words, cwd=cwd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while True:
                chunk = os.read(process.stdout.fileno(), 65536)
                if not chunk:
                    break
                log.write(chunk)
                log.flush()
                sys.stdout.write(decoder.decode(chunk))
                sys.stdout.flush()
            process.stdout.close()
            return process.wait()
        except BaseException:
            _stop(process)
            raise


def _folder(number, cwd):
    if not os.path.isdir(cwd):
        raise StepFailed(f"step {number}: the folder {cwd} does not exist")
    return cwd


def _command_file(run_dir, name, text):
    path = os.path.join(run_dir, name + ".cmd")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text if text.endswith("\n") else text + "\n")
    return path


def _exit_check(number, code, log_path):
    if code != 0:
        raise StepFailed(f"step {number} failed (exit {code}); its output: {log_path}")


def _tail(path):
    with open(path, "rb") as handle:
        lines = handle.read().decode("utf-8", "replace").splitlines()
    return "\n".join(lines[-_TAIL_LINES:])


def _answers(port):
    try:
        socket.create_connection(("127.0.0.1", port), 2).close()
        return True
    except OSError:
        return False


def _files_step(number, step, root):
    dest = _moved(step["dest"], root)
    if step.get("into_folder") and os.path.isdir(dest):
        dest = os.path.join(dest, step["into_folder"])
    missing = step.get("missing")
    if missing:  # checked before anything is written, so nothing made here counts as found
        paths = missing["paths"]
        absent = ([rel for rel in paths if not os.path.exists(dest if rel == "." else os.path.join(dest, rel))]
                  if paths is not None else [] if os.path.exists(dest) else ["."])
        if absent:
            shown = ", ".join(absent[:5]) + (" ..." if len(absent) > 5 else "")
            raise StepFailed(f"step {number}: {missing['what']} not in this script: put them in {dest} (missing "
                             f"there: {shown}), then run again from step {number}")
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


def _job_step(number, step, root, run_dir, name):
    if step.get("scripts") is not None:
        for rel, sha in SCRIPT_SETS[step["scripts"]].items():
            path = _moved(f"{RECORDED_CONTENT}/.schu-colab/{rel}", root)
            _write_file(path, _data(sha, path), False)
    cwd = _folder(number, _moved(step["cwd"], root))
    line = _data(step["script"], "setup script").decode("utf-8") if "script" in step else step["line"]
    command = _command_file(run_dir, name, _moved(line, root))
    log_path = os.path.join(run_dir, name + ".log")
    _exit_check(number, _stream(["bash", command], cwd, log_path), log_path)


def _serve_step(number, step, root, run_dir, name):
    port = step["port"]
    if _answers(port):
        _say(f"port {port} already answers: the server is not started again")
        return
    cwd = _folder(number, _moved(step["cwd"], root))
    command = _command_file(run_dir, name, _moved(step["line"], root))
    log_path = os.path.join(run_dir, name + ".log")
    with open(log_path, "ab") as log:
        process = subprocess.Popen(["bash", command], cwd=cwd, stdin=subprocess.DEVNULL, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
    began, polls = time.monotonic(), 0
    while not _answers(port):
        if process.poll() is not None:
            raise StepFailed(f"step {number}: the server exited with code {process.returncode} before port {port} "
                             f"answered; its output: {log_path}\n{_tail(log_path)}")
        if time.monotonic() - began >= step["wait"]:
            raise StepFailed(f"step {number}: port {port} did not answer within {step['wait']:g} s; the server goes "
                             f"on (process group {process.pid}); its output: {log_path}")
        time.sleep(_PORT_POLLS[min(polls, len(_PORT_POLLS) - 1)])
        polls += 1
    _say(f"port {port} answers after {time.monotonic() - began:.1f} s; the server goes on (process group "
         f"{process.pid}, `kill -- -{process.pid}` stops it); its output: {log_path}")


def _check_machine():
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
    elif hardware not in found.upper():
        _say(f"warning: the run was recorded on {hardware}; this VM has {found}")


def _run_dir(root):
    base = os.path.join(_moved(f"{RECORDED_CONTENT}/.schu-colab/runs", root), TITLE)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    for attempt in range(1, 1000):
        path = os.path.join(base, stamp if attempt == 1 else f"{stamp}-{attempt}")
        try:
            os.makedirs(path)
            return path
        except FileExistsError:
            continue
    raise StepFailed(f"cannot make a new folder under {base}")


def main(start=1, root=RECORDED_CONTENT):
    """Run the steps from ``start`` (1 = the first) with /content moved to ``root``; raise :class:`StepFailed` at the
    first failing step."""
    if not 1 <= start <= len(STEPS):
        raise StepFailed(f"FROM must be 1 to {len(STEPS)}, not {start}")
    root = os.path.abspath(root)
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
                _exit_check(number, _stream(["bash", "-c", _moved(step["line"], root)], None, log_path), log_path)
            elif step["kind"] == "serve":
                _serve_step(number, step, root, run_dir, name)
            else:
                _job_step(number, step, root, run_dir, name)
        except KeyboardInterrupt:
            _say(f"interrupted at step {number}; to go on from there: FROM = {number} (python FILE --from {number})")
            raise
        except OSError as error:
            raise StepFailed(f"step {number}: {error}") from None
        _say(f"=== step {number} done in {time.monotonic() - began:.1f} s")
    _say(f"all {len(STEPS)} steps done; step outputs: {run_dir}")


def _in_notebook():
    return "ipykernel" in sys.modules


# -- the entry point
if __name__ == "__main__":
    if _in_notebook():
        main(FROM, CONTENT)  # a failing step raises StepFailed, which stops the cell and names the step
    else:
        _parser = argparse.ArgumentParser(description=f"Run the steps recorded as {TITLE} on this VM, in order.")
        _parser.add_argument("--from", dest="start", type=int, default=FROM, metavar="N",
                             help="start at step N (default %(default)s)")
        _parser.add_argument("--content", default=CONTENT, metavar="DIR",
                             help="put everything the steps write under /content under DIR instead (paths and "
                                  "command lines that start with /content are rewritten)")
        _options = _parser.parse_args()
        try:
            main(_options.start, _options.content)
        except StepFailed as _error:
            print(f"error: {_error}", file=sys.stderr)
            sys.exit(1)
