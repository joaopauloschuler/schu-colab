"""Running local programs (``colab``, ``ssh``, ...): the one place schu-colab starts a subprocess."""

from __future__ import annotations

import codecs
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import IO


@dataclass(frozen=True)
class CommandResult:
    """The exit code and the joined stdout and stderr of one command (exit code 124 on timeout)."""

    returncode: int
    output: str

    @property
    def ok(self) -> bool:
        return self.returncode == 0


def find_program(name: str) -> str | None:
    """The full path of ``name`` on PATH, or None."""
    return shutil.which(name)


def run_command(args: list[str], timeout_seconds: float) -> CommandResult:
    """Run ``args`` with no input and return its result; a missing program gives exit code 127.

    Output goes through temporary files, not pipes: ``ssh -f`` leaves a background master that
    keeps inherited pipes open, so reading a pipe to its end would wait for that master.
    """
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        try:
            # check=False: callers turn a failed exit code into a message with a fix.
            code = subprocess.run(args, stdin=subprocess.DEVNULL, stdout=out, stderr=err,
                                  timeout=timeout_seconds, check=False).returncode
        except FileNotFoundError:
            return CommandResult(127, f"{args[0]}: not found")
        except subprocess.TimeoutExpired:
            code = 124
        text = _read_all(out) + _read_all(err)
    if code == 124:
        text += f"\n(timed out after {timeout_seconds:.0f} s)"
    return CommandResult(code, text)


def start_detached(args: list[str], stderr_log: Path) -> int:
    """Start ``args`` in a session of its own (no input, stdout discarded, stderr appended to
    ``stderr_log``) and return its pid without waiting: it outlives this process."""
    stderr_log.parent.mkdir(parents=True, exist_ok=True)
    with stderr_log.open("ab") as err:
        process = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=err,
                                   start_new_session=True, close_fds=True)
    return process.pid


@dataclass(frozen=True)
class StreamResult:
    """The exit code, stdout, stderr and wall time of a :func:`stream_command` call (124 on timeout)."""

    returncode: int
    stdout: str
    stderr: str
    seconds: float


def stream_command(args: list[str], timeout_seconds: float, echo: bool) -> StreamResult:
    """Run ``args`` with no input, keeping stdout and stderr apart; with ``echo``, copy each to
    this process's own stdout/stderr as it arrives. A missing program gives 127, a timeout 124
    (the program is killed)."""
    start = time.monotonic()
    try:
        process = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except FileNotFoundError:
        return StreamResult(127, "", f"{args[0]}: not found\n", time.monotonic() - start)
    parts: dict[str, list[str]] = {"stdout": [], "stderr": []}
    readers = [threading.Thread(target=_pump, args=(stream, parts[name], getattr(sys, name) if echo else None),
                                daemon=True)
               for name, stream in (("stdout", process.stdout), ("stderr", process.stderr))]
    for reader in readers:
        reader.start()
    try:
        code = process.wait(timeout=timeout_seconds)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()
        code = 124
    for reader in readers:
        reader.join(timeout=5)
    stderr = "".join(parts["stderr"])
    if code == 124:
        note = f"(timed out after {timeout_seconds:g} s)\n"
        stderr += note
        if echo:
            sys.stderr.write(note)
    return StreamResult(code, "".join(parts["stdout"]), stderr, time.monotonic() - start)


def _pump(stream: IO[bytes] | None, collected: list[str], echo: IO[str] | None) -> None:
    """Read ``stream`` to its end as UTF-8 text into ``collected`` (and onto ``echo``)."""
    if stream is None:
        return
    decoder = codecs.getincrementaldecoder("utf-8")("replace")
    with stream:
        while chunk := stream.read1(65536):  # type: ignore[attr-defined]
            text = decoder.decode(chunk)
            collected.append(text)
            if echo is not None and text:
                echo.write(text)
                echo.flush()
    collected.append(decoder.decode(b"", final=True))


#: The box-drawing characters the ``colab`` CLI (rich) draws around its messages.
_BOX_CHARACTERS = "│╭╮╰╯─ \t"
#: A secret in program output, the part to keep in its one capturing group: an ``Authorization:`` header's scheme
#: (``Bearer``, ``Basic``, ``token``); a key that ends in ``token`` (``colab-runtime-proxy-token``, ``access_token``,
#: ``"token"``) with ``=``, ``:`` or URL-encoded ``%3D``; a quoted value up to its closing quote. ``max_new_tokens=`` and
#: ``tokenizer=`` are no such key.
_KEY = r"""[\w.-]*token["']?\s*(?::|=|%3d)\s*"""
_SECRET = re.compile(rf"""(?ix)
    ( \bauthorization["']?\s*[:=]\s*["']?(?:bearer|basic|token)\s+ ) [^\s"',;&]+
  | ( {_KEY}" ) [^"\n]+
  | ( {_KEY}' ) [^'\n]+
  | ( {_KEY}(?:%22)? ) (?:(?!%2[26])[^\s&;'"<>,}}])+
""")
REDACTED = "REDACTED"


def redact(text: str) -> str:
    """``text`` with the value of every secret :data:`_SECRET` finds replaced by :data:`REDACTED` (a failed ``colab
    upload`` prints its whole URL, the runtime's proxy token included)."""
    return _SECRET.sub(lambda match: match.group(match.lastindex or 0) + REDACTED, text)


def last_line(text: str) -> str:
    """The last line of ``text`` with words in it, without rich's box drawing and with :func:`redact` applied
    (empty when there is none); errors quote program output only through this."""
    lines = [line.strip(_BOX_CHARACTERS) for line in text.splitlines()]
    lines = [line for line in lines if line]
    return redact(lines[-1]) if lines else ""


def _read_all(handle: IO[bytes]) -> str:
    handle.seek(0)
    return handle.read().decode("utf-8", "replace")
