"""Running local programs (``colab``, ``ssh``, ...): the one place schu-colab starts a subprocess."""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass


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
    """Run ``args`` with no input and return its result; a missing program gives exit code 127."""
    try:
        # check=False: callers turn a failed exit code into a message with a fix.
        done = subprocess.run(args, capture_output=True, text=True, encoding="utf-8", errors="replace",
                              stdin=subprocess.DEVNULL, timeout=timeout_seconds, check=False)
    except FileNotFoundError:
        return CommandResult(127, f"{args[0]}: not found")
    except subprocess.TimeoutExpired as exc:
        partial = "".join(_as_text(part) for part in (exc.stdout, exc.stderr))
        return CommandResult(124, f"{partial}\n(timed out after {timeout_seconds:.0f} s)")
    return CommandResult(done.returncode, done.stdout + done.stderr)


#: The box-drawing characters the ``colab`` CLI (rich) draws around its messages.
_BOX_CHARACTERS = "│╭╮╰╯─ \t"


def last_line(text: str) -> str:
    """The last line of ``text`` with words in it, without rich's box drawing (empty when there is none)."""
    lines = [line.strip(_BOX_CHARACTERS) for line in text.splitlines()]
    lines = [line for line in lines if line]
    return lines[-1] if lines else ""


def _as_text(data: str | bytes | None) -> str:
    if isinstance(data, bytes):
        return data.decode("utf-8", "replace")
    return data or ""
