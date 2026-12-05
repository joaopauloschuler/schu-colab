"""The error type for problems the user can cause and fix."""

from __future__ import annotations

import errno
import os
import shlex


class SchuColabError(Exception):
    """A user-fixable problem: ``message`` says what is wrong, ``next_command`` what to run next.

    The CLI prints both without a traceback (and as one JSON document under ``--json``). ``kind`` names a failure
    a caller acts on (empty for most errors).
    """

    def __init__(self, message: str, next_command: str, kind: str = "") -> None:
        super().__init__(message)
        self.message = message
        self.next_command = next_command
        self.kind = kind


def from_os_error(error: OSError, doing: str = "") -> SchuColabError:
    """``error`` (a failed read or write on the local computer) as a :class:`SchuColabError` that names its path:
    ``doing`` starts the message; the next command is ``df -h`` of the nearest existing folder for a full disk,
    ``ls -la PATH`` when there is a path, else ``schu-colab doctor``."""
    path = os.fsdecode(error.filename) if error.filename is not None else ""
    message = f"{doing}{path + ': ' if path else ''}{error.strerror or error}"
    if error.errno in (errno.ENOSPC, errno.EDQUOT):
        folder = path or "."
        while folder and not os.path.isdir(folder):
            folder = os.path.dirname(folder)
        return SchuColabError(message, f"df -h {shlex.quote(folder or '.')}")
    return SchuColabError(message, f"ls -la {shlex.quote(path)}" if path else "schu-colab doctor")
