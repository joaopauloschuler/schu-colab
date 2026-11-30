"""The error type for problems the user can cause and fix."""

from __future__ import annotations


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
