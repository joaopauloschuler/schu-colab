"""schu-colab: an agent-first interface to Google Colab, on top of Google's ``colab`` CLI.

The Python API: :func:`new_session`, :func:`list_sessions`, :func:`session_status`, :func:`stop_session`
(``colab sessions`` lines come back as :class:`SessionInfo`), and :class:`Session` (the SSH
connection: ``Session(name).run(cmd) -> Result``, ``.close()``, a context manager).
"""

__version__ = "0.1.0"

from schu_colab.sessions import SessionInfo, list_sessions, new_session, session_status, stop_session  # noqa: E402
from schu_colab.ssh import Result, Session  # noqa: E402

__all__ = ["Result", "Session", "SessionInfo", "__version__", "list_sessions", "new_session", "session_status",
           "stop_session"]
