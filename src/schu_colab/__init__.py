"""schu-colab: an agent-first interface to Google Colab, on top of Google's ``colab`` CLI.

The Python API: :func:`new_session`, :func:`list_sessions`, :func:`session_status`, :func:`stop_session`.
"""

__version__ = "0.1.0"

from schu_colab.sessions import Session, list_sessions, new_session, session_status, stop_session  # noqa: E402

__all__ = ["Session", "__version__", "list_sessions", "new_session", "session_status", "stop_session"]
