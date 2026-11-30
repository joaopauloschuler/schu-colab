"""schu-colab: an agent-first interface to Google Colab, on top of Google's ``colab`` CLI.

The Python API: :func:`new_session`, :func:`list_sessions`, :func:`session_status`, :func:`stop_session`
(``colab sessions`` lines come back as :class:`SessionInfo`), and :class:`Session` (the SSH
connection: ``Session(name).run(cmd) -> Result``, ``.push``/``.pull``/``.sync -> Transfer`` (rsync,
with an optional SHA-256 :class:`Checksum`), detached jobs (``.job_start``/``.job_status``/``.jobs``/
``.job_logs``/``.job_wait``/``.job_kill`` -> :class:`JobStatus`, :class:`LogChunk`), services
(``.serve``/``.services`` -> :class:`Service`), local port forwards over the master (``.forward(port) -> int``,
``.unforward``, ``.forwards`` -> :class:`Forward`), setup from recipes (``.setup(recipes) -> SetupReport``;
recipes from :func:`load_recipe`, :func:`preset` or :class:`Recipe` with :class:`GitItem`, :class:`HfItem`, :class:`UrlItem`), the shipped
layer-pruning, training and evaluation scripts as jobs (``.distill(script, args, id=None) -> JobStatus``), the
lm-evaluation-harness benchmark as a job (``.benchmark(args, id=None) -> JobStatus``), ``.close()``, a context manager), and
:func:`cost` (hours and compute units per session from the local ledger -> :class:`CostReport`), and
:func:`start_keepalive`/:func:`stop_keepalive`/:func:`keepalive_status` (-> :class:`KeepaliveStatus`; a local
process that keeps a session's kernel active with ``colab exec``, so the session keeps billing).
"""

__version__ = "0.1.0"

from schu_colab.sessions import SessionInfo, list_sessions, new_session, session_status, stop_session  # noqa: E402
from schu_colab.ssh import Result, Session  # noqa: E402
from schu_colab.files import Checksum, Transfer  # noqa: E402
from schu_colab.jobs import JobStatus, LogChunk  # noqa: E402
from schu_colab.forwards import Forward  # noqa: E402
from schu_colab.services import Service  # noqa: E402
from schu_colab.recipes import GitItem, HfItem, Recipe, UrlItem, load_recipe, parse_recipe  # noqa: E402
from schu_colab.presets import preset  # noqa: E402
from schu_colab.machine_setup import SetupReport  # noqa: E402
from schu_colab.costs import CostReport, JobCost, SessionCost, Usage, cost  # noqa: E402
from schu_colab.keepalive import KeepaliveStatus, keepalive_status, start_keepalive, stop_keepalive  # noqa: E402

__all__ = ["Checksum", "CostReport", "JobCost", "SessionCost", "Usage", "cost", "Forward", "GitItem", "HfItem", "JobStatus",
           "KeepaliveStatus", "LogChunk", "Recipe", "Result", "Service", "Session", "SessionInfo", "SetupReport", "Transfer", "UrlItem",
           "__version__", "keepalive_status", "list_sessions", "load_recipe", "new_session", "parse_recipe", "preset",
           "session_status", "start_keepalive", "stop_keepalive", "stop_session"]
