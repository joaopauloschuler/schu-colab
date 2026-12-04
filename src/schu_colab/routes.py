"""Which way ``run`` and ``job`` reach a session's VM: SSH, or the kernel route (``colab exec``, :mod:`schu_colab.kernel`).

- ``auto`` (the default): SSH; when Colab refuses the SSH connection with HTTP 403
  (:data:`schu_colab.ssh.REFUSED_403`), the kernel route, said on stderr. Every command decides afresh (nothing is
  remembered), so SSH is used again on the day it works.
- ``ssh``: SSH only, as before the kernel route existed.
- ``kernel``: the kernel route only, said on stderr.

``--route`` chooses per command; :data:`ROUTE_ENV` sets the default for every command. Results carry ``route``.
Neither route creates a session: both check first that Colab lists NAME.
"""

from __future__ import annotations

import argparse
import os

from schu_colab.errors import SchuColabError
from schu_colab.kernel import KernelSession
from schu_colab.ssh import REFUSED_403, Say, Session, _say_on_stderr

ROUTES = ("auto", "ssh", "kernel")
#: The environment variable that sets the default route.
ROUTE_ENV = "SCHU_COLAB_ROUTE"


def chosen_route(route: str | None) -> str:
    """``route`` when given, else :data:`ROUTE_ENV`, else ``auto``; a value not in :data:`ROUTES` raises."""
    found = route or os.environ.get(ROUTE_ENV, "").strip() or "auto"
    if found not in ROUTES:
        raise SchuColabError(f"{ROUTE_ENV}={found!r} is not a route: use {', '.join(ROUTES)}", f"unset {ROUTE_ENV}")
    return found


def open_session(name: str, route: str | None, say: Say = _say_on_stderr) -> Session | KernelSession:
    """The session ``name`` over the chosen route (see the module docstring). ``auto`` opens the SSH connection
    here, to learn whether Colab refuses it."""
    chosen = chosen_route(route)
    if chosen == "kernel":
        kernel = KernelSession(name, say)
        kernel.prepare()
        say(f"route: kernel (colab exec) to {name}")
        return kernel
    session = Session(name, say)
    if chosen == "ssh":
        return session
    try:
        session.connect()
    except SchuColabError as error:
        if error.kind != REFUSED_403:
            raise
        say(f"route: kernel (colab exec) to {name}: Colab refuses SSH with HTTP 403")
        return KernelSession(name, say, listed=True)
    return session


def add_route_option(parser: argparse.ArgumentParser) -> None:
    """Add ``--route auto|ssh|kernel`` to ``parser``."""
    parser.add_argument("--route", choices=ROUTES, metavar="ROUTE",
                        help=f"auto (default; or ${ROUTE_ENV}): SSH, and the kernel route (colab exec) when Colab "
                             "refuses SSH with HTTP 403; ssh: SSH only; kernel: colab exec only")
