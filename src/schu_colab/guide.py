"""``schu-colab guide``: print the agent guide (``AGENTS.md``, shipped inside the package)."""

from __future__ import annotations

import argparse
from importlib import resources
from typing import Any


def guide_text() -> str:
    """The agent guide as shipped in the package (``schu_colab/data/AGENTS.md``)."""
    return resources.files("schu_colab").joinpath("data", "AGENTS.md").read_text(encoding="utf-8")


def run_guide(args: argparse.Namespace) -> dict[str, Any]:
    """The ``guide`` command: ``{"command": "guide", "ok": true, "text": ...}``."""
    return {"command": "guide", "ok": True, "text": guide_text()}


def add_parser(subparsers: argparse._SubParsersAction, parent: argparse.ArgumentParser) -> None:
    """Register ``schu-colab guide``."""
    parser = subparsers.add_parser(
        "guide", parents=[parent], help="print the agent guide (AGENTS.md): rules and recipes",
        description="Print AGENTS.md, the one-page guide for AI agents: install, rules, recipes, the Python API.")
    parser.set_defaults(handler=run_guide, render=lambda result: result["text"].rstrip("\n"))
