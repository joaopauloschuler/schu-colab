"""``schu-colab presets [NAME]``: the shipped presets, what each is for, its options and what it installs.

Local only: no session, no subprocess, no Colab or network call. The items are the ones ``setup``
would apply for the preset without options (:func:`schu_colab.setupscript.merged_items`).
"""

from __future__ import annotations

import argparse
from typing import Any

from schu_colab import presets
from schu_colab.setupscript import merged_items


def describe_preset(name: str) -> dict[str, Any]:
    """One preset as ``{"name", "description", "options", "items"}``; each item is ``{"section", "label"}``.
    An unknown ``name`` raises :class:`SchuColabError` (``next: schu-colab presets``)."""
    recipe = presets.preset(name)
    return {"name": name, "description": recipe.description,
            "options": [option.as_dict() for option in presets.registered(name).options],
            "items": [{"section": item.section, "label": item.label} for item in merged_items([recipe])]}


def list_presets(name: str | None = None) -> list[dict[str, Any]]:
    """Every preset, or only ``name``, as :func:`describe_preset` gives them."""
    return [describe_preset(each) for each in (presets.PRESETS if name is None else [name])]


def format_presets(result: dict[str, Any]) -> str:
    """One block per preset: name, description, options, items, and the ``setup`` line that uses it."""
    blocks = []
    for found in result["presets"]:
        lines = [found["name"], f"  {found['description']}"]
        if found["options"]:
            lines.append("  options:")
            lines += [f"    {option['flag']} {option['value']}  {option['description']}" for option in found["options"]]
        lines.append("  installs:")
        lines += [f"    {item['label']}" for item in found["items"]]
        extra = "".join(f" [{option['flag']} {option['value']}]" for option in found["options"])
        lines.append(f"  use: schu-colab setup NAME --preset {found['name']}{extra}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def _run_presets(args: argparse.Namespace) -> dict[str, Any]:
    return {"command": "presets", "ok": True, "presets": list_presets(args.preset_name)}


def add_parser(subparsers: argparse._SubParsersAction, parent: argparse.ArgumentParser) -> None:
    """Register ``schu-colab presets``."""
    parser = subparsers.add_parser(
        "presets", parents=[parent], help="list the shipped presets: what each is for, its options, what it installs",
        description="List the presets that `schu-colab setup NAME --preset P` accepts: each one's description, "
                    "the setup options it takes, and the items it installs. Needs no session and makes no Colab call.")
    parser.add_argument("preset_name", nargs="?", metavar="PRESET", help="show only this preset")
    parser.set_defaults(handler=_run_presets, render=format_presets)
