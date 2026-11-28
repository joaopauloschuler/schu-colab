"""The agent guide: the shipped copy equals ``AGENTS.md``, ``guide`` prints it, and the commands it names exist."""

from __future__ import annotations

import json
import re
import shlex
from pathlib import Path

import pytest

from schu_colab import cli, presets
from schu_colab.guide import guide_text

ROOT = Path(__file__).resolve().parent.parent
SHIPPED = ROOT / "src" / "schu_colab" / "data" / "AGENTS.md"


def test_root_agents_md_is_the_shipped_guide() -> None:
    root = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
    assert root == SHIPPED.read_text(encoding="utf-8"), "AGENTS.md differs from src/schu_colab/data/AGENTS.md: copy it over"
    assert guide_text() == root


def test_the_guide_is_package_data_and_readme_points_to_it() -> None:
    assert 'schu_colab = ["data/AGENTS.md"]' in (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "AGENTS.md" in readme and "schu-colab guide" in readme


def test_guide_prints_it(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["guide"]) == 0
    assert capsys.readouterr().out == guide_text().rstrip("\n") + "\n"
    assert cli.main(["guide", "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == {"command": "guide", "ok": True, "text": guide_text()}


def test_every_command_line_in_the_guide_parses() -> None:
    parser = cli.build_parser()
    blocks = "\n".join(re.findall(r"^```bash\n(.*?)^```", guide_text(), re.MULTILINE | re.DOTALL))
    lines = [line.split("  #")[0] for line in blocks.splitlines() if line.startswith("schu-colab ")]
    assert len(lines) >= 15
    for line in lines:
        own, _ = cli.split_command(shlex.split(line)[1:])
        args, extra = parser.parse_known_args(own)
        assert not extra or getattr(args, "positional_tail", None), line
        if args.command == "setup":
            for name in args.preset or []:
                presets.registered(name)  # --preset has no argparse choices: a misspelled name raises here
