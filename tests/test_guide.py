"""The agent guide: the shipped copy equals ``AGENTS.md``, ``guide`` prints it, and the commands it names exist."""

from __future__ import annotations

import json
import re
import shlex
from pathlib import Path

import pytest

from schu_colab import benchmark, cli, distill, presets, scripts
from schu_colab.guide import guide_text

ROOT = Path(__file__).resolve().parent.parent
SHIPPED = ROOT / "src" / "schu_colab" / "data" / "AGENTS.md"


def test_root_agents_md_is_the_shipped_guide() -> None:
    root = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
    assert root == SHIPPED.read_text(encoding="utf-8"), "AGENTS.md differs from src/schu_colab/data/AGENTS.md: copy it over"
    assert guide_text() == root


def test_the_guide_is_package_data_and_readme_points_to_it() -> None:
    assert 'schu_colab = ["data/AGENTS.md", ' in (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "AGENTS.md" in readme and "schu-colab guide" in readme


def test_guide_prints_it(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["guide"]) == 0
    assert capsys.readouterr().out == guide_text().rstrip("\n") + "\n"
    assert cli.main(["guide", "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == {"command": "guide", "ok": True, "text": guide_text()}


LAN_DOC = ROOT / "docs" / "comfyui-from-another-computer.md"
WALKTHROUGH = "## Walkthrough"


def command_lines(text: str) -> list[str]:
    """The ``schu-colab ...`` lines of the ```bash blocks of ``text`` (indented blocks of list items too), comments cut."""
    blocks = re.findall(r"^( *)```bash\n(.*?)^\1```", text, re.MULTILINE | re.DOTALL)
    lines = (line.strip() for _, block in blocks for line in block.splitlines())
    return [line.split("  #")[0] for line in lines if line.startswith("schu-colab ")]


def assert_parses(lines: list[str]) -> None:
    parser = cli.build_parser()
    for line in lines:
        own, passed = cli.split_command(shlex.split(line)[1:])
        args, extra = parser.parse_known_args(own)
        assert not extra or (getattr(args, "positional_tail", None)
                             and not any(word.startswith("-") for word in extra)), line
        if args.command == "setup":
            for name in args.preset or []:
                presets.registered(name)  # --preset has no argparse choices: a misspelled name raises here
        if args.command == "distill" and "--help" not in passed:  # the script's own arguments
            scripts.check_args(distill.folder_of(args.script), args.script, passed, line)
        if args.command == "benchmark" and "--help" not in passed:
            scripts.check_args(benchmark.FOLDER, benchmark.SCRIPT, passed, line)


def test_every_command_line_in_the_guide_parses() -> None:
    lines = command_lines(guide_text())
    assert len(lines) >= 15
    assert_parses(lines)


def test_every_command_line_of_the_lan_walkthrough_parses() -> None:
    text = LAN_DOC.read_text(encoding="utf-8")
    assert f"\n{WALKTHROUGH}\n" in text
    section = text.split(f"\n{WALKTHROUGH}\n", 1)[1].split("\n## ", 1)[0]
    lines = command_lines(section)
    assert [line.split()[1] for line in lines] == ["new", "setup", "setup", "serve", "forward", "forward", "stop", "cost"]
    assert_parses(lines)
    assert command_lines(text.split(f"\n{WALKTHROUGH}\n", 1)[1].split("\n## ", 1)[1]) == []


def test_the_readme_links_the_lan_walkthrough_and_the_recipe_reference() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for doc in (LAN_DOC, ROOT / "docs" / "recipes.md"):
        assert doc.is_file() and f"]({doc.relative_to(ROOT)})" in readme, doc


def test_every_command_line_of_the_readme_distill_section_parses() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    section = readme.split("## Distilling small language models", 1)[1].split("\n## ", 1)[0]
    lines = command_lines(section)
    assert [line.split()[1] for line in lines] == ["setup", "distill", "distill", "distill", "job", "distill", "job",
                                                   "pull", "distill", "sync", "sync", "distill"]
    assert_parses(lines)
    assert "](#benchmarks)" in section


def test_every_command_line_of_the_readme_benchmark_section_parses() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    section = readme.split("\n## Benchmarks\n", 1)[1].split("\n## ", 1)[0]
    lines = command_lines(section)
    assert [line.split()[1] for line in lines] == ["setup", "benchmark", "benchmark", "job", "pull", "benchmark"]
    assert_parses(lines)
