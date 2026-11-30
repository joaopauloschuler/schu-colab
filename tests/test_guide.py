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
#: The docs pages whose command lines are checked, with the command of each line in order.
DOC_PAGES = {
    "distill.md": ["setup", "distill", "distill", "job", "distill", "job", "pull", "distill", "distill", "sync", "sync",
                   "distill"],
    "benchmarks.md": ["setup", "benchmark", "job", "pull", "benchmark"],
    "replay.md": ["log", "log", "log", "log", "log", "replay", "replay"],
}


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


def test_the_readme_links_every_docs_page() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for doc in (LAN_DOC, ROOT / "docs" / "recipes.md", *(ROOT / "docs" / page for page in DOC_PAGES)):
        assert doc.is_file() and f"]({doc.relative_to(ROOT)})" in readme, doc


@pytest.mark.parametrize("page", sorted(DOC_PAGES))
def test_every_command_line_of_a_docs_page_parses(page: str) -> None:
    lines = command_lines((ROOT / "docs" / page).read_text(encoding="utf-8"))
    assert [line.split()[1] for line in lines] == DOC_PAGES[page]
    assert_parses(lines)


def test_every_command_line_of_the_readme_parses() -> None:
    lines = command_lines((ROOT / "README.md").read_text(encoding="utf-8"))
    assert len(lines) >= 8
    assert_parses(lines)


#: The README is a front page: these limits are its size plus about 15 %. Detail goes to ``--help``, AGENTS.md or docs/.
README_MAX_LINES = 150
README_MAX_WORDS = 1100


def test_the_readme_stays_small() -> None:
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert len(text.splitlines()) <= README_MAX_LINES, "README.md is too long: move the detail to --help, AGENTS.md or docs/"
    assert len(text.split()) <= README_MAX_WORDS, "README.md is too long: move the detail to --help, AGENTS.md or docs/"


def test_every_command_has_a_row_in_the_readme_command_table() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    table = readme.split("\n## Commands\n", 1)[1].split("\n## ", 1)[0]
    rows = [line for line in table.splitlines() if line.startswith("| `")]
    names = cli.build_parser().get_default("command_names")
    assert len(rows) == len(names)
    for name in names:
        assert any(re.match(rf"\| `{re.escape(name)}[ `]", row) for row in rows), name


def heading_anchors(text: str) -> set[str]:
    """GitHub's anchors for the headings of ``text``."""
    headings = re.findall(r"^#+ (.+)$", re.sub(r"^```.*?^```", "", text, flags=re.MULTILINE | re.DOTALL), re.MULTILINE)
    return {re.sub(r"[^\w\- ]", "", heading.lower()).replace(" ", "-") for heading in headings}


MARKDOWN = sorted([*ROOT.glob("*.md"), *(ROOT / "docs").glob("*.md"), SHIPPED])


@pytest.mark.parametrize("page", MARKDOWN, ids=lambda path: str(path.relative_to(ROOT)))
def test_every_relative_link_resolves(page: Path) -> None:
    text = page.read_text(encoding="utf-8")
    for target in re.findall(r"\]\(([^)\s]+)\)", text):
        if re.match(r"[a-z]+:", target):
            continue
        path, _, anchor = target.partition("#")
        linked = (page.parent / path).resolve() if path else page
        assert linked.exists(), f"{page.name}: {target}"
        if anchor:
            assert anchor in heading_anchors(linked.read_text(encoding="utf-8")), f"{page.name}: {target}"


def test_every_command_line_of_the_recipes_page_parses() -> None:
    lines = command_lines((ROOT / "docs" / "recipes.md").read_text(encoding="utf-8"))
    assert lines
    assert_parses(lines)
