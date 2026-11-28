"""``schu_colab.process``: running commands and reading their output."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

from schu_colab import process
from schu_colab.process import last_line, run_command


def test_last_line_drops_rich_box_drawing() -> None:
    output = ("Usage: colab [OPTIONS]\n╭─ Error ─────╮\n│ No such option: --version   │\n"
              "╰─────────────╯\n\n")
    assert last_line(output) == "No such option: --version"


def test_last_line_of_blank_text_is_empty() -> None:
    assert last_line("\n  \n") == ""


def test_run_command_joins_stdout_and_stderr() -> None:
    result = run_command([sys.executable, "-c", "import sys; print('out'); print('err', file=sys.stderr)"], 30)
    assert result.ok
    assert "out" in result.output and "err" in result.output


def test_a_missing_program_gives_127() -> None:
    result = run_command(["schu-colab-no-such-program"], 5)
    assert result.returncode == 127 and not result.ok


def test_a_timeout_gives_124() -> None:
    result = run_command([sys.executable, "-c", "import time; time.sleep(5)"], 0.2)
    assert result.returncode == 124
    assert "timed out" in result.output


def test_start_detached_returns_at_once_and_appends_stderr(tmp_path: Path) -> None:
    log = tmp_path / "logs" / "child.log"
    log.parent.mkdir()
    log.write_text("before\n", encoding="utf-8")
    pid = process.start_detached([sys.executable, "-c", "import os, sys; sys.stdout.write('out'); "
                                  "sys.stderr.write(str(os.getsid(0)))"], log)
    deadline = time.monotonic() + 10
    while log.read_text(encoding="utf-8") == "before\n" and time.monotonic() < deadline:
        time.sleep(0.05)
    time.sleep(0.1)
    assert log.read_text(encoding="utf-8") == f"before\n{pid}"   # its own session; stdout discarded
