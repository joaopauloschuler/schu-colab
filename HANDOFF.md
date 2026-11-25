# Handoff

One section per step, appended by the agent that did it.

## Step 1 — skeleton and doctor

**Built.** The `schu-colab` package (src layout, standard library only at runtime, pytest as the
`test` extra), the argparse CLI with a global `--json` and `--version`, and `schu-colab doctor`.

**Files.** `pyproject.toml`, `src/schu_colab/{__init__,__main__,cli,doctor,errors,process}.py`,
`tests/{conftest,test_guard,test_process,test_doctor,test_cli}.py`, `CLAUDE.md`, `README.md`,
`tasklist.md`, `HANDOFF.md`. `.venv/` was already in `.gitignore`.

**Interfaces.**
- `SchuColabError(message, next_command)` in `schu_colab/errors.py`. `cli.main` prints it as
  `error: ...` / `next: ...` on stderr (exit 2), or `{"ok": false, "error", "next"}` on stdout
  under `--json`. argparse usage errors go through the same path (`_Parser.error`).
- Command pattern: a module with `add_parser(subparsers, parent)` that sets `handler` (returns a
  JSON-ready dict with `ok`) and `render` (dict -> text), listed in `cli.COMMAND_MODULES`. The
  `parent` parser gives each subcommand its own `--json`, so `--json` works before or after the
  command. Exit code: 0 when `ok`, 1 when not (a failed doctor check), 2 on `SchuColabError`.
- `schu_colab.process.run_command(args, timeout_seconds) -> CommandResult(returncode, output)`:
  stdin is `/dev/null`, 127 for a missing program, 124 on timeout. `last_line` strips the rich
  box drawing the `colab` CLI prints around errors. `find_program` wraps `shutil.which`.
- `schu_colab.doctor`: `Check(name, ok, detail, fix)`, `run_checks()`, `doctor_result()`,
  `format_doctor()`, `KEY = ~/.ssh/colab_ed25519`. The JSON document is `{"command": "doctor",
  "ok", "checks": [...], "next"}`, `next` being the first failed check's fix.

**Decisions.**
- The sign-in check runs `colab sessions` (read-only, 90 s timeout, no stdin); it counts lines
  shaped `[name] ...` for the detail. `colab version` (30 s timeout) gives the version; `colab`
  has no `--version` flag.
- The key check also reports a missing `.pub` half. It creates nothing (key creation is Step 3).
- `tests/conftest.py` wraps `subprocess.Popen`, `os.system`, `os.exec*` and `os.posix_spawn*`
  so that starting `colab`, `ssh`, `scp`, `rsync` or `ssh-keygen` (by any path) raises
  `AssertionError`, and points `schu_colab.doctor.KEY` into `tmp_path`.
- No `slow` marker yet: the whole suite takes under 1 s.

**Gaps for later steps.** No session, SSH or file code yet. Step 2 needs a `colab sessions`
parser (vidgen's `parse_sessions` regex in `src/vidgen/colab.py` is the reference); doctor's
session count uses a simpler line match.

**Test.** `timeout 300 .venv/bin/python -m pytest -q` (33 passed in 0.40 s). By hand, once:
`.venv/bin/schu-colab doctor` passed all 6 checks on the owner's machine (colab 0.8.0, 1 session
listed).
