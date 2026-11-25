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

## Step 2 — sessions

**Built.** `schu-colab new NAME --gpu {L4,G4,T4,A100,H100,CPU} [--high-mem] [--reuse]`, `list`,
`status NAME`, `stop NAME`, and the same in Python (`schu_colab.new_session`, `list_sessions`,
`session_status`, `stop_session`, `Session`), in `src/schu_colab/sessions.py`.

**Files.** `src/schu_colab/sessions.py` (new), `src/schu_colab/{__init__,cli}.py`,
`tests/test_sessions.py` (new), `tests/test_cli.py` (command list), `README.md`, `tasklist.md`,
`HANDOFF.md`.

**Interfaces.**
- `parse_sessions(text) -> list[Session]`: a line `[name] endpoint | Key: Value | ...` gives
  `Session(name, endpoint, fields)`; `[colab] ...` lines (the empty message) are skipped.
  Properties `hardware`, `shape`, `gpu` (Variant GPU or a GPU name); `as_dict()` adds
  `units_per_hour` and `cost_source` (`measured`/`approximate`/None) from `COST_PER_HOUR`, and
  `uptime` only when Colab prints an `Uptime:` field (colab 0.8.0 prints none).
- `new_session(name, hardware, high_mem=False, reuse=False, say=..., sleep=..., clock=...)`
  returns `{"command": "new", "ok", "created", "session", "wall_seconds", "notes"}`. Progress lines
  go to stderr (`say`), so `--json` stdout stays one document.
- `stop_session(name)` returns `{"command": "stop", "ok", "stopped"}`; it raises when NAME is not
  listed (stops nothing) or is still listed after `colab stop`.
- `new_args(colab, name, hardware, high_mem)`: CPU leaves `--gpu` out; `--high-mem` passes through.

**Decisions.**
- Retries only when the `colab new` output matches 503 / Service Unavailable / capacity; other
  failures (entitlement, sign-in) raise after 1 try. 4 tries, pauses 30, 60, 120 s. Success is
  judged by `colab sessions` listing NAME, not by the exit code.
- `--reuse` refuses an existing session whose hardware differs from `--gpu`.
- Session names must match `[A-Za-z0-9][A-Za-z0-9._-]*`.
- Costs: L4 1.94 and CPU Standard 0.08 units/h are measured; CPU High-RAM 0.12, T4, A100, H100
  are approximate public figures; G4 has no entry (shown as "cost unknown").
- doctor keeps its own simple line count (doctor cannot import sessions: sessions imports
  doctor's `COLAB_INSTALL_FIX`).

**Real check (colab 0.8.0).** `schu-colab new sc2 --gpu CPU --high-mem` created it in 9.7 s on
try 1; `colab sessions` printed `[sc2] m-hm-use4b0-3hgc0ystwy658 | Hardware: CPU | Shape: High-RAM
| Variant: DEFAULT` (a CPU session's variant is `DEFAULT`). `list` and `status sc2` showed it;
`schu-colab stop sc2` stopped it and `colab sessions` then listed only `ltx` (not touched).

**Gaps.** No measured rate for G4, T4, A100, H100 or CPU High-RAM. The ledger (Step 8) can
replace the table with measured values. No core/RAM counts: `colab sessions` does not print them
(Step 3 can read them over SSH).

**Test.** `timeout 300 .venv/bin/python -m pytest -q` (57 passed in about 0.5 s; 24 in
`tests/test_sessions.py`).
