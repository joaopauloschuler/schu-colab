# Conventions for working on schu-colab

> **Who this is for:** agents **developing schu-colab itself** (its code, tests and docs).
> The project and pip distribution are `schu-colab`; the command is `schu-colab` and the Python
> package is `schu_colab`.

schu-colab is an agent-first interface to Google Colab. It is a wrapper on top of Google's `colab`
CLI (google-colab-cli) and never replaces it. Read `tasklist.md` (the roadmap) and the commit
messages of the steps you build on (`git log`) before changing code.

## Fixed decisions
- Linux only. Python >= 3.10.
- No auto-stop of any kind. schu-colab stops a session only when a `stop` command names it.
- Every command that touches a session takes an explicit session name. Nothing creates or uses a
  session silently.
- `--high-mem` is supported wherever a session is created.
- Standard library only at runtime, except PyYAML (setup recipes are YAML). pytest is the `test` extra.

## Hard rules learned in schu-video-generator
- **`colab ssh --proxy-mode -s NAME` creates a missing session** (and it is billed). Before any
  `colab ssh`, check that `colab sessions` lists NAME; if it does not, raise `SchuColabError`.
- **SSH traffic does not count as kernel activity**: Colab can end a session used only over SSH.
  The keepalive's `colab exec` ping (`keepalive.py`) keeps the kernel active.
- **Tests never reach the real `colab`, `ssh`, `scp`, `rsync`, `ssh-keygen` or `~/.ssh`.**
  `tests/conftest.py` refuses those programs and points `schu_colab.doctor.KEY`, the SSH sockets, the
  ledger and the keepalive and colab-history folders into `tmp_path`; keep that guard covering every
  new module (add its key, socket or state paths there too).
- **ControlPath under 108 bytes**: a Unix socket path must fit in `sun_path` (108 bytes, the end
  byte included). Name the socket from a short hash of the session name.
- **Never touch `~/.ssh/config` or `~/.ssh/known_hosts`.** Run ssh with `-F /dev/null`, options
  as `-o`, and a known-hosts file of schu-colab's own (`UserKnownHostsFile=`).
- **An agent that creates a session reports it** (name, machine shape) and leaves stopping it to
  the main session or the user.
- Real Colab calls happen only when a step names them. Every other check is mocked.

## Code
- Small modules, one concern each. Docstrings on public functions; type hints everywhere.
- `pathlib.Path` for all paths; never build paths with string concatenation.
- Always pass `encoding="utf-8"` when reading or writing text.
- Subprocesses go through `schu_colab.process.run_command`: list arguments, never `shell=True`,
  a timeout on every call, output captured for the error message.
- Errors the user can cause raise `SchuColabError(message, next_command)` (`schu_colab/errors.py`).
  The CLI prints `error: ...` and `next: ...` without a traceback, or `{"ok": false, "error": ...,
  "next": ...}` under `--json`. Every error names the next command to run.
- Every command returns one JSON-ready dict with an `ok` key; `--json` prints it, otherwise the
  command's text renderer does. A new command is a module with `add_parser(subparsers, parent)`,
  listed in `cli.COMMAND_MODULES`.
- No dead code, no print-debugging left behind. Before adding a routine, `grep -rn` for one that
  already does it and extend that instead.
- Names are precise and claim no more than the code checks (a check called "signed in" must
  really prove the sign-in works).
- Comments only for what the code cannot say; no history in comments (that goes in commit
  messages).

## Tests
- Add tests for everything you build. Keep them cheap and mocked: fake
  `run_command`/`find_program` in the module under test instead of running programs.
- `.venv/bin/python -m pytest -q` runs everything, and stays under about 60 s.
  Tests that run a real local `bash`, `git` or `rsync` against `tmp_path` may take a few seconds
  each: they are the only proof of the VM-side scripts, so they stay in the default run. There is
  no `slow` marker; add one (and its deselection in `tests/conftest.py`) only when the whole run
  would pass about 60 s.
- Run tests under a timeout (`timeout 300 ...`), one suite at a time, never `pytest -n`.
- Report exactly what you ran: files, counts, seconds. "Tests pass" without numbers is not a
  report. Test time stays proportional to the change; `.md`-only changes need no test run.

## Development setup
```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[test]'
.venv/bin/python -m pytest -q
```

## Git
- Work on the current branch (`dev`); do not switch. **Never push. Never add remotes.**
- One commit per step (more are fine, but the step ends with everything committed and the tree
  clean). Message: `Step N: <summary>`, a short body, then exactly these trailer lines:

      Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
      Claude-Session: <the session URL the caller gives you>

- Never commit `.venv/`, `__pycache__/`, build output or anything from a Colab VM.

## Docs
- `AGENTS.md` is the one-page guide for agents that use schu-colab (`schu-colab guide` prints the
  shipped copy `src/schu_colab/data/AGENTS.md`). When you change a command it names, edit the
  shipped copy and copy it to `AGENTS.md`; `tests/test_guide.py` checks they are equal and that
  every `schu-colab ...` line in it parses.
- `README.md` is a front page with a size limit (`README_MAX_LINES`, `README_MAX_WORDS` in
  `tests/test_guide.py`). Each kind of detail has one home: flags and defaults in the command's
  `--help`; agent recipes in `AGENTS.md`; topic guides in `docs/`. A new command adds one row to the
  README's command table; its detail goes to those homes.
- The README has enforced size limits (`tests/test_guide.py`): do not raise them; move detail to `--help`,
  `AGENTS.md` or `docs/` instead. `AGENTS.md` repeats only what an agent must act on.
- Docs describe only what exists. Plans go to `tasklist.md`, history to commit messages. No
  "untested" or "not run" notes, no "it used to be".
- Write to the user in plain technical language: lead with the result, name the thing (module,
  function, command), quantify with units, say what you did not do, never "should work".

## End of a step
The commit message is the record of the step: its body says what was built, the public interfaces
added or changed, and the decisions and deviations (and why). Tick your step in `tasklist.md`
(`[x]` done, `[~]` partial with a note) in the same commit.
