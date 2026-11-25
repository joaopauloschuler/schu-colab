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

## Step 3 — SSH connection, run, Python API

**Built.** `src/schu_colab/ssh.py`: the SSH connection (`Session`), `schu-colab run NAME -- CMD...`,
`schu-colab ssh NAME`, and `doctor NAME`. `stop` now ends the session's master before `colab stop`.

**Files.** `src/schu_colab/ssh.py` (new), `src/schu_colab/{__init__,cli,doctor,process,sessions}.py`,
`tests/test_ssh.py` (new, 23 tests), `tests/{conftest,test_cli,test_sessions}.py`, `README.md`,
`tasklist.md`, `HANDOFF.md`.

**Interfaces.**
- `schu_colab.Session(name, say=..., socket_dir=None)`: `.run(command, cwd=None, timeout=None,
  echo=False) -> Result`, `.connect()`, `.prepare()`, `.close()`, `.master_up()`, `.ssh_args(*extra,
  proxy=False)`, `.login_args()`, context manager. `schu_colab.Result(exit, stdout, stderr, seconds)`
  with `ok` and `as_dict()`.
- `ssh.ensure_key(key, say)`, `ssh.control_path(name, socket_dir)`, `ssh.remote_command(command, cwd)`,
  `ssh.end_master(name)`, `ssh.check_connection(name) -> doctor.Check`; constants `SOCKET_DIR`
  (`~/.cache/schu-colab/ssh`), `SOCKET_PATH_MAX` 107, `LOGIN`, `PERSIST` 20m, `RUN_SECONDS` 600,
  `PROBE`, `NO_CWD` 3.
- **Renamed**: the `colab sessions` line dataclass `sessions.Session` is now `SessionInfo` (so
  `schu_colab.Session` is the connection, as the step asked).
- `process.run_command` now captures through temporary files (an `ssh -f` master keeps inherited
  pipes open); new `process.stream_command(args, timeout, echo) -> StreamResult(returncode, stdout,
  stderr, seconds)` keeps the streams apart and copies them live when `echo`.
- CLI: `cli.split_command(argv)` splits at the first `--`; words after it reach only commands that
  set `takes_command=True` (`run`), as `args.passed`. A result with an `exit` key sets the process
  exit code; an empty render prints nothing.

**Decisions.**
- Only the master-opening call (and the line `schu-colab ssh` prints) carries the real
  `colab ssh --proxy-mode` ProxyCommand. Calls use `ControlMaster=no` and `ProxyCommand=false`, so a
  call with no master fails with 255 instead of starting a proxy that could create a session.
- Reconnect once only when the call exits 255 **and** `ssh -O check` says the master is gone; a
  remote command that itself exits 255 is not run again.
- When a master already answers, `run` skips `colab sessions` (0.5 s per call instead of about
  1.3 s); `colab sessions` is checked every time a master is opened.
- Opening a master is serialised by `flock` on `SOCKET_DIR/<hash>.lock`; calls take no lock. The
  known_hosts file is emptied on each open (a new VM has a new host key).
- The CLI `run` leaves the master up (held, `ControlPersist=20m`); `Session.close()` ends it only when
  that object opened it. `stop` ends it regardless (found live: after `colab stop` the master and its
  `colab ssh` proxy were still running a minute later).
- Remote line: `cd DIR || exit 3; COMMAND` (`;`, not `&&`: see `remote_command`'s docstring).
- One word after `--` is a shell line; several words are `shlex.join`ed.

**Real check (colab 0.8.0, CPU Standard `sc3`).** `new sc3 --gpu CPU` 9.6 s. `run sc3 -- nproc`
6.1 s (opens the master; printed `2`), `run sc3 -- python3 -c 'print(1)'` 1.3 s, a later `nproc`
0.5 s. 5 parallel `--json run sc3 -- "sleep 2; echo pN"`: all exit 0 with their own output, each
2.9-3.1 s, 3.8 s wall for the five. `--cwd /nope` exit 3; `'pwd; exit 5'` exit 5; `--timeout 2 --
sleep 10` exit 124. `doctor sc3` all 7 checks ok in 3.9 s (`ssh to sc3` 0.4 s). The printed `ssh sc3`
line ran `hostname`; `Session('sc3').run([...])` 0.39 s. `stop sc3` 6.6 s; the master had survived it,
so I ended it by hand and added `end_master` to `stop`. Second run (new, run, stop 7.6 s): no
proxy left, `colab sessions` listed only `ltx` (not touched).

**Gaps.** A timeout stops the local ssh only; the remote command may go on. A dropped connection
during a call runs the command again after reconnecting (the output of the first try was already
streamed). Detached jobs are Step 5; files Step 4.

**Test.** `timeout 300 .venv/bin/python -m pytest -q` (80 passed in 0.83 s; 23 in `tests/test_ssh.py`).

## Step 4 — files (push, pull, sync)

**Built.** `src/schu_colab/files.py`: `schu-colab push NAME LOCAL [REMOTE]`, `pull NAME REMOTE [LOCAL]`,
`sync NAME LOCAL_DIR REMOTE_DIR [--delete] [--protect P]... [--exclude P]... [--back] [--sha256]`, all
`rsync -rlptz -s --timeout=120` over the Step 3 master. `-e` is `Session.ssh_args("-o", "ControlMaster=no")`,
each word quoted the way rsync splits `-e` (ported from vidgen's `colab_rsync.rsh`). `Session.push/pull/sync`
return a `Transfer`; `--json` prints its `as_dict()` (files, bytes, seconds, MB/s, moved, deleted, sha256).

**Files.** `src/schu_colab/files.py` (new), `src/schu_colab/{ssh,cli,__init__}.py`, `tests/test_files.py` (new,
17 tests), `tests/{conftest,test_cli}.py`, `README.md`, `tasklist.md`, `HANDOFF.md`.

**Interfaces.** `Session.push(local, remote=None, sha256=None)`, `.pull(remote, local=None, sha256=None)`,
`.sync(local_dir, remote_dir, delete=False, protect=(), exclude=(), back=False, sha256=False) -> Transfer`;
`schu_colab.Transfer(command, direction, session, source, target, kind, files, deleted, seconds, checksum)` with
`ok`, `bytes`, `mb_per_s`, `as_dict()`; `schu_colab.Checksum(checked, mismatched, seconds)`. In `files`:
`push`, `pull`, `sync`, `sync_args`, `sync_filters`, `base_args`, `rsh`, `remote_path`, `run_rsync`,
`remote_kind`, `local_hashes`, `remote_hashes`, `check_push`, `check_pull`, `parse_moved`.

**Decisions.**
- **SHA-256 default: on for a single file, off for a folder** (`--sha256`/`--no-sha256` override; `sync`
  is opt-in). rsync already checks each file it moves with its own whole-file checksum, so SHA-256 is an
  end-to-end extra. For one file it costs one read on each side (0.4-0.5 s for 20 MB, against 5.5 s of
  copying) and catches the case that matters most (a model or a video). For a folder the check reads
  every file on both sides, including the unchanged ones rsync skipped: re-pushing a 20 GB model folder
  with one changed file would hash 40 GB to verify a few KB. `sync --sha256` hashes only the files moved.
- `-s` (`--protect-args`): paths travel inside rsync's protocol, never on the VM's shell line. Tested
  with `big $HOME; file.bin` in `dir with 'quote'` (the fake ssh's log never sees the path) and live with
  `small dir/sub dir/a$b.txt`.
- `--protect P` emits `--filter=P P` and `--exclude=P` (no `--delete-excluded`): the exclude alone already
  stops both sending and deleting; the `P` rule keeps deletion blocked if a later flag ever adds
  `--delete-excluded`. `keep/**` also keeps the `keep/` folder (rsync will not delete a folder holding
  protected files; exit 0, tested).
- `--back` refuses `--delete` (it would delete local work) and `--protect` (it guards VM paths; nothing on
  the VM is written). Use `--exclude` there.
- A relative REMOTE is under `/content` (same as `run`'s default cwd). A file push probes REMOTE (one
  `run`, 0.4 s) so an existing folder takes the file inside it and the SHA-256 checks the right path;
  `pull` probes always (file, folder or missing). Missing remote parents are made with
  `--rsync-path=mkdir -p DIR && rsync` (from vidgen).
- The VM side of the hash is a `python3 -c` script (JSON out), robust to any file name; the list of files
  to hash goes as one base64 JSON argument, or the VM hashes the whole root when that is over 100 KB.
- A dropped rsync (exit 255/12/30/35) with the master gone reconnects once and runs again (vidgen's rule).
- conftest: the guard now lets `rsync` run only when its `-e` program lies inside the test's `tmp_path`
  (the fake ssh); a test proves a plain `rsync` and one with `/usr/bin/ssh` are still refused.
- The three real-rsync tests take 0.40-0.45 s each; I left them unmarked (the whole suite is 2.7 s and
  marking them slow would drop the proof from the default run).

**Real check (colab 0.8.0, CPU Standard `sc4`).** `new sc4 --gpu CPU` 8.2 s. VM: rsync 3.2.7 at
`/usr/bin/rsync`, python3 at `/usr/bin/python3`, login root. `push` 20 MB random file 5.7 s (3.49 MB/s,
SHA-256 0.4 s included); `pull` it back 5.5 s (3.66 MB/s); local `sha256sum` equal. Folder of 4 small files
(names with spaces and `$`) `push --sha256` 1.3 s, `pull --sha256` 1.7 s, `diff -r` equal. After deleting
`gone.txt` and the whole `keep/` here, `sync --delete --protect 'keep/**'` 1.0 s: deleted `gone.txt` there,
sent `added.txt`, `keep/k.txt` survived. `sync --back` 1.4 s brought back a VM-made file. `stop sc4` 7.6 s;
`colab sessions` then listed only `ltx` (not touched).

**Gaps.** `seconds`/`mb_per_s` cover the whole command (probe and hash included), not rsync alone. `bytes`
is the size of the files moved, not wire bytes. No progress output during a long copy. `--back` never
deletes here (no mirror of VM deletions). A file name with a newline appears escaped in `moved`.

**Test.** `timeout 300 .venv/bin/python -m pytest -q` (97 passed in 2.7 s; 17 in `tests/test_files.py`, 4 of
them with the real local rsync and a fake ssh).
