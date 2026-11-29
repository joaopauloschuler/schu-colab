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

## Step 5 — detached jobs

**Built.** `src/schu_colab/jobs.py`: `schu-colab job start NAME [--cwd DIR] [--id ID] -- CMD...`, `job status NAME ID`,
`job list NAME`, `job logs NAME ID [--from OFFSET] [--follow]`, `job wait NAME ID [--timeout S]`, `job kill NAME ID`.
Each operation is one small shell snippet over `Session.run` (`wait` and `--follow` poll).

**Files.** `src/schu_colab/jobs.py` (new), `src/schu_colab/{ssh,cli,__init__}.py`, `tests/test_jobs.py` (new, 32 tests),
`tests/test_cli.py` (command list), `README.md`, `tasklist.md`, `HANDOFF.md`.

**Interfaces.** `Session.job_start(command, cwd=None, id=None)`, `.job_status(id)`, `.jobs()`, `.job_wait(id,
timeout=None)`, `.job_kill(id) -> JobStatus`; `.job_logs(id, offset=0) -> LogChunk`. `schu_colab.JobStatus(id, state,
exit_code, pid, started, ended, seconds, cmd, killed)` with `running`, `as_dict()`; `schu_colab.LogChunk(id, text,
offset, next_offset, size, done)` with `complete`, `as_dict()`. In `jobs`: `start`, `status`, `jobs`, `logs`, `follow`,
`wait`, `kill`, the snippet builders `start_script`/`status_script`/`logs_script`/`kill_script`, `RUNNER`,
`parse_status`, `parse_logs`, `new_id`, `check_id`, `format_job`; constants `JOBS_DIR` (`/content/.schu-colab/jobs`),
`LOG_CHUNK` 4 MB, `WAIT_TIMED_OUT` 124, `WAIT_POLLS` (0.5, 1, 2, 3, 5 s), `FOLLOW_POLL` 1 s, `ID_TAKEN` 5, `NO_FOLDER` 4.

**Decisions.**
- Two `setsid`s. The start line is `setsid nohup bash -c RUNNER schu-colab-job "$d" > /dev/null 2>&1 < /dev/null &`
  after plain lines (the `cd DIR || exit 3;` shape; no `&&` before the `&`), so nothing holds the ssh channel. The
  runner starts the job with `setsid bash "$d/cmd"` in a process group of its own, `wait`s and writes `ended`, then
  `exit` (via `exit.tmp` + `mv`). `kill` signals only the job's group (`kill -TERM -- -PGID`, KILL after 5 s if the group
  is still there), so the runner survives to record 143/137. Children the job starts in the background die with it
  (checked live); a child that calls `setsid` itself escapes.
- The job inherits the starter's cwd (`--cwd`, default `/content`); a missing one is exit 3, reported as an error.
- `mkdir` of the job folder is the id check (atomic); a taken id exits 5 and becomes an error naming `job list`.
- States: `running` (runner pid alive, no `exit`), `done`, `starting` (no runner pid yet), `lost` (runner gone, no
  `exit`), `gone` (no folder). `start` waits up to 2 s on the VM for the `pid` file, so it never reports `starting`.
- JSON key `exit_code`, not `exit`: the CLI exits with a result's `exit`, and only `job wait` should exit with the
  job's code. The job's shell line is `cmd` (the result's `command` is the schu-colab command, as everywhere).
- `wait` timeout exits 124 (as `run --timeout`); `--json` has `timed_out` to tell it from a job that exited 124.
- Logs: `exit` is read before the log's size, so a size seen together with an exit code is the whole log. The
  bytes travel base64; a UTF-8 character split at the end of a chunk is held back for the next call (not when the job
  has ended and the chunk reaches the end). `status` gives `gone` with exit 1; `logs`/`wait`/`kill` of a gone job raise.
- Run times use the VM clock (`date +%s.%N` printed in the same status call).

**Real check (colab 0.8.0, CPU Standard `sc5`).** `new sc5 --gpu CPU` 9.4 s. `job start` 0.67-0.72 s on a held master
(6 starts; it is two ssh calls: start, then status). Job `j7` (`for i in $(seq 1 20); ... exit 7`): status running 3.7 s,
`logs --from 0` gave `1..5`, next 10; status running 7.7 s, `logs --from 6` gave `4..9`, next 18. Ended the master
(`end_master`; `master_up` False), then `status` reconnected (5.3 s) and showed done exit 7, 20 s; all 20 lines in the
log; `wait` 0.37 s exit 7. Second drop (`drop2`, 25 s): master ended at 2 s, status after reconnect running 10.4 s;
`wait --timeout 5` exit 124; `wait` exit 7; log `1..25` complete. `k1` (`sleep 300 & sleep 301`): `kill` 0.84 s, done
exit 143 killed, `pgrep` found no `sleep 30x` left. `status sc5 nope` gone exit 1; `--cwd /nope` error exit 2;
`logs --follow` printed `a`, `b` and returned when the job ended. `stop sc5` 6.7 s; `list` then showed only `ltx` (not
touched).

**Gaps.** Job folders are never cleaned (no `job rm`); they go with the VM. A child that calls `setsid` itself escapes
`kill`. If `start`'s ssh call drops after the job started, `Session.run` runs it again and gets "already exists" (the job
runs once; the caller sees an error). `--follow` polls every 1 s (one ssh call each). `cmd` in status is the first
200 bytes, tabs and newlines as spaces.

**Test.** `timeout 300 .venv/bin/python -m pytest -q` (129 passed in 4.4 s; 32 in `tests/test_jobs.py`, 5 of them run
the snippets with a local `bash` in `tmp_path`, slowest 0.43 s: start + kill).

## Step 6 — services (serve, forward)

**Built.** `src/schu_colab/services.py`: `schu-colab serve NAME --port P [--name SVC] [--cwd DIR] [--wait S] -- CMD...`
and `schu-colab services NAME`. `src/schu_colab/forwards.py`: `schu-colab forward NAME P [--local L]`, `forward NAME P
--cancel`, `forward NAME --list`. `jobs.start` is now idempotent for a retried start (the Step 5 gap).

**Files.** `src/schu_colab/{services,forwards}.py` (new), `src/schu_colab/{jobs,ssh,cli,__init__}.py`,
`tests/{test_services,test_forwards}.py` (new, 11 + 9 tests), `tests/{test_jobs,test_cli}.py`, `README.md`,
`tasklist.md`, `HANDOFF.md`.

**Interfaces.** `Session.serve(command, port, name=None, cwd=None, wait=None) -> Service`, `.services() ->
list[Service]`, `.forward(port, local=None) -> int`, `.unforward(port) -> int` (the local port removed), `.forwards() ->
list[Forward]`, property `.forwards_file`. `schu_colab.Service(name, port, answers, job, seconds, local)` with
`as_dict()` (adds `state`); `schu_colab.Forward(local, remote)`. In `services`: `serve`, `services`, `probe`,
`ready_script`, `services_script`, `tail_script`, `parse_services`, `service_name`, `format_service`, `PROBE`,
`WAIT_SECONDS` 300, `POLLS` (0.5, 1, 2), `PROGRESS_SECONDS` 15, `TAIL_LINES` 20. In `forwards`: `forward`, `unforward`,
`forwards`, `pick_local`, `port_free`, `check_port`, `control_args`, `forward_spec`, `read_state`, `write_state`,
`format_forward`, `SEARCH` 100. In `jobs`: `start(..., files=None)` and `start_script(..., files=None)` write extra
files into the job folder; `_run` became the public `run_script` (services uses it).

**Decisions.**
- A service is a job with a `port` file in its folder (written by `start_script` before the runner starts); `services`
  lists exactly those. No separate registry on the VM.
- The ready probe is `python3 -c` with `socket.create_connection(('127.0.0.1', P), 2)` (TCP connect, no HTTP), in the
  same ssh call as the job's status lines, so each poll is one call. The port answering wins over the job state: a
  command that forks a daemon and exits still counts as ready.
- `serve` prints `waiting for port ...` on stderr every 15 s. A timeout raises (exit 2) and leaves the job running.
- Idempotent start: when `mkdir` of the job folder fails, the snippet waits up to 2 s for `pid`, then succeeds when
  `cmd` is byte-identical (`printf | cmp -s`), there is no `exit` and the runner pid is alive. A finished job with the
  same id is still refused. So `serve` of a running service only waits for its port (1.0 s live).
- The forward record is `socket_dir/<hash>.forwards.json`, beside the known_hosts file rather than the socket: the
  socket may fall back to `/tmp/schu-colab-UID`, and `socket_dir` is what conftest points into `tmp_path`. ssh cannot
  list a master's forwards, so the record is the source; `forwards()` drops it when `ssh -O check` fails, `connect`
  drops it when opening a new master, `close`/`end_master` (so `stop`) drop it.
- Forwarding a VM port that is already forwarded returns its local port (no second ssh call); asking for a different
  `--local` then is an error naming `--cancel`. An explicit `--local` that is taken here is an error, not moved.

**Real check (colab 0.8.0, CPU Standard `sc6`; no other session existed, so `ltx` was not there to touch).** `new sc6
--gpu CPU` 9.5 s. `serve sc6 --port 8765 -- python3 -m http.server 8765` ready in 5.4 s (master opening included),
`forward sc6 8765` 0.2 s gave local 8765; `curl http://127.0.0.1:8765/` HTTP 200 in 0.23 s; `services` showed `svc-8765
port 8765 running answers forwarded to 127.0.0.1:8765`. Serving it again: 1.0 s, no second job. A command that exits
(`sys.exit("boom")`) failed with exit 2 and its log lines `starting`, `boom`. `--wait 3` on `sleep 60` timed out (exit
2), job left running. With a local `http.server` holding 8768 here, `forward sc6 8768` picked 8769 and curl got 200.
`forward sc6 8765 --cancel`: curl then exit 7 (connection refused), 8765 no longer listening. `stop sc6` 6.9 s: `list`
showed no sessions, no `ControlMaster=yes` process, no local listener on 8765-8769, no `.forwards.json` left.

**Gaps.** The master's `ControlPersist` (20 min) counts only open channels: a forward with no connection for 20 min
and no ssh calls ends with the master (a browser left idle on ComfyUI will lose it; `forward` again reconnects). A
forward made by one schu-colab process is recorded but a master opened elsewhere (plain `ssh -O`) is not seen. The probe
needs `python3` on the VM. Service folders stay until the VM goes (no `job rm`).

**Test.** `timeout 300 .venv/bin/python -m pytest -q` (150 passed in 5.3 s; 11 in `tests/test_services.py`, 3 of them
run the snippets with a local `bash` against a local socket; 9 in `tests/test_forwards.py`; 1 new in
`tests/test_jobs.py`).

## Step 7 — setup recipes and presets

**Built.** `schu-colab setup NAME [RECIPE.yaml ...] [--preset comfyui|gpu-webgl]... [--nodes OWNER/REPO[@REF],...]
[--only SECTION]... [--force]` and `Session.setup(recipes, only=(), force=False, out=None) -> SetupReport`. A recipe
(`apt`, `pip`, `git` `{url, dest, ref, requirements}`, `hf` `{repo, file, dest}`, `run`) becomes one bash script run as
the Step 5 job `setup-<names>`; the local side follows its log, prints the `###` lines live and ends with a timing table.

**Files.** New: `src/schu_colab/{recipes,presets,setupscript,machine_setup}.py`, `recipes/example.yaml`,
`tests/test_setup.py` (24 tests). Changed: `src/schu_colab/{jobs,ssh,cli,__init__}.py`, `pyproject.toml`,
`tests/test_cli.py`, `README.md`, `CLAUDE.md`, `tasklist.md`.

**Interfaces.** `schu_colab.Recipe(name, apt, pip, git, hf, run)`, `GitItem(url, dest, ref, requirements)`,
`HfItem(repo, file, dest)`, `load_recipe(path)`, `parse_recipe(data, name, source)`, `preset(name, nodes=())`,
`SetupReport(session, job, recipes, items, seconds, wall_seconds, exit_code, tail)` with `ok`, `as_dict()`;
`Session.setup`. In `recipes`: `SECTIONS`, `item_key`, `describe`. In `setupscript`: `setup_script(recipes, only, force,
markers, hf_dir, hf_api)`, `merged_items`, `parse_timings -> (list[ItemTime], total)`, `stamp_lines`, `GATE`, `MARKERS`
(`/content/.schu-colab/setup`), `HF_DIR` (`/content/hf`), `TORCH_LINES`. In `machine_setup`: `setup`, `gather`, `job_id`,
`format_report`. In `jobs`: `remove_script`, `remove` (deletes an ended job's folder so its id can be used again). In
`cli`: a parser default `positional_tail` lets list positionals follow options (`setup NAME --preset comfyui x.yaml`).

**Decisions.**
- **PyYAML is the one runtime dependency** (`PyYAML>=5.1`; CLAUDE.md's fixed decision now says so). The format is
  YAML as the step asked; a stdlib subset parser would be more code than the rest of the format, and TOML needs 3.11.
  Colab has PyYAML, but it is needed only here (the recipe is parsed locally). JSON recipes load too (YAML superset).
- Order on the VM: `hf` tool check (`pip install -U huggingface_hub[hf_xet]` only when `hf` or `hf_xet` is missing),
  then the downloads in a background subshell, `apt` (one `apt-get update` + install of all pending packages), `pip`
  (one install), `git` items in order, wait for the downloads, then `run` lines (each `bash -c`; `blocked` once anything
  failed). Independent sections keep going after a failure; the script exits 1 with `SETUP FAILED`.
- Markers: one per item (`<section>-<16 hex of sha256(section, fields)>`), written only on success. `git` and `hf`
  items also need their `.git` / linked file to exist, so a deleted file is fetched again. `apt`/`pip` packages are one
  item each but installed in one call.
- `hf`: the file goes to `/content/hf/<repo>/<file>` (as vidgen), `dest` is a folder that gets a symlink. Gating is
  checked on the VM in the item (`python3 -c GATE https://huggingface.co/api/models/<repo>`): anything but
  `"gated": false` fails the item. Downloads run with `env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN
  HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_XET_HIGH_PERFORMANCE=1 hf download`.
- `git` into a folder that already holds files (found live: the `hf` link into `ComfyUI/models/vae/` was made before
  the ComfyUI clone, and `git clone` refused, exit 128): clone `--no-checkout` beside it, move `.git` in, `reset
  --hard`. Untracked files (the links) stay.
- Job id `setup-<names joined by ->` (`setup-<12 hex>` past 64 chars). An ended job of that id is removed first; a
  running one with the same script is followed (Step 5's idempotent start). `--only` takes sections, not items.
- A `run` entry whose first line is `# text` is labelled `run text` in the log (the gpu-webgl preset uses it).
- Presets are Python (`presets.py`), not YAML files, because `comfyui` takes `--nodes`. `comfyui` does not pin
  commits (vidgen's pins were for LTX); pin with `@REF` or a recipe `git` item. `gpu-webgl` writes only the two ICD
  files; `LD_LIBRARY_PATH=/usr/lib64-nvidia` is already set in a Colab SSH shell (checked live), so no env file.
- The two script tests take 1.1 and 2.3 s (4 bash runs with real git and python3). I left them unmarked like
  Step 4's rsync tests: the whole suite is 9.4 s, and marking them slow would drop the only proof of the script.

**Real check (colab 0.8.0, L4 `sc7`, 13:43-13:48 UTC, about 5.5 min of session, ~0.18 units).** `new sc7 --gpu L4`
99 s, try 1. Runs of `setup sc7 --preset comfyui --preset gpu-webgl recipes/example.yaml` (ffmpeg, `huggingface_hub
[hf_xet]`, the 254 MB ungated `Comfy-Org/Qwen-Image` VAE linked into `ComfyUI/models/vae/`):

| run | what happened | VM s | here s |
|---|---|---|---|
| 1 | hf tool 0 s; apt ffmpeg 49 s (from +0) beside hf VAE 5 s (from +0); pip 2 s; git ComfyUI FAILED (folder not empty, fixed above); 2 run lines blocked | 51 | 59.4 |
| 2 (fix) | 3 skipped; git ComfyUI + requirements 40 s; gpu-webgl 0 s (wrote both ICD files for NVIDIA L4); `ls` 0 s | 40 | 44.6 |
| 3 `--nodes city96/ComfyUI-GGUF` | 6 skipped; git ComfyUI-GGUF + requirements 3 s | 3 | 7.3 |
| 4 same again | all 8 skipped (hf tool check runs, 0 s) | 0 | 4.5 |

torch stayed `2.14.1+cu130` (cuda True). `serve sc7 --port 8188 --cwd /content/ComfyUI -- python main.py --listen
127.0.0.1 --port 8188 --disable-auto-launch` answered after 27.4 s; `/system_stats` gave comfyui_version 0.46.0;
`/object_info` listed 1094 nodes including `UnetLoaderGGUF`, and `VAELoader` offered `qwen_image_vae.safetensors`. A
recipe with `black-forest-labs/FLUX.1-dev` failed its item in 0 s: `black-forest-labs/FLUX.1-dev is gated ('auto') on
Hugging Face; schu-colab downloads only ungated files and never uses a token`. `stop sc7` 5.7 s; `list` then showed no
sessions.

**Gaps.** No single clean run from an empty VM in one go (run 1 failed at git; runs 1+2 together cover every item).
`--only` cannot pick one item. Markers live on the VM only; a new VM starts empty. A `run` line has no check path, so its
marker alone decides (gpu-webgl on a CPU VM is marked done after "nothing to do"). The hf downloads run one after
another inside their background subshell (xet parallelises each file). `setup` follows the log with one ssh call per
second. A setup interrupted here goes on on the VM; the same command again follows it.

**Test.** `timeout 300 .venv/bin/python -m pytest -q` (174 passed in 9.4 s; 24 in `tests/test_setup.py`: parsing and
11 mistake cases, YAML/JSON loading, keys and labels, presets, merging, the script run 4 times by a local bash with fake
`apt-get`/`pip`/`hf`, a real local `git` repo and `file://` API answers, a gated and a missing repo, a clone into a
non-empty folder, `remove_script`, timing-line parsing, `setup` and the CLI with faked jobs).

## Step 8 — cost ledger

**Built.** `src/schu_colab/ledger.py`: the local ledger `~/.local/share/schu-colab/ledger.jsonl`
(`$XDG_DATA_HOME` if set), one JSON line per event. `src/schu_colab/costs.py`: `schu-colab cost [NAME]
[--since DATE]` and `schu_colab.cost(name=None, since=None) -> CostReport`. `list` and `status` now show
hours and units so far. Nothing stops a session; the ledger only records and reports.

**Files.** `src/schu_colab/{ledger,costs}.py` (new), `src/schu_colab/{sessions,ssh,jobs,cli,__init__}.py`,
`tests/test_cost.py` (new, 18 tests), `tests/{conftest,test_cli,test_ssh}.py`, `README.md`, `tasklist.md`,
`HANDOFF.md`.

**Interfaces.**
- Events (all with `name`, `time` ISO 8601 UTC): `new` (`hardware`, `shape`, `endpoint`; written by
  `new_session` only when it created the session, not on `--reuse`), `stop` (by `stop_session` after Colab no
  longer lists it), `seen` (`endpoint` when known; by `list_sessions` for every listed session, so `list`,
  `status`, `new`, `stop` and the SSH pre-check, and by `Session.run` after any call that did not fail with 255;
  at most one per session per 60 s, `SEEN_EVERY`), `job` (`id`, `seconds`, `started`; by `jobs.status`/`jobs.jobs`
  for every `done` job not already in the ledger, so `job status/list/wait/kill` and `setup` record it).
- `ledger`: `LEDGER`, `append(event, path=None)`, `read`, `recent(path, size)` (the last 1 MB, `RECENT_BYTES`),
  `record_new/stop/seen/jobs`, `runs(events) -> list[Run]`, `Run(name, hardware, shape, endpoint, start, stop,
  last_seen, jobs)` with `same_vm(endpoint)`, `stamp`, `parse_time`, `utc_now`.
- `costs`: `CostReport(sessions, total_hours, total_units, approximate, usage, since, notes)` with `as_dict()`;
  `SessionCost(name, hardware, shape, state, start, end, hours, units_per_hour, units, approximate, jobs)`;
  `JobCost(id, seconds)`; `Usage(balance, rate_per_hour, active)`; `build_report(events, listed, now, name, since,
  usage, notes)` (pure), `cost`, `hours_so_far`, `match_listed`, `parse_usage`, `account_usage`, `rate`,
  `format_report`; states `STOPPED`, `RUNNING`, `ENDED_BY_COLAB`, `UNKNOWN_START`.
- `sessions.check_name` (was `_check_name`) and `sessions.with_hours(listed)`; `list`/`status` JSON sessions gain
  `hours` and `units` (None for a session schu-colab did not create).
- Top-level exports: `cost`, `CostReport`, `SessionCost`, `JobCost`, `Usage`. The module is `costs` because
  `schu_colab.cost` is the function.

**Decisions.**
- **colab 0.8.0 has `colab usage`** ("Show account compute-unit usage rate and balance"): it prints `Current
  balance: 1768.30 compute units`, `Usage rate: 0.00/hr`, `Active assignments: 0`. `cost` shows all three (one
  call, about 2 s); a failure becomes a note, not an error. The rate is the account total, not per session, so
  the per-session rate stays the Step 2 table (`COST_PER_HOUR`). `list` does not call `colab usage` (one more
  network call each time). No other subcommand (`status`, `log`) gives rates. No web pages were read.
- Writes: `os.open(O_WRONLY|O_APPEND|O_CREAT)`, `flock(LOCK_EX)`, one `os.write` of the whole line. An
  unwritable ledger prints a warning on stderr and the command goes on (its work is already done).
- Runs: a `new` opens a run of that name; its `stop` closes it; `seen`/`job` events attach to the open run. A
  `seen` on another endpoint (same name, another VM) does not count. A listed session is "running" only when its
  name's latest run is open and the endpoint matches; otherwise it is "unknown start" (no hours, not in the
  total). An open run that Colab no longer lists is "ended by Colab (time unknown)", counted to its last
  `seen`/`job` (or 0 h when never seen). A new `new` of the same name leaves the old open run in that state.
- `--since` clips each run's start to DATE and drops runs that ended before it; jobs are those seen after it.
  Unknown-start sessions are always shown. A DATE without a zone is local time.
- The seen throttle and the job dedupe read only the ledger's last 1 MB (a few weeks of use), so `list` and
  `run` stay cheap; a job seen again after that would get a second line.

**Gaps.** A session stopped with plain `colab stop` counts as "ended by Colab (time unknown)". Hours to a last
`seen` undercount by up to a minute plus the time nobody looked. No measured rates beyond L4 and CPU Standard
yet; `colab usage`'s rate with one session running could measure them (not done: no real session in this step).
The ledger is never trimmed.

**Real check (read-only).** `colab usage` printed the 3 lines above. `schu-colab cost` (3.8 s, no sessions)
printed "no sessions in the ledger", total 0.00 h, and the balance 1768.30 units; `list` printed "no sessions".

**Test.** `timeout 300 .venv/bin/python -m pytest -q` (192 passed in 13.5 s; 18 in `tests/test_cost.py`: appends,
2 processes appending 300 lines of 0.5 KB each at once (0.6 s, all 600 lines whole and in order per writer;
left unmarked as the only proof), the seen throttle, job dedupe, stopped/running/ended-by-Colab/unknown-start
hours, another VM under the same name, a name reused after stop, `--since` and NAME, `colab usage` parsing, the
ledger lines from `new`/`list`/`stop`, the `cost` command text and JSON, the API without usage, and jobs; plus a
`seen` check in `tests/test_ssh.py`).

## Step 9 — AGENTS.md, guide, end-to-end run

**Built.** `AGENTS.md`, a one-page guide for agents in other projects (what it is, install, `doctor`,
rules, recipes (a) CPU High-RAM script, (b) L4 + ComfyUI served and forwarded, (c) push / detached job /
follow / pull, (d) stop and cost, the Python API in 11 lines, `--json`). `schu-colab guide` prints the
shipped copy `src/schu_colab/data/AGENTS.md` (package data). README points to AGENTS.md at the top and
stays the full reference.

**Files.** New: `AGENTS.md`, `src/schu_colab/data/AGENTS.md`, `src/schu_colab/guide.py`,
`tests/test_guide.py` (4 tests). Changed: `src/schu_colab/{cli,doctor,sessions}.py`, `pyproject.toml`
(package-data), `tests/{test_cli,test_doctor,test_cost,test_sessions}.py`, `README.md`, `CLAUDE.md`,
`tasklist.md`.

**Interfaces.** `schu-colab guide` (`--json`: `{"command": "guide", "ok", "text"}`);
`schu_colab.guide.guide_text()`. No API change.

**Decisions.**
- **Test markers: the rule changed, no `slow` marker.** The whole suite is 11-21 s; the tests over
  0.4 s (setup script 3.2 s and 1.0 s, job start+kill 0.7 s, rsync 0.45 s, two-process append) run real
  local bash/git/rsync and are the only proof of the VM-side scripts. CLAUDE.md now says: everything runs
  by default while the run stays under about 60 s; add a `slow` marker and its conftest deselection only
  past that.
- `tests/test_guide.py` checks the root and shipped copies are equal, `guide` prints it (text and JSON),
  README names it, and every `schu-colab ...` line in a bash block of AGENTS.md parses.
- CLAUDE.md: a Docs rule to edit the shipped AGENTS.md and copy it to the root.

**Fixes found by following AGENTS.md literally.**
- `doctor` counted Colab's `[colab] No active sessions found on server.` notice as a session ("1 session
  listed" with none). It now skips the `[colab]` line as `parse_sessions` does (new test).
- No L4 capacity: `new e2e --gpu L4` failed after 4 tries (HTTP 503) in 16 min 50 s (each try about
  3.3 min before the 503, plus 30+60+120 s pauses). AGENTS.md now says so and names the CPU fallback.
- On a CPU session ComfyUI needs `--cpu` (recipe (b) is for an L4); AGENTS.md says so.
- CPU High-RAM rate: `colab usage` with `e2e` the only session read `Usage rate: 0.26/hr`, not the
  approximate 0.12. `COST_PER_HOUR[("CPU", "High-RAM")]` is now 0.26 "measured" (comment updated); the
  rule in AGENTS.md says 0.26. The L4 1.94 stays as it was (not measured here: no L4).

**Real run (colab 0.8.0, 2026-11-25 UTC; fallback `e2e` CPU High-RAM, 54.7 GB RAM; about 3.0 min of
session, ~0.01 units).**

| step | command | seconds |
|---|---|---|
| doctor | `doctor` | 3.9 |
| new L4 | `new e2e --gpu L4` (failed: 4 x 503, no session made) | 1010 |
| new CPU | `new e2e --gpu CPU --high-mem` (try 1) | 12.6 |
| usage | `colab usage`: 0.26/hr, 1 active | ~2 |
| setup | `setup e2e --preset comfyui --preset gpu-webgl models.yaml` (hf VAE 5 s beside git ComfyUI 39 s; gpu-webgl 0 s, no GPU) | 50.2 (VM 40) |
| serve | `serve e2e --port 8188 --cwd /content/ComfyUI -- python main.py ... --cpu` | 26.9 |
| forward | `forward e2e 8188` | 0.4 |
| curl | `/system_stats` from here: comfyui_version 0.46.0, pytorch 2.14.1+cpu | 0.6 |
| push | `push e2e ./proj /content/proj` | 2.8 |
| job start | `job start e2e --cwd /content/proj --id work -- python3 run.py` | 1.7 |
| logs | `job logs e2e work --follow` (6 steps, 5 s each) | 29.5 |
| wait | `job wait e2e work` (done, exit 0, 30 s) | 0.9 |
| pull | `pull e2e /content/proj/out ./out` (`result.txt` came back) | 3.7 |
| cost | `cost e2e`: 0.04 h, ~0.01 units; jobs 39 s and 30 s | 7.2 |
| stop | `stop e2e` | 12.4 |

After `stop`: `list` "no sessions", `colab sessions` "No active sessions", no `ControlMaster`/`colab ssh`
process, nothing listening on 8188 here, no socket or `.forwards.json` in `~/.cache/schu-colab/ssh/`, and
`colab usage` rate 0.00/hr with 0 active.

**Gaps.** Not checked on a GPU: the L4 rate (1.94 stays from schu-video-generator), gpu-webgl writing
its files, ComfyUI on CUDA. The Python API block in AGENTS.md was not run live (its names are checked
against the code only). `~/.cache/schu-colab/ssh/` keeps one `.known_hosts` and `.lock` per session
name ever used (small, harmless).

**Test.** `timeout 300 .venv/bin/python -m pytest -q` (197 passed in 20.7 s; 4 in `tests/test_guide.py`,
1 new in `tests/test_doctor.py`).

## Step 10 — keepalive

**Built.** `schu-colab keepalive NAME [--every 7m] [--hours 8]` starts a detached local process
(`python -m schu_colab keepalive NAME --foreground ...`) that keeps the session's kernel active;
`--status`, `--stop` and `--foreground` (the loop in this terminal). Each round, on a fixed grid from
the start: `colab sessions` (NAME not listed: `gone`, the loop ends); skip when the colab CLI's
history file `~/.config/colab-cli/history/NAME.jsonl` changed within `--every` and after the
keepalive's own last exec + 2 s (`skip-recent`); else one `colab exec -s NAME --timeout 30 -f
<hash>.py` (cut at 60 s here) printing `schu-colab-keepalive A+1` for a random A (`ok rtt=Ns`,
`wrong-answer`, `no-answer: ...`). It ends after `--hours`, when NAME is gone, on SIGTERM (`--stop`,
`stop NAME`) or Ctrl-C, with a `stop ...` log line. `stop NAME` ends the keepalive before anything else
(also when Colab no longer lists NAME). `list` shows `keepalive on`.

**Why.** Ported from schu-video-generator Step 416 (`tools/colab/keepalive.py`): Colab ended two L4
sessions used only over SSH there; Google's `colab` README says sessions stay alive while the kernel is
active, and SSH does not touch the kernel. `colab exec -s NAME` does not create a missing session
(`colab_cli/common.py` `get_session` exits), but the round still checks `colab sessions` first.

**Files.** `src/schu_colab/keepalive.py` (new), `process.py` (`start_detached`), `sessions.py`
(`_colab` is now public `colab_program`; `stop_session` stops the keepalive and returns
`keepalive_stopped`; `with_hours` adds `keepalive`; `format_session` prints it), `cli.py`,
`__init__.py`, `tests/test_keepalive.py` (new, 14 tests), `tests/test_process.py` (1 new),
`tests/test_cli.py`, `tests/conftest.py` (`KEEPALIVE_DIR`, `HISTORY_DIR` into `tmp_path`), README,
AGENTS.md (both copies; recipe (d), old (d) is now (e)), CLAUDE.md.

**Public interfaces.** `start_keepalive(name, every=420, hours=8) -> dict`, `stop_keepalive(name) -> bool`,
`keepalive_status(name) -> KeepaliveStatus`, `KeepaliveStatus`; `sessions.colab_program()`;
`process.start_detached(args, stderr_log) -> pid`. `stop --json` has `keepalive_stopped`; `list --json`
sessions have `keepalive`.

**Decisions and deviations from schu-video-generator.**
- A `schu-colab` command that runs in the background, not a script run by hand in a terminal, so an
  agent can start it and `stop NAME` can end it.
- No lock and no "last call" stamp: schu-colab has no per-session colab lock, and its own SSH calls
  do not touch the kernel, so only the colab CLI history file (other `colab exec`/`repl`) counts as recent.
- The ping is `print(MARK, A + 1)` in a file written next to the state, not a VM script with `--env`.
- `--every` at least 30 s; `--hours` above 0 (no unlimited run). A second `start` with the same
  settings returns the running keepalive; with other settings it is an error.
- `stop` signals only a pid whose `/proc/PID/cmdline` holds `keepalive`, NAME and `--foreground`.

**Known gaps.** No real Colab run in this step (a T4 session of another agent was in use). Whether one
`colab exec` every 7 min really stops Colab from ending an idle L4 is not proven anywhere:
schu-video-generator ran only short rounds (`ok rtt=25.1s`, `ok rtt=13.0s`, and `no-answer` when an
exec hung) and never its 8-hour idle test. The 7 min default is schu-video-generator's choice, not a
measured Colab idle limit. The state and log files in `~/.cache/schu-colab/keepalive/` stay after the
keepalive ends (`--status` reads the last line from them).

**Test.** `timeout 300 .venv/bin/python -m pytest -q` (212 passed in 5.1 s). By hand, outside pytest,
with a fake `colab` script first on PATH and HOME in a scratch folder: `keepalive fake1 --every 30s
--hours 1` started pid N and returned; `list` showed `keepalive on`; the log had `start`, `ok rtt=0.0s`;
`stop fake1 --json` gave `"keepalive_stopped": true` and the log ended `stop (SIGTERM)`; no process left.

**Review fixes (same step).** `keepalive_running` is False for a name schu-colab cannot use (`colab
sessions` lists `[?]` for an assignment missing from the colab CLI's local store; `list`/`status`
crashed on it). `_read_state` validates every field (pid a positive int, settings finite) and gives
None otherwise; parent and child write through per-pid temp files. `stop_keepalive` ignores a process
that ended between check and kill; `stop_session` warns and goes on to `colab stop` when the kill
raises any other `OSError`. `process_is_keepalive` needs NAME right after `keepalive`. `--every`/
`--hours` must be finite. The child gets the settings as `repr` (exact). A round that overruns skips
the missed slots instead of running them back to back. SIGKILL goes to the process group when the
keepalive leads one. `tests/conftest.py` refuses any `python -m schu_colab keepalive ...` child. 23
new tests; `pytest -q` 235 passed in 8.3 s.

## Step 11 — url recipe section

**Built.** A recipe section `url`: items `{url, dest, sha256, extract}`. Each is downloaded on the VM
with `curl -fsSL --retry 5 --retry-delay 5 -C -`, checked with `sha256sum`, unpacked into `dest` and
marked done. The `url` items run in the same background subshell as the `hf` items (after them, one
at a time), beside `apt`/`pip`/`git`; the script waits for that subshell (`wait "$DOWNLOADS"`) before
the `run` lines. `--only url` works through `SECTIONS`; the timing table has one row `url <file name>`
per item.

**Files.** `src/schu_colab/{recipes,setupscript,machine_setup,__init__}.py`, `tests/test_setup_url.py`
(new, 30 tests), `recipes/example.yaml`, `README.md`, `AGENTS.md` and `src/schu_colab/data/AGENTS.md`,
`tasklist.md`.

**Interfaces.** `schu_colab.UrlItem(url, dest, sha256, extract)` (all four required) and
`Recipe.url`. In `recipes`: `SECTIONS` is `("apt", "pip", "git", "hf", "url", "run")`, `URL_KEYS`,
`EXTRACTS`, `TAR_SUFFIXES`, `url_name(url)` (the percent-decoded last path segment),
`default_extract(name)`; `item_key`/`describe` take a `UrlItem` (`url data.tar.gz`). In `setupscript`:
`url_check(item)` (the path that must exist for a skip). `setup_script` has no new parameter.

**Rules, checked by `parse_recipe`.** `url` starts with `https://`, has no white space and ends in a
file name; `dest` starts with `/` and has no `..`; `sha256` is required, 64 hex characters (upper case
accepted, stored lower case); `extract` is `tar|zip|gz|none`, by default `tar` for `.tar`, `.tar.gz`,
`.tgz`, `.tar.bz2`, `.tar.xz`, `.tar.zst`, `zip` for `.zip`, `gz` for another `.gz`, else `none`
(case-insensitive). A `UrlItem` built in Python is used as it is (no checks).

**Decisions.**
- **Where the archive lives:** `DEST/.schu-colab-<item_key>.download`, so `extract: none` is a rename
  on the same file system and there is never a second copy in another folder. After a good unpack it
  is deleted (`tar`, `zip`, `gz`) or renamed to `DEST/<name>` (`none`). On a checksum mismatch it is
  deleted, the item prints `sha256 mismatch for NAME: expected X, got Y (download removed)` and fails
  (no marker; the other downloads go on; `run` lines blocked; `SETUP FAILED`, exit 1). When `curl`
  fails, the partial file stays and the next run resumes it (`-C -`; review fix C covers a failed resume). When the unpack fails, the
  verified file stays and the next run hashes it and unpacks it without downloading again.
- zip: first `python3 -m zipfile -e` only; the live check showed it drops the exec bit, so review
  fix A uses `unzip -q -o` when present (see below).
- `tar -xf` detects the compression itself; a zstd tar needs the `zstd` program, which Colab lacks
  (review fix B). `gz` writes `DEST/<name without .gz>` with
  `gunzip -c` and removes a half-written output on failure.
- Skip check: the marker and a non-empty `dest` for `tar`/`zip`; the marker and `DEST/<name>` (or
  `DEST/<name without .gz>`) for `none`/`gz`, so a deleted file is fetched again. `--force` runs the
  item again (download, check, unpack over what is there).
- `curl --retry 5` retries only what curl calls transient (timeouts, HTTP 408/429/5xx), not a 404.
- **Deviation, Step 7 fix:** `git` items now always clone `--no-checkout` beside `dest`, move `.git`
  in and `reset --hard`. The old code checked "folder empty?" and then ran `git clone DEST`; a
  background `hf` link (or now a `url` unpack) could create the folder between the two, and `git
  clone` failed with exit 128. Seen once in 13 runs of `test_script_installs_then_skips_then_forces`
  on a loaded machine; after the fix 12 runs of `tests/test_setup.py tests/test_setup_url.py` passed.
- Tests build `UrlItem` directly with `file://` URLs (the `https://` rule stays in the parser), and
  run the real `curl` through a wrapper first on `PATH` that exits 99 on any `http://`, `https://` or
  `ftp://` argument. `tests/conftest.py` is unchanged: the new code keeps no local state paths, and
  `curl` is started only by the test's `bash`.

**Known gaps.** Live, only the first version ran (below). Not tried on Colab: resume over HTTP, the
fallback download from the start, the zstd message, unzip keeping modes, the stall timeout. The `url` items download one after another after the `hf` items, not in parallel.
`recipes/example.yaml` has only a commented `url` example (no file with a verified hash to fetch).
**Test.** `timeout 300 .venv/bin/python -m pytest -q` (first commit: 265 passed in 41.2 s; after the
review fixes see the end of this section).

**Live check (main session, `sc-test`, CPU Standard, 0.08 units/h), on the first commit c79b454.**
A recipe with `https://github.com/jqlang/jq/releases/download/jq-1.7.1/jq-1.7.1.tar.gz` (1950645
bytes, sha256 `478c9ca1...580c2`) and `https://github.com/ninja-build/ninja/releases/download/v1.12.1/
ninja-linux.zip` (123084 bytes, sha256 `6f988056...30255`), both hashed locally first:

| run | result | VM s | here s |
|---|---|---|---|
| 1 | both done | 1 | 6.7 |
| 2 | 3 skipped | 0 | 1.7 |
| `ninja-mac.zip` with the linux hash | `sha256 mismatch ... expected 6f98..., got 89a287444b5b3e98f88a945afa50ce937b8ffd1dcc59c555ad9b1baf855298c9 (download removed)`, exit 1, `/content/live11/bad` empty, no marker | | |

On the VM `/usr/bin/unzip`, `/usr/bin/curl` and `/usr/bin/sha256sum` exist; `zstd` does not. `ninja`
came out `-rw-r--r--` (python3 zipfile dropped the exec bit), which led to fix A below. The fixes below
were not run live; the main session reruns the check after this round.

**Review fixes (same step).**
- A. zip: `unzip -q -o` when `unzip` is on the VM (keeps the modes stored in the zip; Colab has it),
  else `python3 -m zipfile -e`. Tested: exec bit kept with unzip (asserted only when this machine has
  `unzip`); the fallback under a PATH without `unzip`.
- B. A tar whose first 4 bytes are the zstd magic fails before `tar` when `command -v zstd` fails, with
  a message naming the cure: `apt: [zstd]` and run setup again. I did not make `url` items wait for
  `apt`: they start before it, so the run that installs zstd can still fail here; the message says so,
  and the checked download is kept, so the second run only unpacks. Documented in the `recipes`
  docstring and the README.
- C. A partial file that `curl -C -` cannot resume (exit 33, no byte ranges) or that resumes to the
  wrong hash is deleted and downloaded once more from the start, with the log line `the partial
  download did not resume to the right file; downloading from the start`. With `--force` the partial
  file is deleted first. Tests: a wrong prefix over `file://`, a curl stand-in that exits 33 on `-C`,
  and `--force` (no `-C` call).
- D. A failed `git` clone removes its `$(dirname dest)/.clone.XXXXXX` and `rmdir`s `dest` (only an
  empty one), keeping git's exit code. Test: a missing local repo under `custom_nodes/` leaves it empty.
- E. `have` in the script: a check path that is a folder must also be non-empty. That covers the `url`
  `tar`/`zip` check (`dest`); `git` (`dest/.git`) and `hf` (a file) are not changed by it. `url_check`'s
  docstring says exactly that.
- F. A URL whose text or percent-decoded file name holds a control character (below 32, or 127; NUL
  included) is a parse error. Tests: `%0A`, `%00`, a raw `\x01`.
- G. curl runs as `setupscript.CURL`: `--connect-timeout 30 --speed-limit 1024 --speed-time 120` (a
  transfer under 1 KiB/s for 2 min is a timeout, which `--retry 5` retries). The values are the ones the
  reviewer proposed; 120 s leaves room for a slow mirror's first bytes.
- H. The test wrapper runs the real curl as `curl -q ...` (no `~/.curlrc`; the shipped script is
  unchanged), matches schemes case-insensitively and refuses every `scheme://` argument except
  `file://`. It does not catch a bare host name without a scheme; the script never passes one.
- I. New tests: a `none` and a `gz` item run again after their file is deleted; a `tar` item runs again
  when `dest` is emptied; the checked download is reused after a failed unpack (the zstd case: the
  second run makes no curl call).
- `tests/test_setup_url.py` now has 37 tests. The script tests take 0.5-3.3 s each on this loaded machine
  (load average about 5); the first one runs the script three times.
- Test after the fixes: `timeout 300 .venv/bin/python -m pytest -q`: 272 passed in 28.9 s (load average 3.8).

## Step 12 — dataset repos in hf

**Built.** `hf` items take `type: model|dataset` (default `model`) and `file` is optional: without it
the whole repo is downloaded (`hf download REPO --local-dir DIR`). A dataset is gate-checked against
`https://huggingface.co/api/datasets/<repo>` (anything but `"gated": false` fails the item, as for
models), downloaded with `--repo-type dataset` and stored in `/content/hf/datasets/<repo>/`; models
stay in `/content/hf/<repo>/`. The download environment is unchanged (no token). Part 0 (its own
commit): the `url` resume fallback keeps the partial file unless curl says the server cannot resume.

**Files.** `src/schu_colab/{recipes,setupscript,machine_setup}.py`, `tests/test_setup.py`,
`tests/test_setup_url.py`, `recipes/example.yaml`, `README.md`, `AGENTS.md` and
`src/schu_colab/data/AGENTS.md`, `tasklist.md`.

**Interfaces.** `HfItem(repo, file=None, dest=None, type="model")` (`file` was required; `type` is
new, last, so positional calls keep working). `recipes.HF_TYPES = ("model", "dataset")`; `HF_KEYS`
has `file` optional and `type`. In `setupscript`: `HF_API` is now the API root
`https://huggingface.co/api` (it was `.../api/models`); the gate URL is `HF_API/<type>s/<repo>`, so
the `hf_api` argument of `setup_script` is a root too. New `hf_repo_dir(item, hf_dir)`; `hf_path`
returns the repo folder for a whole repo; `hf_check` names the link after the repo for a whole repo.
`describe`: `hf o/m/f` (model file, unchanged), `hf o/m` (whole model), `hf dataset o/d/f`,
`hf dataset o/d`. `as_dict` carries `type`.

**Decisions.**
- **Whole-repo `dest`: a folder that gets a link named like the repo** (the part after `/`):
  `{repo: o/d, type: dataset, dest: /content/data/}` gives `/content/data/d -> /content/hf/datasets/o/d`.
  Why: the existing `hf` rule is "`dest` is a folder that gets one link", and the `url` section's `dest`
  is a folder too (things land inside it). "dest is the link itself" would make the same key mean a
  folder for a file and a path for a repo, and an existing non-empty `dest` (like
  `ComfyUI/models/checkpoints/`) would get the link inside it anyway (`ln` into a directory). Two
  repos with the same name part in one `dest` share one link (the later wins), as two files of one
  basename do today.
- **Marker keys:** `item_key` leaves `type` out of an `hf` item of type `model`, so an item without
  `type` and with `file` hashes exactly the fields it hashed at `e31e204`. The test
  `test_marker_keys_of_items_without_a_type_are_the_ones_of_e31e204` pins literal keys computed
  with the code at `e31e204` before the change: `hf-130f209fd01d7a1b` (the example VAE with dest),
  `hf-9b41cc8c52ae398e` (`o/m`, `f.bin`, no dest), and one item each of `apt`, `pip`, `git`, `url`,
  `run`. A dataset key includes `type`, so a dataset and a model of the same repo/file differ; the
  labels differ by the word `dataset`.
- `datasets` as a model repo's owner is a parse error (with the hint `type: dataset`): a model
  `datasets/x` would land in `/content/hf/datasets/x/`, the dataset folder space. Hugging Face has
  no user `datasets` (that path is the dataset listing), so no real model is refused.
- Whole-repo skip: the marker plus `have` on the check path (the link in `dest`, or the repo folder
  without `dest`), which since Step 11 needs a folder not empty; no second check. After the
  download, a whole-repo item fails unless the folder holds something besides `.cache`.
- Whole-repo items download before single files in the background subshell (stable sort): with a
  file item of the same repo first, an emptied repo folder was refilled by that one file and the
  whole-repo item was then skipped (found by the new script test).
- `file: null` is a parse error (`must be a non-empty string`), not a whole repo; leave `file` out.
- **Part 0:** `_url_body`'s resume: curl exit 33 or 36 (the server cannot resume) deletes the partial
  file and downloads from the start (`the server cannot resume the partial download (curl exit N)`);
  a wrong hash after a resume that succeeded does the same (`did not resume to the right file`); any
  other exit fails the item with `the download stopped (curl exit N); the partial file is kept and the
  next run resumes it`. The test curl stand-in takes `CURL_RESUME_EXIT=N` (was `CURL_NO_RESUME`);
  new test with 7: item failed, partial kept, no download from the start, the next run finishes it.
  The README and the `setupscript` docstring now say that `unzip` exits non-zero on warnings (an
  absolute member path it strips) and the item then fails.

**Live check (`sc-test`, CPU Standard, 0.08 units/h, colab session managed by the main session,
`hf` 1.33.0 on the VM), 22:06 UTC.** Repos checked first on the API (all `"gated": false`):
`cornell-movie-review-data/rotten_tomatoes` (dataset, file `validation.parquet`, 90001 bytes),
`lhoestq/demo1` (dataset, whole, 4 files, 5695 bytes), `sshleifer/tiny-gpt2` (model, whole, 9 files,
4734064 bytes), `hf-internal-testing/tiny-random-bert` (model, file `model.safetensors`, 520212
bytes). `/content/hf` held 5.4 MB afterwards.

| run | result | VM s | here s |
|---|---|---|---|
| 1 | 4 items done (whole repos first: demo1 2 s, tiny-gpt2 1 s, then the two files 1 s each) | 5 | 7.2 |
| 2 | 4 skipped | 0 | 2.1 |
| 3, after `rm -rf /content/hf/sshleifer/tiny-gpt2` and `rm -rf .../lhoestq/demo1/*` | tiny-gpt2 done again; demo1 skipped (the `*` left `.cache` and `.gitattributes`) | 1 | 3.0 |
| 4 `--force` | 5 done (demo1 complete again) | 3 | 4.3 |

On the VM: `/content/live12/data/demo1 -> /content/hf/datasets/lhoestq/demo1`,
`/content/live12/data/validation.parquet -> /content/hf/datasets/cornell-movie-review-data/rotten_tomatoes/validation.parquet`
(pyarrow read 1066 rows), `/content/live12/models/tiny-gpt2 -> /content/hf/sshleifer/tiny-gpt2`,
`/content/live12/models/bert/model.safetensors -> /content/hf/hf-internal-testing/tiny-random-bert/model.safetensors`.
`hf download` keeps a `.cache/` folder inside every local dir. The files are left on `sc-test`.

**Known gaps.** A whole repo counts as present while its folder is not empty, so deleting some of its
files (or `rm -rf DIR/*`, which leaves `.cache` and dot files) does not make the next run fetch it;
delete the folder or use `--force` (README says so). Gated repos and tokens stay out of scope. Spaces
are not a type. Part 0 was not run live (no outage to provoke on Colab).

**Test.** `timeout 300 .venv/bin/python -m pytest -q`: 284 passed in 21.1 s and 30.2 s on two runs (load-dependent; `tests/test_setup.py`
35 tests, 4.0 s alone). New: parsing of types and whole repos and 4 more mistake cases, the pinned
keys, the generated lines for the four cases, a real-bash run with the fake `hf` (now parsing
`--local-dir`/`--repo-type`, writing whole repos and a `.cache` folder) and `file://` model and dataset
API folders: a dataset file, a whole dataset repo and a whole model repo, then all skipped with no
`hf` call, then re-run after both folders are emptied; a gated dataset and a dataset only on the
models API both fail.

**Review fixes (Step 13 Part 0, own commit).**
- A. The `hf` link is made with `ln -sfnT` (file and whole-repo items). With `ln -sfn`, a real folder
  at the link path (a repo `o/vae` with `dest: /content/ComfyUI/models`, where ComfyUI has a real
  `models/vae/`) got the link nested inside it (`models/vae/vae`), the item was marked done and later
  runs skipped it. Now the item fails with `cannot link DEST/NAME: a real folder of that name is in
  the way; move or delete it, or give the item another dest`, writes no marker and nests nothing; an
  old link is still replaced. `mkdir -p dest` is its own line (`|| return`). A VM that already holds
  a marker from a nested link keeps skipping that item until `--force` (which now fails it with the
  message). Test: a real-bash run with a real folder in the way, then a stale link replaced.
- B. `setupscript.check_hf_links(items, hf_dir)` (called first in `setup_script`) raises
  `SchuColabError` (`next: schu-colab setup --help`) when two `hf` items of the merged recipes would
  make the same link with different targets: a dataset and a model `o/d`, whole repos `a/x` and
  `b/x`, two files of one basename, in one `dest`. The same item written with and without a trailing
  `/` on `dest` is not an error (same link, same target). Only the sections being applied are
  checked (`--only apt` does not refuse). The Step 12 decision "the later wins" no longer holds.
- C. A resume that fails with a curl exit other than 33/36 prints `the partial file <path> is kept
  and the next run resumes it; delete it or run setup with --force to start over`.
- D. A repo written `datasets/OWNER/NAME` fails with `is not OWNER/NAME; for a dataset write type:
  dataset and repo: OWNER/NAME`.
- Test: `timeout 300 .venv/bin/python -m pytest -q`: 290 passed in 15.5 s.
- Live (`sc-test`, CPU Standard, 22:16 UTC, run after this commit with the Step 13 code not yet
  committed; the hf code was the same): a recipe `{repo: lhoestq/demo1, type: dataset, dest:
  /content/live13/data}` with a real folder `/content/live13/data/demo1` (holding `mine.txt`) made
  first by `schu-colab run`. Run 1: item FAILED in 1 s, log `ln: /content/live13/data/demo1: cannot
  overwrite directory` and the new message, exit 1; the folder still held only `mine.txt`; no
  marker `hf-79bbee1ef9581577`. After `rm -rf` of the folder, run 2: done in 1 s, `demo1 ->
  /content/hf/datasets/lhoestq/demo1` (README.md, data, .gitattributes, .cache). Run 3: skipped,
  VM 0 s, 1.7 s here. So GNU `ln -T` works on the Colab image. B, C and D were not run live.

## Step 13 — presets command

**Built.** `schu-colab presets [PRESET] [--json]` lists the shipped presets: name, description, the
`setup` options each takes, the items it installs, and the `setup` line that uses it. It takes no
session, starts no process and makes no Colab or network call. Recipes get an optional top-level
`description:`.

**Files.** New: `src/schu_colab/presets_command.py`, `tests/test_presets.py` (8 tests). Changed:
`src/schu_colab/{recipes,presets,machine_setup,cli}.py`, `tests/test_cli.py`, `tests/test_setup.py`,
`recipes/example.yaml`, `README.md`, `AGENTS.md` and `src/schu_colab/data/AGENTS.md`, `tasklist.md`.

**Interfaces.** `Recipe.description: str = ""` (last field, `compare=False` like `source`;
`as_dict()` carries it). In `recipes`: `RECIPE_KEYS = ("description", *SECTIONS)`; `description` in
YAML must be a non-empty string (`description must be a non-empty string, not ...`), stored
stripped. In `presets`: `Option(flag, value, description)` with `as_dict()`, `NODES` (the `--nodes`
option), `OPTIONS: dict[str, tuple[Option, ...]]` (every preset and its options; `PRESETS` is now
`tuple(OPTIONS)`), `taking(option) -> list[str]`, `nodes_error()`, `COMFYUI_DESCRIPTION`,
`GPU_WEBGL_DESCRIPTION`. `preset("nope")` now has `next: schu-colab presets` (was `schu-colab setup
--help`). In `presets_command`: `describe_preset(name)`, `list_presets(name=None)`, `format_presets`,
`add_parser`. JSON: `{"command": "presets", "ok": true, "presets": [{"name", "description",
"options": [{"flag", "value", "description"}], "items": [{"section", "label"}]}]}`.

**Decisions.**
- **A separate module `presets_command.py`**, not `add_parser` in `presets.py`: `presets.py` holds
  the preset recipes that `setup`, the Python API (`schu_colab.preset`) and the listing all use; the
  command adds argparse, the listing and the text renderer, which `presets.py` does not need.
- **Items come from `setupscript.merged_items([preset(name)])`**, the same labels `setup` logs. The
  listing shows each preset without options, so `comfyui` lists `git ComfyUI` only; the nodes are
  described by its `--nodes` option.
- **Options live in `presets.OPTIONS`** next to the presets. `preset()`'s "`--nodes` goes with" check,
  `machine_setup.gather`'s check (it had its own hard-coded `"comfyui"`), the `setup --nodes` flag,
  metavar, help and usage line, and the listing all read `NODES`/`OPTIONS`. `preset()` still picks the
  builder by name (`comfyui(nodes)` or `gpu_webgl()`).
- **`setup` shows the description nowhere**: its output is the VM log lines and the timing table;
  the description is for choosing a preset, which `presets` shows. It is in `Recipe.as_dict()`.
- `description` does not enter `item_key` (`item_key` hashes items, not recipes); a test checks that
  a recipe with and without a description has the same item keys and the pinned key
  `hf-9b41cc8c52ae398e`. The Step 12 pinned-key test is unchanged.
- The result dict also has `"command": "presets"`, as every other command's has.
- An unknown name in `presets NAME` uses `presets.preset`'s own error (one message for both commands).

**Real output** of `schu-colab presets` and `schu-colab presets comfyui --json` is in the Step 13
report; neither touches Colab.

**Known gaps.** `presets comfyui --nodes ...` is not accepted (the listing shows the preset without
options). No new presets; presets stay Python.

**Test.** `timeout 300 .venv/bin/python -m pytest -q`: 301 passed (four runs: 18.9 s with one
failure in the untouched `tests/test_keepalive.py::test_stop_ends_the_keepalive_when_colab_no_longer_lists_the_session`,
then 15.9 s, 8.1 s and 14.8 s (after the docs) all green; that test passed 5 of 5 alone and the keepalive, sessions and setup
files 3 of 3 together). New: `tests/test_presets.py` (listing in text and JSON, one preset, an
unknown name in text and JSON, the changed `next:`, `--nodes` against `OPTIONS`, `setup --help`
naming `presets`, every preset has a description and is listed); in `tests/test_setup.py` the
`description` parse, its two error cases and the item keys; `tests/test_cli.py` lists `presets`.

**Review fixes (Step 14 Part 0, own commit).**
- F1. One registry: `presets.REGISTRY: dict[str, Preset]`, `Preset(build, options=())`. `PRESETS =
  tuple(REGISTRY)`; `preset()`, `taking()`, the listing and `setup`'s checks all read it. `OPTIONS` is
  gone (use `REGISTRY[name].options`). New `presets.registered(name) -> Preset` gives the entry or the
  "no preset" error. `preset()` calls `build(nodes)` when the preset takes `NODES`, else `build()`, so
  no name is special-cased. The listing test asserts `preset(name).name == name` for every preset.
- F2. `setup --preset` has no argparse `choices` any more (metavar `P`, the help names the presets).
  `gather` checks every name with `registered` first, and `_run_setup` calls `gather` before it makes
  the `Session`, so `setup s --preset nope` (also with `--nodes`) prints `error: no preset 'nope'
  (presets: ...)` / `next: schu-colab presets` (and the same under `--json`, exit 2) without a session
  object or any process. CLI test with `schu_colab.ssh.Session` replaced by a function that fails.
- F3. `check_hf_links` compares links and targets after `setupscript._vm_path` (joined to
  `ssh.DEFAULT_CWD` = `/content`, `posixpath.normpath`, a leading `//` made `/`). `item_key` and the
  generated script are unchanged; the pinned-key test is untouched. Tests: `/content//m`,
  `/content/./m`, `m`, `./m/`, `/content/x/../m`, `//content/m` against `/content/m` are refused;
  `a/f.bin`, `./a/f.bin`, `a//f.bin` of one repo in three spellings of one dest are accepted.
- F4. `_hf_body`: before `ln`, `if [ -e L ] && [ ! -L L ]` fails the item with `cannot link L: a real
  file or folder of that name is in the way; move or delete it, or give the item another dest`; then
  `ln -sfnT P L || return`, so any other `ln` failure shows only ln's own message. A broken old link
  is still replaced. Real-bash tests: a hand-copied file at the link path is kept (content and
  not-a-link checked), the item fails, no marker; a fake `ln` that fails with "Permission denied"
  shows that text and not "in the way".
- F6. `presets ""` is the unknown-preset error (`is not None`). README's JSON shape has `"command"`.
- F7. comfyui's description, module docstring, `comfyui()`/`GitItem` docstrings, the `TORCH_LINES`
  comment and README now say the torch, torchvision and torchaudio lines are left out so pip does not
  reinstall them (pip can still change torch if another requirement demands it); gpu-webgl says
  Chromium started with `--use-angle=vulkan` can render WebGL on the GPU.
- F8. `tests/test_keepalive.py`: `_started(child, words)` polls `/proc/PID/cmdline` (10 ms steps, up to
  5 s) until it holds the words; `_sleeper` and the `Popen` in `test_the_name_must_follow_the_keepalive_word`
  use it. `tests/test_keepalive.py` 40 times in a loop (each under `timeout 300`): 0 failures of 40,
  37 passed each time, 0.67-1.47 s per run.
- Known gap: an `hf` link and a `url` item's unpacked files in the same `dest` can still collide
  (`check_hf_links` looks at `hf` items only).
- Test: `timeout 300 .venv/bin/python -m pytest -q`: 311 passed in 26.4 s.

## Step 14 — lazarus preset

**Built.** `schu-colab setup NAME --preset lazarus`: a preset recipe with `apt: [fpc, fpc-source,
lazarus, git-lfs, subversion, zip, unzip]` (in that order), applied by the existing `apt` section
(`apt_install` in `setupscript.HEAD`: `DEBIAN_FRONTEND=noninteractive`, one `apt-get update -qq`, one
`apt-get install -y -qq --no-install-recommends` of every package not done before). No new mechanism.
It takes no options, is in `presets.REGISTRY`, listed by `schu-colab presets`, and combines with
other presets and recipe files in one `setup`.

**Files.** `src/schu_colab/presets.py`, `tests/test_presets.py`, `tests/test_setup.py`, `README.md`,
`src/schu_colab/data/AGENTS.md` and `AGENTS.md`, `tasklist.md`, `HANDOFF.md`.

**Interfaces.** In `presets`: `lazarus() -> Recipe`, `LAZARUS_APT` (the 7 package names),
`LAZARUS_DESCRIPTION`; `REGISTRY["lazarus"] = Preset(lazarus)`; `PRESETS` is now `("comfyui",
"gpu-webgl", "lazarus")`, so the "no preset" error lists three names.

**Decisions.**
- The description names the packages and "Ubuntu's apt packages", no versions (they belong to the
  image and change); versions and numbers are in README as "as of 2026-11-28 on Colab".
- `--no-install-recommends` (the `apt` section's rule) is kept: the live install had every tool working
  with it, `lazbuild` included (it comes with `lazarus-ide`, a dependency of `lazarus`).
- Each package is its own item and marker (as every `apt` entry), so a recipe that also lists `zip`
  shares its marker with the preset (`merged_items` keeps it once).
- Test pinning the marker keys of the other presets at `06bf312` (`git-bcc3d89a76c22a99` ComfyUI,
  `git-fa629967f472f2e0` `city96/ComfyUI-GGUF`, `run-a36925d662300261` gpu-webgl), computed with the code
  before the lazarus preset was added.

**Live check (`sc-test`, CPU Standard, 0.08 units/h, Ubuntu 24.04.5 LTS; the session is managed by the
main session and was neither created nor stopped here), 22:36-22:40 UTC 2026-11-28.**
- Before: `df -k /` used 114124 KiB (111 MiB); `zip` and `unzip` already on the VM, no `fpc`,
  `lazbuild`, `git-lfs`, `svn`.
- Run 1 `setup sc-test --preset lazarus`: `apt fpc fpc-source lazarus git-lfs subversion zip unzip`
  done in 55 s (VM 55 s, 56.8 s here); no prompt, no held package.
- After: `df -k /` used 1602536 KiB (1.53 GiB), so the install used 1488412 KiB (1.42 GiB).
- Versions: `fpc -iV` 3.2.2 (package `fpc 3.2.2+dfsg-32`), `lazbuild --version` 3.0 (`lazarus
  3.0+dfsg1-8build3`; `/usr/bin/lazbuild -> /usr/lib/lazarus/3.0/lazbuild`), `git lfs version`
  git-lfs/3.4.1, `svn --version --quiet` 1.14.3, Zip 3.0, UnZip 6.00.
- `fpc -O2 hello.pas && ./hello` printed `hello from fpc` (0.1 s compile). A two-file console project
  (`hello.lpr` and a minimal `hello.lpi`, pushed to `/content/live14/lazproj`) built with `lazbuild
  hello.lpi`, exit 0, 0.5 s, and `./hello` printed `hello from lazbuild`. No `--ws=nogui` or
  `--lazarusdir` was needed; on first use lazbuild printed `CopySecondaryConfigFile
  /etc/lazarus/environmentoptions.xml -> /root/.lazarus/environmentoptions.xml`.
- Run 2, same command: all 7 skipped, VM 0 s, 1.7 s here. Run 3 `--preset lazarus --preset gpu-webgl`:
  7 skipped, gpu-webgl done in 0 s (no `nvidia-smi`), 1.7 s here.
- Left on `sc-test`: the packages and `/content/live14/`.

**Known gaps.** No LCL (GUI) project was built; whether one needs `--ws=nogui` on a headless VM is not
checked. Not run on a GPU VM or a High-RAM shape. Versions follow whatever Ubuntu image Colab ships.

**Test.** `timeout 300 .venv/bin/python -m pytest -q`: 313 passed in 22.2 s (12.7 s on the run before
the docs). New: `test_lazarus_preset_is_seven_apt_packages_in_order` (recipe, gather alone, `--nodes x`
error and its next command, gather with comfyui+nodes, gpu-webgl and a recipe file, the merged labels,
one apt batch of 7), `test_marker_keys_of_the_other_presets_are_the_ones_of_06bf312`; in
`tests/test_presets.py` the lazarus listing entry in JSON and text, the three-name "no preset" error,
and `--nodes` refused with lazarus.

**Review fixes (after the Step 14 review).**
- R1 `lazarus` now installs recommended packages, as the literal `apt-get -y install fpc fpc-source
  lazarus git-lfs subversion zip unzip` does. New recipe key `apt_recommends: true` (`Recipe.apt_recommends`,
  default false; anything but a bool is an error). Its packages go to a second batch `apt_install_recommends`
  (`apt-get install -y -qq --install-recommends`, explicit so an image that turns recommends off still gets
  them) after the same single `apt-get update` (`apt_update`, once per script); the others keep
  `--no-install-recommends`. Keys: `item_key(section, item, recommends=False)`; a plain package keeps its key
  (pinned tests unchanged); with recommends it hashes `{"package": NAME, "recommends": true}`. A package one
  recipe asks for with recommends and another without is one item with recommends (`merged_items`), and its
  success also writes the plain key, so a later plain setup skips it; a plain marker never counts for one with
  recommends. Labels: `apt NAME (with recommends)` (listing and log), batch line `apt with recommends ...`.
- (The step this entry describes was removed in the Step 15 review fixes.) Found live: apt adds no
  recommends to a package already installed, so the first try on `sc-test` (where
  Step 14 had installed the 7 without them) ran `--install-recommends` in 4 s and installed nothing
  (`gdb` still missing). `apt-get -s --reinstall --install-recommends` lists only the 7, `--fix-policy` 304
  packages system-wide. So `apt_install_recommends` records which asked packages were installed before
  (`dpkg-query`); for those it runs `setupscript.RECOMMENDS` (`python3 -c`): the recommended packages not
  installed of those packages and of the automatically installed (`apt-mark showauto`) packages they depend
  on, each as its first alternative with an apt candidate, and installs them with `--install-recommends`.
  Manually installed image packages (`libc6` and so on) are not walked. On a fresh VM nothing is installed
  before and this step does nothing.
- R2 `tests/test_guide.py` checks every `--preset` of a `schu-colab setup` line with `presets.registered`
  (checked: a misspelled `comfyiu` in AGENTS.md fails it).
- R3 real-bash tests with fake `apt-get`, `dpkg-query`, `apt-mark`, `apt-cache`: one update and two installs
  for a mixed setup; a failed batch writes no marker and exits 1, the next run writes them, the third calls no
  `apt-get`; the recommends of packages installed before.
- R4 `setupscript._vm_path` is gone; `files.remote_path(path, one_spelling=False)` does both (`one_spelling`
  drops the trailing slash and a leading `//`); setupscript imports it from `files` (no cycle: `files` imports
  only `ssh`, `process`, `errors`).
- R5 `machine_setup.gather`'s docstring names no preset.
- Live (`sc-test`, 2026-11-28 22:56-23:02 UTC): with the fix, `setup sc-test --preset lazarus --force` (the
  4 s try had written the new markers) took 70 s on the VM (71.5 s here); the log named 21 missing
  recommended packages (`debhelper gdb krb5-locales lazarus-doc-3.0 libc-devtools libforms-dev libgail-common
  libgd-dev libgl-dev libgmp-dev libgraphviz-dev libgtk2.0-bin libmad0-dev libmodplug-dev librsvg2-common
  libsasl2-modules libsdl-mixer1.2-dev libvlc-dev libxxf86dga-dev libxxf86vm-dev xdg-user-dirs`; a dry run
  `apt-get -s` of them counted 134 packages with their own recommends). `df -k /` used 1603296 KiB before,
  2020632 KiB after (+417336 KiB, 408 MiB). After: `which gdb` `/usr/bin/gdb`; `dpkg -s` libgl-dev
  1.7.0-1build1 and lazarus-doc-3.0 3.0+dfsg1-8build3 `install ok installed`; all 13 packages the review
  named are installed. Second run: 7 skipped, VM 0 s, 1.4 s here; `lazbuild hello.lpi` still builds.
  Not measured: a fresh VM with the preset (only `--install-recommends`, no extra step).
- Tests: `timeout 300 .venv/bin/python -m pytest -q`: 319 passed in 22.9 s (6 new in `tests/test_setup.py`;
  the lazarus expectations in `tests/test_setup.py` and `tests/test_presets.py` now carry the recommends).

## Step 15 — bind address for forwards

**Built.** `schu-colab forward NAME PORT [--local L] [--bind ADDRESS]` and `schu-colab serve ... [--forward]
[--bind ADDRESS]`: the local end of a forward listens on ADDRESS (default `127.0.0.1`), an IPv4 address of
this computer or `0.0.0.0`. The `-L` spec is `ADDRESS:L:127.0.0.1:P` on the master (`ssh -O forward` /
`-O cancel`). A bind that is not loopback prints (and puts in JSON) a warning and the URLs other computers
open. README has the section "Reaching a forwarded service from another computer on the local network".

**Files.** `src/schu_colab/{forwards,services,ssh}.py`, `tests/{conftest,test_forwards,test_services,test_guard}.py`,
`README.md`, `src/schu_colab/data/AGENTS.md` and `AGENTS.md`, `tasklist.md`, `HANDOFF.md`.

**Interfaces.**
- `Forward(local, remote, bind="127.0.0.1")`; `as_dict()` and the record file carry `bind` (a record without it
  reads as `127.0.0.1`).
- `forwards.forward(session, port, local=None, bind="127.0.0.1", free=None)` (`free` moved after `bind`; it is
  keyword-only in practice); `forwards.cancel(session, port) -> Forward` (new; `unforward` returns its
  `.local`); `check_bind(address) -> str`; `is_loopback(bind)`; `port_free(port, bind="127.0.0.1")`;
  `local_ipv4() -> [(interface, address)]`; `exposure(name, forward, addresses=None) -> {"bind", "url",
  "lan_urls", "warning"}`; `format_exposure(found) -> list[str]`; constants `ANY` (`0.0.0.0`), `SIOCGIFADDR`.
- `services.serve(..., wait=None, forward=False, bind="127.0.0.1", sleep=..., clock=...)`; `Service.bind`
  (and `"bind"` in `as_dict()`); `format_service` shows the bind.
- `Session.forward(port, local=None, bind="127.0.0.1")`, `Session.serve(..., forward=False, bind="127.0.0.1")`.
- JSON: `forward` returns `local`, `remote`, `bind`, `url` (for this computer), `lan_urls` (`[{"url",
  "interface"}]`), `warning` (null for 127.x); `forward --cancel` and `--list` items carry `bind`; `serve
  --forward/--bind` adds `local`, `bind`, `url`, `lan_urls`, `warning`.

**Decisions.**
- `serve` made no forward before this step, so "`--bind` on `serve`" needed one: `serve --forward` forwards
  the answering port (as `forward NAME PORT`), `serve --bind ADDRESS` does it bound to ADDRESS and implies
  `--forward`. Without either, `serve` is unchanged (prints `next: schu-colab forward ...`). In Python
  `bind` other than the default without `forward=True` is an error, raised before the job starts.
- Validation with `ipaddress`: a host name (`localhost` too), IPv6 (also `[..]`) or garbage is an error with
  `next: ip -4 addr`; IPv6 is refused outright. An IPv4 address this computer does not have is found by the
  probe (`EADDRNOTAVAIL`) and is an error before any ssh call.
- GatewayPorts: not set. `man ssh` says an explicit `bind_address` of `-L` overrides the GatewayPorts
  default, and the live check confirmed it for a mux `-O forward` (LAN address and `0.0.0.0` both
  listened; the master runs `-F /dev/null` with no GatewayPorts option). Existing masters are unchanged.
- One forward per VM port (as before). The same VM port with the same bind returns the existing local port;
  with another bind it is an error `... already forwarded to 127.0.0.1:8188 here; cancel it first`, `next:
  schu-colab forward NAME PORT --cancel`. `--cancel` uses the recorded spec. `--bind` with `--cancel` or
  `--list` is an error. Local ports recorded for other forwards are skipped whatever their bind.
- The probe binds the address that will be bound and now sets `SO_REUSEADDR`, like ssh's listener. Found
  live: right after a cancel, a TIME-WAIT socket left on `127.0.0.1:8188` by an earlier curl made a plain
  bind of `0.0.0.0:8188` fail, and `forward --bind 0.0.0.0` moved to 8189 for nothing. With `SO_REUSEADDR` a
  TIME-WAIT socket no longer counts as taken; a listening socket still does on Linux (tested). This changes
  the default probe too, only in that case.
- `0.0.0.0` URLs: `local_ipv4` reads each interface's IPv4 address with `ioctl(SIOCGIFADDR)` (stdlib, no
  packet leaves the machine; one address per interface, so the text points at `ip -4 addr` for all). The
  warning says the port is reachable by every computer that reaches that address, that schu-colab does not
  protect the service (ComfyUI has no login: workflows, code, compute units), that a local firewall may
  still block the port, and the cancel command. Nothing claims the firewall allows it.
- `tests/conftest.py` now refuses a socket bind to any IPv4 address other than loopback and `0.0.0.0`
  (and to host names); `tests/test_guard.py` checks that.

**Live check (`sc-test`, CPU Standard; this computer has `enp0s3` 10.0.2.15/24, a VirtualBox NAT address;
2026-11-28 ~23:05-23:15 UTC).** Service: `serve sc-test --port 8188 --name live15 --cwd /content/live15/www --
python3 -m http.server 8188 --bind 127.0.0.1` answered after 1 s; `/content/live15/www/known.txt` holds
`live15-known-file`. All curls `--max-time 10` to local addresses.
1. `forward sc-test 8188`: `127.0.0.1:8188 -> VM 127.0.0.1:8188`; `curl http://127.0.0.1:8188/known.txt`
   printed `live15-known-file` (exit 0); `curl http://10.0.2.15:8188/known.txt` exit 7 (connection refused);
   `ss -ltn` `127.0.0.1:8188` only.
2. `forward sc-test 8188 --bind 10.0.2.15` while (1) existed: exit 2, the cancel error. After `--cancel`:
   `10.0.2.15:8188 -> VM 127.0.0.1:8188` with the warning; LAN curl exit 0 with the file, 127.0.0.1 curl exit 7;
   `ss -ltn` `10.0.2.15:8188` only.
3. `--cancel`, then `--bind 0.0.0.0`: first try picked 8189 (the TIME-WAIT finding above); after the probe
   fix, the same command gave `0.0.0.0:8188`, both curls exit 0 with the file, `ss -ltn` `0.0.0.0:8188`.
4. `forward sc-test --list`: `0.0.0.0:8188 -> VM 127.0.0.1:8188`; `services sc-test`: `live15 port 8188
   running answers forwarded to 0.0.0.0:8188`; `--cancel`: `cancelled 0.0.0.0:8188 -> VM 127.0.0.1:8188`; `ss
   -ltn` no listener on 8180-8189.
- `serve ... --bind 10.0.2.15` of the running service: answered after 1.2 s, forwarded `10.0.2.15:8188`, LAN
  curl exit 0; cancelled. `--bind 192.0.2.1`: `error: 192.0.2.1 is not an address of this computer`, `next:
  ip -4 addr`; `--bind ::1`: the IPv6 error. GatewayPorts was never needed (no process had it in its args).
- End: `job kill sc-test live15` (exit 143); `forward sc-test --list` `no forwards`; `ss -ltn` no listener
  on 8100-8199 (left: the system's 22, 53, 631 and three ephemeral 127.0.0.1 ports, none from this step).
  Left on `sc-test`: `/content/live15/` and the ended job folder `live15`.
- Not tested: a second computer. "Another computer" was simulated by curl from this computer to its own
  LAN address; whether another machine on the network reaches it (routing, NAT of the VirtualBox VM, a
  firewall) is not checked. The `ssh -L` alternative in README was not run.

**Known gaps.** IPv6 bind addresses are refused. `local_ipv4` lists one address per interface. A forward made
with an address that later leaves the computer (DHCP change) is not noticed until it is cancelled.

**Test.** `timeout 300 .venv/bin/python -m pytest -q`: 345 passed in 28.3 s (26 new: 18 in
`tests/test_forwards.py`, 27 there now, counting the parametrised `-L` specs, the validation cases and the
TIME-WAIT probe; 4 in `tests/test_services.py`; 4 in `tests/test_guard.py`). The three existing tests that
compared the record, the "already forwarded" message and the `serve` fake's signature now include the bind.

**Step 15 review fixes (no live Colab run in this round).**
1. Removed the "missing recommends" machinery of the Step 14 review fixes (`setupscript.RECOMMENDS`,
   `APT_RECOMMENDS`, the before/after `dpkg-query` bookkeeping, the third `apt-get install`, and the fake
   `dpkg-query`/`apt-mark`/`apt-cache` in `tests/test_setup.py`). Why: it walked automatic dependencies
   already in the image and installed more than the user's command would (21 packages on `sc-test`
   against the 13 the review named, `krb5-locales` and `debhelper` among them); naming recommends
   explicitly meant one uninstallable recommend would make `apt-get` exit 100 on every rerun, so the
   preset would fail on that VM for good; and it made "the preset runs exactly ..." false. What stays:
   `apt_install_recommends` is `apt_update && apt-get install -y -qq --install-recommends "$@"` (one
   update for the script), with the keys and labels of the review fixes. Documented limitation (README,
   `recipes` and `setupscript` docstrings): apt adds no recommended packages to a package that is already
   installed, so a package installed earlier without them does not get them. The `sc-test` runs above
   (the 4 s run that added nothing, the 70 s / 408 MiB run with the removed step) stay as history; the
   README no longer quotes them. A fresh-VM measurement is left to the main session.
2. README, `presets.py` docstring and `LAZARUS_DESCRIPTION` now say what `setup_script([presets.lazarus()])`
   runs: `export DEBIAN_FRONTEND=noninteractive; apt-get update -qq`, then `apt-get install -y -qq
   --install-recommends fpc fpc-source lazarus git-lfs subversion zip unzip`. The dated Step 14 numbers are
   labelled as the install without recommended packages.
3. `serve(forward=True)` checks first that the bind address exists here (`forwards.check_address_here`,
   `port_free(0, bind)`: the kernel picks a port, released at once), so the error comes before the job
   starts. A forward that fails after the port answers raises `service S answers on port P of NAME and goes
   on running, but the forward failed: ...; `schu-colab job kill NAME S` stops the service`, with the
   next command of the forward's own error (a cancel, a `--local` port).
4. `check_bind` refuses multicast, `255.255.255.255` and reserved (`240.0.0.0/4`) addresses (`next: ip -4
   addr`); `127.0.0.2` stays accepted as loopback.
5. `port_free`: `EACCES` raises `listening on port P here needs root (ports below 1024); give a --local port
   of 1024 or more`, next `schu-colab forward NAME PORT --local P+8000`, so no scan of 100 ports.
6. README LAN section: this computer must be reachable at ADDRESS (VM guest behind NAT, container); the
   listed addresses are not proof of reachability; a forward outlives its job (`job kill` does not cancel
   it). The same caveat is in the printed and JSON `warning`.
7. `files.remote_path` docstring states what it returns (`//x` stays `//x`, `/` gives `//`; with
   `one_spelling` `/x` and `/`). Behaviour unchanged.
8. New tests: `local_ipv4` with a mocked interface list (loopback and an interface without IPv4 left
   out) and the `if_nameindex` failure; `serve(forward=True)` makes no forward on a timeout or a dead
   job; `--force` with `apt_recommends`; a record without `bind` listed, reused, refused for another
   bind and cancelled with the old spec; EACCES; the three refused addresses; the address check before
   `jobs.start`; the failed-forward-after-start message; the reachability caveat in the warning.
9. `ssh.LOCALHOST` is the one constant (`forwards` imports it from `ssh`, so `forwards.LOCALHOST` still
   exists); `Session.forward` and `Session.serve` use it. No import cycle (`forwards` already imported `ssh`).

Test after these fixes: `timeout 300 .venv/bin/python -m pytest -q`: 356 passed in 36.5 s.

**After the second review of `2c3d265`** (verdict: fix later is acceptable; 356 passed in 37.4 s):
- `services.serve`: the error of a forward that fails after the service is up keeps the forward error's
  own next command (it was always `forward NAME P --bind B`, which repeats the failure when the port is
  already forwarded on another bind or is below 1024).
- `tests/test_setup.py`: `test_a_package_done_without_recommends_is_installed_again_with_the_recommends_flag`
  (the old name claimed the recommended packages arrive; apt adds none to an installed package).
- Live, final code, a new CPU Standard session `sc-fresh` (created and stopped by the main session,
  2026-11-28): `setup sc-fresh --preset lazarus` done in 122 s on the VM (124.4 s here); `df -k /` used
  86088 KiB before and 1986524 KiB after (1900436 KiB, 1.81 GiB); `zip` and `unzip` were in the image,
  `git-lfs` and `gdb` were not. Afterwards `gdb`, `lazarus-doc-3.0` and the eleven `-dev` libraries named
  in the Step 14 review are installed, `fpc -iV` 3.2.2, `lazbuild --version` 3.0; the second run skips all
  7 in 0 s (1.4 s here). The README quotes these numbers.

## Step 16 — forwards state rows and lazarus wording

**Built.**
1. `forwards.read_state` reads each row through the new `forwards.read_row`, which returns None for a
   malformed row: not a JSON object, `local` or `remote` missing, not a JSON integer (a bool, float,
   string or null is refused) or outside 1-65535 (`check_port`), `bind` not a string or not accepted by
   `check_bind`. A malformed row is left out and the well-formed rows are returned. Before, any bad row
   made the whole file read as no forwards, so `forward NAME --list` showed nothing and `--cancel` could
   not reach forwards that ssh kept listening (possibly on `0.0.0.0`). A file that is missing, unreadable,
   not JSON or whose top level is not a list still reads as no forwards (unchanged; before, a top-level
   object or scalar also read as empty, through the caught `TypeError`/`KeyError`).
2. `presets.py` module docstring and `README.md` (presets paragraph): the lazarus install is one
   `apt-get install -y -qq --install-recommends` of the packages whose marker is not yet written (all
   seven on a new VM), with no apt call when every one is done (`batch` returns at once on an empty
   `todo`, so `apt_update` is not reached either). `LAZARUS_DESCRIPTION` made no such claim and is
   unchanged; no marker key changes.

**Files.** `src/schu_colab/forwards.py`, `src/schu_colab/presets.py`, `README.md`,
`tests/test_forwards.py`, `tasklist.md`, `HANDOFF.md`.

**Interfaces.** New `forwards.read_row(row) -> Forward | None`. `read_state` keeps its signature.

**Known behaviour.** `write_state` writes only the forwards read, so the next `forward` or `cancel`
on that session drops the malformed rows from the file. If a dropped row stood for a live ssh forward,
schu-colab no longer knows it; it keeps listening until the master ends (`stop NAME`, or
`ssh.PERSIST` with no ssh use). That is accepted: a malformed row cannot give a reliable `-L` spec to
cancel with anyway. No warning is printed (`forwards` has no warning channel for the state file).

**Decisions.** Stricter types than before: a port written as a string (`"8188"`) used to be accepted
by `int()`; `write_state` always writes integers, so such a row is now malformed. The test name
`test_lazarus_preset_is_seven_apt_packages_in_order` and the README's "skips all 7 packages" stay:
both state facts (the preset lists seven packages; the second run skipped all seven).

**Tests.** `tests/test_forwards.py`: a top-level object, number, string, null or empty file reads as
empty; 15 kinds of bad row mixed with good ones, only the good ones read; `forward --list --json` and
`cancel` work past bad rows, and the rewrite leaves only the remaining good row.
`timeout 300 .venv/bin/python -m pytest -q tests/test_forwards.py`: 42 passed in 7.6 s.
`timeout 300 .venv/bin/python -m pytest -q`: 363 passed in 82.3 s on a 1-CPU machine at load 4 (the
slowest are the unchanged bash-based `test_setup.py` tests, 4.6-9.7 s each; Step 15 measured 356 in 37 s).
