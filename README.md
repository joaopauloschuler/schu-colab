# schu-colab

An agent-first command line and Python interface to Google Colab, for AI agents. It is a wrapper
on top of Google's `colab` CLI (google-colab-cli), which must be installed and signed in. Linux
only, Python >= 3.10, standard library only.

## Install

```bash
pip install -e .
```

## Check this computer

```bash
schu-colab doctor          # text report: ok/FAIL per check, a fix line under each failure
schu-colab --json doctor   # the same report as one JSON document
```

`doctor` checks that the `colab` CLI is on PATH (and its version), that `colab sessions` works
(signed in), that the SSH key `~/.ssh/colab_ed25519` exists, and that `ssh`, `rsync` and
`ssh-keygen` are on PATH. It only lists sessions; it never creates one.

## Sessions

```bash
schu-colab new NAME --gpu L4|G4|T4|A100|H100|CPU [--high-mem] [--reuse]
schu-colab list            # name, hardware, shape, units/h (~ approximate); ⚠ marks GPU sessions
schu-colab status NAME
schu-colab stop NAME       # stops exactly NAME, then checks `colab sessions` no longer lists it
```

`new` is the only command that creates a session. It refuses a NAME that already exists unless
`--reuse` is given, and retries `colab new` up to 4 times (30, 60, 120 s apart) when Colab has no
capacity (HTTP 503). `--high-mem` is ignored for L4, which has one shape. The same functions are in
Python: `schu_colab.new_session`, `list_sessions`, `session_status`, `stop_session` (sessions
come back as `SessionInfo`).

## Commands over SSH

```bash
schu-colab run NAME [--cwd DIR] [--timeout SECONDS] -- COMMAND...
schu-colab ssh NAME        # prints the ssh command line (ProxyCommand, ControlPath); opens no shell
schu-colab doctor NAME     # the checks above, plus an SSH connection to NAME
```

`run` runs COMMAND on the VM in `/content` (or `--cwd`), streams its stdout and stderr, and exits
with its exit code (3 when `--cwd` does not exist, 124 after `--timeout`, default 600 s; the remote
command may keep running after a timeout). One word after `--` is a shell line (`'ls | wc -l'`);
several words are quoted one by one. `--json` prints `{exit, stdout, stderr, seconds}`. Calls may
run in parallel.

The connection is `ssh -F /dev/null` through `colab ssh --proxy-mode`, with one held master per
session (it ends after 20 minutes idle, or when `stop` names the session). It is opened only after
`colab sessions` lists NAME, because `colab ssh` creates a missing session. The key is
`~/.ssh/colab_ed25519` (created with `ssh-keygen` when missing); the socket and a per-session
known_hosts file are in `~/.cache/schu-colab/ssh/`. `~/.ssh/config` and `~/.ssh/known_hosts` are
never read or written. A call whose connection dropped reconnects once and runs again.

In Python:

```python
from schu_colab import Session

with Session("NAME") as session:          # close() ends the master if this object opened it
    result = session.run("nproc", cwd="/content", timeout=60)
    print(result.exit, result.stdout, result.stderr, result.seconds)
```

## Files

```bash
schu-colab push NAME LOCAL [REMOTE] [--sha256 | --no-sha256]   # REMOTE default /content/<basename>
schu-colab pull NAME REMOTE [LOCAL] [--sha256 | --no-sha256]   # LOCAL default ./<basename>
schu-colab sync NAME LOCAL_DIR REMOTE_DIR [--delete] [--protect PATTERN]... [--exclude PATTERN]... [--sha256]
schu-colab sync NAME LOCAL_DIR REMOTE_DIR --back [--exclude PATTERN]... [--sha256]
```

All three are `rsync -rlptz -s` over the session's SSH master (opened as for `run`); an unchanged
file is not sent again. A relative REMOTE is under `/content`. A folder's contents land in the
target folder; a file lands at the target path, or inside it when the target is a folder.
`--sha256` hashes every file of the copy on both sides afterwards; it is on by default for a file
and off for a folder (`--no-sha256` / `--sha256` override). A mismatch exits 1.

`sync` sends new and changed files and deletes nothing unless `--delete` (then what is gone here
is deleted there). `--protect PATTERN` paths are never deleted or overwritten on the VM;
`--exclude PATTERN` paths are neither sent nor deleted. Patterns are rsync patterns (`keep/**`,
`*.ckpt`, `/top-only`). `--back` copies REMOTE_DIR here instead, with `--update` (a newer file here
is kept); it never deletes here and takes neither `--delete` nor `--protect`.

`--json` prints `{direction, source, target, kind, files, bytes, seconds, mb_per_s, moved,
deleted, sha256: {ok, checked, mismatched, seconds} | null}`; `seconds` is the whole command.
Measured: about 3.5 MB/s each way on a CPU session (2.2 up, 3.2 down on an L4 in
schu-video-generator). In Python: `Session(NAME).push(local, remote=None, sha256=None)`,
`.pull(remote, local=None, sha256=None)`, `.sync(local_dir, remote_dir, delete=False, protect=(),
exclude=(), back=False, sha256=False)`, each returning a `Transfer` (`.ok`, `.files`, `.bytes`,
`.deleted`, `.checksum`, `.as_dict()`).

Every command accepts `--json` and prints one JSON document. Every error ends with the next
command to run. `schu-colab --version` prints the version.
