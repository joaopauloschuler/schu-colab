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
Python: `schu_colab.new_session`, `list_sessions`, `session_status`, `stop_session`.

Every command accepts `--json` and prints one JSON document. Every error ends with the next
command to run. `schu-colab --version` prints the version.
