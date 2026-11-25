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

Every command accepts `--json` and prints one JSON document. Every error ends with the next
command to run. `schu-colab --version` prints the version.
