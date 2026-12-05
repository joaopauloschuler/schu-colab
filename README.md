# schu-colab

An agent-first command line and Python interface to Google Colab. It wraps Google's `colab` CLI
(google-colab-cli), which must be installed and signed in. Linux only; Python >= 3.10.
"The local computer" is the computer that runs schu-colab; "the VM" is the Colab machine it controls.

**Agents: read [`AGENTS.md`](AGENTS.md) first**, also printed by `schu-colab guide`: the rules and
short recipes for each kind of work.

## Rules

- A session bills from `new` until `schu-colab stop NAME`; schu-colab never stops it by itself.
- Every command that touches a session takes an explicit NAME; only `new` creates a session.
- `colab ssh` creates a missing session, which bills. schu-colab's own commands check that `colab sessions` lists
  NAME first; the line `schu-colab ssh NAME` prints does not, so run it only while `schu-colab list` shows NAME.
- Colab can end a session used only over SSH. `schu-colab keepalive NAME` keeps the kernel active for up to
  `--hours`, and the session bills meanwhile; `keepalive NAME --stop` or `stop NAME` ends it.
- No Hugging Face token is used; only ungated Hugging Face files are downloaded.
- Commands that change a session are recorded in a local log in a private folder. Command lines may hold
  secrets: check a saved file before sharing it.
- A replay file is code: replay only files you trust.

## Install and check

```bash
pip install -e .
schu-colab doctor          # colab CLI, sign-in, SSH key, ssh/rsync; a fix line under each failure
```

## Quick start

```bash
schu-colab new gpu1 --gpu L4
schu-colab push gpu1 ./proj /content/proj
schu-colab run gpu1 --cwd /content/proj -- nvidia-smi -L
schu-colab job start gpu1 --cwd /content/proj --id work -- python3 run.py
schu-colab job wait gpu1 work
schu-colab pull gpu1 /content/proj/out ./out
schu-colab stop gpu1
schu-colab cost gpu1
```

## Commands

| command | what it does |
|---|---|
| `doctor [NAME]` | checks the local computer; with NAME, SSH to it and leftover `colab` calls (`--end-leftovers`) |
| `guide` | prints `AGENTS.md` |
| `new NAME --gpu L4\|G4\|T4\|A100\|H100\|CPU [--high-mem]` | creates a session, retried while Colab has no capacity |
| `list` | lists sessions with hardware, rate, age and units so far |
| `status NAME` | shows one session |
| `watch NAME` | blocks until Colab no longer lists NAME; exits 69 and says when it ended (runs no cell) |
| `stop NAME` | stops exactly NAME, with its keepalive, SSH connection and forwards |
| `keepalive NAME` | keeps the kernel active from the local computer; `--status`, `--stop` |
| `cost [NAME]` | hours and compute units per session, the total and the balance |
| `run NAME -- COMMAND` | runs a command over SSH (or `colab exec` when SSH is refused) and exits with its exit code |
| `ssh NAME` | prints the ssh command line for NAME; `--reset` ends stuck SSH connections |
| `push NAME LOCAL [REMOTE]` | copies a file or folder to the VM (rsync, or `colab upload` when SSH is refused) |
| `pull NAME REMOTE [LOCAL]` | copies a file or folder from the VM (rsync, or `colab download`) |
| `sync NAME LOCAL_DIR REMOTE_DIR` | sends what changed, or copies back with `--back` |
| `job start\|status\|list\|logs\|wait\|kill NAME` | detached jobs that survive a dropped connection |
| `serve NAME --port PORT -- COMMAND` | starts a server as a job and waits until its port answers |
| `services NAME` | lists the servers started with `serve` |
| `forward NAME PORT` | forwards a VM port to the local computer; `--cancel`; `forward NAME --list` |
| `setup NAME [RECIPE.yaml ...] [--preset P]` | installs a machine from recipes and presets (over SSH or `colab exec`) |
| `presets [PRESET]` | describes the shipped presets |
| `distill NAME SCRIPT -- ARGS` | prunes, trains and evaluates small language models |
| `benchmark NAME -- ARGS` | scores language models on lm-evaluation-harness tasks |
| `log [NAME]` | shows the command log; `--save` writes a run to a file (YAML, shell or Python) |
| `replay FILE NAME` | runs a saved run on an existing session |

Each command has `--help` with its flags and defaults.

## Reaching a service from another computer

A forward listens on 127.0.0.1, so only the local computer opens it. `--bind` lets other computers on the
network open it through the local computer:

```bash
schu-colab forward gpu1 8188 --bind 0.0.0.0        # every IPv4 address of the local computer
schu-colab forward gpu1 8188 --cancel              # closes the port again
```

**The port is then unprotected.** ComfyUI has no login, so anyone who reaches it can run code on the VM and
spend your compute units: use `--bind` only on a network you trust and only while needed. `serve ... --bind
ADDRESS` does the same once the service answers.
[docs/comfyui-from-another-computer.md](docs/comfyui-from-another-computer.md) walks through it.

## Setup recipes

A recipe is a short YAML file; every key is optional:

```yaml
apt: [ffmpeg]
pip: ["huggingface_hub[hf_xet]"]
hf:
  - {repo: Comfy-Org/Qwen-Image, file: split_files/vae/qwen_image_vae.safetensors, dest: /content/ComfyUI/models/vae/}
run:
  - ls -laL /content/ComfyUI/models/vae
```

Presets: `comfyui`, `gpu-webgl`, `lazarus`, `unsloth` and `lm-eval`; `schu-colab presets` describes them.
[docs/recipes.md](docs/recipes.md) is the full reference.

## Distilling, benchmarks, log and replay

[docs/distill.md](docs/distill.md), [docs/benchmarks.md](docs/benchmarks.md), [docs/replay.md](docs/replay.md).

## Files on the local computer

| path | holds |
|---|---|
| `~/.ssh/colab_ed25519` | the SSH key, created with `ssh-keygen` when missing |
| `~/.cache/schu-colab/ssh/` | the SSH sockets and schu-colab's own known_hosts files |
| `~/.local/share/schu-colab/ledger.jsonl` | the ledger of sessions and jobs that `cost` reads |
| `~/.local/share/schu-colab/log/` | the command log and `blobs/`, the copies of small files |
| `~/.local/share/schu-colab/job-logs/` | copies of the job logs schu-colab read (`job logs --help`) |
| `~/.cache/schu-colab/keepalive/` | each keepalive's log and state |

`$XDG_DATA_HOME` replaces `~/.local/share` when set. ssh runs with `-F /dev/null`; `~/.ssh/config` and `~/.ssh/known_hosts` are never read or written.

## Python and JSON

```python
from schu_colab import Session

with Session("gpu1") as session:
    result = session.run("nproc", cwd="/content", timeout=60)
    print(result.exit, result.stdout)
```

`help(schu_colab)` describes the Python API. Every command takes `--json` and prints one JSON document with an
`ok` key; an error is `{"ok": false, "error": ..., "next": ...}`, where `next` is the command to run next.
