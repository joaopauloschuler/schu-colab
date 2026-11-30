# schu-colab

An agent-first command line and Python interface to Google Colab, for AI agents. It is a wrapper
on top of Google's `colab` CLI (google-colab-cli), which must be installed and signed in. Linux
only, Python >= 3.10; PyYAML (for setup recipes) is the one runtime dependency.

In this document, "the local computer" is the computer where schu-colab is installed and run; "the
VM" is the Colab machine it controls.

Every command accepts `--json` and prints one JSON document. Every error ends with the next
command to run. `schu-colab --version` prints the version.

**Agents: read [`AGENTS.md`](AGENTS.md) first** (also printed by `schu-colab guide`): the rules
and short recipes for a CPU session, an L4 with ComfyUI, detached jobs, and stopping. This README is
the reference of every command; [`docs/`](docs/) holds the full recipe reference and a walkthrough of
ComfyUI opened from another computer.

## Install

```bash
pip install -e .
```

## Check the local computer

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
schu-colab list            # name, hardware, shape, units/h (~ approximate), hours and units so far; ⚠ marks GPU sessions
schu-colab status NAME
schu-colab stop NAME       # ends NAME's keepalive and SSH master, stops exactly NAME, checks `colab sessions` no longer lists it
```

`new` is the only command that creates a session. It refuses a NAME that already exists unless
`--reuse` is given. It tries `colab new` up to 4 times while Colab has no capacity (HTTP 503),
pausing 30, 60 and 120 s between tries; any other failure ends it at once. `--high-mem` is ignored
for L4, which has one shape. The same functions are in
Python: `schu_colab.new_session`, `list_sessions`, `session_status`, `stop_session` (sessions
come back as `SessionInfo`).

## Keepalive

```bash
schu-colab keepalive NAME [--every 7m] [--hours 8]   # start a background process on the local computer
schu-colab keepalive NAME --status                   # running, pid, settings, end time, last log line
schu-colab keepalive NAME --stop                     # end it; the session keeps running (and billing)
schu-colab keepalive NAME --foreground [--every 7m] [--hours 8]   # the same loop in this terminal
```

Colab keeps a session while its kernel is active, and work over SSH (everything schu-colab does)
does not touch the kernel, so Colab can end a session used only over SSH. The keepalive is a local
process that, every `--every` (at least 30 s; `--hours` is a finite number above 0), runs `colab
sessions` and then one `colab exec` that prints `A + 1` for a random `A` and checks the answer. It
skips the exec when the colab CLI's history file for NAME (`~/.config/colab-cli/history/NAME.jsonl`)
changed within `--every`, that is, when another `colab exec` or `colab repl` finished in that time
(one still running does not count). A round that runs past its slot skips the slots it missed.

**It keeps a billed session billing.** Start it only for a session you will use again soon, and stop
it when you are done. `start` prints the session's rate and the most units the run can cost.

- It ends after `--hours`, when `colab sessions` no longer lists NAME (`gone`), on `--stop`, on
  `schu-colab stop NAME`, or on SIGTERM. It never creates or stops a session.
- Each round logs one line to `~/.cache/schu-colab/keepalive/<hash>.log`: `ok rtt=Ns`,
  `skip-recent (Ns ago)`, `wrong-answer`, `no-answer: ...`, `sessions-failed: ...`, `gone`, then a
  `stop ...` line. Its pid and settings are in `<hash>.json` beside it.
- `list` shows `keepalive on` for NAME (`"keepalive": true` under `--json`).
- `--stop` sends SIGTERM only when the pid's command line is `... keepalive NAME --foreground ...`,
  and after 5 s SIGKILLs its process group (an in-flight `colab exec` included).
- A missing or malformed state file means no keepalive; `stop NAME` always goes on to `colab stop`.
- A second start for NAME returns the running keepalive, or is an error when `--every`/`--hours`
  differ.

In Python: `schu_colab.start_keepalive(name, every=420, hours=8)`, `stop_keepalive(name) -> bool`,
`keepalive_status(name) -> KeepaliveStatus` (`running`, `pid`, `every_seconds`, `hours`, `started`,
`ends`, `log`, `last`).

## Cost

```bash
schu-colab cost [NAME] [--since DATE]   # hours and compute units per session, the total, and the balance
```

schu-colab keeps a ledger, `~/.local/share/schu-colab/ledger.jsonl` (`$XDG_DATA_HOME` if set), one
JSON line per event: `new` (name, hardware, shape, endpoint, time), `stop`, `seen` (Colab listed the
session or a command ran on it; at most once a minute per session) and `job` (a job seen ending: id,
seconds). Lines are appended under a file lock, so parallel commands are safe.

`cost` gives each session's hours (from `new` to `stop`, or to now while `colab sessions` lists it)
times its units/h (the `list` table; `~` marks an approximate rate), the jobs seen ending on it, the
total, and the account balance and current rate from `colab usage`. A listed session schu-colab did
not create is shown as "unknown start", without hours. A session schu-colab created but never stopped,
which Colab no longer lists, is "ended by Colab (time unknown)" and counts up to the last time
schu-colab saw it alive. `--since` (ISO date or time, local time without a zone) counts only from
then. `list` shows the hours and units so far of the sessions schu-colab created. The ledger only
records; nothing stops a session but `stop NAME`. In Python: `schu_colab.cost(name=None, since=None)
-> CostReport`.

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
session (it ends after 20 minutes idle, or when `stop` names the session; the keepalive does not keep
it up, as it uses `colab exec`, not SSH). It is opened only after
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

`sync` sends new and changed files and deletes nothing unless `--delete` (then what is gone from
LOCAL_DIR is deleted from REMOTE_DIR). `--protect PATTERN` paths are never deleted or overwritten on the VM;
`--exclude PATTERN` paths are neither sent nor deleted. Patterns are rsync patterns (`keep/**`,
`*.ckpt`, `/top-only`). `--back` copies REMOTE_DIR into LOCAL_DIR instead, with `--update` (a newer
local file is kept); it never deletes a local file and takes neither `--delete` nor `--protect`.

`--json` prints `{direction, source, target, kind, files, bytes, seconds, mb_per_s, moved,
deleted, sha256: {ok, checked, mismatched, seconds} | null}`; `seconds` is the whole command.
In Python: `Session(NAME).push(local, remote=None, sha256=None)`,
`.pull(remote, local=None, sha256=None)`, `.sync(local_dir, remote_dir, delete=False, protect=(),
exclude=(), back=False, sha256=False)`, each returning a `Transfer` (`.ok`, `.files`, `.bytes`,
`.deleted`, `.checksum`, `.as_dict()`).

## Detached jobs

```bash
schu-colab job start NAME [--cwd DIR] [--id ID] -- COMMAND...   # prints the job id (default HHMMSS-xxxx)
schu-colab job status NAME ID          # running | done (exit code) | starting | lost | gone, and the run time
schu-colab job list NAME               # every job on the session, oldest first
schu-colab job logs NAME ID [--from OFFSET] [--follow]
schu-colab job wait NAME ID [--timeout SECONDS]   # exits with the job's exit code; 124 on timeout
schu-colab job kill NAME ID            # TERM to the job's process group, KILL after 5 s
```

A job is a shell command started with `setsid nohup`, every fd redirected, so it keeps running when
the SSH connection drops and `start` returns at once. Each job has a
folder `/content/.schu-colab/jobs/<id>/` on the VM with `cmd`, `pid` (its process group), `log`
(stdout and stderr), `started`/`ended` (epoch seconds) and `exit` (written when it ends). `status`
exits 1 for a job that is gone; `lost` means it ended without an exit code (its watcher was killed).
`logs --json` gives `{text, offset, next_offset, size, done, complete}`: pass `next_offset` as `--from`
next time to read only what is new (at most 4 MB per call). `--follow` prints the log until the job
ends. `wait` polls (0.5 s growing to 5 s) and, under `--json`, says `timed_out`. A killed job's exit
code is 143 (TERM) or 137 (KILL), with `killed: true`.
Starting the same command under an id whose job still runs returns that job (a start retried
after a dropped connection is safe); another command under a taken id is refused.

In Python: `Session(NAME).job_start(command, cwd=None, id=None)`, `.job_status(id)`, `.jobs()`,
`.job_wait(id, timeout=None)`, `.job_kill(id)` return a `JobStatus` (`.id`, `.state`, `.exit_code`, `.pid`,
`.seconds`, `.cmd`, `.running`); `.job_logs(id, offset=0)` returns a `LogChunk` (`.text`, `.next_offset`,
`.complete`).

## Services and port forwards

```bash
schu-colab serve NAME --port PORT [--name SVC] [--cwd DIR] [--wait SECONDS] [--forward] [--bind ADDRESS] -- COMMAND...
schu-colab services NAME               # each service: port, job state, answers now, local forward
schu-colab forward NAME PORT [--local L] [--bind ADDRESS]   # local ADDRESS:L (default 127.0.0.1) -> 127.0.0.1:PORT on the VM
schu-colab forward NAME PORT --cancel
schu-colab forward NAME --list
```

`serve` starts COMMAND as a detached job whose id is the service name (default `svc-PORT`), then
polls (0.5 s growing to 2 s, one ssh call each) until `127.0.0.1:PORT` on the VM accepts a TCP
connection, and prints the time that took. A job that ends first fails with its last 20 log lines;
a port still silent after `--wait` (default 300 s) fails and leaves the job running (`job logs`,
`job kill` work on it). Serving the same command again while it runs only waits for the port.
`--forward` then forwards the port as `forward NAME PORT` does; `--bind ADDRESS` (it implies
`--forward`) binds the forward to ADDRESS (next section).

`forward` adds `-L 127.0.0.1:L:127.0.0.1:PORT` to the session's held SSH master (`ssh -O forward`;
`-L ADDRESS:L:127.0.0.1:PORT` with `--bind ADDRESS`).

- L defaults to PORT, or the next free port on that local address when PORT is taken (a closed
  connection still in TIME-WAIT does not count as taken: ssh can listen there).
- One forward per VM port: forwarding it again with the same address returns its local port; with
  another address it is an error that names `forward NAME PORT --cancel`. `--cancel` removes it
  with the `-L` spec it was made with.
- The forward lives as long as the master: `stop` ends it, and the master ends by itself after 20
  minutes with no ssh call and no open forwarded connection (a listening forward with no open
  connection does not keep it up).
- `--list` reads a small record next to the master's known_hosts file and shows each forward's
  address (`0.0.0.0:8188 -> VM 127.0.0.1:8188`).

The JSON result of `forward` and of `serve --forward` has `bind`, `url` (to open on the local
computer), `lan_urls` (`[{"url", "interface"}]`, for
other computers) and `warning` (null for a 127.x address).

In Python: `Session(NAME).serve(command, port, name=None, cwd=None, wait=None, forward=False,
bind="127.0.0.1")` and `.services()` return `Service` (`.name`, `.port`, `.answers`, `.job`,
`.seconds`, `.local`, `.bind`); `.forward(port, local=None, bind="127.0.0.1")` returns the local
port, `.unforward(port)` the local port it removed, `.forwards()` a list of `Forward(local, remote,
bind)`.

## Reaching a forwarded service from another computer on the local network

By default a forward listens on 127.0.0.1, so only the local computer can open it. To let another
computer on the same network open a service on the VM through the local computer, bind the forward
to one of its network addresses:

```bash
schu-colab forward NAME 8188 --bind 0.0.0.0        # every IPv4 address of the local computer
schu-colab forward NAME 8188 --bind 192.168.1.20   # only this one (see `ip -4 addr`)
```

`serve ... --bind ADDRESS` does the same once the service answers. `--bind` takes an IPv4 address
of the local computer or `0.0.0.0`; a host name, an IPv6 address, a multicast, broadcast or reserved
address, or an address the local computer does not have is an error (with `serve --bind`, before
the job starts). A port below 1024 needs root on the local computer; give `--local` 1024 or more. No
`GatewayPorts` setting is needed (ssh honours an explicit bind address), and schu-colab changes no
ssh configuration, firewall rule or system setting.

**Warning.** The port is then open to every computer that can reach that address. schu-colab does
not protect the forwarded service: ComfyUI has no login, so anyone who reaches it can run workflows
and code on the VM and spend your compute units. Use it only on a network you trust, and only while
you need it. A local firewall may still block the port. The command prints this warning (`--json`
carries it in `warning`). `schu-colab forward NAME PORT --cancel` closes the port again.

[docs/comfyui-from-another-computer.md](docs/comfyui-from-another-computer.md) walks through
ComfyUI opened from another computer, a local computer that is itself a VirtualBox guest, and an
ssh forward from the other computer that needs no `--bind`.

## Setting up a machine from a recipe

```bash
schu-colab setup NAME RECIPE.yaml [RECIPE.yaml ...] [--only SECTION]... [--force]
schu-colab setup NAME --preset comfyui [--nodes OWNER/REPO[@REF],...] --preset gpu-webgl models.yaml
schu-colab presets [PRESET]   # each preset: what it is for, its options, what it installs
```

A recipe is a short YAML file; every key is optional, any other key is an error:

```yaml
description: Tools and one VAE.
apt: [ffmpeg]
pip: ["huggingface_hub[hf_xet]"]
git:
  - {url: https://github.com/OWNER/REPO, dest: /content/REPO, ref: main, requirements: true}
hf:
  - {repo: Comfy-Org/Qwen-Image, file: split_files/vae/qwen_image_vae.safetensors, dest: /content/ComfyUI/models/vae/}
url:
  - {url: https://example.org/data.tar.gz, dest: /content/data, sha256: <64 hex>}
run:
  - ls -laL /content/ComfyUI/models/vae
```

- `apt`: Debian packages, `--no-install-recommends` unless the recipe sets `apt_recommends: true`.
- `pip`: one pip argument per entry.
- `git`: a clone into `dest`, `ref` checked out; `requirements: true` installs its
  `requirements.txt` without the torch, torchvision and torchaudio lines.
- `hf`: an ungated Hugging Face file, or without `file` the whole repo (`type: dataset` for a
  dataset), downloaded without a token under `/content/hf/` and linked into the folder `dest` when
  one is given.
- `url`: an https archive, checked against `sha256` and unpacked into `dest` (`extract: tar|zip|gz|none`,
  default from the file name).
- `run`: shell lines, run in order after everything else, none after a failure.

`setup` runs as one detached job `setup-<recipe names>`, section by section in the order above; the
`hf` and `url` downloads run while `apt`, `pip` and `git` do. Within a section the presets' items
come first, then the recipe files'. It prints each item's `###` log line as it comes
and ends with a timing table; a failed setup exits 1 and shows the last log lines. A finished item
leaves a marker on the VM, so the same command again skips what is done; `--force` runs everything
again, and `--only hf` applies one section. In Python:
`Session(NAME).setup([preset("comfyui"), load_recipe("models.yaml")])` returns a `SetupReport`.

Presets (they combine with each other and with recipe files; `schu-colab presets NAME` describes one):

- `comfyui`: ComfyUI in `/content/ComfyUI`, plus the custom nodes of `--nodes`, each with its requirements.
- `gpu-webgl`: the NVIDIA Vulkan and EGL vendor files, so Chromium can render WebGL on the GPU.
- `lazarus`: Free Pascal, Lazarus, git-lfs, subversion, zip and unzip from Ubuntu's apt packages.
- `unsloth`: Unsloth for LLM fine-tuning, as its official Colab notebooks install it (a GPU session).
- `lm-eval`: the lm-evaluation-harness for `schu-colab benchmark NAME`, under pip constraints that keep every
  package of the image (torch, transformers, datasets among them) at its version.

[docs/recipes.md](docs/recipes.md) is the full reference: every key's fields and rules, download,
checksum and unpack behaviour, the `hf` layout and links, markers and reruns, and each preset's items.

## Distilling small language models

`schu-colab distill` runs shipped scripts on a GPU session to make a smaller student from a causal
language model below 1B parameters: `prune` removes a block of the teacher's transformer layers (or
layers one at a time, `--choose greedy`), `train` trains every weight of the shorter model to reproduce
the teacher, and `evaluate` compares them on held-out rows. They use the Colab image's PyTorch,
transformers and datasets, read models from local folders made by `setup` and data from such a folder or
straight from the Hugging Face Hub (`--data hf:...`, below), and run as detached jobs.
[Benchmarks](#benchmarks) scores the teacher and its students on standard lm-evaluation-harness tasks.

```bash
schu-colab setup gpu1 recipes/distill-smollm2-135m.yaml   # /content/models/SmolLM2-135M-Instruct, /content/data/FineTome-100k
schu-colab distill gpu1 prune -- --help                    # the script's arguments
schu-colab distill gpu1 prune --wait -- --model /content/models/SmolLM2-135M-Instruct --data /content/data/FineTome-100k --out /content/students/smol-pruned
schu-colab distill gpu1 train --id train1 -- --teacher /content/models/SmolLM2-135M-Instruct --student /content/students/smol-pruned --data /content/data/FineTome-100k --out /content/students/smol-distilled --minutes 10
schu-colab job logs gpu1 train1 --follow
schu-colab distill gpu1 evaluate --id eval1 -- --model /content/models/SmolLM2-135M-Instruct --model /content/students/smol-pruned --model /content/students/smol-distilled --data /content/data/FineTome-100k --out /content/students/eval.json
schu-colab job wait gpu1 eval1
schu-colab pull gpu1 /content/students/eval.json
```

`recipes/distill-qwen3-0.6b.yaml` and `recipes/distill-granite-4.0-350m.yaml` lay out Qwen3-0.6B and
granite-4.0-350m the same way. Qwen3 takes `--template-arg enable_thinking=false` (it sets the
generation prompt of `evaluate`'s answers); pass it to all three scripts.

The dataset recipes download one dataset each to `/content/data/` (the folder for `--data` is in each
recipe's comment). For the large ones, give `--max-rows N`:

| recipe | dataset and files | layout |
|---|---|---|
| `dataset-smol-smoltalk.yaml` | HuggingFaceTB/smol-smoltalk, the whole repo | `messages` |
| `dataset-smoltalk.yaml` | HuggingFaceTB/smoltalk, the whole repo, one folder per config: `--data /content/data/smoltalk/data/all` (or `data/<config>`) | `messages` |
| `dataset-smoltalk2.yaml` | HuggingFaceTB/smoltalk2, the general-chat `smoltalk_smollm3_*` no_think SFT files (no tool turns) | `messages` |
| `dataset-the-tome.yaml` | arcee-ai/The-Tome, its one jsonl file (`--max-rows`) | `sharegpt` |
| `dataset-cosmopedia-v2-textbook-and-howto.yaml` | schuler/cosmopedia-v2-textbook-and-howto-2.3m, a zipped text file, one document per line (`--max-rows`) | `text` |
| `dataset-cosmopedia-v2-textbook-and-howto-4.5m.yaml` | schuler/cosmopedia-v2-textbook-and-howto-4.5m, the whole repo, one document per row (`--max-rows`) | `text` |
| `dataset-cosmopedia-v2-textbook-and-howto-8.3m.yaml` | schuler/cosmopedia-v2-textbook-and-howto-8.3m, the whole repo, one document per row (`--max-rows`) | `text` |
| `dataset-slimorca-pascal-txt.yaml` | schuler/open-orca-slimorca-deduped-cleaned-corrected-for-pascal-txt, zipped text, one `<human>...</human><gpt>...</gpt>` exchange per line | `text` |
| `dataset-tinystories4pascaltxt.yaml` | schuler/TinyStories4PascalTxt, a zipped text file, one story per line (`--max-rows`) | `text` |

A folder of several files is read in file-name order. `--max-rows N` takes a share of N from the start
of each file, in proportion to its rows (from the parquet metadata when every file is parquet) or else
to its size; a file with fewer rows than its share passes the rest on to the others, so N rows are read
whenever the dataset holds them. A single file gives its first N rows. Each distinct `--max-rows` keeps
its own copy of the rows in the Hugging Face datasets cache on the VM.

`--data hf:OWNER/REPO` or `--data hf:OWNER/REPO/SUBFOLDER` reads a public ungated Hugging Face dataset
without downloading the repository, for quick runs on datasets too large to download. It needs
`--max-rows N`; a revision suffix (`@REV`) is refused.

```bash
schu-colab distill gpu1 prune --wait -- --model /content/models/SmolLM2-135M-Instruct --data hf:HuggingFaceTB/smol-smoltalk --max-rows 20000 --out /content/students/smol-hub-pruned
```

- The repo is asked once from the Hub API, without a token; a gated, private or unknown repo, or an
  unanswered API call, stops the script before anything loads.
- Only parquet and JSON lines files (`.jsonl`, `.json` holding one object per line) under the address
  are read; the datasets library's metadata files (`dataset_info.json`, `state.json`) are left out.
  Files whose paths name splits give the `train` split (else the first). The README's `configs:` are
  not read, nor are JSON arrays. Parquet and JSON lines files together need a SUBFOLDER of one kind; so
  do parquet files whose footers give other column names or types (JSON lines files are not compared).
  A repo with no parquet or JSON lines file is refused, naming the shipped recipe that downloads it
  when there is one (`schu-colab setup NAME recipes/dataset-....yaml`).
- Parquet files are read over HTTP ranges, only the row groups that hold the rows taken, with row
  counts from their footers. Each share comes in whole row groups, so the rows come from as many files
  as N over a typical first row group's rows asks for, spread evenly over the files in name order and
  shared out by their row counts. The log gives the bytes of the row groups read and the files; a read
  above a fixed size is refused. JSON lines files record no row count: N is shared out by their sizes
  and each is read from its start (the log line says so).
- `prune` reads the repo's latest commit; `train` and `evaluate` read the commit their model's report
  records for that address, after checking its `--data` and `--max-rows`. Models whose reports record
  different commits are evaluated in separate runs. Every read is pinned to that commit.
- The rows read are kept in the datasets cache on the VM (`schu-colab-hub/`), one copy per address,
  commit, files and `--max-rows`; a run that finds them reads nothing else from the Hub besides the
  API answer. A read that fails names the file, the commit and the failure, keeps nothing, and says to
  run the same command again only for a network failure.

`distill NAME SCRIPT [--id ID] [--wait] -- ARGS` syncs the scripts to `/content/.schu-colab/distill/`
(and the Hub access module they share with `benchmark` to `/content/.schu-colab/hub/`), checks ARGS
with the script's own parser on the local computer, and starts the job (id `SCRIPT-HHMMSS-xxxx` by default; `job logs|wait|kill` work on it). `--wait` prints the log until the job ends and exits with its exit code.
`-- --help` prints the script's arguments and starts nothing. `--data` is a folder `datasets.load_dataset`
reads (a dataset repo, or parquet, jsonl, csv, txt or zipped txt files), or a `hf:` address. Its rows
are in one of three layouts, detected from the columns and the first rows: `sharegpt` (a list of `{from, value}`) or
`messages` (a list of `{role, content}`), rendered with each model's chat template, or `text` (a string
in a column named `text`, tokenized as it is, with no template and no assistant turns). A text row is one
document, cut at `--max-seq` tokens. `--format sharegpt|messages|text` and `--column NAME` override the
detection; a layout it cannot tell, or a row of another shape among the first 512, is an error that lists
the columns. A chat row with a speaker other than system, user and assistant (such as `tool`) or a turn
without text is skipped; each script logs the skipped count and the first reason, and stops when more
than half the rows are skipped. 1000 rows (at most a tenth of the rows read) are held out: the rows
read are cut into that many equal stretches and one row is drawn from each with a fixed seed, so the
three scripts hold out the same rows whatever their `--seed`. `prune` never reads them, `train` trains
only on the other rows (and scores a few held-out rows to log progress), `evaluate` reads only them.
`prune.json`, `train.json` and `evaluate`'s report record the dataset (rows read, the count, bytes and a
hash of the names and sizes of the data files read, and how the held-out rows were drawn; for a `hf:`
address also the commit and the rows taken from each file, so a folder and a Hub dataset never match);
`train` and `evaluate` refuse a model whose report records other `--data`, layout, `--max-rows` or dataset, and a
model whose report records no dataset is refused (prune it again). `train --resume` checks its
checkpoint the same way.

- `prune` removes `--fraction` (default 0.25, rounded to the nearest count, a half up: 30 layers lose 8)
  or `--remove N` layers as one contiguous block, never one of the first `--keep-first` (default 1) or
  the last `--keep-last` (default 1) layers. With `--choose loss` (the default) it runs the model with
  each allowed block skipped in turn and removes the one that gives the lowest mean token loss on
  `--choose-rows` rows (default 64). With `--choose distance` it removes the block with the smallest
  mean angular distance, `arccos(cos)/pi`, between the last token's hidden state entering the block and
  leaving it, over `--samples` rows (default 256); the distances are measured in both cases.
  `--layers A-B` removes that block instead. It saves the model (float32) and tokenizer with
  `save_pretrained`, loadable with `AutoModelForCausalLM` and no custom code, after updating
  `num_hidden_layers` and the per-layer config lists (keys holding `layer`, such as `layer_types`), and
  writes `prune.json`: the distance and loss of every block, the chosen one and the rule that chose it,
  `keep` (the original indices of the kept layers, in order), the layer and parameter counts before and
  after, and a check that the saved folder loads every weight and equals the pruned model.
- `prune --choose greedy` drops one layer per round instead of a block: each round scores the loss on the
  same `--choose-rows` rows with each remaining unprotected layer skipped in turn and drops the one with
  the lowest (the lower layer on a tie; a non-finite loss is never picked), so the removed layers need not
  be adjacent. It needs a stop rule, `--max-drops N`, `--max-loss X` or `--max-loss-ratio R` (R >= 1,
  times the teacher's loss on the same rows); with several, the first reached ends it, and a loss rule
  stops before the drop that would exceed it. `--fraction`, `--remove` and `--layers` set a block size and
  are refused with it, as the stop rules are without it. A threshold below the teacher's own loss, or a
  first round with no drop under the threshold, stops the script with nothing saved. `prune.json` adds
  `removed.layers`, `removed.order` and `removed.runs` and a `greedy` record: the teacher's loss, the
  thresholds, every round's candidates and losses, and why it stopped; the log prints one line per round.
- `train` trains every weight of the student (float32, under `--precision` autocast) against the frozen
  teacher. Per real token the loss is `T^2 KL(teacher || student)` of the next-token distributions, plus
  the cosine distance between student and teacher hidden states, plus optional cross-entropy on the
  data, each with its weight flag. The hidden states are paired through `keep` in the student's
  `prune.json` (by default the state entering the first student layer after each removed block, and the
  last layer's output); the hidden-state loss is the mean over these pairs, so each pair's share shrinks
  as the number of separate gaps grows. `--hidden-weight 0` trains without `prune.json`. Teacher and student must share
  the vocabulary. The budget is `--minutes` of the training loop (checkpoint writing not counted)
  and/or `--steps`, whichever ends first; the learning rate warms up, then follows a cosine over the
  rest of the budget. The best `--lr` (default 2e-4) differs between models: compare short runs at a
  few rates on the held-out loss. Checkpoints go to `OUT/checkpoints/` (the last 2 kept; after a slow
  write the next one waits longer, so writing takes at most about a tenth of the training time);
  `--resume` continues the newest one that loads, with the time already trained counted against
  `--minutes`. At the end the student is saved to `--out`
  (`save_pretrained`, float32, with the tokenizer and `prune.json`) and `OUT/train.json` holds the
  arguments, the loss and held-out histories and the checkpoint paths.
  `schu-colab distill NAME train -- --help` lists every argument and its default.
- `evaluate` scores each `--model` on `--rows` (default 200) of the held-out rows, evenly spaced among
  them: mean next-token cross-entropy and perplexity over all tokens and over the tokens of assistant
  turns (each assistant message and the end-of-turn token after it), token counts, assistant messages
  not found in the rendered text, parameter counts and seconds, plus greedy answers to five fixed chat
  prompts. For `text` rows the assistant score is null, with the reason in the report. A tokenizer
  without a chat template continues the prompts as raw text. It writes `--out` (JSON) and prints a
  table; a dataset too small for held-out rows is an error.

`prune`, `train` and `evaluate` take `--max-seq` (default 512), `--precision fp32|bf16|fp16` (default fp32 for `prune`
and `evaluate`; weights stay float32) and `--template-arg KEY=VALUE` for the chat template (such as
`enable_thinking=false`).

A killed training job continues from its last checkpoint with the same command plus `--resume`. To
survive the loss of the VM, copy the checkpoints to the local computer while it runs; on a new
session with the teacher, the student folder and the data in place (`setup`, then `prune` again or a
`sync` of the student folder), copy them back and resume:

```bash
schu-colab sync gpu1 smol-checkpoints /content/students/smol-distilled/checkpoints --back
schu-colab sync gpu2 smol-checkpoints /content/students/smol-distilled/checkpoints
schu-colab distill gpu2 train --id train2 -- --teacher /content/models/SmolLM2-135M-Instruct --student /content/students/smol-pruned --data /content/data/FineTome-100k --out /content/students/smol-distilled --minutes 10 --resume
```

In Python:
`Session(NAME).distill("prune", [...args], id=None)` returns the job's `JobStatus`.

To score the teacher and its students on lm-evaluation-harness tasks, see [Benchmarks](#benchmarks);
`schu-colab distill NAME benchmark` is the same command as `schu-colab benchmark NAME`.

## Benchmarks

`schu-colab benchmark` scores causal language models on lm-evaluation-harness tasks on a GPU session, as a
detached job, after `setup NAME --preset lm-eval` (lm-eval installed under pip constraints that keep every
package of the image as it is). With one `--model` the report gives each score with its stderr; with
several, every later model is compared with the first.

```bash
schu-colab setup gpu1 --preset lm-eval
schu-colab benchmark gpu1 -- --help                        # the script's arguments
schu-colab benchmark gpu1 --id bench1 -- --model HuggingFaceTB/SmolLM2-135M --tasks quick --out /content/bench/smollm2.json
schu-colab job wait gpu1 bench1 --timeout 540
schu-colab pull gpu1 /content/bench/smollm2.json
schu-colab benchmark gpu1 --id bench2 -- --model /content/models/SmolLM2-135M-Instruct --model /content/students/smol-pruned --model /content/students/smol-distilled --tasks quick --out /content/students/bench.json
```

- `--model` is a folder on the VM or a Hugging Face model repo id: a path that exists on the VM is a
  folder, read from its files only, so a folder of that name under `/content` (the job's working folder)
  wins over a repo id. A repo id is checked with the Hub API, without a token, before anything loads: a gated,
  private or unknown repo, an adapter (`adapter_config.json`) and a `@REV` suffix are refused, naming the
  model; when the API cannot be reached, the script stops and says so. A repo loads at the commit the API
  lists (the report records it) and downloads into the Hugging Face cache on the VM.
- `--trust-remote-code` (off by default) runs the code a model's repository or folder ships (the
  `auto_map` of its `config.json` or `tokenizer_config.json`) to load an architecture transformers does
  not have; the log says per model whether it runs such code, and the report records it. An `auto_map`
  entry that takes code from another repository is refused. Without the flag, such a model is refused
  naming the flag before any weights load; an error inside that code names its file, its line and the
  transformers version.
- `--tasks` takes group names and any lm-eval task, group or tag names, comma-separated
  (`--tasks quick,sciq`): `quick` is boolq, piqa, truthfulqa_mc2, arc_easy, winogrande, hellaswag,
  openbookqa, arc_challenge and lambada_openai, zero-shot; `long` is mmlu and gsm8k, five-shot. A task
  named by itself takes lm-eval's default shots; `--num-fewshot N` sets them for every task. A tag (such
  as `ai2_arc`) gives one row per task. A task that two names stand for is scored once; when they would
  give it different shot counts, or two groups share only some tasks, the script stops and names them.
- Before any model loads, the Hub dataset of every task is checked with the Hub API, without a token:
  a gated, private or unknown one is refused, and so is a task with no Hub dataset repo to check (a
  Python-class task, or one on a `datasets` file builder). The message names each task and the `--tasks`
  that run all the others (a group that lost a task is given as its other tasks).
- Every model is scored with the same prompts (no chat template), in one dtype (`--precision`, default
  fp32) and one batch size (`--batch-size`, default 32), on the full test sets. A run out of GPU memory is
  run again at half the batch size; out of memory at batch size 1 stops the job, naming what to try.
  The report records each model's batch size per run and notes a smaller one. In bf16 or fp16, and with `--batch-size auto` (a probe per model, at most
  `--max-batch-size`), a score depends on which documents share a batch (a note on a smaller batch
  size then says so). An
  architecture without sdpa attention is loaded with eager attention, noted in the report. `--limit N`
  scores only the first N documents of each task (of each subtask of a group such as mmlu): a quick
  check, not comparable with full runs.
- `--out` holds per task the shots, the headline metric, the dataset, the documents scored and the
  chance level (and, where every document offers the same answers, as in boolq, the majority-class
  rate); per model the string given, folder or Hub, the commit, the batch sizes, the attention, each
  score with its stderr and, when several models are given, for every model after the first the difference from
  the first with a paired stderr over the same documents (none, with the reason, when the models scored
  different documents, the metric is not a per-document mean, or a group averages its subtasks equally); the settings, package versions and seconds.
  lm-eval's own results of each model are next to it (`OUT.N-LABEL.lm-eval.json`, LABEL the folder's or repo's last part), with the per-document
  values of the headline metric instead of the full sample records.

In Python: `Session(NAME).benchmark([...args], id=None)` returns the job's `JobStatus`.

## Command log and replay

```bash
schu-colab log                                     # the session names logged, with their runs
schu-colab log gpu1 [--run N]                      # the steps of a run (default the latest)
schu-colab log gpu1 --save exp.yaml                # a replay file (.yaml or .yml); .sh: a shell script
schu-colab replay exp.yaml gpu2 --dry-run          # the steps and warnings; nothing runs
schu-colab replay exp.yaml gpu2 [--from N]         # run the steps on gpu2, which must exist
```

schu-colab logs the commands that change a session in `~/.local/share/schu-colab/log/NAME.jsonl` beside the
ledger (folder mode 0700, files 0600): `new`, `setup`, `run`, `job start`, `job kill`, `serve`, `push`, `sync`
(towards the VM), `distill` and `benchmark` (not their `-- --help`), and `stop`, which ends a run. A run is one
life of the name: from `new` to `stop` for a session schu-colab created, otherwise from the first logged
command to a `stop` or to another VM under the name; runs without steps are not listed or numbered. A command
writes a line when it begins (time, the argument list as given, `cwd`, the schu-colab version and git commit,
the local files it reads) and one when it ends (ok, seconds, the job it started and the command line it ran on
the VM); one with no end line, or ended by Ctrl-C, SIGTERM or SIGHUP, is interrupted. Local files a step reads
(recipes, `push` and `sync` sources without the `--exclude` and `--protect` paths) are recorded by SHA-256
(up to 256 MiB; larger ones by names and sizes). `log/blobs/` holds copies of the small pushed and synced
files and recipes (up to 1 MiB each), the compiled setup scripts and the shipped VM scripts of `distill` and
`benchmark`. The log folder only grows; it may be deleted. A command that cannot be logged still runs; a
warning says so.

`log NAME` numbers the steps of a run ("log step N"); a saved file numbers its own steps from 1, which is what
`replay --from N` takes. `--save` (mode 0600; a `.sh` file 0700) leaves out failed steps, a detached job that
ended with another exit code, and steps interrupted before they started a job (`--failed` keeps them; `job
kill` is always left out), and refuses an existing file unless `--force`. While the run goes on, `--save` asks
the session for the jobs whose end is not logged. A `distill ... train` with `--minutes M` saves as `--steps N`
when its step count is known: read from its `train.json` when it ran with `--wait`, or at `--save` while the
run goes on. Command lines may contain secrets: check the file before sharing it. The YAML file holds the format
number (`schu_colab_replay: 1`), the recorded machine (hardware, shape), the schu-colab commit, and the steps:
each `command` is the argument list with `{name}` in place of the session name (a literal `{name}` is saved as
`{{name}}`), with `files` (path to digest) and `replay_with` (the `--steps` substitution) where they apply. It
can be edited by hand. The shell file runs the same commands with `bash FILE NAME`, waiting for each job,
without any checks.

A replay file is code: `replay` runs every command in it, and `push` and `sync` read local files. Replay only
files you trust; `--dry-run` lists what would run and the local paths each step reads.

`replay` never creates a session: a NAME that `colab sessions` does not list is refused, naming the `new`
command for the recorded machine. Before the first step it checks every step's command and recipes, the local
files (missing: refused; changed: a warning), the hardware (different: a warning), job ids given twice, and in
one call to the session: job ids it already has, `distill train --out` folders holding checkpoints (without
`--resume`) and `serve` names of ended jobs (refused; a running one is a warning). `--new-ids` drops the `--id`
of every job step (words inside remote commands that name a job id stay as they are). The steps run in order
through the same commands, so they are logged; `distill` and `benchmark` get `--wait` and a `job start` is
waited for, so every job ends before the next step. The first failing step stops the replay (`ok: false`, with
the results so far) and gives `--from N` to go on from there; Ctrl-C names the job that goes on running.
Relative paths are read from the folder `replay` runs in.

A replay runs the same commands; it does not reproduce the environment. The Colab image and its packages
can differ from the recorded run; Hugging Face content not pinned to a commit can differ; GPU arithmetic
differs slightly between runs and machines; files on the VM that the steps did not make are not checked.
