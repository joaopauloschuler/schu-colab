# schu-colab for agents

schu-colab drives Google Colab VMs from the local computer (the one where schu-colab runs):
sessions, commands over SSH, files, detached jobs, services with port forwards, setup recipes, and a
cost ledger. It wraps Google's `colab` CLI.

## Install

```bash
pip install -e ~/app/schu-colab     # or the path of your schu-colab checkout
schu-colab guide                    # prints this page
```

## Check the local computer

```bash
schu-colab doctor       # colab CLI, signed in, SSH key, ssh/rsync; each FAIL has a fix line
schu-colab doctor NAME  # also SSH to NAME, the colab exec lock of NAME, leftover colab calls for NAME
```

## Rules

- **Name every session yourself** (`new NAME`); every command takes NAME. Nothing picks one for you.
- **Nothing stops by itself. You stop what you start** (`schu-colab stop NAME`), also after an error.
- **GPU sessions bill** (`schu-colab list` shows each session's rate: the one `colab usage` reports when the account
  has one active session, marked `(colab usage)`; else schu-colab's table, where an L4 is 2.73 units/h). Use a CPU
  High-RAM session for any work that needs no GPU.
- **Age and time left**: `list`, `status` and `cost` show each running session's age (from `new`; unknown for a session
  schu-colab did not create) and, for an L4, the hours left before Colab's limit on continuous run, 24 h for an L4 as
  observed. It is no guarantee (Colab ended an L4 after 12.56 h on 2026-12-04); other accelerators show the age only.
  `job start`, `setup` and `new --reuse` warn on stderr when less than 2 h is left; plan a long run to fit.
- **An L4 is not always free.** On HTTP 503 `new` tries up to 4 times (pauses of 30, 60 and 120 s),
  then fails; try later, or do the non-GPU work on `--gpu CPU --high-mem` meanwhile.
- **Never use Hugging Face tokens.** `setup` downloads only ungated files.
- **Spell options in full** (`--route`, not `--rout`): schu-colab refuses abbreviations, so the command log and
  `replay` read every option by its one spelling.
- **Colab can end a session used only over SSH** (its kernel looks idle). Between experiments on a
  GPU, `schu-colab keepalive NAME` keeps the kernel active (one tiny `colab exec` every 7 min, for at
  most `--hours`, default 8; skipped when another `colab exec`, `colab upload` or `colab download` of NAME
  ended within those 7 min (each writes a line to the colab CLI's history file, which the keepalive watches), or
  when another schu-colab command holds NAME's `colab exec` lock at that moment; when one process has held that
  lock at every ping for 35 min, `keepalive NAME --status` warns with its pid: it may be stopped (Ctrl-Z) or hung,
  see `schu-colab doctor NAME`; the keepalive never breaks the lock). **It keeps the session billing**:
  end it with `schu-colab keepalive NAME --stop`; `stop NAME` ends it too.
- **Check the cost** with `schu-colab cost` before you finish; `schu-colab list` shows what runs.
- **Colab can end a session by itself** (an L4 after 12.56 h on 2026-12-04; every file on its VM, job logs included,
  went with it). schu-colab keeps a copy of every job log it reads (`job logs`, `--follow`, `job wait`, `run` over the
  kernel route, `setup`) under `~/.local/share/schu-colab/job-logs/` (mode 0600; 32 MiB per job, 256 MiB in all,
  oldest removed first; `SCHU_COLAB_LOG_COPIES=off` turns it off); after the session ended, `schu-colab job logs NAME ID`
  prints that copy and says on stderr how far it reaches. A copy holds one run of a job: an id used again replaces
  it. Once NAME was created again, its 'no job' error names the copies of the earlier session; read one with
  `schu-colab job logs NAME ID --copy START`.
  **Exit 69** means exactly: the session ended without a `schu-colab stop` (Colab ended it, or `colab
  stop` or the Colab web page did), or it can no longer be reached from this computer. Ended: two listings of `colab
  sessions` 5 s apart show neither it nor its machine under another name, or Colab lists another machine under its
  name, or `colab exec` says it "appears to be lost" and `colab sessions` cannot be read. Not reached: `colab exec`
  says it "appears to be lost" while Colab still lists it under its name. Every command that waits on a session (`job
  wait`, `job logs --follow`, `run`, `setup`, `replay`, `serve`) and `status NAME` then end with exit 69 and an error
  that says when the session was last seen answering and first seen missing, which job log is lost, and `next:
  schu-colab cost NAME` (`--json`: `kind: gone`, `last_seen`, `missing_since`). They read `colab sessions` once a
  minute while they wait and at once when a poll fails; when `colab sessions` fails, or prints neither sessions nor
  its "No active sessions" line, they keep waiting, say so once on stderr, and give up after 30 min (exit 2). Exit 2,
  not 69, for a session `schu-colab stop` stopped or is stopping (`kind: stopped`, `next: schu-colab new NAME ...`),
  and for a session whose machine Colab still lists without its name, as `[?] ENDPOINT` (`kind: listed-without-name`):
  the colab CLI has dropped its record of it, so nothing on this computer reaches or stops it, it may still bill, and
  `cost` counts it as running; stop it on the Colab web page (Runtime > Manage sessions). `new NAME` refuses then
  (also with `--reuse`), since it would be a second billed machine; `--another-machine` creates it anyway. A keepalive
  of NAME goes on, logs `skip-unnamed` and sends no ping (no `colab exec` reaches NAME). `schu-colab watch NAME`
  blocks until Colab no longer lists NAME, then exits 69 the same way; it runs no cell, so it neither keeps the
  session alive nor extends its billing (use it instead of `sleep N; schu-colab cost NAME` in the background; its
  `--every` and `--timeout` take a unit: `30m`, `3h`). `cost`, `list` and `status` say `ended by Colab between T1 and
  T2` for every end without `schu-colab stop`; `cost` counts the hours up to T1.
- Every error prints `next:` with the command to run next.
- **SSH refused with "Already-active SSH session (HTTP 429)"**: Colab allows one SSH connection per session
  and can keep counting one whose network path died. `schu-colab ssh NAME --reset` tries a new connection and,
  only while Colab refuses it, ends the SSH connections to NAME on the VM (one from another computer too) and
  the leftovers on the local computer, then reconnects. A `run`, `push`, `pull` or `sync` in flight starts its
  call again from the start; port forwards end; detached jobs and services keep running.
- **SSH refused with "Forbidden (HTTP 403)"** (seen on new L4 and CPU sessions since 2026-12-03; cause
  unknown): `ssh NAME --reset` does not help. `run`, `job`, `push`, `pull`, `sync`, `setup` and `replay` then go
  through `colab exec`, `colab upload` and `colab download` by themselves (the kernel route; stderr says `route: kernel`,
  `--json` has `route`); `--route kernel` (or
  `SCHU_COLAB_ROUTE=kernel`) picks it on purpose. A `run` there starts detached on the VM and its output
  (stdout and stderr together) arrives in pieces; after `--timeout` or Ctrl-C it goes on running there, and the
  note on stderr names its id: `schu-colab job kill NAME RUN_ID` stops it, `job logs NAME RUN_ID` reads it. A new
  `run` there deletes the run folders that ended 24 h ago. Jobs keep one layout on both routes; `job logs
  --follow` and `job wait` end with exit 2 on a job whose runner died or that never started. One `colab exec`,
  `colab upload` or `colab download` per session runs at a time from this computer (the keepalive and
  `ssh NAME --reset` take the same lock); a caller that waits more than 5 s says on stderr which pid holds the
  lock. Each such call has a time limit at which schu-colab kills it; one left over by a killed schu-colab
  command or typed by hand can block later cells: `schu-colab doctor NAME` lists those older than 35 min (pid,
  age, command line) that no holder of NAME's lock awaits (after this computer slept, a call a schu-colab command
  still waits for looks old but is in use), and `schu-colab doctor NAME --end-leftovers` ends them (never a call
  in use). The colab CLI copies every cell's code and output into `~/.config/colab-cli/history/NAME.jsonl` on
  this computer, with no limit and no switch to turn it off: each cell adds 2 to 4 KB, and a log read adds about
  1.3 times its gzip-compressed size (a 1 MB training log about 0.3 MB). schu-colab never deletes that file.
  What lands there: a `run` or `job start` command line in plain text (its cell holds it) and its output (a log
  read gzip-compressed and base64-encoded: not readable with grep, but decodable); for `setup`, the job id, the
  start lines, the VM path of the script, the script's fixed first 200 bytes (status) and its log (compressed so;
  the `###` lines name each item, a `run` line by its first 60 characters). Not the setup script: `colab upload`
  sends it as a file (a 0600 temporary file here, deleted afterwards) to
  `/content/.schu-colab/commands/`, writing only the two paths; the start cell deletes that file, and the
  job's `cmd` keeps the script on the VM as over SSH. A credential in a recipe stays out of that file unless a
  `run` line's first 60 characters or an item's output show it. schu-colab's own command log
  (`~/.local/share/schu-colab/log/`, mode 0600) keeps every logged command line and the compiled setup
  script on both routes.
  `push`, `pull` and `sync` there compare SHA-256 computed on both computers and copy only new and changed files,
  in one archive sent in parts of 32 MiB, checked by SHA-256 and deleted on both computers afterwards; `pull`
  refuses a symlink that points outside the folder it copies, and `sync` refuses patterns with `\` or
  `[[:class:]]` (each an error with its `next:`). The VM side reuses the SHA-256 of a file whose size and time
  did not change (as rsync's quick check): a VM file changed with the same size and time is seen only with
  `--sha256` on `push` or `pull`. A source file that vanishes during the copy is skipped and listed under
  `vanished` (the command succeeds); one that cannot be read is an error that names it. Each file is written
  under a temporary name and renamed, so a cut copy keeps the old file. `pull` refuses a VM folder without its
  owner's read and search bits (or a file without read); `next:` is the `chmod u+rX` to run there. Names are
  compared case-sensitively, so on a case-insensitive local file system (vfat, ntfs) the outside-symlink check
  of `pull` can be fooled. `setup` there runs the same job with the same markers (a setup cut over one route goes
  on over the other); short cells read its log, so its `###` lines arrive late (the pause between reads grows to
  10 s while the log is quiet). `replay` reaches NAME
  once and gives its steps `--route kernel`; `serve`, `forward`, `distill` and `benchmark` still need SSH, and a
  replay stops at such a step, naming `--from N`; a replay's wait for a job follows its step to the kernel route
  when Colab refuses SSH in the middle of the replay. `log NAME` marks steps that took the kernel route; saved files
  leave `--route` out, and a saved `.sh` calls `schu-colab`, so its steps take the kernel route by themselves.

## Recipes

(a) A CPU High-RAM session runs a script:

```bash
schu-colab new cpu1 --gpu CPU --high-mem
schu-colab push cpu1 script.py                      # -> /content/script.py
schu-colab run cpu1 --timeout 3600 -- python3 script.py
schu-colab stop cpu1
```

(b) An L4 with ComfyUI served and forwarded to `127.0.0.1:8188` on the local computer:

```bash
schu-colab presets                                  # the shipped presets, their options, what they install
schu-colab new gpu1 --gpu L4
printf 'hf:\n  - {repo: Comfy-Org/Qwen-Image, file: split_files/vae/qwen_image_vae.safetensors, dest: /content/ComfyUI/models/vae/}\n' > models.yaml
schu-colab setup gpu1 --preset comfyui --preset gpu-webgl models.yaml
schu-colab serve gpu1 --port 8188 --cwd /content/ComfyUI -- python main.py --listen 127.0.0.1 --port 8188 --disable-auto-launch
schu-colab forward gpu1 8188
curl -s http://127.0.0.1:8188/system_stats
```

`forward NAME PORT --bind 0.0.0.0` (or `serve ... --bind ADDRESS`) lets other computers on the network
open the service through the local computer: the port is then unprotected (ComfyUI has no login), the
command prints a warning and the URLs, and `forward NAME PORT --cancel` undoes it. Use it only when
the user asks for it; docs/comfyui-from-another-computer.md walks through it, a VirtualBox NAT guest
included. On a CPU session add `--cpu` to ComfyUI's command.

A recipe file has the keys `apt`, `pip`, `git` (`{url, dest, ref, requirements}`), `hf`
(`{repo, file, dest, type}`: an ungated model or `type: dataset`; without `file` the whole repo; an
optional `dest` gets a link), `url` (`{url, dest, sha256, extract}`: an https archive checked with sha256 and
unpacked into `dest`) and `run`, an optional one-line `description` and `apt_recommends: true` (install
its apt packages with their recommended ones); done items are skipped the next time.
docs/recipes.md is the full reference.
`schu-colab setup cpu1 --preset lazarus` installs Free Pascal (`fpc`), Lazarus (`lazbuild`), git-lfs,
subversion, zip and unzip from Ubuntu's apt packages, with their recommended packages (`gdb` among them).
`schu-colab setup gpu1 --preset unsloth` (a GPU session) installs Unsloth for LLM fine-tuning as its
official Colab notebooks do (`pip --no-deps`, so Colab's torch stays, then `unsloth install-kernels`). It
replaces the image's transformers, huggingface_hub and datasets with the versions Unsloth's notebooks
pin (these win over a recipe's pip items) and downloads no model.
`schu-colab setup gpu1 --preset lm-eval` installs the lm-evaluation-harness for `schu-colab benchmark NAME`
under pip constraints that keep every package of the image (torch, transformers, datasets among them).

(c) Push a project, run a long job detached, follow it, pull the results:

```bash
schu-colab push gpu1 ./proj /content/proj
schu-colab job start gpu1 --cwd /content/proj --id work -- python3 run.py
schu-colab job logs gpu1 work --follow             # Ctrl-C leaves the job running
schu-colab job wait gpu1 work                       # exits with the job's exit code; 69 if the session ended
schu-colab watch gpu1 --every 1m                    # in the background: exits 69 when gpu1 ends without stop
schu-colab pull gpu1 /content/proj/out ./out
```

A job survives a dropped connection; `job status`, `job list`, `job kill` work on it.

(d) Keep an L4 between experiments, then end the keepalive:

```bash
schu-colab keepalive gpu1 --hours 4                  # background; prints the rate and the most units it can cost
schu-colab keepalive gpu1 --status                   # running or not, pings sent and skipped (and why), last log line
schu-colab keepalive gpu1 --stop                     # the session keeps running until `stop gpu1`
```

(e) Stop and check the cost:

```bash
schu-colab stop gpu1                                # also ends its keepalive, SSH master and forwards
schu-colab cost gpu1                                # hours, units, account balance
schu-colab list                                     # "no sessions" when nothing is left
```

(f) Distil a small language model (below 1B parameters): prune some of its layers, train the shorter
model to reproduce the original, and compare them on held-out rows:

```bash
schu-colab setup gpu1 recipes/distill-smollm2-135m.yaml
schu-colab distill gpu1 prune -- --help              # the script's arguments (also train, evaluate)
schu-colab distill gpu1 prune --wait -- --model /content/models/SmolLM2-135M-Instruct --data /content/data/FineTome-100k --out /content/students/smol-pruned
schu-colab distill gpu1 train --id train1 -- --teacher /content/models/SmolLM2-135M-Instruct --student /content/students/smol-pruned --data /content/data/FineTome-100k --out /content/students/smol-distilled --minutes 10
schu-colab job wait gpu1 train1 --timeout 540        # repeat until it ends; job logs gpu1 train1 shows progress
schu-colab distill gpu1 evaluate --wait -- --model /content/models/SmolLM2-135M-Instruct --model /content/students/smol-pruned --model /content/students/smol-distilled --data /content/data/FineTome-100k --out /content/students/eval.json
schu-colab distill gpu1 prune --wait -- --model /content/models/SmolLM2-135M-Instruct --data hf:HuggingFaceTB/smol-smoltalk --max-rows 20000 --out /content/students/smol-hub-pruned
```

- Give all three scripts the same `--data`, layout and `--max-rows N`, so they hold out the same rows. `train` and `evaluate` refuse a model whose report records another dataset or none; prune it again.
- `--choose greedy` drops one layer per round and needs a stop rule: `--max-drops N`, `--max-loss X` or `--max-loss-ratio R`.
- Qwen3, from `recipes/distill-qwen3-0.6b.yaml`, takes `--template-arg enable_thinking=false` in all three scripts.
- `recipes/dataset-*.yaml` each download one dataset to `/content/data/`; docs/distill.md lists them and their layouts.
- `--data hf:OWNER/REPO[/SUBFOLDER]` reads a public ungated dataset without downloading it and needs `--max-rows N`; a read too large is refused: give a lower N or a SUBFOLDER.
- After a `job kill` or a crash, the same `distill ... train` line with `--resume` continues from `OUT/checkpoints/`.
- `schu-colab sync gpu1 ckpt /content/students/smol-distilled/checkpoints --back` keeps the checkpoints if the VM is lost.
- The reports are `OUT/prune.json`, `OUT/train.json` and `evaluate`'s `--out` on the VM: `pull` them.

docs/distill.md in the schu-colab checkout is the full guide.

(g) Benchmark language models on lm-evaluation-harness tasks:

```bash
schu-colab setup gpu1 --preset lm-eval
schu-colab benchmark gpu1 --id bench1 -- --model HuggingFaceTB/SmolLM2-135M --tasks quick --out /content/bench/smollm2.json
schu-colab job wait gpu1 bench1 --timeout 540        # repeat until it ends
schu-colab pull gpu1 /content/bench/smollm2.json
schu-colab benchmark gpu1 --id bench2 -- --model /content/models/SmolLM2-135M-Instruct --model /content/students/smol-pruned --tasks arc_easy,piqa --out /content/students/bench.json
```

- `--model` is a folder on the VM or a public ungated Hugging Face repo id; repeat it to compare every later model with the first.
- Gated, private or unknown repos and task datasets, adapters and `@REV` suffixes are refused before any model loads.
- A model that ships its own code needs `--trust-remote-code`; that code then runs on the VM.
- `--limit N` and `--pct-limit P` (the first P percent of each task) are quick checks only; leave them out for real scores.

docs/benchmarks.md in the schu-colab checkout is the full guide.

(h) Save what ran on a session and run it again. schu-colab logs every command that changes a session:

```bash
schu-colab log gpu1                                  # the steps of its latest run (--run N for an older one)
schu-colab log gpu1 --save exp.yaml                  # steps that succeeded; .sh writes a shell script instead
schu-colab replay exp.yaml gpu2 --dry-run            # the steps and warnings; nothing runs
schu-colab replay exp.yaml gpu2                      # gpu2 must exist: replay never creates a session
```

- Command lines may contain secrets: check a saved file before sharing it.
- A replay file is code: replay only files you trust; `--dry-run` lists the commands and the local files they read.
- `replay` refuses a job `--id` the session already has unless `--new-ids`.
- The first failing step stops the replay, which names `--from N` to go on.
- `replay --route kernel` (or `auto`, the default, after an HTTP 403) gives every step that has a kernel route
  `--route kernel`; it stops at a `serve`, `distill` or `benchmark` step.
- `log gpu1 --save exp.py` writes a Python script that runs the steps inside any Colab VM without schu-colab
  (`python exp.py [--from N]` there, or a notebook cell); see docs/replay.md for what it cannot carry.
- `--steps 3,7-9` saves only those steps, numbered as `log gpu1` lists them (such as one benchmark job and the
  setup it needs).
- A replay runs the same commands; the Colab image, Hub content not pinned to a commit and GPU arithmetic can differ.

docs/replay.md in the schu-colab checkout is the full guide.

## Python API

```python
from schu_colab import Session, cost, load_recipe, new_session, preset, start_keepalive, stop_keepalive, stop_session

new_session("gpu1", "L4")
with Session("gpu1") as s:
    s.push("proj", "/content/proj")
    s.setup([preset("comfyui"), load_recipe("models.yaml")])
    s.job_start("python3 run.py", cwd="/content/proj", id="work")
    print(s.job_wait("work").exit_code, s.run("nvidia-smi -L").stdout)
    s.pull("/content/proj/out", "out")
start_keepalive("gpu1", hours=2)        # between experiments; stop_keepalive("gpu1") ends it
stop_session("gpu1")                    # also ends the keepalive
print(cost("gpu1").total_units)
```

## JSON

Every command takes `--json` and prints one JSON document with an `ok` key; an error is
`{"ok": false, "error": ..., "next": ...}`, with `kind` when a caller can act on it (`gone`: the session
ended without `schu-colab stop`, exit 69; `stopped`, `listed-without-name`: exit 2). `run` and `job wait` exit with
the remote exit code.
