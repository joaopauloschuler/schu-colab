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
schu-colab doctor      # colab CLI, signed in, SSH key, ssh/rsync; each FAIL has a fix line
```

## Rules

- **Name every session yourself** (`new NAME`); every command takes NAME. Nothing picks one for you.
- **Nothing stops by itself. You stop what you start** (`schu-colab stop NAME`), also after an error.
- **GPU sessions bill** (`schu-colab list` shows each session's rate). A CPU High-RAM session is cheap;
  use it for any work that needs no GPU.
- **An L4 is not always free.** On HTTP 503 `new` tries up to 4 times (pauses of 30, 60 and 120 s),
  then fails; try later, or do the non-GPU work on `--gpu CPU --high-mem` meanwhile.
- **Never use Hugging Face tokens.** `setup` downloads only ungated files.
- **Colab can end a session used only over SSH** (its kernel looks idle). Between experiments on a
  GPU, `schu-colab keepalive NAME` keeps the kernel active (one tiny `colab exec` every 7 min, for at
  most `--hours`, default 8). **It keeps the session billing**:
  end it with `schu-colab keepalive NAME --stop`; `stop NAME` ends it too.
- **Check the cost** with `schu-colab cost` before you finish; `schu-colab list` shows what runs.
- Every error prints `next:` with the command to run next.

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
schu-colab job wait gpu1 work                       # exits with the job's exit code
schu-colab pull gpu1 /content/proj/out ./out
```

A job survives a dropped connection; `job status`, `job list`, `job kill` work on it.

(d) Keep an L4 between experiments, then end the keepalive:

```bash
schu-colab keepalive gpu1 --hours 4                  # background; prints the rate and the most units it can cost
schu-colab keepalive gpu1 --status                   # last line: ok rtt=..., skip-recent, gone, ...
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
```

`prune --choose greedy --max-drops N` drops one layer per round instead of a block (the one whose removal
gives the lowest loss); `--max-loss X` or `--max-loss-ratio R` (times the teacher's loss) stop it earlier,
and at least one stop rule is required. `train` works the same on its student:

```bash
schu-colab distill gpu1 prune --wait -- --model /content/models/SmolLM2-135M-Instruct --data /content/data/FineTome-100k --out /content/students/smol-greedy --choose greedy --max-drops 8 --max-loss-ratio 1.5
```

The shipped recipes `recipes/distill-smollm2-135m.yaml`, `recipes/distill-qwen3-0.6b.yaml` and
`recipes/distill-granite-4.0-350m.yaml` download the model to `/content/models/` and FineTome-100k. Qwen3
takes `--template-arg enable_thinking=false` (it sets the generation prompt of `evaluate`'s answers);
pass it to all three scripts.

The scripts read three dataset layouts, detected from the columns: `sharegpt` (`{from, value}` lists),
`messages` (`{role, content}` lists) and plain `text` (no chat template; `evaluate`'s assistant score is
null). `--format sharegpt|messages|text` and `--column NAME` override the detection; `--max-rows N` reads
only N rows (give all three scripts the same N; `train` and `evaluate` refuse a model from a run on other
rows or another dataset, and a model whose report records no dataset: prune it again). Chat rows with
other speakers (such as `tool`) are skipped and counted. The
`recipes/dataset-*.yaml` recipes each download one dataset to `/content/data/` (smol-smoltalk, smoltalk,
smoltalk2, The-Tome, three cosmopedia-v2 sizes, slimorca and TinyStories); the README lists their layouts.
smoltalk has one folder per config: `--data /content/data/smoltalk/data/all` (or `data/<config>`). A
dataset with several splits is read from its `train` split; from a folder of several files `--max-rows N`
takes a share from the start of each file (by rows for parquet, else by size). The held-out rows (1000, at
most a tenth) are drawn evenly across all the rows read, the same in all three scripts.

```bash
schu-colab distill gpu1 prune --wait -- --model /content/models/SmolLM2-135M-Instruct --data /content/data/cosmopedia-v2-textbook-and-howto --max-rows 100000 --out /content/students/smol-text-pruned
```

`--data hf:OWNER/REPO` or `hf:OWNER/REPO/SUBFOLDER` reads a public ungated Hugging Face dataset without
downloading it (quick runs on datasets too large to download); it needs `--max-rows N`. Only parquet
(by row groups, from as few files as the rows need, spread in name order) and JSON lines files are read;
a repo without them is refused, naming its shipped dataset recipe when there is one. A read above a fixed
size is refused: give a lower N or a SUBFOLDER. The commit read and the rows taken from each file go into
the reports; `train` and `evaluate` read the commit their model's report records. The rows read stay in
the datasets cache on the VM, so the same address, commit and `--max-rows` are read once.

```bash
schu-colab distill gpu1 prune --wait -- --model /content/models/SmolLM2-135M-Instruct --data hf:HuggingFaceTB/smol-smoltalk --max-rows 20000 --out /content/students/smol-hub-pruned
```

`distill` syncs the shipped scripts and starts them as jobs (`job logs|wait|kill` work on them); the
reports are `OUT/prune.json`, `OUT/train.json` and the `--out` JSON of `evaluate` on the VM (`pull`
them). `train` writes a checkpoint to `OUT/checkpoints/` every `--save-minutes` (by default a third of `--minutes`, at most 10); after a
`job kill` or a crash, the same `distill ... train` line with `--resume` added continues it, the
minutes already trained counted against `--minutes`. To keep the checkpoints if the VM is lost,
copy them to the local computer:

```bash
schu-colab sync gpu1 smol-checkpoints /content/students/smol-distilled/checkpoints --back
```

To score the teacher and its students on lm-evaluation-harness tasks, use (g); `distill NAME benchmark` is
the same command as `benchmark NAME`.

(g) Benchmark language models on lm-evaluation-harness tasks. `--model` is a folder on the VM or a public
ungated Hugging Face model repo id (repeat it; every later model gets its difference from the first with a
paired stderr; one model gets its scores with their stderr):

```bash
schu-colab setup gpu1 --preset lm-eval
schu-colab benchmark gpu1 --id bench1 -- --model HuggingFaceTB/SmolLM2-135M --tasks quick --out /content/bench/smollm2.json
schu-colab job wait gpu1 bench1 --timeout 540        # repeat until it ends
schu-colab pull gpu1 /content/bench/smollm2.json
schu-colab benchmark gpu1 --id bench2 -- --model /content/models/SmolLM2-135M-Instruct --model /content/students/smol-pruned --tasks arc_easy,piqa --out /content/students/bench.json
```

A path that exists on the VM is a folder, read from its files only (it wins over a repo id of that name);
anything else is a repo id, checked with the Hub API (no token) before anything loads: a gated, private or
unknown repo, an adapter and a `@REV` suffix are refused, naming the model. A repo loads at the commit the API
lists (recorded in the report). A model whose architecture or tokenizer is code from its repository needs
`--trust-remote-code` (that code then runs on the VM; the refusal names the flag; code from another
repository is refused).
`--tasks` mixes the groups `quick` (nine zero-shot multiple-choice tasks) and `long` (mmlu, gsm8k,
five-shot) with any lm-eval task names (`--tasks quick,sciq`); `--num-fewshot N` sets the shots of all.
Before any model loads, tasks on gated or private datasets and tasks with no Hub dataset repo to check
(Python-class tasks, file builders) are refused, with the `--tasks` that run the others. Scores use fp32
and `--batch-size 32` by default; a run out of GPU memory is run again at half the batch size and the
report notes it; bf16 or `--batch-size auto` make scores depend on the batch composition.
`--limit N` (the first N documents per task) is a quick check only; leave it out for real scores.
`Session("gpu1").benchmark([...args], id=None)` is the Python form.

(h) Save what ran on a session and run it again. schu-colab logs every command that changes a session
(`new`, `setup`, `run`, `job start|kill`, `serve`, `push`, `sync`, `distill`, `benchmark`; `stop` ends the run):

```bash
schu-colab log gpu1                                  # the steps of its latest run (--run N for an older one)
schu-colab log gpu1 --save exp.yaml                  # steps that succeeded; .sh writes a shell script instead
schu-colab replay exp.yaml gpu2 --dry-run            # the steps and warnings; nothing runs
schu-colab replay exp.yaml gpu2                      # gpu2 must exist: replay never creates a session
```

Command lines may contain secrets: check a saved file before sharing it. A replay file is code: `replay` runs
every command in it and `push`/`sync` read local files, so replay only files you trust (`--dry-run` lists the
commands and the local paths they read). In the YAML file the word `{name}` is the session; edit it by hand as
needed (`replay` refuses a job `--id` the session already has, unless `--new-ids`, and a `train` `--out` that
holds checkpoints there). `log/blobs` beside the log holds copies of small pushed and synced files and recipes. A `distill ... train --minutes M` is saved as `--steps N` when its step count is
known. `replay` checks every step first (local files missing: refused; changed, or other hardware: a
warning), waits for every job, stops at the first failing step and names `--from N` to go on. It does not
reproduce the environment: the Colab image and its packages, Hub content not pinned to a commit and GPU
arithmetic can differ.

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
`{"ok": false, "error": ..., "next": ...}`. `run` and `job wait` exit with the remote exit code.
