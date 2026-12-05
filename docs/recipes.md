# Setup recipes and presets: reference

The full rules of `schu-colab setup`: the recipe format key by key, how the setup job runs, and what
each shipped preset installs. The short version is the README section
[Setup recipes](../README.md#setup-recipes).

```bash
schu-colab setup NAME [RECIPE.yaml ...] [--preset P]... [--nodes OWNER/REPO[@REF],...] [--only SECTION]... [--force]
schu-colab presets [PRESET]
```

## Recipe file

A recipe is a YAML mapping (a `.json` file loads too, JSON being valid YAML). Every key is optional;
any other key is an error. The recipe's name is the file's stem. `recipes/example.yaml` is an example.

| key | value |
|---|---|
| `description` | one line on what the recipe is for; not part of any item, so changing it redoes nothing; `setup` does not print it |
| `apt` | list of Debian package names |
| `apt_recommends` | `true` or `false` (default): install this recipe's `apt` packages with their recommended packages |
| `pip` | list of pip arguments, one line each (a requirement spec per entry) |
| `git` | list of `{url, dest, ref, requirements}` |
| `hf` | list of `{repo, file, dest, type}` |
| `url` | list of `{url, dest, sha256, extract}` |
| `run` | list of shell lines |

Each entry is one *item*. A mistake in a recipe is an error before anything runs, naming the file
and the key.

### apt

The `apt` items not done before are installed after one `apt-get update -qq`, with
`DEBIAN_FRONTEND=noninteractive`, in at most two calls:

- `apt-get install -y -qq --no-install-recommends` for the packages of recipes without
  `apt_recommends`;
- `apt-get install -y -qq --install-recommends` for the packages that any recipe with
  `apt_recommends: true` names. A package one recipe asks for with recommends and another without is
  installed once, with them.

A package installed with recommends also counts as done for a later setup that asks for it without
them. A package installed without them is installed again when a recipe asks for it with them; the
log and `schu-colab presets` label that item `apt NAME (with recommends)`. apt adds no recommended
packages to a package that is already installed, so a package installed earlier without them (by
the image or by a recipe without the flag) does not get them.

### pip

All `pip` items not done before go to one `pip install -q` call.

### git

`url` and `dest` are required. The repo is cloned into `dest`; a folder that already holds files
gets the clone around them (the clone is made beside it and its `.git` moved in). `ref` (a branch,
tag or commit) is fetched from `origin` and checked out. `requirements: true` installs
`DEST/requirements.txt` without its `torch`, `torchvision` and `torchaudio` lines, so pip does not
reinstall Colab's builds (pip can still change torch if another requirement demands it). The log
shows the commit checked out.

### hf

Ungated Hugging Face files or whole repos, downloaded without a token.

- `repo` (required) is `OWNER/NAME`. `type` is `model` (default) or `dataset`. `datasets` is refused
  as a model owner (write `type: dataset`).
- `file` is a path inside the repo; without it the whole repo is downloaded.
- A model goes to `/content/hf/<repo>/`, a dataset to `/content/hf/datasets/<repo>/`, so a model and
  a dataset of the same name never meet.
- `dest` (optional) is a folder that gets one symlink: named like the file and pointing at it, or for a whole
  repo named like the repo (the part after `/`) and pointing at its folder (`{repo: o/d, type:
  dataset, dest: /content/data/}` gives `/content/data/d`). A relative `dest` is under `/content`.
  An old link there is replaced; a real file or folder of that name (a model copied there by hand,
  or ComfyUI's own `models/vae/` for a repo `o/vae` with `dest: /content/ComfyUI/models`) is kept
  and fails the item. Without `dest` nothing is linked; the download stays under `/content/hf/`.
- Two `hf` items whose links would have the same path but point at different downloads (a model and
  a dataset `o/d`, the repos `a/x` and `b/x`, or two files of one name, in one `dest`) are an error
  before anything runs. `/content/m`, `/content//m`, `/content/./m` and the relative `m` count as one
  `dest`.

Each item first reads `https://huggingface.co/api/models/<repo>` (`/api/datasets/<repo>` for a
dataset) and fails unless it says `"gated": false`. Downloads run `hf download` (`--repo-type
dataset` for a dataset) with xet transfer and every token variable removed. When `hf` or `hf_xet` is
missing, `setup` first installs `huggingface_hub[hf_xet]`. Whole repos download before single files.

### url

An https archive, checked and unpacked.

- `url` (required) starts with `https://`, has no spaces or control characters, and ends in a file
  name.
- `dest` (required) is an absolute folder without `..`.
- `sha256` (required) is the file's SHA-256, 64 hex characters (`sha256sum FILE`).
- `extract` is `tar`, `zip`, `gz` or `none`. The default comes from the file name: `.tar`,
  `.tar.gz`, `.tgz`, `.tar.bz2`, `.tar.xz` and `.tar.zst` are `tar`, `.zip` is `zip`, another `.gz`
  is `gz`, anything else `none`.

Download: `curl -fsSL --connect-timeout 30 --speed-limit 1024 --speed-time 120 --retry 5
--retry-delay 5` (fails on an HTTP error, follows redirects, retries transient errors, gives up after
120 s under 1 KiB/s) to the hidden file `DEST/.schu-colab-<item key>.download`.

- A partial file from an earlier run is resumed (`curl -C -`). When the server cannot resume (curl
  exit 33 or 36) or the resumed file has the wrong hash, it is deleted and downloaded from the start.
- Any other curl failure (a network outage, say) fails the item and keeps the partial file; the
  next run resumes it. When the failure happens while resuming, the message names the file (delete
  it, or use `--force`, to start over).
- The file is checked with `sha256sum`. A mismatch prints both hashes, deletes the file and fails the
  item.

Unpack, then the download is deleted:

| `extract` | what runs |
|---|---|
| `tar` | `tar -xf` into `dest` |
| `zip` | `unzip -q -o` into `dest`, or `python3 -m zipfile -e` when there is no `unzip` (it keeps no file modes) |
| `gz` | `gunzip` to `dest/<name without .gz>` |
| `none` | the file is moved to `dest/<name>` |

`unzip` exits non-zero on warnings too (for example an absolute member path it strips), and the item
then fails. A zstd tar needs `zstd`, which Colab does not have: without it the item fails. `apt:
[zstd]` in the same setup may come too late, since `apt` runs beside the downloads; run the setup
again. A checked download whose unpack failed is kept and used by the next run without downloading
again.

### run

Shell lines, each run with `bash -c` in order after every other item has finished. After any failed
item, the remaining `run` lines are not run (logged `blocked`). A multi-line entry whose first line
is `# text` is labelled by that text in the log.

## How setup runs

- Items run section by section: `apt`, `pip`, `git`, `hf`, `url`, `run` (the downloads beside the
  first three, see below). Within a section the presets' items come first, in the order given, then
  the recipe files' items. An item that appears more than once is applied once.
- `setup` sends one bash script and runs it as the detached job
  `setup-<recipe names>` (joined with `-`; `setup-<hash>` when that is longer than 64 characters) in
  `/content`. An ended job of that id is removed first. A running one with the same script is
  followed instead of started again; a running one with a different script is an error. Over SSH
  the lines that start the job hold the script twice, quoted, in one argument, and Linux passes at most
  131,072 bytes in one argument: a script of about 64 KB is the most (less when it has many `'`).
  A longer one is refused before anything runs, on both routes, with its size; split the recipe into
  smaller recipe files and set them up one after another (or one section at a time with `--only`).
- The `hf` and then the `url` downloads run in the background while `apt`, `pip` and `git` run; then
  `setup` waits for the downloads and runs the `run` lines.
- `--only SECTION` (repeatable) applies only those sections.
- Each item logs `### HH:MM:SS +Ns start|done|FAILED|skip|blocked WHAT` (UTC clock, seconds since the
  script began); the last line is `SETUP DONE in Ns` or `SETUP FAILED in Ns (N failed)`. `setup`
  prints these lines as they come (`job logs --from`) and ends with a table of each item's start
  offset, seconds and state. A failed setup exits 1 and shows the last 15 log lines. What it reads of the
  log is also kept on the local computer (`~/.local/share/schu-colab/job-logs/`, see `schu-colab job logs
  --help`), so `job logs NAME setup-...` still prints it after the session ended.
- The route: over SSH, or through `colab exec` when Colab refuses SSH with HTTP 403 or with
  `--route kernel` (`SCHU_COLAB_ROUTE` sets the default). Both routes run the same script as the same
  job with the same markers, so a setup cut over one route goes on over the other. Over the kernel
  route one short cell starts the job and short cells read its log (a pause of 1 s growing to 10 s
  while the log does not grow), so an item may run for hours; the job runs with the kernel's
  environment rather than an SSH login's. stderr says `route: kernel`, the summary line names the
  route, and `--json` has `route`.
- The colab CLI's history file over the kernel route. The colab CLI appends every cell's code and
  output to `~/.config/colab-cli/history/NAME.jsonl` on this computer, and one line per `colab upload`
  with the two paths only. So `setup` sends the script as a file: it writes it to a temporary file here
  (mode 0600, deleted also when the upload fails) and `colab upload`s it to
  `/content/.schu-colab/commands/setup-<names>-<hex>.sh`; the start cell copies it to the job's `cmd`
  (the same bytes as over SSH) and deletes it (a start cut before its end leaves it, and the next
  `setup` there deletes files older than 24 h). Written to the history file: the job id, the start
  lines, that VM path, the local temporary path, status lines (with the script's first 200 bytes, its
  fixed header) and the job's log, gzip-compressed and base64-encoded (not plain text, but anyone who
  reads the file can decode it). The log holds the `###` lines, which name each item (a `run` line by
  its first 60 characters, a `git` item by its repository's name, a `url` item by its file name), and
  whatever the items print. Not written there: the script, so a `git` URL with `user:token@`, a signed
  `url` or a token later in a `run` line stays out unless an item prints it. On the VM the job's `cmd`
  keeps the script, as over SSH. schu-colab's command log (`~/.local/share/schu-colab/log/`, mode 0600)
  keeps the compiled script on both routes, for `log --save` and `replay`.

### Markers and reruns

A finished item writes a marker in `/content/.schu-colab/setup/`, named from a hash of the item. A
later setup skips an item that has a marker. For `apt`, `pip` and `run` the marker is enough; the
other sections also need what the item made to be still there:

- `git`: `DEST/.git` still there;
- `hf`: its link in `dest` (or, without `dest`, the download) still there; a whole repo's folder
  must not be empty, and `hf download` keeps a `.cache` folder in it, so delete that too to fetch
  the repo again;
- `url`: for `tar` and `zip`, `dest` not empty; for `gz` and `none`, the file in `dest`.

`--force` runs every item again, markers or not, and first deletes any earlier download of a `url`
item (a partial one, or a checked one whose unpack failed).

In Python: `Session(NAME).setup([preset("comfyui"), load_recipe("models.yaml")], only=(), force=False,
out=None)` returns a `SetupReport`; `out` gets each `###` line as it comes.

## Presets

`schu-colab presets` lists each preset's name, description, the `setup` options it takes, the items
it installs and the `setup` line that uses it; `schu-colab presets PRESET` shows one. `--json` gives
`{"command": "presets", "ok": true, "presets": [{"name", "description", "options", "items"}]}`. It
needs no session and runs nothing. Presets combine with each other and with recipe files in one
`setup` command.

### comfyui

ComfyUI cloned from `https://github.com/Comfy-Org/ComfyUI` into `/content/ComfyUI`, its
`requirements.txt` installed without the torch lines (as `git` with `requirements: true`). It
downloads no model and does not start ComfyUI; models come from a recipe of your own (`hf` items
with `dest: /content/ComfyUI/models/<kind>/`) in the same `setup` command.

`--nodes OWNER/REPO[@REF],...` (comma-separated, repeatable; only with this preset) adds custom
nodes: GitHub `OWNER/REPO` or an https URL, `@REF` a branch, tag or commit, each cloned into
`/content/ComfyUI/custom_nodes/<repo>` with its requirements.

### gpu-webgl

Writes the NVIDIA Vulkan ICD (`/etc/vulkan/icd.d/nvidia_icd.json`) and EGL vendor
(`/etc/glvnd/egl_vendor.d/10_nvidia.json`) files that Colab leaves out, pointing at the libraries in
`/usr/lib64-nvidia`, so Chromium started with `--use-angle=vulkan` can render WebGL on the GPU. On a
VM without `nvidia-smi` (or without those libraries) it writes nothing and succeeds.

### lazarus

The Ubuntu apt packages `fpc`, `fpc-source`, `lazarus` (the IDE and `lazbuild`), `git-lfs`,
`subversion`, `zip` and `unzip`, with their recommended packages, as `apt-get -y install` does on
Ubuntu. It runs one `apt-get update -qq` and one `apt-get install -y -qq --install-recommends` of the
packages whose marker is not yet written (all seven on a new VM; no apt call when every one is done).
Where the packages were not installed before, `gdb`, the Lazarus documentation and the `-dev`
libraries Lazarus recommends come too.

### unsloth

Unsloth (https://github.com/unslothai/unsloth, LLM fine-tuning) in Colab's Python, with the commands
of the install cell of Unsloth's official Colab notebooks (github.com/unslothai/notebooks), one `run`
item each. The first item checks that `nvidia-smi -L` lists a GPU; when it lists none the preset
fails there, before installing any package. The other six items install, in order: datasets, sentencepiece,
protobuf and the Hugging Face hub tools; unsloth, unsloth_zoo and their libraries with `--no-deps`; Unsloth's
kernels (`unsloth install-kernels`); torchao with `--no-deps`; transformers; trl with `--no-deps`. Several of
them are pinned; `schu-colab presets unsloth` prints the pins.

`--no-deps` keeps pip from replacing the Colab image's torch and its CUDA build. `unsloth
install-kernels` installs prebuilt kernel wheels (xformers among them) that match the installed
torch. The image's torch, torchvision and torchaudio stay; its transformers, huggingface_hub and
datasets are replaced with the pinned versions. `run` items come after every apt, pip, git and download
item of the same `setup`, so these pins win over a recipe's `pip` items. It needs a GPU session and
downloads no model.

```bash
schu-colab new tune1 --gpu T4
schu-colab setup tune1 --preset unsloth
schu-colab run tune1 -- python3 -c "import unsloth, torch; print(unsloth.__version__, torch.__version__, torch.cuda.is_available())"
```

### lm-eval

The lm-evaluation-harness (https://github.com/EleutherAI/lm-evaluation-harness) with its Hugging Face
backend, `lm-eval[hf]` at one pinned release, for `schu-colab benchmark NAME`. Three `run`
items: the first saves the image's `pip list --format=freeze` to `/content/.schu-colab/lm-eval/freeze.txt`
and writes its `NAME==VERSION` lines (lm-eval's own left out) to
`/content/.schu-colab/lm-eval/constraints.txt`; the second runs
`pip install -q -c /content/.schu-colab/lm-eval/constraints.txt` of the pinned `lm-eval[hf]`, so pip fails
rather than change any of them; the third checks that `lm_eval` imports and that no constrained version
changed, naming torch, torchvision, torchaudio, transformers, tokenizers, safetensors, datasets,
accelerate, peft, numpy and huggingface_hub first. It downloads no model or dataset (lm-eval downloads a task's dataset when it runs).

```bash
schu-colab setup gpu1 --preset lm-eval
```
