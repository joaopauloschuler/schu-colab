# schu-colab task list

Each step is done by one agent, in order. `[x]` done, `[~]` partial (with a note), `[ ]` to do.

- [x] **Step 1 — skeleton and doctor.** `pyproject.toml` (src layout, console script
  `schu-colab`), `CLAUDE.md`, argparse CLI with `--json` and `--version`, errors that end with
  the next command, `schu-colab doctor` (colab CLI and version, signed in, SSH key, ssh/rsync/
  ssh-keygen), the conftest guard against real `colab`/`ssh`/`scp`/`rsync`/`ssh-keygen`.
- [x] **Step 2 — sessions.** `new`/`list`/`status`/`stop` with `--gpu L4|G4|T4|A100|H100|CPU`
  and `--high-mem`; retries on HTTP 503 / no capacity; the machine shape (hardware and
  High-RAM/Standard, as `colab sessions` reports it) and units per hour shown in `list`.
- [x] **Step 3 — SSH connection.** One held ssh master per session through `colab ssh
  --proxy-mode` (checked against `colab sessions` first), key creation, `run NAME -- cmd`, and
  the Python API.
- [x] **Step 4 — files.** `push`/`pull`/`sync` with rsync over the master, SHA-256 checks,
  protected folders, delete only when asked (opt-in).
- [x] **Step 5 — jobs.** Detached jobs with nohup/setsid: `start`/`status`/`list`/`logs`/`wait`/`kill`.
- [x] **Step 6 — services.** `serve` and wait for the port; forward a port over the master.
- [x] **Step 7 — setup recipes.** YAML recipes: pip, apt, git, ungated Hugging Face downloads in
  parallel; idempotent and timed. Presets: ComfyUI and GPU WebGL.
- [x] **Step 8 — cost ledger.** A local append-only ledger (`new`/`stop`/`seen`/`job` events),
  `schu-colab cost [NAME] [--since DATE]` with the `colab usage` balance, hours and units so far in
  `list`, and `schu_colab.cost()`.
- [~] **Step 9 — agent guide and end-to-end run.** A one-page `AGENTS.md`, a `guide` command,
  and an end-to-end run on an L4. Partial: Colab had no L4 (4 x HTTP 503 over 17 min), so the run
  was on CPU High-RAM; the GPU parts (gpu-webgl doing work, a GPU ComfyUI, the L4 rate) are not checked.
- [x] **Step 10 — keepalive.** `schu-colab keepalive NAME [--every 7m] [--hours 8]`, `--status`,
  `--stop`, `--foreground`: a local background process with one tiny `colab exec` per idle round so
  Colab does not end a session used only over SSH; `stop NAME` ends it; `list` shows it. Not run on
  a real session yet.
- [x] **Step 11 — `url` recipe section.** `url` items `{url, dest, sha256, extract}` in a recipe:
  `https://` only, `sha256` required, downloaded in the background with the `hf` items, verified
  with `sha256sum`, unpacked into `dest` (`tar`, `zip`, `gz` or `none`; default from the file
  name), marker only after a verified unpack, run again when `dest` is missing. `--only url`.
- [x] **Step 12 — dataset repos in `hf`.** `hf` items take `type: model|dataset` (default
  `model`) and `file` is optional (a whole repo, for models and datasets). Datasets use the
  `/api/datasets/` gate check and `--repo-type dataset` and land in `/content/hf/datasets/<repo>/`.
  An item without `type` keeps its marker key, so installed files are not fetched again.
- [x] **Step 13 — `schu-colab presets`.** A `description` on `Recipe` (YAML key `description:`,
  set on the shipped presets); `schu-colab presets [NAME]` lists name, description, options and
  what each installs, with `--json`; no session and no Colab call. The "no preset" error of
  `setup` names `schu-colab presets` as the next command.
- [x] **Step 14 — `lazarus` preset.** `--preset lazarus`: Free Pascal and Lazarus from apt
  (`fpc`, `fpc-source`, `lazarus`, `git-lfs`, `subversion`, `zip`, `unzip`), with a description,
  listed by `schu-colab presets`.
- [x] **Step 15 — `--bind` for `forward` and `serve`.** The local end of a forward binds to
  `127.0.0.1` by default; `--bind ADDRESS` (for example `0.0.0.0` or a LAN address) lets other
  computers on the local network reach the VM port. Documented in `README.md` with the warning
  that the forwarded service (ComfyUI has no login) is then open to that network.
- [x] **Step 16 — forwards state and lazarus wording.** `forwards.read_state` skips a malformed row
  and keeps the well-formed ones (one bad row no longer hides every recorded forward); the lazarus
  wording in `presets.py` and `README.md` says one `apt-get install` of the packages not yet done
  (none when all are), not of all seven.
- [x] **Step 17 — LAN walkthrough for ComfyUI.** README: a numbered walkthrough (session, `setup --preset
  comfyui` with a model recipe, `serve --bind 0.0.0.0`, finding the address, curl checks, the other
  computer, cancel, stop) and the steps for a VirtualBox NAT guest (port-forward rule, bridged adapter);
  AGENTS.md points to it; `tests/test_guide.py` parses the walkthrough's commands.
- [x] **Step 18 — `unsloth` preset.** `--preset unsloth`: Unsloth (LLM fine-tuning) installed as the
  install cell of Unsloth's official Colab notebooks does it, as seven `run` items (a check that
  `nvidia-smi -L` lists a GPU, then `pip --no-deps` for unsloth and its libraries so Colab's torch stays,
  `unsloth install-kernels`, and the notebooks' torchao, transformers and trl pins); no model download;
  listed by `schu-colab presets`.
- [x] **Step 19 — distill: pruning and evaluation.** `schu-colab distill NAME prune|evaluate [--id ID] [--wait] --
  ARGS`: shipped VM scripts (`src/schu_colab/data/distill/`) synced to `/content/.schu-colab/distill/` and
  started as jobs. `prune` removes one contiguous block of layers (25 % by default): the one whose removal gives
  the lowest loss on training rows (`--choose loss`), the smallest angular distance between the block's
  input and output hidden states (`--choose distance`) or `--layers A-B`, and saves a
  standard `save_pretrained` folder with `prune.json`; `evaluate` scores models on the held-out tail
  (loss, perplexity, greedy answers). Recipe `recipes/distill-smollm2-135m.yaml` for SmolLM2-135M.
- [x] **Step 20 — distill: full-weight distillation training.** `distill NAME train`: the pruned student,
  every weight trainable (float32, bf16 autocast by default), trained to reproduce the teacher on the rows
  before the held-out tail with KL on the next-token distributions and a cosine loss on the hidden states
  that prune.json's `keep` pairs; length-packed batches by token budget, AdamW with warmup and a cosine
  over the time or step budget; checkpoints every `--save-minutes` and `--resume`; the student saved with
  `save_pretrained` and `train.json`. One hour on an L4 for SmolLM2-135M, then `evaluate`.
- [x] **Step 21 — distill on Qwen3-0.6B and Granite-4.0-350M.** The same prune, train and evaluate on
  `unsloth/Qwen3-0.6B` and `ibm-granite/granite-4.0-350m` (`granitemoehybrid`), with their recipes.
- [x] **Step 22 — distill: more dataset layouts.** Accept datasets in the `messages` (`{role, content}`) and
  plain `text` layouts besides ShareGPT, detected per dataset, with `--format` and `--column` to override,
  and `--max-rows N` for large datasets; recipes for smol-smoltalk and cosmopedia-v2-textbook-and-howto.
- [x] **Step 23 — dataset recipes.** One recipe per chosen dataset, each downloading it in full except
  smoltalk2 (its general-chat no_think SFT files): smol-smoltalk and smoltalk (whole repos; smoltalk is read
  per config folder, `data/all`), smoltalk2, The-Tome, cosmopedia-v2-textbook-and-howto 4.5m and 8.3m,
  slimorca for Pascal and TinyStories for Pascal; the recipe tests cover every `recipes/dataset-*.yaml`.
- [x] **Step 24 — distill: benchmarks.** A benchmark script under `distill` with the lm-evaluation-harness
  as engine, an `lm-eval` preset, task groups quick/long, gated tasks refused, a side-by-side report with
  paired differences.
- [x] **Step 25 — `schu-colab benchmark`.** A top-level command for lm-evaluation-harness benchmarks of any
  model (`distill NAME benchmark` stays the same command); `--model` takes a folder on the VM or a public ungated
  Hugging Face model repo id (checked with the Hub API, loaded at its listed commit); `--trust-remote-code`;
  a run out of GPU memory runs again at half the batch size; `Session(NAME).benchmark(...)`.
- [x] **Step 26 — greedy layer dropping in `prune`.** `--choose greedy`: each round drops the layer whose
  removal raises the loss least; it stops at `--max-loss`, `--max-loss-ratio` (relative to the teacher's loss) or `--max-drops`.
- [x] **Step 27 — distill: dataset reading.** Held-out rows drawn as a seeded sample, one row in each of equal
  stretches of the rows read; in a folder of several files, `--max-rows` takes a share from the start of every
  file, by row counts (parquet) or sizes, a file's shortfall passed on; the dataset (rows, data files, bytes, a
  hash of names and sizes, the held-out scheme) recorded in prune.json, train.json and evaluate's report and
  compared by `check_run` and `--resume`, which refuse reports and checkpoints that record no dataset; prune's
  loss scans score rows in padded batches.
- [x] **Step 28 — distill: datasets read from the Hub.** `--data hf:OWNER/REPO[/SUBFOLDER]` for prune, train and
  evaluate, with `--max-rows` required: parquet by row groups (row counts from the footers; rows from as many files
  as a typical first row group asks for, spread in name order; a read above a fixed size refused) and JSON lines
  from each file's start, no token, gated/private/unknown repos refused, zipped or text repos refused (naming the
  shipped recipe if any); every read pinned to one commit (train and evaluate read the commit their model's report records); the
  commit and the rows taken per file in the dataset record; the rows read kept on the VM per address, commit,
  files and `--max-rows`; the Hub access shared with benchmark through a synced `hub` folder.
- [x] **Step 29 — command log, `log` and `replay`.** Every command that changes a session appends one JSON line to
  `log/NAME.jsonl` beside the ledger (`schu_colab.steplog`): argument list, ok, seconds, schu-colab version and commit,
  the ledger's run; digests of the local files a step reads and small contents, the compiled setup script and the
  shipped VM scripts kept by hash in `log/blobs/`; the step count of a time-budgeted `distill train`.
  `schu-colab log [NAME [--run N] [--save FILE.yaml|FILE.sh]]`; `schu-colab replay FILE NAME [--from N] [--dry-run]`
  (never creates a session; checks first; waits for every job). Review fixes: begin and end lines (interrupted
  commands, SIGTERM/SIGHUP), the job and its VM command line logged at launch, private modes, `sync` excludes
  followed, job states read at `--save`, up-front checks of recipes, ids, checkpoints and services, `--new-ids`.
- [x] **Step 30 — README shortened.** The README is a front page (rules, install, quick start, a command
  table, links); distill, benchmark and replay detail moved to `docs/distill.md`, `docs/benchmarks.md` and
  `docs/replay.md`, flag-level facts to `--help`; AGENTS.md recipes (f)–(h) trimmed; a size limit and a
  command-table check on the README in `tests/test_guide.py`.
- [x] **Step 31 — `log NAME --save x.py`.** A self-contained Python script (standard library only) that runs a logged
  run inside a Colab VM without schu-colab (`python x.py [--from N] [--content DIR]`, or a notebook cell with `FROM`
  and `CONTENT`): each step as the VM-side command it became, in order, every job to its end, stopping at the first
  failing step; output shown and kept per step under `/content/.schu-colab/runs/`; the files of `push`/`sync`, the
  compiled setup scripts and the shipped VM scripts embedded; `--steps N` for a time-budgeted train; a step whose
  files the log did not keep refused unless `--skip-missing-files` (then it checks the VM). The log now records the
  path a `push`/`sync` wrote, the names of files not kept and the executable bits (`schu_colab.pyexport`).
- [x] **Step 32 — `ssh NAME --reset`.** The way out when Colab refuses every `colab ssh` with HTTP 429 (its server on
  the VM keeps one SSH slot and holds it for a connection whose network path died): through `colab exec`, the VM's
  per-connection sshd processes and the commands in their SSH sessions end (detached jobs and services keep running);
  then NAME's master and this user's leftover `colab ssh --proxy-mode -s NAME` and ssh processes end on the local
  computer; then a new master opens, retried while Colab still refuses it. Refuses a connection that answers unless
  `--force`; holds the session's open lock; reports the forwards it ended. The 429 error and `doctor NAME` name it.
  Review fixes: a new connection is tried first (opens: nothing ends); the VM payload runs in a namespace of its own
  with a deadline; only the sshd listening on 127.0.0.1:2222; Colab's listing checked before every open; in-flight
  calls end with their master (and reconnect); the 429 error has a kind; a bounded wait for the open lock.
- [x] **Step 33 — `log NAME --save FILE --steps LIST`.** Save only some log steps (`3,7-9`, numbered as `log NAME`
  lists them) as .yaml, .sh or .py, such as one model's benchmark job and the setup it needs; the failed-step rule
  still applies; the saved file numbers them from 1; only the chosen steps' jobs are asked about on the session.
