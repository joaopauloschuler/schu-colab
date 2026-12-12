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
- [x] **Step 34 — when Colab refuses SSH with HTTP 403.** Seen on 2026-12-03 from the neural-api project: two new L4
  sessions (`qg-l4`, `qg-l4b`; colab CLI 0.8.0) refused every `colab ssh --proxy-mode` at the WebSocket upgrade to
  `wss://8080-…prod.r.colab.dev/colab/ssh` with status 403 and body `{"message":"Forbidden"}`, on the first
  connection ever made to each session. `colab sessions` listed the session, `colab exec`, `colab upload` and
  `colab download` worked on it, `ssh NAME --reset` changed nothing, and no `colab ssh` or ssh process was left on
  the local computer. The cause is unknown (SSH worked on 2026-11-30, Step 31's L4 run); check first whether it
  still happens. Three items:
  1. **A kernel-route fallback for `run`, `push`, `pull`, `sync` and `job`.** Today each ends with
     `error: cannot open an SSH connection … (HTTP 403)` and `next: schu-colab status NAME`, which does not help.
     When the SSH master cannot open with a 403, the same commands work through `colab exec` (a Python cell that
     runs the shell command, streams its output and prints its exit code), `colab upload` (a tar of the new and
     changed files, unpacked by a cell) and `colab download`; detached jobs through `nohup setsid`, a log file and
     an exit-code file. A working example, tied to one project and without tests, is
     `/home/bpsa/app/cx-kernel-route-example.py` (a copy of the helper the neural-api session of 2026-12-03 used). Its design, tested on `qg-l4b` (exit codes, two callers at once, a job, a push): every command runs
     detached on the VM (a log file, an exit-code file, a one-time mark so that a repeated start cell starts
     nothing twice); each kernel cell only starts a command or reads new log bytes, lasts about a second and is
     safe to repeat, so a cell that fails is tried again; the pause between polls is on the local computer; a
     per-session `flock` on the local computer lets one `colab` call run at a time (it does not cover callers
     that bypass it, the keepalive among them, or another computer). `setup`, `serve`
     and `forward` need a decision of their own (a port forward has no kernel route).
     Done 2026-12-04 (Part A, `run` and `job`): `src/schu_colab/kernel.py` is the kernel-route core:
     `session_lock(NAME, wait)` (`flock` on `~/.cache/schu-colab/kernel/<hash>.lock` on the local computer, held
     for one `colab exec` call and never across a pause; `wait=0` tries once and raises kind `kernel-busy`, for the
     keepalive), `exec_cell` (one cell in a namespace of its own between begin and end marks; a local time limit on
     every call, the cell's limit + 90 s; up to 4 calls with pauses of 4, 7 and 10 s when a mark is missing;
     "appears to be lost" raises kind `gone`), `run_snippet` (a shell line safe to run twice, in one cell, killed at
     its limit), `start_detached` (once, in the job layout, with a one-time mark file `once`), `follow` (short log
     reads, the pause on the local computer, 1 s growing to 10 s) and `KernelSession` (the `run` of `Session`).
     `src/schu_colab/routes.py` chooses the route: `--route auto|ssh|kernel` on `run` and every `job` verb, the
     default from `SCHU_COLAB_ROUTE`, else `auto` (SSH; after a 403 refusal the kernel route for that command,
     nothing remembered); stderr says `route: kernel (colab exec) to NAME`, `--json` has `route`; the kernel
     route checks `colab sessions` lists NAME first. `job` keeps one layout on both routes (every `jobs.py`
     snippet now runs as one cell over the kernel route; `start_script` writes the `once` mark, so a repeated
     start of a job that already ended is not refused); `run` over the kernel route keeps its command in
     `/content/.schu-colab/runs/<id>/` (same layout, not in `job list`; stdout and stderr in one log; after
     `--timeout` or Ctrl-C it goes on running). Tests: `tests/test_kernel.py` (17 tests, about 12 s: a fake
     `colab exec` runs each cell with the local Python against `tmp_path`), fakes updated in `test_jobs.py`,
     `test_steplog.py`, `test_replay.py`, `test_pyexport.py`; whole run 807 passed in 62 s. Live check on the CPU
     session `sc-dev` (`--route kernel`): `run` of `echo first; sleep 5; echo second; exit 3` printed both lines and
     exited 3 (26 s); two `run` calls started at once from two local processes both completed (8.6 s and 17.7 s
     after their listing checks, exits 3 and 0); `job start` of a 20 s job (exit 7), `job status`, `job list`,
     `job logs`, `job wait` (exit 7) and `job kill` of a second job (exit 143, `killed`) worked; one cell took
     about 2 to 4 s; `run` and `job logs` without `--route` took the kernel route after the 403. Still owed: `push`,
     `pull`, `sync` (Part B, = Step 35 item 2); `setup`, `serve`, `forward` and `replay` have no kernel route;
     item 3 (the keepalive takes `kernel.session_lock`; `reset.end_on_vm` does not take it yet) is Part C.
     SSH checked on 2026-12-04 19:26 (-03): `schu-colab run sc-dev --route ssh -- true` on the new CPU session
     `sc-dev` was refused with HTTP 403, so the 403 still happens, at least on CPU sessions (L4 sessions were not
     checked that day).
     Review fixes done 2026-12-04 20:02 (-03), Part A: (a) `jobs.start_script` no longer counts a start whose runner
     never started: a repeated start cell that finds its own `once` mark and no `pid`, `started` or `runner` (also
     after 1 s) starts the runner now; a start whose runner wrote no `pid` within 10 s exits 6
     (`jobs.NOT_STARTED`), which `job start` and `run` report as an error. (b) The colab CLI 0.8.0
     (`colab_cli/history.py`, `commands/execution.py`) appends every cell's code and full output to
     `~/.config/colab-cli/history/NAME.jsonl` on the local computer, with no option or environment variable to
     turn it off. Measured on `sc-dev`: one full read of a 968,890-byte job log over the kernel route added
     1,730,046 bytes to that file before; now a snippet's answer is JSON text (not base64) and log bytes over the
     kernel route go gzip-compressed, and the same read added 313,622 bytes (same text). Each cell still adds 2 to
     4 KB; `AGENTS.md` says so. (c) `job logs --follow` and `job wait` end with exit 2 on a job whose runner died
     (`lost`, kind `job-lost`) or that stayed `starting` for 30 s (kind `job-never-started`), on both routes; the
     log header now carries the runner state (`jobs.stuck`). (d) `kernel.session_lock` writes the holder's pid and
     command line into the lock file, says once on stderr when a wait passes 5 s, and on `kernel-busy` names
     `ps -o pid,etime,args -p PID` (`fuser -v LOCKFILE` when no holder is recorded); `kernel.follow` and
     `jobs.follow` pause 0.5 s between backlog reads over the kernel route so a waiting caller gets its turn.
     (e) Ids of the form `run-HHMMSS-xxxxxxxx` belong to `run`: every `job` verb takes them (`jobs.root_of`),
     `job start --id` refuses them, and the `--timeout` and Ctrl-C notes of `run` over the kernel route name
     `schu-colab job kill NAME RUN_ID`; the start cell of each new `run` there deletes the folders in
     `/content/.schu-colab/runs` whose `exit` is older than 24 h (`jobs.prune_script`; running and lost ones stay).
     Tests: 10 new in `tests/test_jobs.py` and `tests/test_kernel.py` (the lost-job follow hung and the cut-start
     test failed on `221a368`); whole run 817 passed in 78 to 91 s, against 807 in 124 s for `221a368` on the same
     loaded computer at the same hour. Live on `sc-dev` (`--route kernel`): the history measurement above;
     `run --timeout 5 -- 'echo begin; sleep 60; echo end'` printed `begin` and the note and exited 124 (14 s), then
     `job kill sc-dev run-200039-f0f12831` recorded exit 143 `killed`; `job logs --follow` of a job whose runner
     was killed with `kill -9` printed its log and ended in 9.5 s with exit 2 and the lost-job message.
     Done 2026-12-04 20:38 (-03), Part B (`push`, `pull`, `sync`; = Step 35 item 2): the three commands take
     `--route auto|ssh|kernel` and `SCHU_COLAB_ROUTE` as `run` does (`files._route`); over SSH they call rsync as
     before; `--json` has `route` on both routes (`files.Transfer.route`), and the text line ends `(kernel route)`.
     `src/schu_colab/kernel_files.py` copies over the kernel route: one survey cell on the VM writes the manifest of
     the VM path (SHA-256, size, mtime, owner execute bit, symlink target per path) to
     `/content/.schu-colab/manifests/` on the VM (it reuses the SHA-256 of a file whose size and mtime did not
     change: a cache on the VM, not a record on the local computer, so a changed VM or a new session is seen as it
     is), `colab download` brings it, the local computer compares; the new and changed paths go in one tar.gz cut
     into 32 MiB parts with a SHA-256 each. Push: each part is uploaded as soon as it is written and deleted on the
     local computer (the local disk holds one part, not the archive), then the plan; a detached command on the VM
     (`kernel.start_detached` + `follow`) checks every part and the whole archive, checks every member before it
     writes, unpacks, deletes (`sync --delete`), re-hashes the files asked and deletes the parts. Pull: a detached
     pack on the VM, `colab download` per part, SHA-256 check, a cell deletes the parts on the VM, unpack on the
     local computer after checking every member (no path that escapes, no folder on the way that is a symlink, no
     symlink that points outside the destination). Free space checked on both computers before anything is written
     (64 MB to spare); every survey cell deletes transfer files on the VM older than 24 h. `src/schu_colab/packing.py`
     is the code both computers run (written once per VM and version to `/content/.schu-colab/bin/`, so no cell
     carries it again); the rsync pattern matcher moved there from `snapshots.py`. `kernel.copy_file` runs
     `colab upload`/`colab download` under the per-session lock with a 900 s limit per call and up to 4 tries.
     colab CLI 0.8.0 (`commands/files.py`, `contents.py`): upload reads the whole file into memory and sends it
     base64-encoded in one PUT to the Jupyter contents API (no request timeout); download gets it in one JSON
     reply; each call appends one line without content to `~/.config/colab-cli/history/NAME.jsonl`; neither runs a
     cell, so by the code they could run beside a `colab exec` (not tried; they take the lock anyway). Kept from
     `files.py`: paths and defaults, file or folder, unchanged files not sent, links as links (push), modes and file
     mtimes, `--sha256` defaults, sync's delete/protect/exclude/`--back --update` and its refusals. Errors instead of
     a silent difference: a folder on one side and a file or symlink on the other; a pulled symlink that points
     outside; sync patterns with `\` or `[[:class:]]`. Differences: compared by SHA-256 (a touched-only file keeps
     its old mtime on the VM); folder mtimes not kept. 403 text (`ssh.open_error`), `AGENTS.md`, `README.md`
     updated. Tests: `tests/test_kernel_files.py` (11 tests, 6.5 s; the fake `colab exec` of `tests/test_kernel.py`
     moved to `tests/conftest.py` and copies files for `colab upload`/`colab download`); whole run 828 passed in
     53 s, against 817 in 49 s for `c81509d` measured at the same hour (load 0.5). Live on `sc-dev`
     (`--route kernel`): push of a folder (nested folders, a file with spaces, a 1.5 MB binary, a symlink, an
     executable) 16 s, `--sha256` ok on 4 files; after one change only that file travelled (14 bytes, 12.6 s); an
     unchanged push 5 s; pull into a new local folder 15 s, `diff -r` identical; sync up with `--delete
     --protect 'keep/**' --exclude '*.tmp'` deleted 2 and kept the protected and excluded files; sync `--back` kept
     a newer local file; `--exclude '[[:digit:]]*'` and a pulled symlink to `/etc/hostname` ended in their errors;
     nothing was left in `/content/.schu-colab/xfer` or the local temporary folder; the colab CLI history file grew
     109 KB over the whole check (first push 21.9 KB, second 8.9 KB, unchanged 2.3 KB).
     Review fixes done 2026-12-04 21:07 (-03), Part B: (1) `packing.refusal` resolves each symlink target through
     the symlinks on the disk and all those of the same archive (a second pass after every member is known, as a
     pack of the VM sends `esc` before `q`), refuses a link that goes through more than 40 symlinks, and refuses on
     both computers a member whose folder is a symlink or file of the same archive (`q -> .`, `esc -> q/..`,
     `esc/victim`; a folder swapped for a symlink while it was packed). (2) `packing.unpack` gives folders their
     modes after their contents and makes a folder on the way owner-writable while it is filled (then restores its
     mode), so a read-only folder with files arrives whole and a destination left by a failed pull recovers.
     (3) Each file and symlink is written as `.schu-colab-tmp-PID-HEX` in its folder and renamed over the old one;
     the temporary goes on failure, no manifest lists one, and the next unpack into that folder deletes one older
     than 1 h (left by a kill -9). (4) The survey answers the free bytes at the target and in
     `/content/.schu-colab/xfer` and whether they are one disk; `kernel_files._vm_room(parts, files)` checks room
     for the parts in xfer and for the files at the target (pull: the parts only). (5) Rule, on both computers: a
     source path that vanishes while it is listed or packed is skipped and listed in `vanished` (text line and
     `--json`, also `[]` on the SSH route), the command succeeds; any other `OSError` ends the transfer with an
     error that names the path (on the VM `packing.main` answers `failed`; locally `kernel_files._local` and
     `errors.from_os_error`, next `ls -la PATH`, or `df -h FOLDER` for a full disk). (6) `cli.main` also turns a
     stray `OSError` into the usual error (one JSON document with `ok: false` and `next` under `--json`, exit 2), as
     a last resort for reads and writes no command converts itself. (7) Each survey writes its own manifest
     `/content/.schu-colab/xfer/ID.manifest.json.gz` (the SHA-256 cache in `/content/.schu-colab/manifests` stays
     shared); it goes with the transfer's pack or unpack, or by a cell when the transfer fails; a transfer that
     copies nothing leaves it for the next survey to delete after 1 h (no extra cell, 2 to 4 s each). (8) `pull`
     deletes its plan and parts on the VM in a `finally` from the plan upload on. Still left for the 24 h prune: the
     parts of a pack still running after its time limit or a Ctrl-C during its follow, the parts and plan of a push
     whose local side stopped while the detached unpack started, anything after a kill -9 of the local process.
     Differences from rsync that remain (module docstring of `kernel_files.py`, `AGENTS.md`): the VM's SHA-256
     cache misses a file changed with the same size and mtime unless `--sha256` on `push` or `pull` (`sync` always
     reuses it); vanished paths do not fail the command (rsync exit 24); an unreadable path fails it (rsync exit
     23); a symlink loop is refused on `pull`. Tests: 7 new in `tests/test_kernel_files.py` (each failed on
     `5b2a1da`), `tests/test_files.py` updated for `vanished`; whole run 835 passed in 55.9 s, against 828 in 51.4 s
     for `5b2a1da` measured right after. Live on `sc-dev` (`--route kernel`): `pull` of a folder holding
     `ro/` (0o555) with `ro/x.txt` and `ro/deep/` (0o555) with `y.txt` arrived whole with both modes (17.5 s); the
     same pull into a local folder holding `a.txt` and an empty read-only `ro/` copied the 2 missing files; `pull`
     of a folder with `q -> .` and `esc -> q/..` first went through (the sorted-order case above; that local copy
     was deleted), and after the fix ended with `refused ... esc: a symlink to q/.., outside ...`, exit 2, nothing
     written; `push --sha256` of 3 files (13.6 s) and `sync --delete` after one change and one removal (one file
     sent, `gone.txt` deleted, 11.4 s) worked; `xfer` was empty afterwards and no temporary was left. The check's
     files are deleted on both computers.
     Unpack review fixes done 2026-12-04 21:23 (-03), `packing.py`: (1) without outside links, a symlink whose
     target has `..` after a part that is missing or not a folder (resolved through the disk and archive symlinks)
     is refused, and the symlinks already under the destination are checked again when the archive adds or changes
     a symlink their resolution goes through (`sub/l -> x/../..` on the disk, `sub/x -> ..` in the archive); the
     listing stops at `MAX_SCAN` (100 000) entries, past which such an archive is refused. (2) A symlink with an
     empty target is refused before anything is written; a failed write names the member's path, never the
     temporary. (3) Temporaries are exactly `.schu-colab-tmp-PID-8HEX` (`TEMP_NAME`, `temporary_name`,
     `is_temporary`; a folder never is one): a user's own `.schu-colab-tmp-*` is copied and never deleted, and an
     archive member of that shape is refused. (4) A folder without the owner's read and search bits, or a file
     without read, is refused (the local computer could neither verify nor list it again; changing modes during
     the check pass would write while it promises to write nothing); `pull`'s `next:` is `chmod u+rX PATHS` on the
     VM. Names are compared case-sensitively, so the outside-link check can be fooled on a vfat or ntfs local
     folder (documented, not fixed). Tests: 4 new in `tests/test_kernel_files.py` (each failed on `42651db`);
     whole run 839 passed in 57.1 s.
  2. **The 403 in the SSH error.** `ssh.py` reports the 403 with the colab CLI's text. Give it a kind as the 429
     has, say that `ssh NAME --reset` does not help (that is the 429 case), and name the fallback of item 1 as the
     next command; `doctor NAME` names it too.
     Done 2026-12-04 (Part A): `ssh.open_error` gives the 403 the kind `ssh-refused-403` (`ssh.REFUSED_403`); its
     text says that `ssh NAME --reset` does not help (that is HTTP 429), that `run` and `job` take the kernel route,
     that `push`, `pull`, `sync`, `setup`, `serve`, `forward`, `replay` and the ssh login need SSH, and that
     `colab upload`/`colab download` copy single files; `next: schu-colab run NAME --route kernel -- COMMAND...`.
     `doctor NAME` already reported the SSH connection per session (`ssh.check_connection`); its fix line is now
     that next command. `ssh NAME --reset` on a 403 ends nothing and passes the same text on. Test:
     `tests/test_reset.py::test_the_403_error_says_reset_does_not_help_and_names_the_kernel_route`. Seen live on
     `sc-dev`.
  3. **The keepalive ping and another `colab exec` at the same moment.** Measured on 2026-12-04 between 21:27 and
     21:42 (-03) on the CPU session `sc-dev` (colab CLI 0.8.0): the collision did not reproduce. Without any lock
     (a script outside the repository, `/home/bpsa/x/bin/colab exec -s sc-dev -f CELL --timeout 60`, each cell
     printing a line, sleeping 4 s and printing a line): 5 rounds of two calls started at the same moment and 5
     rounds started 1 s apart, 20 calls, 0 failed; the kernel ran the two cells one after the other (the first
     call took 6 to 7 s, the second 9 to 11 s, 16 s once). Also 3 rounds of a 30 s cell with a 1 s cell started 5 s
     into it: 6 calls, 0 failed; the short call waited for the long one (28 to 38 s). Through schu-colab with the
     lock, while `keepalive sc-dev --every 30s --foreground` ran: 8 rounds of two `run sc-dev --route kernel --
     'echo begin; sleep 3; echo end'` (5 at the same moment, 3 1 s apart), 16 runs, 0 failed (14 to 31 s each;
     12 of them waited for the lock, which stderr said once each); the keepalive's 11 pings in that time all
     answered (rtt 2.4 to 12.2 s), 8 rounds were `skip-recent`, and a lock held on purpose for 40 s gave one
     `skip-busy`. So the hangs of 2026-12-03 (`RuntimeError: Connection was lost` at the CLI's first cell on
     `qg-l4b`) are not explained by two calls at once; their cause is unknown. The lock stays: it costs nothing
     measurable and keeps the calls of this computer in order.
     Done 2026-12-04 21:45 (-03), Part C: every `colab exec`, `upload` and `download` that schu-colab starts now
     takes the per-session lock (`kernel.session_lock`) and has a local time limit at which `run_command` kills it.
     `grep -rn` over `src/` for calls of the `colab` program found two that went around the lock, now inside it:
     the keepalive's ping (`keepalive.Keepalive.ping`, `wait=0`, limit 60 s) and `reset.end_on_vm` (waits up to
     `reset.LOCK_SECONDS`, 150 s, then reports the VM side as not reached; limit 60 s per call). The other
     subcommands run no cell (colab CLI source, read only): `sessions` and `usage` call Colab's HTTP API, `new`
     only asks for a machine, `stop` shuts the kernel down and gives the machine back (its session ends, so no
     cell outlives it), `ssh --proxy-mode` opens a WebSocket to the VM's SSH bridge; `version` is local. The
     keepalive: a busy lock skips the ping, logged `skip-busy (the colab exec lock is held, pid N: COMMAND)`;
     `keepalive NAME --status` (and `--json`: `rounds`, `last_skip`) counts the rounds since the last start by kind
     (`ok`, `skip-recent`, `skip-busy`, `no-answer`, ...), says what each skip kind means and shows the last skipped
     round. Its skip-recent rule already counted kernel-route activity: the colab CLI appends every cell's
     execution to `~/.config/colab-cli/history/NAME.jsonl` when the cell ends (`colab_cli/commands/execution.py`),
     and every kernel-route cell is a `colab exec`; a `colab upload`/`download` appends a line too, so it also
     counts as recent activity although it runs no cell (left as it is: a long run of uploads with no cell, as in
     the upload phase of a large `push`, makes the keepalive skip pings meanwhile). Tests: `tests/test_keepalive.py`
     4 new (busy lock skips and names the holder, the ping holds and releases the lock, a kernel-route cell counts
     as recent activity, `--status` counts), `tests/test_reset.py` 1 new (the reset holds the lock, and gives up
     without a `colab exec` while another command holds it).
     Review fixes 2026-12-04 22:01 (-03), Part C: every `colab exec`/`upload`/`download` schu-colab starts (the
     kernel route's cells and copies, the keepalive's ping, `reset.end_on_vm`) goes through
     `kernel.run_session_call`, which refuses (ValueError, never clamps) a local limit above
     `localprocs.MAX_CALL_SECONDS` (2000 s); `doctor.LEFTOVER_SECONDS` is that plus 100 s (35 min). Busy rounds in a
     row with one holder for `keepalive.HELD_SECONDS` (= `doctor.LEFTOVER_SECONDS`) are logged `skip-held (... held
     for at least N min, pid N: COMMAND ...; inspect with `schu-colab doctor NAME`)`; `keepalive NAME --status`
     shows a `warning:` line while the last round was one (`--json`: `held`); the keepalive never breaks the lock
     or signals the holder. Any other round kind or another holder starts the count again. Tests: see Step 35
     item 4.
- [x] **Step 35 — the rest of the kernel route (after Step 34 item 1).** Items 2 (Part B), 4 (Part C), 1 and 3
  (Part D) done. Gaps of schu-colab that the neural-api
  conversation of 2026-12-03 and 2026-12-04 worked around on the Colab sessions `qg-l4b` and `qg-l4c`; none is
  built. Four items:
  1. **`setup` over the kernel route.** `setup` runs its recipe steps over SSH, so with the 403 of Step 34 it
     installed nothing. The agent ran the steps of its recipe as shell lines through `colab exec`, once on each
     session: `apt-get install` of fpc, fpc-source, lazarus, ocl-icd-opencl-dev and clinfo (system-wide on the VM),
     and `hf download` of `Qwen/Qwen3.5-0.8B` and `Qwen/Qwen3.5-4B` into `/content/models/` on the VM. On `qg-l4c`
     SSH was not tried, so whether the 403 still held on 2026-12-04 is unknown. `setup` takes the fallback of
     Step 34 item 1 for the `apt`, `pip`, `git`, `hf`, `url` and `run` steps, each as a detached job with its log.
     Done 2026-12-04 22:19 (-03), Part D: `setup NAME ... --route auto|ssh|kernel` (and `SCHU_COLAB_ROUTE`), the
     `auto` fallback as `run` has it (`routes.open_session`). Over SSH nothing changed: one bash script
     (`setupscript.setup_script`, at most 100,000 bytes) runs as one detached job `setup-<recipe names>` in
     `/content` (an ended job of that id removed first, a running one with the same script followed); `hf` and
     then `url` downloads run in a background subshell beside `apt`, `pip` and `git`, then the `run` lines; each item
     writes `### HH:MM:SS +Ns ...` lines and a marker in `/content/.schu-colab/setup/`; the summary table and, on a
     failure, exit 1, the last 15 log lines and `next: schu-colab job logs NAME setup-...`. Over the kernel route the
     same script runs as the same job with the same markers (`jobs.remove`/`jobs.start`/`jobs.status` through
     `KernelSession`, so the start is one repeatable cell with the `once` mark), and `kernel.follow` reads its log
     (short cells, pause 1 s growing to 10 s while the log is quiet) and prints the `###` lines as they come; no cell
     lasts as long as an item. Not one job per item as this item proposed: one job keeps the SSH route's layout,
     timing and markers, so a setup cut over one route goes on over the other (a test runs it). The summary line
     says `over SSH` or `over the kernel route (colab exec)`; `--json` has `route`. The job runs with the kernel's
     environment (the live check found `hf`, `pip` and `apt-get` there as over SSH). Tests:
     `tests/test_setup.py::test_setup_over_the_kernel_route_runs_the_job_and_shares_its_markers_with_the_ssh_route`
     (the fake `colab exec` runs the job with fake `apt-get`/`pip`/`hf`: a failed `apt` item over the kernel route,
     then the same script by local bash goes on from its markers, then a kernel-route run skips everything; 3.1 s).
     Live on `sc-dev` (`--route kernel`; SSH still refused with HTTP 403 at 22:16 -03): a recipe of `apt` jq, `pip`
     tomli-w, `hf` hf-internal-testing/tiny-random-gpt2 `config.json`, `url` CPython v3.12.0 `LICENSE` (13,936
     bytes, sha256 checked) and one `run` line: 6 items done, VM 12 s, 25.6 s here; the second `setup` skipped the
     5 items (VM 0 s, 13.8 s here).
     Review fixes 2026-12-04 22:41 (-03): over the kernel route the setup script goes to the VM as a file
     (`kernel.upload_text`: a 0600 temporary file here, deleted also on failure, `colab upload` to
     `/content/.schu-colab/commands/setup-<names>-<hex>.sh`, the folder made by the `jobs.remove` cell); the start
     cell copies it to the job's `cmd` (`jobs.start_script(command_file=)`, the same bytes as over SSH, so a job
     started over one route is still followed over the other) and deletes it on exit; files older than 24 h there
     are deleted by the next kernel-route `setup`. The start cell no longer holds the script (it held it twice,
     quoted twice more: about 427 KB of history per try for a 98 KB script). `run` and `job start` keep their
     command in the cell: schu-colab's command log keeps that line on this computer on both routes anyway, and an
     upload would add a few seconds per command; `AGENTS.md`, `setup --help` and `docs/recipes.md` say what is
     and is not written to the colab CLI's history file. The size limit is now the real one, on both routes:
     `SCRIPT_MAX` (100,000 bytes) is gone; `machine_setup.ssh_argument_bytes` measures the one argument that starts
     the job over SSH (the script twice, quoted) against `jobs.ARG_MAX` = 131,072 (Linux `MAX_ARG_STRLEN`), about
     64.7 KB of script; the error gives both sizes and says to split the recipe. Options must be spelled in full
     (`cli._Parser` sets `allow_abbrev=False`), so a logged `--rout kernel` cannot exist and `without_route`,
     `--json` dropping, `--id`/`--out`/`--minutes` lookups of the command log all see the one spelling (an old log
     line with an abbreviation now fails `replay`'s parse check instead of passing). Tests: `tests/test_cli.py` 4
     (abbreviations refused, words after `--` untouched), `tests/test_jobs.py` 1 (a start from a command file: same
     `cmd`, file deleted, repeat needs no file, the 24 h cleanup), `tests/test_setup.py` 1 (the limit found by
     search; real exec of `true` with the argument at the limit runs and one byte more fails with E2BIG; the
     error text) and the kernel-route test extended (no cell or output holds the recipe's text, the uploaded file
     and the local temporary file are gone). Whole run 906 passed in 62.6 s. Live on `sc-dev`: `setup sc-dev
     --route kernel` of a one-`run`-line recipe echoing a made-up marker (13.2 s here): `grep -c` of the marker in
     `~/.config/colab-cli/history/sc-dev.jsonl` 0 before and after; the VM path is there twice (the upload line and
     the start cell); `/content/.schu-colab/commands/` empty afterwards; the job's `cmd` has the SHA-256 of the
     local script plus newline; no temporary file left here.
  2. **`push` and `sync` without rsync.** The helper keeps a manifest on the local computer (size, modification
     time and SHA-1 per file of `git ls-files -co --exclude-standard`), uploads one tar.gz of the new and changed
     files with `colab upload`, unpacks it on the VM and removes there the files that left the list. A new session
     gets a full upload because the manifest is per session name. Decide what replaces `git ls-files` for a
     folder that is not a git repository.
     Done 2026-12-04 (Part B, with Step 34 item 1): nothing replaces `git ls-files`; the folder given is walked as
     rsync walks it (`sync --exclude` and `--protect` patterns apply), and the manifest is made on the VM each time
     (with a SHA-256 cache kept there), so a new session gets a full upload because the VM is empty, not because a
     record was lost. See Step 34 item 1 for the rest.
     Review fixes 2026-12-04 21:07 (-03): see the note under Step 34 item 1.
     Unpack review fixes 2026-12-04 21:23 (-03): see the note under Step 34 item 1.
  3. **`replay` over the kernel route.** After Colab ended `qg-l4b`, creating `qg-l4c`, the setup and the push
     were repeated by hand (about 20 minutes). `replay` runs a saved run over SSH today.
     Done 2026-12-04 22:19 (-03), Part D: `replay FILE NAME --route auto|ssh|kernel` (and `SCHU_COLAB_ROUTE`).
     The replay reaches NAME once, before its first step (`replay.Reach`; `auto` tries SSH once and takes the kernel
     route after a 403), and uses that session for its checks and job waits. Every step that takes `--route`
     (`setup`, `run`, `job start`, `push`, `sync`) gets `--route kernel` once the replay reaches NAME over the kernel
     route, else the replay's `--route` (none for `auto`); a `--route` recorded in the file is replaced
     (`replay.with_route`). `serve`, `distill` and `benchmark` have no kernel route (`serve` is built on the SSH
     session and its forwards; `distill` and `benchmark` copy their shipped scripts with rsync): over the kernel
     route each is a warning before the first step and stops the replay when reached, `ok: false`, with
     `next: schu-colab replay FILE NAME --from N --route auto` and the text naming `--from N+1` to skip it. The
     command log: the end line of a command with `--route` records `route` (`ssh` or `kernel`); `log NAME` shows
     `(kernel route)` and `--json` has `route`; `log --save` reaches the session with `auto` (it was SSH only), so
     the job states are read after a 403 too. Saved files leave `--route` out, as `--json`
     (`replayfile.without_route`): a replay chooses the route itself; a saved `.sh` calls `schu-colab` per step, so
     each step takes `SCHU_COLAB_ROUTE`, else `auto`, and goes through `colab exec` by itself when SSH is refused
     (its header says so; a `serve`, `distill` or `benchmark` step fails there with the 403 error and `set -e`
     stops the script); a `.py` runs inside the VM and needs neither route. The 403 text (`ssh.open_error`),
     `AGENTS.md`, `README.md`, `docs/recipes.md`, `docs/replay.md` updated. Tests: `tests/test_replay.py` 3 new
     (after a 403: one SSH try, `--route kernel` given to `run` and `job start`, the stop at `serve` with its
     `next:`; `--route kernel` known before any step in a dry run, a recorded `--route` replaced or dropped;
     `with_route`/`without_route`), `tests/test_steplog.py` 1 new (a kernel-route `run` logged with `route`, shown
     as `(kernel route)`, saved as `.yaml`, `.sh`, `.py` without `--route`); fakes updated in
     `tests/test_setup.py`, `tests/test_steplog.py`, `tests/test_reset.py`. Whole run 898 passed in 80.0 s, against
     893 in 82.9 s for `8abe3cd` measured right after on the same computer (load 1.1). Live on `sc-dev`: `log sc-dev
     --save` of log steps 47 and 49 (a `setup --route kernel` and a `run --route kernel`) to `.yaml`, `.sh` and
     `.py` (the files hold no `--route`); `replay run.yaml sc-dev --route kernel` ran both steps with `--route
     kernel` (setup skipped its 5 items; 38.6 s); `replay run.yaml sc-dev` (auto) said `Colab refuses SSH with HTTP
     403` once and ran both the same way (49.7 s); `bash run.sh sc-dev` took the kernel route by itself in both
     steps (24.9 s); a copy with a `serve` step, `replay ... --route kernel --from 2`, stopped at it before
     running anything, exit 1, with the warning, the error and `next: ... --from 2 --route auto`. The check's files
     are deleted on the VM (`/content/sc-live`, the `hf` download) and here; the markers of the check's items stay
     in `/content/.schu-colab/setup/` on `sc-dev`.
     Review fixes 2026-12-04 22:41 (-03): a stop at a `serve`, `distill` or `benchmark` step that is the file's last
     step says that nothing remains after it instead of naming `--from N+1`. The replay's wait for a `job start`
     step follows the step's route: with `auto`, when Colab refuses the held SSH session with HTTP 403 during the
     wait, `Reach.wait` reaches NAME again through `routes.open_session` (the kernel route) and waits there.
     Saved files: see item 1 (options are spelled in full, so `without_route` sees every `--route`). Tests:
     `tests/test_replay.py` 2 (the last-step text; a job step after a 403 that arrives between the replay's connect
     and the step: the step and then the wait go over the kernel route, `ok: true`).
  4. **A leftover `colab exec` process on the local computer.** One hung `colab exec` call stayed alive for about
     50 minutes and one later cell hung while it lived (see Step 34 item 3). Every `colab exec` schu-colab starts
     gets a timeout and is killed when it passes it; `doctor NAME` lists `colab exec` processes of that session
     older than a few minutes and names the command that ends them.
     Done 2026-12-04 21:45 (-03), Part C: `doctor NAME` adds two checks. `colab exec lock`: who holds NAME's lock
     now (from `/proc/locks`), else the holder the lock file still records (`kernel.lock_holder`) when that process
     ended without releasing it, said as "no longer exists" (or "exists but does not hold the lock" for a reused
     pid). `colab calls for NAME older than 35 min`: this user's `colab exec`/`upload`/`download` processes for NAME
     on the local computer older than `doctor.LEFTOVER_SECONDS` (35 min, above the longest local limit schu-colab
     puts on one call, 1900 s for a survey cell of `kernel_files`; a test checks every limit against it), with pid,
     age and command line, a FAIL with `fix: schu-colab doctor NAME --end-leftovers`; younger calls are counted and
     left alone. One way, decided: schu-colab ends them itself with `doctor NAME --end-leftovers` (SIGTERM and
     SIGCONT, SIGKILL after 3 s to those that still match), rather than printing a `kill` line, because it reads
     `/proc` again at that moment and matches exactly: the program is `colab` (or a Python interpreter running a
     file named `colab`, as `/proc` shows a `#!` script), the subcommand is `exec`, `upload` or `download`, and
     the session is given as `-s NAME`, `-sNAME`, `--session NAME` or `--session=NAME`; a shell line, `timeout`, an
     editor or a name that only contains NAME never matches. `ssh NAME --reset` was not chosen: it is for SSH and
     ends things on the VM too. `src/schu_colab/localprocs.py` is the one reader of `/proc` (standard library;
     `list_processes`, `signal_process`, `process_alive`, faked by tests and refused in `tests/conftest.py`); the
     process functions of `reset.py` moved there, and `reset.is_proxy` uses its exact matching. Tests:
     `tests/test_localprocs.py` (17: matching, only old calls of NAME ended, a pid reused before SIGKILL left
     alone, one real read of `/proc` for a child), `tests/test_doctor.py` 4 new; whole run 865 passed in 61.2 s
     (839 in 57.1 s at `b76b60d`; the new tests take under 1 s). Live on `sc-dev`: `doctor sc-dev` during two
     `run` calls showed `held by pid ... schu-colab run sc-dev --route kernel ...` and `none; 1 younger call(s) in
     use, left alone`; with the age lowered to 5 s in a script, a real `colab exec -s sc-dev` of a 20 s cell (8 s
     old) was listed and ended (exit -15) while a decoy `python3 -c ... /home/bpsa/x/bin/colab exec -s sc-dev`
     kept running; the next `run sc-dev --route kernel -- echo after-kill` worked (15 s).
     Review fixes 2026-12-04 22:01 (-03), Part C: a call's age counts from boot time, so it includes time this
     computer was suspended, while the limits run on a monotonic clock. Rule now (`localprocs.classify_session_calls`):
     a call at least 35 min old is a leftover unless it descends by parent pid (field 4 of `/proc/PID/stat`, walked
     up through this user's processes) from a process that holds NAME's lock file in `/proc/locks`; such a call is
     listed as in use and never signalled. A call reparented to pid 1 or a subreaper, or whose ancestors hold no
     lock, stays a leftover. When `/proc/locks` cannot be read no call is called a leftover and `--end-leftovers`
     ends nothing. `/proc/locks` is matched on device and inode (`localprocs.lock_holder_pids`; waiters are not
     holders); `colab exec lock` says "cannot tell" when `/proc/locks` cannot be read or the lock changed hands
     between its two reads. `--end-leftovers` waits up to 2 s (`localprocs.KILL_WAIT`) after SIGKILL before it
     lists again. The interpreter of a `colab` script is any program whose name starts with `python` or `pypy`
     (`python3.13t`, `pypy3`), with interpreter options (`-u`, `-W VALUE`, `--`) before the script; `-c`/`-m`, a
     shell, `timeout`, `env`, `sudo` or an editor never match (also `reset.is_proxy`). `localprocs.PROC` is the one
     path to `/proc`; `tests/conftest.py` points it at `tmp_path/proc` and refuses `signal_process`, so no test
     reads this computer's processes or locks (the real-`/proc` test and the real-`/proc/locks` doctor test now
     use a fake tree). Tests: `tests/test_localprocs.py` 33, `tests/test_doctor.py` 17, `tests/test_keepalive.py`
     45, `tests/test_kernel.py` 23, `tests/test_reset.py` 58 (176 passed in 9.9 s); whole run 893 passed in 58.3 s
     (865 in 61.2 s at `ab0e68a`). No live check.
- [x] **Step 36 — a session that Colab ends by itself.** Items 1, 2 and 4 done (Part E); 3 and 5 done (Part F). Seen on 2026-12-04: Colab ended the L4 session `qg-l4b`
  after 12.56 h (created 2026-12-03 17:17, last seen running 2026-12-04 05:50); the cause is unknown. A coding
  agent's wait on a job of that session did not return for about 4 hours, and all job logs on the VM were lost.
  The owner states that an L4 session is limited to 24 hours of continuous run. Five items:
  1. **`job wait` ends when the session is gone.** While it polls, `job wait` (and `run`, `serve`) checks that
     the session is still listed and running; when it is not, it exits with a code of its own and a message that
     says the session ended, when it was last seen, and that the job's log on the VM is lost.
     Done 2026-12-04 23:10 (-03), Part E. Before (read in the code at `459ab8f`, the kernel cases also run against
     fakes): no loop of schu-colab hangs without bound, but none said that the session had ended. Over the kernel
     route `colab exec` says "appears to be lost (404/401)" on the first cell after Colab ends a session (and drops
     its own record of it); `kernel.exec_cell` then raised kind `gone` with `colab exec says the session NAME is
     lost` and `next: schu-colab list` (exit 2). When the colab CLI had already dropped the record (`colab stop`,
     an earlier "lost", or a token refresh that finds no assignment) it prints `Session 'NAME' not found.`: four
     calls and 21 s of pauses, then `the kernel of NAME did not complete a cell in 4 colab exec calls` with `next:
     schu-colab status NAME`; a cell that hangs is cut at its limit, so that took about 11 min (4 x 160 s + 21 s).
     Over SSH a call through a master whose VM is gone fails with 255 within 60 s (`ServerAliveInterval=15`,
     `ServerAliveCountMax=4`), the reconnect checks `colab sessions` and ended with `no session named 'NAME'`,
     `next: schu-colab list` (exit 2). `job wait`, `job logs --follow`, `setup`, `replay`, `serve`, `distill`/
     `benchmark --wait` all go through these. The 4-hour wait of 2026-12-04 is not explained by this code nor by
     the example helper (its `follow` gives up after 8 calls of at most 90 s); what that agent ran is not known.
     Now: `src/schu_colab/watch.py` `Presence` is held by `jobs.wait`, `jobs.follow`, `kernel.follow` (so `run` over
     the kernel route and `setup`) and `services.serve`; `replay` and `distill`/`benchmark --wait` use `jobs.wait`
     and `jobs.follow`. After a poll that answered it reads `colab sessions` once `watch.CHECK_EVERY` (60 s) has
     passed; after a poll that failed it reads it at once; a session missing from two listings 5 s apart
     (`CONFIRM_PAUSE`), or listed with another endpoint than at the first read, has ended. `kernel.exec_cell` and
     `kernel.copy_file` read `colab sessions` after every failed try (a hung cell now ends after one try, about
     3 min) and turn "appears to be lost" and "not found" into the same error; `Session.run` does after a failed
     reconnect. The error: kind `gone` (`errors.GONE`), exit 69 (`errors.GONE_EXIT`, EX_UNAVAILABLE; not 1, 2 or
     124), text `the session NAME has ended: Colab no longer lists it; Colab ended it between T1 (last seen
     answering) and T2 (first seen missing). The log /content/.schu-colab/jobs/ID/log on the Colab machine is lost
     with it; schu-colab keeps no copy of it on this computer. ...`, `next: schu-colab cost NAME`, and `schu-colab
     new NAME --gpu HW` named; `--json` adds `kind`, `session`, `last_seen`, `missing_since`, `stopped`,
     `still_listed`. A stop by `schu-colab stop` in another process is named as such. The lost-files sentence is one
     function, `watch.lost_files` (Part F changes it when a local copy exists). When `colab sessions` fails too, the
     session is not known to have ended: the loop says so once on stderr, polls again every 30 s, and gives up
     after 30 min without an answer from either (kind `colab-unreachable`, exit 2). `status NAME` (and so every
     command's first check) raises the same error for a session the ledger has. The JSON error document of every
     command now carries `kind` when the error has one. Also: `process.last_line`, through which every error quotes
     a program's output, redacts `...token=VALUE` (`process.redact`): a failed `colab upload` printed its whole URL
     with `colab-runtime-proxy-token=` on stderr. Tests: `tests/test_watch.py` (17, 0.4 s; fake clocks), 1 new in
     `tests/test_ssh.py`, fakes of `colab sessions` added to `tests/conftest.py` (`LocalKernel.list_sessions`,
     `ended`), `tests/test_jobs.py`, `tests/test_kernel.py`, `tests/test_kernel_files.py`; whole run 924 passed in
     61.6 s (906 in 62.6 s at `459ab8f`). Live on the second CPU session `sc-gone` (created for this check, ended by
     it): a 10-minute job `sleep 600` over the kernel route, `job wait sc-gone ten --route kernel` and `watch
     sc-gone --every 20s` in two local processes, then `colab stop -s sc-gone` called directly (no `stop` event in
     the ledger) at 23:08:36, done at 23:08:38. The wait returned at 23:08:48 (10 s after) with exit 69 and the
     text above (T1 23:08:33, T2 23:08:42); the watch at 23:08:59 (21 s after) with exit 69 (T1 23:08:08 from the
     ledger, whose `seen` lines are at most one a minute). This proves the path of a session that leaves Colab's
     list without a `stop` event; it does not prove the first-cell "appears to be lost" of a real end (`colab stop`
     also drops the colab CLI's record, so the wait saw "not found"; the unit tests cover "lost"), nor the SSH
     route live (SSH is refused with HTTP 403 on these sessions).
     Review fixes 2026-12-04 23:37 (-03): exit 69 now means exactly "ended without `schu-colab stop`" (or not
     reached: "lost" while still listed by name); a session `schu-colab stop` stopped or is stopping is kind
     `stopped`, exit 2, `next: schu-colab new NAME --gpu HW`. A session whose machine (the ledger's endpoint) Colab
     lists as `[?] ENDPOINT` has not ended: kind `listed-without-name`, exit 2, `next: schu-colab list`, no
     `missing` line, its `seen` lines go on and `cost` counts it as running; the colab CLI 0.8.0 reaches a session
     only by its local record (`colab stop`, `exec`, `url` look it up by name; `colab new` always assigns a new
     machine; `unassign(endpoint)` exists only in its Python client), so the text sends the user to the Colab web
     page (Runtime > Manage sessions). An exit-0 `colab sessions` with no session line and no `[colab] No active
     sessions found on server.` cannot tell (kind `colab-sessions-failed`: the loops keep waiting; `new`, `stop`,
     `list`, `status` stop with exit 2; `doctor` fails its "signed in" check). `replay` stops with exit 69 and
     `next: schu-colab cost NAME` when a step ends that way. A poll that answered "no job" keeps that error. The
     generic `' not found` mark is now the colab CLI's own `[colab] Session 'NAME' not found.`. Redaction covers
     `Authorization:` schemes, keys ending in `token` with `=`, `:` or `%3D`, and quoted values.
  2. **A watch command.** One command (for example `watch NAME`) that blocks and exits when the session stops
     answering or leaves the list, for a caller that works through other tools. The agent ran
     `sleep 2700; schu-colab cost NAME` in the background three times in its place.
     Done 2026-12-04 23:10 (-03), Part E: `schu-colab watch NAME [--every 1m] [--timeout DURATION] [--json]`
     (`watch.watch`, in `cli.COMMAND_MODULES`). Decided: it reads only `colab sessions` (one HTTP call to Colab per
     `--every`, at least 10 s) and runs no cell, so it is no kernel activity: it neither keeps the session from
     being ended nor extends its billing (the help says so). It cannot tell "listed but dead" from alive; the next
     command that reaches the session can (its kernel answers 404/401). It blocks while Colab lists NAME with the
     endpoint it had at the start and ends with the error and exit 69 of item 1 (`--json`: that one document);
     exit 124 when `--timeout` passes while NAME still runs; `colab sessions` failing is said once and tolerated
     for 30 min. `AGENTS.md` (both copies) and `README.md` name it. Live: see item 1.
     Review fixes 2026-12-04 23:37 (-03): a failing `colab sessions` at the start is tolerated as later (30 min);
     `--every` and `--timeout` refuse a bare number (`--timeout 3600` was 60 hours); `job wait --timeout` keeps
     seconds and its help says so.
  3. **Age and time left.** `status`, `list` and `cost` show the session's age and the hours left before the
     24-hour limit; `job start` and `new --reuse` warn when less than a stated margin is left. Confirm the limit
     per accelerator first (the owner named it for the L4).
     Done 2026-12-04 23:58 (-03), Part F. The limit: neither the colab CLI 0.8.0 source (read under
     `/home/bpsa/x/lib/python3.12/site-packages/colab_cli`) nor its help names a limit on run time; its assignment
     records carry no start time either. The only source is the owner's statement of 2026-12-04 (an L4 session is
     limited to 24 hours of continuous run), so `src/schu_colab/runlimit.py` `RUN_LIMIT_HOURS = {"L4": 24.0}` is the
     one table, and every other accelerator's limit is unknown (age only). It is not a guarantee: Colab ended
     `qg-l4b` after 12.56 h; the texts say so (`runlimit.LIMIT_SOURCE`, `NOT_GUARANTEED`). Age = now minus the
     ledger's `new` (`runlimit.age_hours`); a session schu-colab did not create shows `unknown start, age unknown`.
     `list` and `status` (`sessions.with_hours`, JSON `age_hours`, `limit_hours`, `hours_left`) print `age 4.49 h,
     0.36 units so far` and for an L4 `..., 4.00 h left of 24 h`; `cost` prints `running, age 2.00 h, 22.00 h left
     of 24 h` for a running session (`SessionCost` gets the same three fields). `job start`, `setup` and `new
     --reuse` call `runlimit.warn_near_limit`: a line on stderr when less than `WARN_HOURS` (2 h) is left (or the
     limit has passed), never a refusal. Tests: `tests/test_runlimit.py` (7), 3 in `tests/test_sessions.py`, 1 in
     `tests/test_cost.py`. Live on `sc-dev` (CPU): `list` and `status sc-dev` printed `sc-dev CPU | Standard | 0.08
     units/h (colab usage) | age 4.49 h` (no limit for CPU), `cost sc-dev` printed `running, age 4.49 h | 4.49 h |
     0.36 units at 0.08 units/h (colab usage)`.
     Review fixes 2026-12-05 00:23 (-03): past the limit `list`, `status` and `cost` printed `-1.50 h left of 24
     h`; now `1.50 h past the 24 h observed for an L4` (`runlimit.left_text`, the wording of `warn_near_limit`).
     Tests: 1 in `tests/test_runlimit.py` changed, 1 new in `tests/test_sessions.py`.
  4. **The end time.** `cost` printed `ended by Colab (time unknown)`. Record the last time the session answered
     (every schu-colab command that reaches it updates it) and print "ended by Colab between T1 and T2".
     Done 2026-12-04 23:10 (-03), Part E. `seen` was written by `sessions.list_sessions` (each listed session),
     `Session.run` (a command over SSH that did not fail with 255), `kernel.exec_cell` (a cell that answered) and
     `kernel.copy_file`, at most one per session per `ledger.SEEN_EVERY` (60 s, kept) however often a loop polls;
     now also an rsync that succeeded (`files.run_rsync`) and the VM side of `ssh --reset` (`reset.end_on_vm`). New
     ledger event `missing` (`ledger.record_missing`, from every listing): a session schu-colab created and never
     stopped that `colab sessions` no longer lists, or lists on another machine; once per session, undone by a
     later `seen` (a listing that missed it). `stop` does not write it (`list_sessions(note_missing=False)` after
     `colab stop`). `cost` prints `START -> T1 ended by Colab between T1 and T2, counted to the first`
     (`costs.ended_text`; JSON `state` is now `ended by Colab`, with `last_seen` and `missing_since`), `list` adds a
     line per such session last seen within 24 h (`sessions.ENDED_LIST_HOURS`; JSON `ended`), `status NAME` exits
     69 with the item 1 text. What is charged did not change: the hours stop at T1, the last time schu-colab saw the
     session alive (the rule of `costs.build_report` since the ledger exists), so `cost` gives the lower bound and
     the true bill lies between T1 and T2. A ledger written before this change gets its T2 at the first listing
     after it: on this computer `qg-l4b` shows `between 2026-12-04 05:50 and 2026-12-04 23:06`, a true but wide
     span. Live: `cost sc-gone` printed `2026-12-04 23:07 -> 2026-12-04 23:08 ended by Colab between 2026-12-04
     23:08 and 2026-12-04 23:08, counted to the first | 0.02 h`; `list` printed `sc-dev` and two `ended by Colab
     between ...` lines (`qg-l4b`, `sc-gone`); `sc-gone` is no longer listed.
     Review fixes 2026-12-04 23:37 (-03): `missing` is written only when a second listing 5 s after the first
     (`sessions.CONFIRM_PAUSE`) misses the session too, and a `seen` that follows a `missing` is always written (it
     was skipped within 60 s of the last `seen`). `schu-colab stop` writes `stopping` before `colab stop`, then
     `stop`, or `stop-failed` when the session is still listed or the stop is cut short; a run that is stopping gets
     no `missing`, and another process names the stop. The checks made on every listing read
     `ledger.current()`: an index beside the ledger (`ledger.jsonl.runs.json`, each name's latest run, the offset it
     covers and hashes of the ledger's start and of the bytes before that offset), so a listing reads only the new
     lines (synthetic 50 MB ledger: 2.6 to 16.8 s per listing before, 0.03 to 0.09 s after the first listing, which
     builds the index). The label stays `ended by Colab`; `cost --help`, `list --help` and `AGENTS.md` say it
     covers an end by `colab stop` or the Colab web page, and errors say "it ended without `schu-colab stop`".
  5. **Job logs kept on the local computer.** When a job ends, or at each `job wait` poll, copy the new part of
     its log to a folder on the local computer (off by default for large logs; a size limit), so a session that
     ends does not take the log with it.
     Done 2026-12-04 23:58 (-03), Part F: `src/schu_colab/joblogs.py`. Decided: on by default, with caps, because
     the local disk is the only place a log outlives its session and the caps keep the folder small on a disk with
     about 3 GB free: at most 32 MiB per job (`JOB_CAP`, the log's first 32 MiB; the copy then says where it stops)
     and 256 MiB in all (`TOTAL_CAP`, the copies changed longest ago removed first); `SCHU_COLAB_LOG_COPIES=off`
     turns it off. Where: `~/.local/share/schu-colab/job-logs/NAME/START/ID.log` and `ID.json` (START = the ledger's
     `new` time of NAME, so a new session of the same name gets another folder; a session schu-colab did not create
     gets no copy), folders 0700, files 0600, appended under `flock`, from byte 0 without gaps. Who copies: what
     the readers read anyway, through two functions: `jobs.logs` (so `job logs`, `job logs --follow`, `setup` over
     SSH, `distill`/`benchmark --wait`) and `kernel._read_log` (so `run` over the kernel route and `setup` there)
     call `jobs.keep_copy`. `job wait` reads only the status otherwise: its poll (`jobs.poll`) now puts the log read
     from the copy's end into the same snippet, so over SSH it is the same `ssh` call and over the kernel route the
     same cell (no extra cell; the cost there: the cell prints the new bytes gzip-compressed and base64-encoded, up
     to 256 KiB of log per poll, and the colab CLI's history file grows by about 1.3 times their compressed size, as
     for a `job logs`; chosen because a wait is often the only reader of a long job). `job logs NAME ID` for a
     session that has ended (kind `gone` or `stopped`) or that Colab lists without its name prints the copy from
     `--from`, exit 0, and says on stderr `(the session NAME has ended; this is the copy of the log of job ID kept on
     this computer, PATH: bytes 0 to N of the log; at the last read, TIME, ...)` with whether the job had ended
     and what is lost (`--json`: `copy`, `note`, `session_error`); without a copy the session error stands.
     `watch.lost_files(job_folder, session)` names the copy (`schu-colab keeps a copy of it on this computer, PATH:
     ...`) or says `has no copy`; without a job, the folder and count of the session's copies; `Presence` works it
     out when it raises (`jobs.lost_text`). `tests/conftest.py` points `joblogs.COPY_DIR` into `tmp_path`. Tests:
     `tests/test_joblogs.py` (12, 1.8 s; the kernel ones run the VM scripts through the fake `colab exec`); whole run
     (all of Part F) 963 passed in 62.8 to 71.2 s in four runs (936 in 61.9 s at `2df2c52`; the five suites
     the change touches most, `test_kernel`, `test_kernel_files`, `test_setup`, `test_jobs`, `test_watch`: 36.1 s
     before, 36.9 s after, so most of the rise is this computer's load). Live:
     on `sc-dev` a 30-second job (`for i in $(seq 1 30); do echo "line $i $(date +%T)"; sleep 1; done`, id `copy30`,
     `--route kernel`), `job wait sc-dev copy30 --route kernel` (33.7 s here): `copy30.log` mode 600, 501 bytes, 30
     lines `line 1 02:55:47` to `line 30 02:56:16` (VM clock, UTC), folders 700, `copy30.json` `done: true,
     exit_code: 0`; `job logs sc-dev copy30` printed the same lines from the VM. Second CPU session `sc-gone2`
     (created for this check, ended by it): job `known` (`echo alpha; echo beta; echo gamma`), `job wait`, then
     `colab stop -s sc-gone2` called directly; `job logs sc-gone2 known` printed `alpha`, `beta`, `gamma` and `(the
     session sc-gone2 has ended; this is the copy of the log of job known kept on this computer, .../sc-gone2/
     20261205T025644Z/known.log: bytes 0 to 17 of the log; at the last read, 2026-12-04 23:56:58 -0300, the job had
     ended (exit 0) and this is its whole log)`, exit 0; `job wait sc-gone2 known` ended with exit 69 and `schu-colab
     keeps copies of the 1 job log it read on this computer, in .../sc-gone2/20261205T025644Z`; `list` shows
     `sc-gone2` only as `ended by Colab between 2026-12-04 23:56 and 2026-12-04 23:57`.
     Review fixes 2026-12-05 00:23 (-03). (a) One copy per run: an id used again on one session (`setup-<recipes>`,
     a `serve` name, any id after `jobs.remove`) kept or mixed the earlier run's bytes. Every log read now carries
     the run's mark, the job's `started` file (`logs_script` header `SIZE EXIT RUNNER PACKING FROM RUN`, no extra
     cell), kept as `run` in `ID.json`; a read of another run, or without a mark of a log shorter than the copy,
     empties the copy first. Chosen: the earlier run's copy is replaced, not kept. `job wait`'s poll always carries
     the log part (`joblogs.wanted` gives the copy's size and run; the VM reads from byte 0 when its run differs),
     so a second run is copied even after a complete first one. For one run, `done` never goes back to false and
     the size on the Colab machine never goes down (two writers). (b) Every public function of `joblogs` catches
     `OSError`/`ValueError` (one warning on stderr per kind, then "no copy"), so a broken copy folder no longer
     changes the result of `job wait`, `job logs` or the exit 69 of an ended session. (c) `job logs --from -3` on an
     ended session refuses as the live path does (`jobs.check_offset`). (d) The log part of a poll is capped at
     `jobs.POLL_LOG_CHUNK` = 256 KiB on both routes (over SSH about 350 kB of base64, about 22 s of the 60 s call at
     128 kbit/s); the snippet exits with the status part's code, and a failed combined call is repeated once as a
     plain status. (e) `_trim` spares copies changed within 300 s (`SPARE_SECONDS`) and copies another process
     holds (`flock LOCK_NB`), opens with `O_NOFOLLOW` (so do the writes), removes `ID.json.PID.tmp` files older
     than 300 s; a writer whose file was removed between open and lock opens it again. (f) `job logs NAME ID --copy
     START` prints the copy kept from the session NAME that started at START (UTC, the folder name), without any
     colab command; the "no job" error (and the ended-session error without a copy) names the earlier sessions'
     copies and that command. Tests: 12 new in `tests/test_joblogs.py` (24 in all), headers updated in
     `tests/test_jobs.py`. Live on `sc-dev` (kernel route): job `review-same` printing `first-run 1` to `first-run
     20` (251 bytes), `job wait` (exit 0; copy 251 bytes, run `1796440947.538124223`), folder removed with `run`,
     the same id started again printing `second-run` twice and `exit 3`, `job wait` exit 3: `review-same.log` 22
     bytes, only the two `second-run` lines, `review-same.json` `run 1796440970.564246877, vm_size 22, done true,
     exit_code 3`.
  Also in Part F, the two defects the review of `2df2c52` named (a session whose machine Colab lists as `[?]`):
     `keepalive.py` `Keepalive.round` matched by name and ended with `gone`; now such a round is `skip-unnamed` (its
     log line names the machine and says the ping cannot reach it), sends no ping and the loop goes on until
     `--hours` or until the machine leaves the list (`gone`). No ping: the colab CLI 0.8.0 `colab exec -s NAME` looks
     NAME up only in its own record (`common.py` `State.get_session`: `store.get(name)`, then `Session 'NAME' not
     found.`), which it has dropped. `sessions.new_session` refuses `new NAME` (also with `--reuse`) while the
     ledger's machine of NAME is listed without its name (kind `listed-without-name`, exit 2, `next: schu-colab new
     NAME --gpu HW --another-machine`); `--another-machine` creates the second machine anyway. Tests: 1 in
     `tests/test_keepalive.py`, 1 in `tests/test_sessions.py`.
     Review fix 2026-12-05 00:23 (-03): the `skip-unnamed` log line and its reason in `keepalive --status` also
     say that without pings Colab may end the session as idle.
- [x] **Step 37 — the billing rate shown for an L4.** On 2026-12-03 and 2026-12-04 `new` and `list` printed
  `L4 | Standard | 1.94 units/h` for `qg-l4b` and `qg-l4c`, while the `account (colab usage)` line of `cost`
  printed `rate now 2.73 units/h` with that one session active. `cost` itself charged 24.36 units for 12.56 h
  (1.94 units/h). Find which number the balance follows (the balance fell from about 1255 to 1221.16 units over
  14.93 session hours of the three sessions `qg-l4`, `qg-l4b`, `qg-l4c`, about 2.3 units/h, with other use of the
  account not excluded) and make `new`, `list` and `cost` print the same, true rate.
  Done 2026-12-04 23:58 (-03), Part F. Where each number came from: `1.94 units/h` is
  `sessions.COST_PER_HOUR[("L4", "Standard")]`, a number measured in schu-video-generator's L4 runs, printed by
  `new` and `list` (`SessionInfo.as_dict`) and multiplied by the hours in `cost` (`costs.rate`), so 12.56 h x 1.94
  = 24.36 units. `rate now 2.73 units/h` is the colab CLI's `colab usage` (`commands/usage.py`,
  `consumption.py`: `GET /tun/m/ccu-info`, fields `currentBalance`, `consumptionRateHourly`, `assignmentsCount`,
  printed as `Current balance: ... compute units`, `Usage rate: .../hr`, `Active assignments: N`): the account's
  rate over all its assignments, no rate per session. Its real output at 23:42 with `sc-dev` the only session:
  `Current balance: 1214.27 compute units`, `Usage rate: 0.08/hr`, `Active assignments: 1` (the table's CPU
  Standard 0.08). Which one the balance follows: `qg-l4c`, 2026-12-04 09:53 to 12:13 (-03), 2.33 h, the only
  session then:
  | interval | balance | drop | session hours | units/h |
  |---|---|---|---|---|
  | 09:50 to 11:00 | 1227.51 to 1224.58 | 2.93 | 1.12 | 2.62 |
  | 11:00 to 11:46 | 1224.58 to 1222.52 | 2.06 | 0.76 | 2.71 |
  | 11:46 to after the stop | 1222.52 to 1221.16 | 1.36 | 0.45 | 3.02 |
  | whole run | 1227.51 to 1221.16 | 6.35 | 2.33 | 2.73 |
  The balance follows `colab usage`'s 2.73; at 1.94 the run would have cost 4.52 units, not 6.35. The table was out
  of date: L4 Standard is now 2.73 (`measured`, the source in the comment). The CPU entries (0.08, 0.26) stay
  `measured` (`colab usage` with that session alone; 0.08 seen again today); T4, A100, H100 stay `approximate`
  (`~`, public Colab Pro rates, not checked: no GPU session was created). Colab's own rate wins for a running session
  when `colab usage` counts one active assignment (then the account's rate is that session's):
  `costs.reported_rate`, used by `list` (when it lists one session; with more no `colab usage` call), `status`, `new`
  (`cost_source: colab usage`, text `0.08 units/h (colab usage)`) and `cost` (`build_report`: that session's units
  at that rate, `rate_source`, text `... units at 2.73 units/h (colab usage)`); with two or more sessions the table
  is the estimate. Past charges: the ledger stores events, not charges or rates, so `cost` counts every past
  session again at today's table rate (`qg-l4b`: 12.56 h, 34.29 units instead of 24.36); the help of `cost` says so.
  Not explained: the task's 1255 to 1221.16 units over 14.93 h (2.3 units/h); at 2.73 those hours cost 40.8 units;
  the time of the 1255 reading is not recorded, so it may postdate part of `qg-l4b`. Tests: 2 in
  `tests/test_cost.py` (the rate from `colab usage`, the 2026-12-04 arithmetic), 1 in `tests/test_sessions.py`;
  numbers updated in `tests/test_cost.py`, `tests/test_keepalive.py`, `tests/test_sessions.py`. Live: `cost sc-dev`
  printed `account (colab usage): balance 1214.25 units, rate now 0.08 units/h, 1 active`.
  Review fix 2026-12-05 00:23 (-03): `status NAME` and `new` passed only their own session to `with_hours`, so
  NAME got the account's rate whenever `colab usage` counted one active session, even another one. Now Colab's
  rate goes to a session only when the whole `colab sessions` listing has one session and `colab usage` counts one
  active (`with_hours(listed, listed_total)`, `sessions.listed_status`); that `colab usage` call has a 15 s limit
  (`costs.RATE_SECONDS`; the other calls keep 60 s). Tests: 1 new and 1 extended in `tests/test_sessions.py`.
- [x] **Step 38 — `benchmark --pct-limit P`.** Score only the first P percent of each task's documents (P above 0,
  at most 100, decimals allowed), passed to lm-eval's `simple_evaluate` as the fraction P/100; `--pct-limit 100`
  scores every document (no limit), since lm-eval 0.4.13 reads a `limit` of 1.0 as one document. Not with
  `--limit N`. The report's `settings` records `pct_limit`; the log names it as a quick check.
