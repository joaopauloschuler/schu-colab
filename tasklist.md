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
