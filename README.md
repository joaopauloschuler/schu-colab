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
the full reference of every command.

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
`--reuse` is given, and retries `colab new` up to 4 times (30, 60, 120 s apart) when Colab has no
capacity (HTTP 503). `--high-mem` is ignored for L4, which has one shape. The same functions are in
Python: `schu_colab.new_session`, `list_sessions`, `session_status`, `stop_session` (sessions
come back as `SessionInfo`).

## Keepalive

```bash
schu-colab keepalive NAME [--every 7m] [--hours 8]   # start a background process here
schu-colab keepalive NAME --status                   # running, pid, settings, end time, last log line
schu-colab keepalive NAME --stop                     # end it; the session keeps running (and billing)
schu-colab keepalive NAME --foreground [--every 7m] [--hours 8]   # the same loop in this terminal
```

Colab keeps a session while its kernel is active. Work over SSH (everything schu-colab does)
does not touch the kernel, and Colab has ended L4 sessions used only over SSH (seen in
schu-video-generator). The keepalive is a local process that, every `--every` (at least 30 s;
`--hours` must be a finite number above 0),
runs `colab sessions` and then one `colab exec` that prints `A + 1` for a random `A` and checks the
answer. It skips the exec when the colab CLI's history file for NAME
(`~/.config/colab-cli/history/NAME.jsonl`) changed within `--every`, that is, when another
`colab exec` or `colab repl` finished in that time (the CLI writes the line when an execution ends,
so one still running does not count). A round that runs past its slot skips the slots it missed.

**It keeps a billed session billing**: an L4 kept alive for the default 8 hours is about 15.5
units. Start it only for a session you are going to use again soon, and stop it when you are done.
`start` prints the session's rate and the most units the run can cost.

The keepalive ends after `--hours`, when `colab sessions` no longer lists NAME (`gone`), on
`--stop`, on `schu-colab stop NAME`, or on SIGTERM; it never creates or stops a session. One line per
round goes to `~/.cache/schu-colab/keepalive/<hash>.log`: `ok rtt=Ns`, `skip-recent (Ns ago)`,
`wrong-answer`, `no-answer: ...`, `sessions-failed: ...`, `gone`, then a `stop ...` line. Its pid and
settings are in `<hash>.json` next to it. `list` shows `keepalive on` for a session with a running
keepalive (`"keepalive": true` under `--json`). `--stop` sends SIGTERM only when the pid's command line
is `... keepalive NAME --foreground ...`, and after 5 s SIGKILLs its process group (an in-flight
`colab exec` included). A missing or malformed state file means no keepalive; `stop NAME` always
goes on to `colab stop`. Starting a second keepalive for NAME returns the running one, or is an
error when `--every`/`--hours` differ.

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

`sync` sends new and changed files and deletes nothing unless `--delete` (then what is gone here
is deleted there). `--protect PATTERN` paths are never deleted or overwritten on the VM;
`--exclude PATTERN` paths are neither sent nor deleted. Patterns are rsync patterns (`keep/**`,
`*.ckpt`, `/top-only`). `--back` copies REMOTE_DIR here instead, with `--update` (a newer file here
is kept); it never deletes here and takes neither `--delete` nor `--protect`.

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
schu-colab forward NAME PORT [--local L] [--bind ADDRESS]   # ADDRESS:L here (default 127.0.0.1) -> 127.0.0.1:PORT on the VM
schu-colab forward NAME PORT --cancel
schu-colab forward NAME --list
```

`serve` starts COMMAND as a detached job whose id is the service name (default `svc-PORT`), then
polls (0.5 s growing to 2 s, one ssh call each) until `127.0.0.1:PORT` on the VM accepts a TCP
connection, and prints the time that took. A job that ends first fails with its last 20 log lines;
a port still silent after `--wait` (default 300 s) fails and leaves the job running (`job logs`,
`job kill` work on it). Serving the same command again while it runs only waits for the port.
`--forward` then forwards the port as `forward NAME PORT` does, and `--bind ADDRESS` forwards it
bound to ADDRESS (it implies `--forward`; see the next section).

`forward` adds `-L 127.0.0.1:L:127.0.0.1:PORT` to the session's held SSH master (`ssh -O forward`;
`-L ADDRESS:L:127.0.0.1:PORT` with `--bind ADDRESS`). L defaults to PORT, or the next free port on
that address here when PORT is taken (a closed connection still in TIME-WAIT does not count as
taken: ssh can listen there). By default the local side binds only to 127.0.0.1. One forward per VM
port: forwarding it again with the same address returns its local port, and with another address
is an error that names `forward NAME PORT --cancel`; `--cancel` removes it with the `-L` spec it was
made with. The forward lives as long as the master: `stop` ends it, and the master ends by itself
after 20 minutes with no ssh call and no open forwarded connection (a listening forward alone does
not keep it up). `--list` reads a small record next to the master's known_hosts file and shows each
forward's address (`0.0.0.0:8188 -> VM 127.0.0.1:8188`). The JSON result of `forward` and of `serve
--forward` has `bind`, `url` (to open on the local computer), `lan_urls` (`[{"url", "interface"}]`, for
other computers) and `warning` (null for a 127.x address).

In Python: `Session(NAME).serve(command, port, name=None, cwd=None, wait=None, forward=False,
bind="127.0.0.1")` and `.services()` return `Service` (`.name`, `.port`, `.answers`, `.job`,
`.seconds`, `.local`, `.bind`); `.forward(port, local=None, bind="127.0.0.1")` returns the local
port, `.unforward(port)` the local port it removed, `.forwards()` a list of `Forward(local, remote,
bind)`.

## Reaching a forwarded service from another computer on the local network

By default a forward listens on 127.0.0.1, so only the local computer opens it. To let another computer
on the same network open a service on the VM through the local computer, bind the forward to a network
address of the local computer:

```bash
schu-colab forward NAME 8188 --bind 0.0.0.0        # every IPv4 address of the local computer
schu-colab forward NAME 8188 --bind 192.168.1.20   # only this address (one of the local computer's, see `ip -4 addr`)
```

`serve ... --bind ADDRESS` does the same once the service answers (the walkthrough below). `--bind`
takes an IPv4 address of the local computer or `0.0.0.0`; a host name, an IPv6 address, a multicast,
broadcast or reserved address, or an address the local computer does not have is an error (with `serve
--bind`, before the job starts). A port below 1024 needs root here; give `--local` 1024 or more. No
`GatewayPorts` setting is needed (ssh honours an explicit bind address), and schu-colab changes no
ssh configuration, firewall rule or system setting.

**Warning.** The port is then open to every computer that can reach that address, not only yours.
schu-colab does not protect the forwarded service: ComfyUI has no login, so anyone who reaches it
can run workflows and code on the VM and spend your compute units. Use it only on a network you
trust, and only while you need it. A local firewall may still block the port; schu-colab does not
check or change that. The command prints this warning (and `--json` carries it in `warning`).
`schu-colab forward NAME PORT --cancel` closes the port again (step 8 below).

### Walkthrough: ComfyUI on a Colab VM, opened from another computer on the local network

"The other computer" has the browser. The session is `comfy1`.

1. Create the session, with the GPU of your choice:

   ```bash
   schu-colab new comfy1 --gpu L4               # or T4, G4, A100, H100; --high-mem for a High-RAM shape (not L4)
   ```

   It bills from now until step 9 (`schu-colab list` shows the rate).

2. Install ComfyUI and the models. `--preset comfyui` clones ComfyUI into `/content/ComfyUI` with its
   requirements (without the torch lines) and the custom nodes of `--nodes`, each with its
   requirements. It downloads no model and does not start ComfyUI. Models come from a recipe of
   your own: an `hf` item per ungated file, with `dest` the ComfyUI model folder of its kind.

   ```bash
   printf 'hf:\n  - {repo: Comfy-Org/Qwen-Image, file: split_files/vae/qwen_image_vae.safetensors, dest: /content/ComfyUI/models/vae/}\n' > models.yaml
   schu-colab setup comfy1 --preset comfyui models.yaml
   schu-colab setup comfy1 --preset comfyui --nodes city96/ComfyUI-GGUF models.yaml   # the same, with a custom node
   ```

3. Start ComfyUI and forward its port on every address of the local computer. ComfyUI itself listens
   only on the VM's 127.0.0.1; the forward is what other computers reach. On a CPU session add
   `--cpu` to ComfyUI's command.

   ```bash
   schu-colab serve comfy1 --port 8188 --cwd /content/ComfyUI --bind 0.0.0.0 -- python main.py --listen 127.0.0.1 --port 8188 --disable-auto-launch
   ```

   `serve` waits (up to 300 s) until port 8188 answers on the VM, then
   forwards it and prints `forwarded 0.0.0.0:L -> VM 127.0.0.1:8188`, one `http://ADDRESS:L/
   (INTERFACE)` line per address of the local computer it reads from the kernel (one per interface),
   `this computer: http://127.0.0.1:L/`, and the warning. L, the port here, is 8188 when that port is
   free here, otherwise the next free one; the steps below assume 8188. To bind one address only,
   give it instead of `0.0.0.0` (`--bind 192.168.1.20`).

4. Find the address of the local computer on the network the other computer is on. It is one of the
   addresses step 3 printed; `ip -4 addr` lists all of them (several per interface too):

   ```bash
   ip -4 -br addr        # one line per interface: name, state, address/prefix, e.g. enp0s3 UP 192.168.1.20/24
   ```

   Pick the one on the other computer's network (same prefix as the other computer's address,
   192.168.1.x in this example). These are the local computer's addresses; whether the other computer
   reaches them depends on the network (see the next section).

5. Check from the local computer first, on the loopback address and on the network address:

   ```bash
   curl -sS --max-time 10 http://127.0.0.1:8188/system_stats
   curl -sS --max-time 10 http://192.168.1.20:8188/system_stats
   ```

   Each prints ComfyUI's JSON (`"system"`, `"devices"`); a failure prints curl's reason.
   `schu-colab forward comfy1 --list` shows `0.0.0.0:8188 -> VM 127.0.0.1:8188`.

6. On the other computer, open `http://192.168.1.20:8188/` in a browser (the local computer's address
   from step 4). When it does not load while step 5 worked, the network or a firewall stops it; when
   the local computer is a virtual machine, see the next section.

7. Between uses, `schu-colab keepalive comfy1` keeps the kernel active (browser traffic goes over
   SSH, which Colab does not count as activity); it also keeps the session billing. It does not keep
   the forward: the keepalive uses `colab exec`, not SSH, and the SSH master, with its forwards,
   ends 20 minutes after the last ssh call and the last connection through the forward close. Then
   step 6 no longer loads, `schu-colab forward comfy1 --list` shows `no forwards` and step 8 says
   the port is not forwarded. This makes the forward again, on a new master:

   ```bash
   schu-colab forward comfy1 8188 --bind 0.0.0.0
   ```

8. Undo the exposure when you are done with it:

   ```bash
   schu-colab forward comfy1 8188 --cancel
   ```

   A forward outlives the job it points to: `job kill` does not cancel it, `forward NAME PORT
   --cancel` does. ComfyUI goes on running on the VM; `schu-colab forward comfy1 8188` reaches it
   from the local computer only.

9. Stop the session. It bills until this command; `stop` also ends the keepalive, the SSH master and
   every forward of the session.

   ```bash
   schu-colab stop comfy1
   schu-colab cost comfy1
   ```

### When the local computer is itself a virtual machine

The other computer reaches the forward only when the local computer is reachable at ADDRESS. A VM guest
behind NAT or a container is not, without a port-forward rule or bridged networking.

**Recognising NAT.** In a VirtualBox guest with a NAT adapter, `ip -4 -br addr` shows `10.0.2.15/24`
(the default address of VirtualBox NAT) and `ip route` shows `default via 10.0.2.2`. That network
exists only between the guest and VirtualBox: the other computer cannot ping or open 10.0.2.15,
though step 5 works inside the guest.

**VirtualBox, option A: a NAT port-forward rule.** Run `VBoxManage` on the VirtualBox host, not in
the guest. The rule is `NAME,PROTOCOL,HOST-IP,HOST-PORT,GUEST-IP,GUEST-PORT`. Put the host's LAN
address in HOST-IP (192.168.1.10 here), so the host listens only there; an empty HOST-IP
(`comfyui,tcp,,8188,,8188`) makes it listen on every address of the host. An empty GUEST-IP means
the address VirtualBox's DHCP gave the guest (10.0.2.15 by default).

```bash
VBoxManage controlvm "VM NAME" natpf1 "comfyui,tcp,192.168.1.10,8188,,8188"    # the VM is running
VBoxManage modifyvm "VM NAME" --natpf1 "comfyui,tcp,192.168.1.10,8188,,8188"   # the VM is powered off
VBoxManage showvminfo "VM NAME" --machinereadable | grep '^Forwarding'         # the rules (Windows host: | findstr Forwarding)
VBoxManage controlvm "VM NAME" natpf1 delete comfyui                           # remove it (running VM)
VBoxManage modifyvm "VM NAME" --natpf1 delete comfyui                          # remove it (powered off)
```

In the VirtualBox window the same rule is under Settings → Network → Adapter 1 (Attached to: NAT)
→ Advanced → Port Forwarding. VirtualBox delivers the connections to the guest's NAT address,
10.0.2.15, not to its 127.0.0.1, so the guest's forward must listen there: `--bind 0.0.0.0` or
`--bind 10.0.2.15`; the default 127.0.0.1 is not reached by the rule. The other computer then opens
`http://192.168.1.10:8188/`, the VirtualBox host's address on the network, not the guest's.

**VirtualBox, option B: a bridged adapter.** Settings → Network → Adapter 1 → Attached to: Bridged
Adapter, Name: the host's network interface (or, powered off, `VBoxManage modifyvm "VM NAME" --nic1
bridged --bridgeadapter1 HOST-INTERFACE`). The guest then gets its own address on the network
(`ip -4 -br addr` shows it), and the walkthrough applies as written, with that address.

### Without `--bind`: an ssh forward from the other computer

A safer way needs no `--bind`: when the local computer runs an SSH server, the other computer makes its
own forward to the local computer's 127.0.0.1 forward and opens it locally:

```bash
ssh -L 8188:127.0.0.1:8188 USER@THIS-COMPUTER    # run on the other computer
# then open http://127.0.0.1:8188 there
```

Only someone who can log in to the local computer reaches the service that way.

## Setting up a machine from a recipe

```bash
schu-colab setup NAME RECIPE.yaml [RECIPE.yaml ...] [--only SECTION]... [--force]
schu-colab setup NAME --preset comfyui [--nodes OWNER/REPO[@REF],...] --preset gpu-webgl models.yaml
schu-colab setup NAME --preset lazarus   # Free Pascal, Lazarus, git-lfs, subversion, zip, unzip
schu-colab setup NAME --preset unsloth   # Unsloth for LLM fine-tuning (a GPU session)
schu-colab presets [PRESET]   # the presets: what each is for, its setup options, what it installs
```

A recipe is a short YAML file (every key optional, any other key an error; see `recipes/example.yaml`):

```yaml
description: Tools and one VAE.   # optional, one line on what the recipe is for
apt: [ffmpeg]
apt_recommends: false   # optional; true installs this recipe's apt packages with their recommended ones
pip: ["huggingface_hub[hf_xet]"]
git:
  - {url: https://github.com/OWNER/REPO, dest: /content/REPO, ref: main, requirements: true}
hf:   # ungated Hugging Face files or whole repos (no file), models or datasets, no token
  - {repo: Comfy-Org/Qwen-Image, file: split_files/vae/qwen_image_vae.safetensors, dest: /content/ComfyUI/models/vae/}
  - {repo: OWNER/NAME, type: dataset, dest: /content/data/}
url:  # https archives, sha256 required; extract: tar|zip|gz|none (default from the file name)
  - {url: https://example.org/data.tar.gz, dest: /content/data, sha256: <64 hex>}
run:
  - ls -laL /content/ComfyUI/models/vae
```

`setup` sends one bash script and runs it as the detached job `setup-<recipe names>` (presets
first, then the files; an identical item appears once). The `hf` and `url` downloads run in the background
while `apt`, `pip` and `git` run; then the `run` lines run in order (none after a failure). `apt`
runs one `apt-get update` and one `apt-get install -y -qq --no-install-recommends` of every package
not done before (`DEBIAN_FRONTEND=noninteractive`); the packages of a recipe with `apt_recommends:
true` go to a second `apt-get install -y -qq --install-recommends`. A package that one recipe asks
for with recommends and another without is installed once, with them; installed with recommends it
also counts as done for a later setup that asks for it without them, but a package installed
without them is installed again when a recipe asks for it with them (the log and `schu-colab
presets` label it `apt NAME (with recommends)`). apt adds no recommended packages to a package that
is already installed, so a package installed earlier without them (by the image or by a recipe
without the flag) does not get them. A
`git` item with `requirements: true` installs `DEST/requirements.txt` without its torch,
torchvision and torchaudio lines, so pip does not reinstall them (pip can still change torch if
another requirement demands it); a folder that already holds files gets the clone around them. An `hf` item
has `type: model` (the default) or `type: dataset`, and downloads one `file` or, without `file`, the
whole repo. A model goes to `/content/hf/<repo>/`, a dataset to `/content/hf/datasets/<repo>/` (so a
model and a dataset of the same name never meet; `datasets` is refused as a model owner). `dest` is
always a folder that gets one symlink: named like the file and pointing at it, or for a whole repo
named like the repo (the part after `/`) and pointing at its folder (`{repo: o/d, type: dataset,
dest: /content/data/}` gives `/content/data/d`). An old link there is replaced; a real file or
folder of that name (a model copied there by hand, or ComfyUI's own `models/vae/` for a repo `o/vae`
with `dest: /content/ComfyUI/models`) is kept and fails the item. Two `hf` items whose links would have the same path but point at different downloads (a
model and a dataset `o/d`, the repos `a/x` and `b/x`, or two files of one name, in one `dest`) are an
error before anything runs; `/content/m`, `/content//m`, `/content/./m` and the relative `m` (jobs run
in `/content`) count as one `dest`. The item fails unless
`https://huggingface.co/api/models/<repo>` (`/api/datasets/<repo>`) says `"gated": false`, and
downloads run with every token variable removed (`hf download`, `--repo-type dataset` for a
dataset, xet transfer); whole repos download before single files. A `url` item is downloaded with `curl`
(fails on an HTTP error, follows redirects, retries, gives up after 120 s under 1 KiB/s) to a hidden
file in `dest`; a partial file from an earlier run is resumed, and downloaded again from the start
when the server cannot resume (curl exit 33 or 36) or the resumed file has the wrong hash; any other
curl failure (a network outage, say) fails the item and keeps the partial file for the next run;
the message names that file (delete it, or `--force`, to start from the start). It is checked with
`sha256sum` (a mismatch prints both hashes, deletes the file and fails the item), then unpacked into
`dest` (`tar -xf`; `unzip -q -o`, or `python3 -m zipfile -e` without `unzip`, which keeps no file
modes; `gunzip` to `dest/<name without .gz>`) and deleted, or with `extract: none` moved to
`dest/<name>`. `unzip` exits non-zero on warnings too (for example an absolute member path it
strips), and the item then fails. `extract` defaults to `tar` for `.tar`, `.tar.gz`, `.tgz`, `.tar.bz2`, `.tar.xz`,
`.tar.zst`, `zip` for `.zip`, `gz` for another `.gz`, else `none`. A zstd tar needs `zstd`, which Colab
does not have: without it the item fails, and since `apt` runs beside the downloads, `apt: [zstd]` in
the same setup may come too late, so run the setup again (the checked download is kept). `url` must
start with `https://`, `dest` must be an absolute folder. A `tar` or `zip` item counts as done while
its marker exists and `dest` is not empty.

Each item logs `### HH:MM:SS +Ns start|done|FAILED|skip|blocked WHAT`; `setup` prints those lines
as they come (`job logs --from`) and ends with a table of each item's start offset and seconds. A
finished item leaves a marker in `/content/.schu-colab/setup/` (a hash of the item), so the same
command again skips what is done (a `git`, `hf` or `url` item also needs its clone, file or unpacked
`dest` still there; a whole `hf` repo needs its folder not empty, and `hf download` keeps a `.cache`
folder in it, so delete that too to fetch the repo again);
`--force` runs everything again; `--only hf` applies one section. A failed setup exits 1 and shows
the last log lines. A recipe's `description` is not part of any item, so adding or changing it
redoes nothing; `setup` does not print it. Presets: `comfyui` (ComfyUI in `/content/ComfyUI` and the
`--nodes` in its `custom_nodes/`, each with its requirements), `gpu-webgl` (the NVIDIA Vulkan and
EGL vendor files, so Chromium started with `--use-angle=vulkan` can render WebGL on the GPU; nothing
to do without `nvidia-smi`), `lazarus` (the Ubuntu apt packages `fpc`, `fpc-source`, `lazarus`,
`git-lfs`, `subversion`, `zip` and `unzip` with their recommended packages, as `apt-get -y install`
does on Ubuntu; the preset runs `export DEBIAN_FRONTEND=noninteractive; apt-get update -qq` and then
one `apt-get install -y -qq --install-recommends` of the packages whose marker is not yet written (on a
new VM all seven: `fpc fpc-source lazarus git-lfs subversion zip unzip`; no apt call when every one is
done), so on a VM where they are not yet installed `gdb`, the Lazarus documentation and the `-dev` libraries
Lazarus recommends come too) and `unsloth` (Unsloth, below).
On the headless VM `fpc hello.pas` and `lazbuild hello.lpi` (a console project) build with no extra
options (`lazbuild` copies `/etc/lazarus/environmentoptions.xml` to `~/.lazarus/` on first use).
The `unsloth` preset installs Unsloth (https://github.com/unslothai/unsloth, LLM fine-tuning) into
Colab's Python with the commands of the install cell of Unsloth's official Colab notebooks
(github.com/unslothai/notebooks), one `run` item each. Its first item checks that `nvidia-smi -L` lists
a GPU; when it lists none, the preset fails there, before installing any of its packages. The other six
items run these commands, in this order:

```bash
pip install -q sentencepiece protobuf 'datasets==4.3.0' 'huggingface_hub>=0.34.0' hf_transfer
pip install -q --no-deps unsloth_zoo bitsandbytes accelerate peft trl triton unsloth
unsloth install-kernels
pip install -q --no-deps --upgrade 'torchao>=0.16.0'
pip install -q transformers==4.57.6
pip install -q --no-deps trl==0.22.2
```

`--no-deps` keeps pip from replacing the torch and CUDA build of the Colab image or pulling other
xformers, bitsandbytes or transformers versions; `unsloth install-kernels` installs prebuilt kernel wheels
(xformers among them) that match the installed torch and skips a kernel that has no matching wheel. The
image's torch, torchvision and torchaudio stay as they are. It needs a GPU session
and downloads no model; `FastLanguageModel.from_pretrained` fetches one when your code asks for it. For
example:

```bash
schu-colab new tune1 --gpu T4
schu-colab setup tune1 --preset unsloth
schu-colab run tune1 -- python3 -c "import unsloth, torch; print(unsloth.__version__, torch.__version__, torch.cuda.is_available())"
```

Presets combine with each other and with recipe files in one `setup` command.
`schu-colab presets` lists each preset's name, description, the `setup` options it takes (`--nodes`
for `comfyui` only), the items it installs and the `setup` line that uses it; `schu-colab presets
PRESET` shows one, `--json` gives `{"command": "presets", "ok": true, "presets": [{"name", "description",
"options", "items"}]}`. It needs no session and runs nothing. In Python:
`Session(NAME).setup([preset("comfyui"), load_recipe("models.yaml")])` returns a `SetupReport`.

## Distilling small language models

`schu-colab distill` runs shipped scripts on a GPU session to make a smaller student from a causal
language model below 1B parameters: the teacher with a block of its transformer layers removed. They use
the Colab image's PyTorch, transformers and datasets, read models and data from local folders made by
`setup` (no Hub calls), and run as detached jobs.

```bash
schu-colab setup gpu1 recipes/distill-smollm2-135m.yaml   # /content/models/SmolLM2-135M-Instruct, /content/data/FineTome-100k
schu-colab distill gpu1 prune -- --help                    # the script's arguments, printed here
schu-colab distill gpu1 prune --wait -- --model /content/models/SmolLM2-135M-Instruct --data /content/data/FineTome-100k --out /content/students/smol-pruned
schu-colab distill gpu1 evaluate --id eval1 -- --model /content/models/SmolLM2-135M-Instruct --model /content/students/smol-pruned --data /content/data/FineTome-100k --out /content/students/eval.json
schu-colab job wait gpu1 eval1
schu-colab pull gpu1 /content/students/eval.json
```

`distill NAME SCRIPT [--id ID] [--wait] -- ARGS` syncs the scripts to `/content/.schu-colab/distill/`,
checks ARGS with the script's own parser here, and starts the job (id `SCRIPT-HHMMSS-xxxx` by default;
`job logs|wait|kill` work on it). `--wait` prints the log until the job ends and exits with its exit code.
`-- --help` prints the script's arguments and starts nothing. The dataset holds ShareGPT rows (a
`conversations` list of `{from, value}`), rendered with each model's chat template; its last 1000 rows
(at most a tenth of it) are held out: `prune` never reads them, `evaluate` reads only them.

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
- `evaluate` scores each `--model` on the first `--rows` (default 200) held-out rows: mean next-token
  cross-entropy and perplexity over all tokens and over the tokens of assistant turns (each assistant
  message and the end-of-turn token after it), token counts, assistant messages not found in the
  rendered text, parameter counts and seconds, plus greedy answers to five fixed chat prompts. It writes
  `--out` (JSON) and prints a table; a dataset too small for held-out rows is an error.

Both take `--max-seq` (default 512), `--precision fp32|bf16|fp16` (default fp32; weights stay float32)
and `--template-arg KEY=VALUE` for the chat template (such as `enable_thinking=false`). In Python:
`Session(NAME).distill("prune", [...args], id=None)` returns the job's `JobStatus`.
