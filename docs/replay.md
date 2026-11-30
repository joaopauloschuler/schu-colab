# Command log and replay

schu-colab logs every command that changes a session. `schu-colab log` shows the log, `log NAME --save`
writes a run to a file, and `schu-colab replay` runs that file on another session.

```bash
schu-colab log                                     # the session names logged, with their runs
schu-colab log gpu1 --run 2                        # the steps of a run (default the latest)
schu-colab log gpu1 --save exp.yaml                # a replay file; a .sh name writes a shell script
schu-colab log gpu1 --save exp.py                  # a Python script that runs the steps inside a Colab VM
schu-colab replay exp.yaml gpu2 --dry-run          # the steps, the local files they read, the warnings
schu-colab replay exp.yaml gpu2 --from 3           # run from step 3 on gpu2, which must exist
```

## The log

- Logged commands: `new`, `setup`, `run`, `job start`, `job kill`, `serve`, `push`, `sync` towards the VM, `distill`, `benchmark` and `stop`.
- A run is one life of the name: from `new` to `stop`, or from the first logged command to a `stop` or another VM under the name.
- Each step records its argument list, folder, result, seconds, the schu-colab version and commit, and the job it started.
- The local files a step reads are recorded by SHA-256; `log/blobs/` keeps copies of the small ones.
- A step with no end line, or ended by Ctrl-C, SIGTERM or SIGHUP, is shown as interrupted.
- A command that cannot be logged still runs and prints a warning.

## Privacy

- The log is `~/.local/share/schu-colab/log/`, beside the ledger; the folder is mode 0700 and its files 0600.
- Command lines may contain secrets: check a saved file before sharing it.
- A saved file is mode 0600; a `.sh` file is 0700.
- The log folder only grows; delete it when you no longer need it.

## Saved files

- `--save` leaves out failed steps, failed jobs and steps interrupted before they started a job; `--failed` keeps them.
- `job kill` is always left out.
- An existing file is refused unless `--force`.
- A `distill ... train --minutes M` is saved as `--steps N` when its step count is known.
- The YAML file holds the recorded machine, the schu-colab commit and the steps, with `{name}` in place of the session name.
- The YAML file can be edited by hand; `replay --from N` counts its steps from 1.
- The `.sh` file runs the same commands with `bash FILE NAME`, waiting for each job, without any checks.
- A `.py` file is mode 0600 and starts with the secrets notice; see below.

## Replay

A replay file is code: `replay` runs every command in it, and `push` and `sync` read local files. Replay
only files you trust.

- `replay` never creates a session: a NAME that `colab sessions` does not list is refused, naming the `new` command for the recorded machine.
- Refused before the first step: a bad command or recipe, a missing local file, and a job id given twice or already on the session.
- Also refused: a `distill train --out` that holds checkpoints without `--resume`, and a `serve` name of an ended job.
- A changed local file, other hardware and a running service of the same name give warnings.
- `--new-ids` drops the `--id` of every job step.
- Every job ends before the next step runs; the steps are logged like any command.
- The first failing step stops the replay and names `--from N` to go on; relative paths are read from the folder `replay` runs in.

A replay does not reproduce the environment. The Colab image and its packages, Hugging Face content not
pinned to a commit and GPU arithmetic can differ. Files on the VM that the steps did not make are not checked.

## The Python file

`log NAME --save exp.py` writes one Python script (standard library only) that runs the run's steps inside a
Colab VM, with no schu-colab, no SSH and no local computer: `python exp.py` on the VM, or the file pasted into a
notebook cell. The steps are listed at its top and the files they write are embedded at its end (text as text,
other files as base64).

- Steps run in order, as the VM-side command each one became: `run` its remote line, `job start`, `distill` and
  `benchmark` their job's command line in the job's folder, `setup` its compiled setup script (it skips what its
  markers say is done), `push` and `sync` write the embedded files where they went.
- Every job runs to its end before the next step. The first failing step stops the script, naming the step and
  its output file; as a file it exits 1, in a notebook cell it raises `StepFailed`.
- Each step's output is shown and kept in `/content/.schu-colab/runs/SESSION-runN/TIME/`.
- `distill` and `benchmark` write the shipped scripts they used under `/content/.schu-colab/` first.
- A `distill ... train --minutes M` runs with `--steps N` when its step count is known (noted in the file).
- `serve` starts the server in the background and goes on when its port answers; the server keeps running.
  A port that already answers is taken as the server running, and it is not started again.
- `sync --delete` deletes nothing; symbolic links and empty folders of a pushed folder are not carried.
- The file prints the recorded machine and warns when `nvidia-smi` shows another GPU; it never refuses.
- `--from N` (or `FROM = N` at the top, in a notebook) starts at step N. Running it again runs every step again;
  a `distill train` whose `--out` holds checkpoints refuses on its own.
- `--content DIR` (or `CONTENT`) moves every path under `/content` in the steps to DIR, for a separate copy;
  a command that names `/content` in another way is not changed.

Files larger than the log keeps cannot be embedded: `--save` refuses such a step and names it. With
`--skip-missing-files` the file is written and that step checks the VM instead: it stops the script, naming
the path to fill, unless the files are already there.

The file does not carry port forwards or anything reached from the local computer, parallel jobs (they run one
after another), the machine choice, or the Colab image and its packages.
