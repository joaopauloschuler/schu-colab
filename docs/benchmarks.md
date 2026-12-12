# Benchmarks

`schu-colab benchmark NAME` scores causal language models on lm-evaluation-harness tasks on a GPU session,
as a detached job. It needs `schu-colab setup NAME --preset lm-eval` first. With one `--model` the report
gives each score with its stderr; with several, every later model is compared with the first.
`schu-colab benchmark NAME -- --help` prints the script's arguments, the task groups and the defaults.

```bash
schu-colab setup gpu1 --preset lm-eval
schu-colab benchmark gpu1 --id bench1 -- --model HuggingFaceTB/SmolLM2-135M --tasks quick --out /content/bench/smollm2.json
schu-colab job wait gpu1 bench1 --timeout 540
schu-colab pull gpu1 /content/bench/smollm2.json
schu-colab benchmark gpu1 --id bench2 -- --model /content/models/SmolLM2-135M-Instruct --model /content/students/smol-pruned --model /content/students/smol-distilled --tasks quick --out /content/students/bench.json
```

`job wait` exits 124 when `--timeout` passes first; run it again until the job ends.
[distill.md](distill.md) makes the students compared here.

## Models

- A path that exists on the VM is a folder, read from its files only; it wins over a repo id of the same name.
- Anything else is a Hugging Face model repo id, checked with the Hub API without a token before anything loads.
- A gated, private or unknown repo, an adapter and a `@REV` suffix are refused, naming the model.
- A repo loads at the commit the API lists; the report records it.
- A model that ships its own architecture code is refused unless `--trust-remote-code`; that code then runs on the VM.

## Tasks

- `--tasks` mixes the groups `quick` and `long` with any lm-eval task, group or tag names (`--tasks quick,sciq`).
- A task that two names stand for is scored once; names that give it different shot counts stop the script.
- Tasks on a gated, private or unknown Hub dataset are refused before any model loads.
- So is a task with no Hub dataset repo to check, such as a Python-class task.
- The refusal names each task and the `--tasks` that run all the others.
- `--limit N` scores the first N documents of each task: a quick check, not comparable with full runs.
- `--pct-limit P` scores the first P percent of each task's documents instead (not with `--limit`): also a quick check, not comparable with full runs; `100` scores every document.

## The report

- `--out` holds per task the shots, the headline metric, the dataset, the documents scored and the chance level.
- Per model it holds the source, the commit, the batch sizes, the attention and each score with its stderr.
- With several models, each later model gets its difference from the first, with a paired stderr where the comparison allows one; the report gives the reason otherwise.
- lm-eval's own results of each model sit next to it as `OUT.N-LABEL.lm-eval.json`.
- A run out of GPU memory is run again at half the batch size; the report notes the smaller batch.

In Python, `Session(NAME).benchmark([...args], id=None)` returns the job's `JobStatus`.
