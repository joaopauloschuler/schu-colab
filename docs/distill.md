# Distilling small language models

`schu-colab distill NAME SCRIPT` runs a shipped script on a GPU session as a detached job. The three
scripts make a smaller student from a causal language model below 1B parameters:

- `prune` removes a block of the teacher's transformer layers, or one layer per round with `--choose greedy`.
- `train` trains every weight of the shorter model to reproduce the teacher.
- `evaluate` compares the models on held-out rows.

They use the Colab image's PyTorch, transformers and datasets. Models come from folders on the VM; data
comes from a folder on the VM or straight from the Hugging Face Hub.
`schu-colab distill NAME SCRIPT -- --help` prints a script's arguments and their defaults and starts nothing.
[benchmarks.md](benchmarks.md) scores the teacher and its students on lm-evaluation-harness tasks
(`distill NAME benchmark` is the same as `benchmark NAME`).

## A run

```bash
schu-colab setup gpu1 recipes/distill-smollm2-135m.yaml   # /content/models/SmolLM2-135M-Instruct, /content/data/FineTome-100k
schu-colab distill gpu1 prune --wait -- --model /content/models/SmolLM2-135M-Instruct --data /content/data/FineTome-100k --out /content/students/smol-pruned
schu-colab distill gpu1 train --id train1 -- --teacher /content/models/SmolLM2-135M-Instruct --student /content/students/smol-pruned --data /content/data/FineTome-100k --out /content/students/smol-distilled --minutes 10
schu-colab job logs gpu1 train1 --follow
schu-colab distill gpu1 evaluate --id eval1 -- --model /content/models/SmolLM2-135M-Instruct --model /content/students/smol-pruned --model /content/students/smol-distilled --data /content/data/FineTome-100k --out /content/students/eval.json
schu-colab job wait gpu1 eval1
schu-colab pull gpu1 /content/students/eval.json
```

- `distill` checks the script's arguments on the local computer, syncs the scripts to the VM and starts the job.
- Its id is `SCRIPT-HHMMSS-xxxx` unless `--id` names it; `job logs|wait|kill` work on it.
- `--wait` prints the log until the job ends and exits with the job's exit code.
- `recipes/distill-qwen3-0.6b.yaml` and `recipes/distill-granite-4.0-350m.yaml` lay out Qwen3-0.6B and granite-4.0-350m the same way.
- Qwen3 takes `--template-arg enable_thinking=false`; pass it to all three scripts.

Greedy pruning drops the layer whose removal gives the lowest loss, one per round, until a stop rule
ends it: `--max-drops`, `--max-loss` or `--max-loss-ratio`, at least one of them.

```bash
schu-colab distill gpu1 prune --wait -- --model /content/models/SmolLM2-135M-Instruct --data /content/data/FineTome-100k --out /content/students/smol-greedy --choose greedy --max-drops 8 --max-loss-ratio 1.5
```

## Datasets

The rows are in one of three layouts, detected from the columns and the first rows: `sharegpt`, `messages`
or `text`. A `text` row is one document, tokenized with no chat template. A chat row with a speaker other
than system, user and assistant (such as `tool`), or a turn without text, is skipped and counted. A script
stops when more than half the rows are skipped. A folder of several files is read in file-name order.

Each dataset recipe downloads one dataset to `/content/data/`; its comment names the folder for `--data`.
Give `--max-rows N` for the large ones.

| recipe | dataset | layout |
|---|---|---|
| `dataset-smol-smoltalk.yaml` | HuggingFaceTB/smol-smoltalk | `messages` |
| `dataset-smoltalk.yaml` | HuggingFaceTB/smoltalk, one folder per config: `--data /content/data/smoltalk/data/all` | `messages` |
| `dataset-smoltalk2.yaml` | HuggingFaceTB/smoltalk2, the general-chat no_think SFT files | `messages` |
| `dataset-the-tome.yaml` | arcee-ai/The-Tome | `sharegpt` |
| `dataset-cosmopedia-v2-textbook-and-howto.yaml` | schuler/cosmopedia-v2-textbook-and-howto-2.3m | `text` |
| `dataset-cosmopedia-v2-textbook-and-howto-4.5m.yaml` | schuler/cosmopedia-v2-textbook-and-howto-4.5m | `text` |
| `dataset-cosmopedia-v2-textbook-and-howto-8.3m.yaml` | schuler/cosmopedia-v2-textbook-and-howto-8.3m | `text` |
| `dataset-slimorca-pascal-txt.yaml` | schuler/open-orca-slimorca-deduped-cleaned-corrected-for-pascal-txt | `text` |
| `dataset-tinystories4pascaltxt.yaml` | schuler/TinyStories4PascalTxt | `text` |

## Reading from the Hub

`--data hf:OWNER/REPO` or `--data hf:OWNER/REPO/SUBFOLDER` reads a public ungated dataset without
downloading the repository. It needs `--max-rows N`.

```bash
schu-colab distill gpu1 prune --wait -- --model /content/models/SmolLM2-135M-Instruct --data hf:HuggingFaceTB/smol-smoltalk --max-rows 20000 --out /content/students/smol-hub-pruned
```

- A gated, private or unknown repo is refused before anything loads; so is a `@REV` suffix.
- Only parquet and JSON lines files under the address are read; the `train` split when file paths name splits.
- A repo with neither is refused, naming the shipped dataset recipe that downloads it when there is one.
- Parquet and JSON lines files together need a SUBFOLDER of one kind; so do parquet files with different columns.
- Parquet is read by row groups; a read above a fixed size is refused: give a lower N or a SUBFOLDER.
- `prune` reads the repo's latest commit; `train` and `evaluate` read the commit their model's report records.
- Models whose reports record different commits are evaluated in separate runs.
- The rows read stay in the datasets cache on the VM, so the same address, commit and `--max-rows` are read once.
- A failed read keeps nothing; its message says to run the same command again only after a network failure.

## Held-out rows and the same dataset

- 1000 rows, at most a tenth of the rows read, are held out, the same rows in all three scripts.
- `prune` never reads them, `train` trains on the other rows, `evaluate` reads only them.
- Give the three scripts the same `--data`, layout and `--max-rows`.
- `train` and `evaluate` refuse a model whose report records another dataset, layout or `--max-rows`.
- A model whose report records no dataset is refused: prune it again.

## Resume and checkpoint backup

`train` writes checkpoints to `OUT/checkpoints/`. A killed or crashed training job continues from the
newest one with the same command plus `--resume`; the minutes already trained count against `--minutes`.
To survive the loss of the VM, copy the checkpoints to the local computer while it runs. On a new session
with the teacher, the student folder and the data in place, copy them back and resume:

```bash
schu-colab sync gpu1 smol-checkpoints /content/students/smol-distilled/checkpoints --back
schu-colab sync gpu2 smol-checkpoints /content/students/smol-distilled/checkpoints
schu-colab distill gpu2 train --id train2 -- --teacher /content/models/SmolLM2-135M-Instruct --student /content/students/smol-pruned --data /content/data/FineTome-100k --out /content/students/smol-distilled --minutes 10 --resume
```

## Reports

- `OUT/prune.json`: each block's loss and distance or each greedy round's losses, the layers removed and why, the kept layers' original indices, the layer and parameter counts, and a check that the saved folder loads.
- `OUT/train.json`: the arguments, the loss and held-out histories, and the checkpoint paths.
- `evaluate`'s `--out`: per model the loss and perplexity over all tokens and over assistant tokens, null for `text` rows; token and parameter counts, seconds, and greedy answers to fixed chat prompts.
- All three record the dataset: rows read, data files, and for a `hf:` address the commit and the rows taken from each file.
- The students are saved with `save_pretrained` and load with `AutoModelForCausalLM` without custom code.

In Python, `Session(NAME).distill("prune", [...args], id=None)` returns the job's `JobStatus`.
