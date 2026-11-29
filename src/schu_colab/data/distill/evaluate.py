"""Score causal language models on the held-out tail of a chat dataset (run on the VM).

Per model: the mean next-token cross-entropy and perplexity over every token of each rendered
conversation (``all``) and over the tokens of its assistant turns (``assistant``: a token whose first
character lies in an assistant message's text or in the end-of-turn token right after it), the token
counts, the assistant messages not found in the rendered text, the parameter
count, the seconds, and the greedy answers to :data:`distill_lib.PROMPTS`. Writes --out (JSON) and
prints a table. ``python3 evaluate.py --help`` lists the arguments.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import distill_lib as lib


def encode_rows(tokenizer: Any, rows: Any, indices: range, max_seq: int,
                kwargs: dict[str, Any]) -> tuple[list[dict[str, Any]], int]:
    """``(encoded, missing)``: each row as ``{"ids", "assistant"}`` (token ids and the assistant-token mask), and
    the count of assistant messages not found in the rendered text. A row that is not ShareGPT or that the
    template refuses is left out."""
    encoded, missing = [], 0
    ends = lib.end_markers(tokenizer)
    for index in indices:
        try:
            tokens, text, messages = lib.tokenize_row(tokenizer, rows[index], max_seq, kwargs, offsets=True)
        except Exception:  # a row that is not ShareGPT, or a template that refuses its role order
            continue
        spans, lost = lib.content_spans(text, messages, ends)
        missing += lost
        if len(tokens["input_ids"]) >= 2:
            encoded.append({"row": index, "ids": tokens["input_ids"],
                            "assistant": lib.mask_from_offsets(tokens["offset_mapping"], spans)})
    return encoded, missing


def score(model: Any, encoded: list[dict[str, Any]], where: str, precision: str) -> dict[str, Any]:
    """Cross-entropy sums and token counts over ``encoded``: all tokens and assistant tokens."""
    import torch
    sums = {"all": 0.0, "assistant": 0.0}
    counts = {"all": 0, "assistant": 0}
    with torch.no_grad():
        for row in encoded:
            ids = torch.tensor([row["ids"]], device=where)
            with lib.autocast(precision, where):
                logits = model(input_ids=ids, use_cache=False).logits
            losses = torch.nn.functional.cross_entropy(logits[0, :-1].float(), ids[0, 1:], reduction="none")
            target = torch.tensor(row["assistant"][1:], device=where)
            sums["all"] += float(losses.sum())
            counts["all"] += losses.numel()
            sums["assistant"] += float(losses[target].sum())
            counts["assistant"] += int(target.sum())
    result = {}
    for part in sums:
        loss = sums[part] / counts[part] if counts[part] else None
        result[part] = {"loss": None if loss is None else round(loss, 5),
                        "perplexity": None if loss is None else round(math.exp(loss), 3), "tokens": counts[part]}
    return result


def answer(model: Any, tokenizer: Any, where: str, max_new_tokens: int, kwargs: dict[str, Any]) -> list[dict[str, str]]:
    """The greedy answer of ``model`` to each of :data:`distill_lib.PROMPTS`."""
    import torch
    answers = []
    for prompt in lib.PROMPTS:
        text = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                             add_generation_prompt=True, **kwargs)
        ids = torch.tensor([tokenizer(text, add_special_tokens=False)["input_ids"]], device=where)
        with torch.no_grad():
            out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new_tokens,
                                 do_sample=False, pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id)
        answers.append({"prompt": prompt, "answer": tokenizer.decode(out[0, ids.shape[1]:], skip_special_tokens=True)})
    return answers


def table(models: list[dict[str, Any]]) -> str:
    """The human-readable summary: one line per model."""
    lines = [f"{'model':<40} {'layers':>6} {'params':>12} {'loss all':>9} {'ppl all':>9} {'loss asst':>9} "
             f"{'ppl asst':>9} {'seconds':>8}"]
    for found in models:
        every, assistant = found["scores"]["all"], found["scores"]["assistant"]
        lines.append(f"{Path(found['model']).name[:40]:<40} {found['layers']:>6} {found['parameters']['total']:>12,} "
                     f"{every['loss'] or 0:>9.4f} {every['perplexity'] or 0:>9.2f} {assistant['loss'] or 0:>9.4f} "
                     f"{assistant['perplexity'] or 0:>9.2f} {found['seconds']['score']:>8.1f}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Score every --model; see the module docstring."""
    args = lib.evaluate_parser().parse_args(argv)
    lib.offline()
    began = time.monotonic()
    import torch

    where = lib.device()
    kwargs = lib.template_kwargs(args.template_arg)
    rows = lib.open_dataset(args.data)
    _, held_out = lib.split_rows(len(rows))
    indices = held_out[:args.rows]
    if not indices:
        raise SystemExit(f"{args.data}: {len(rows)} rows leave no held-out rows to score "
                         f"(the held-out tail is the last {lib.HELD_OUT_ROWS} rows, at most a tenth of the dataset)")
    lib.say(f"{len(rows)} rows; scoring held-out rows {indices.start}-{indices.stop - 1} on {where}")
    models = []
    for folder in args.model:
        start = time.monotonic()
        model, tokenizer = lib.load_model(folder, where)
        loaded = time.monotonic()
        encoded, missing = encode_rows(tokenizer, rows, indices, args.max_seq, kwargs)
        if not encoded:
            raise SystemExit(f"{args.data}: none of the held-out rows {indices.start}-{indices.stop - 1} is a ShareGPT "
                             f"conversation that the chat template of {folder} renders")
        scores = score(model, encoded, where, args.precision)
        scored = time.monotonic()
        answers = answer(model, tokenizer, where, args.max_new_tokens, kwargs)
        found = {"model": str(folder), "layers": model.config.num_hidden_layers,
                 "parameters": lib.count_parameters(model), "rows": len(encoded), "assistant_messages_not_found": missing,
                 "scores": scores,
                 "answers": answers,
                 "seconds": {"load": round(loaded - start, 1), "score": round(scored - loaded, 1),
                             "answers": round(time.monotonic() - scored, 1)}}
        models.append(found)
        lib.say(f"{folder}: loss {scores['all']['loss']} (all), {scores['assistant']['loss']} (assistant) "
                f"over {scores['all']['tokens']} tokens")
        del model
        if where == "cuda":
            torch.cuda.empty_cache()
    report = {"data": str(args.data), "held_out": {"start": held_out.start, "stop": held_out.stop},
              "rows": [indices.start, indices.stop], "max_seq": args.max_seq, "precision": args.precision,
              "template_args": kwargs, "max_new_tokens": args.max_new_tokens, "models": models,
              "seconds": round(time.monotonic() - began, 1)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(table(models), flush=True)
    for found in models:
        print(f"\n== {found['model']}", flush=True)
        for item in found["answers"][:2]:
            print(f"Q: {item['prompt']}\nA: {item['answer'].strip()}\n", flush=True)
    lib.say(f"report {args.out}; {report['seconds']} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
