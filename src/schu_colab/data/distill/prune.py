"""Remove one contiguous block of transformer layers from a causal language model (run on the VM).

The block is measured (Gromov et al. 2024, "The Unreasonable Ineffectiveness of the Deeper Layers"):
for every block of the chosen length, the mean angular distance between the last token's hidden state
entering its first layer and leaving its last layer; the allowed block with the smallest distance goes.
Writes the shorter model and its tokenizer to --out (save_pretrained, float32) and --out/prune.json,
then loads the saved folder with AutoModelForCausalLM and checks it gives the in-memory model's loss.
``python3 prune.py --help`` lists the arguments.
"""

from __future__ import annotations

import json
import sys
import time
from typing import Any

import distill_lib as lib


def measure(model: Any, layers: Any, samples: list[list[int]], where: str, precision: str) -> list[dict[str, Any]]:
    """The last token's hidden state entering and leaving every layer, per sample: ``[{"in": [...], "out": [...]}]``
    as float32 tensors on the CPU, one entry per layer, one row per sample."""
    import torch
    entering: list[list[Any]] = [[] for _ in layers]
    leaving: list[list[Any]] = [[] for _ in layers]

    def hidden(value: Any) -> Any:
        return value[0] if isinstance(value, (tuple, list)) else value

    def pre_hook(index: int) -> Any:
        def hook(module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            state = hidden(args[0]) if args else kwargs["hidden_states"]
            entering[index].append(state[0, -1].float().cpu())
        return hook

    def post_hook(index: int) -> Any:
        def hook(module: Any, args: Any, output: Any) -> None:
            leaving[index].append(hidden(output)[0, -1].float().cpu())
        return hook

    handles = []
    for index, layer in enumerate(layers):
        handles.append(layer.register_forward_pre_hook(pre_hook(index), with_kwargs=True))
        handles.append(layer.register_forward_hook(post_hook(index)))
    try:
        with torch.no_grad(), lib.autocast(precision, where):
            for ids in samples:
                model(input_ids=torch.tensor([ids], device=where), use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    return [{"in": torch.stack(entering[index]), "out": torch.stack(leaving[index])} for index in range(len(layers))]


def block_distances(states: list[dict[str, Any]], count: int) -> dict[int, float]:
    """Per block start, the mean over samples of the angular distance between the state entering layer
    ``start`` and the state leaving layer ``start + count - 1``."""
    import torch
    distances = {}
    for start in range(len(states) - count + 1):
        cosine = torch.nn.functional.cosine_similarity(states[start]["in"], states[start + count - 1]["out"], dim=-1)
        distances[start] = float((torch.arccos(cosine.clamp(-1.0, 1.0)) / torch.pi).mean())
    return distances


def remove_block(model: Any, name: str, layers: Any, keep: list[int]) -> dict[str, Any]:
    """Keep only the layers ``keep`` in the module list ``name``, renumber their ``layer_idx``, and update the
    config (:func:`distill_lib.shorten_config`); return the config entries changed."""
    import torch
    kept = torch.nn.ModuleList([layers[index] for index in keep])
    for new_index, layer in enumerate(kept):
        for module in layer.modules():
            if isinstance(getattr(module, "layer_idx", None), int):
                module.layer_idx = new_index
    parent_name, _, attribute = name.rpartition(".")
    setattr(model.get_submodule(parent_name) if parent_name else model, attribute, kept)
    changed = lib.shorten_config(dict(vars(model.config)), len(layers), keep)
    for key, value in changed.items():
        setattr(model.config, key, value)
    return changed


def mean_loss(model: Any, samples: list[list[int]], where: str) -> float:
    """The mean next-token cross-entropy of ``model`` over ``samples`` (float32)."""
    import torch
    total, tokens = 0.0, 0
    with torch.no_grad():
        for ids in samples:
            batch = torch.tensor([ids], device=where)
            logits = model(input_ids=batch, use_cache=False).logits[0, :-1].float()
            total += float(torch.nn.functional.cross_entropy(logits, batch[0, 1:], reduction="sum"))
            tokens += len(ids) - 1
    return total / max(tokens, 1)


def main(argv: list[str] | None = None) -> int:
    """Measure, choose, remove, save and check; see the module docstring."""
    args = lib.prune_parser().parse_args(argv)
    lib.offline()
    began = time.monotonic()
    import torch
    from transformers import AutoModelForCausalLM

    where = lib.device()
    kwargs = lib.template_kwargs(args.template_arg)
    lib.say(f"loading {args.model} on {where}")
    model, tokenizer = lib.load_model(args.model, where)
    name, layers = lib.decoder_layers(model)
    total_layers = len(layers)
    if args.layers is not None:
        start, end = args.layers
        if end >= total_layers or end - start + 1 >= total_layers:
            raise SystemExit(f"--layers {start}-{end} does not fit a model of {total_layers} layers (0-{total_layers - 1}) "
                             "and must leave at least one")
        count = end - start + 1
    else:
        count = lib.remove_count(total_layers, args.fraction, args.remove)
    rows = lib.open_dataset(args.data)
    train, held_out = lib.split_rows(len(rows))
    samples, skipped = [], 0
    for index in lib.sample_rows(train, args.samples, args.seed):
        try:
            ids = lib.tokenize_row(tokenizer, rows[index], args.max_seq, kwargs)[0]["input_ids"]
        except Exception:  # a row that is not ShareGPT, or a template that refuses its role order
            skipped += 1
            continue
        if len(ids) >= 2:
            samples.append(ids)
        else:
            skipped += 1
    lib.say(f"{name}: {total_layers} layers; measuring {len(samples)} rows ({sum(map(len, samples))} tokens) "
            f"of the {len(train)} before the held-out {len(held_out)}")
    states = measure(model, layers, samples, where, args.precision)
    distances = block_distances(states, count)
    allowed = set(lib.candidate_starts(total_layers, count, args.keep_first, args.keep_last))
    if args.layers is None:
        start = lib.choose_block(distances, total_layers, count, args.keep_first, args.keep_last)
    end = start + count - 1
    table = [{"start": first, "end": first + count - 1, "distance": round(value, 5), "allowed": first in allowed}
             for first, value in sorted(distances.items())]
    for row in table:
        mark = "<- removed" if row["start"] == start else ("" if row["allowed"] else "(protected)")
        print(f"  layers {row['start']:>2}-{row['end']:<2}  distance {row['distance']:.4f}  {mark}", flush=True)
    before = lib.count_parameters(model)
    keep = [index for index in range(total_layers) if not start <= index <= end]
    changed = remove_block(model, name, layers, keep)
    after = lib.count_parameters(model)
    pruned_loss = mean_loss(model, samples[:16], where)
    args.out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)
    reloaded = AutoModelForCausalLM.from_pretrained(args.out, dtype=torch.float32).to(where)
    reloaded.eval()
    reloaded_loss = mean_loss(reloaded, samples[:16], where)
    report = {
        "model": str(args.model), "out": str(args.out), "layer_list": name,
        "layers_before": total_layers, "layers_after": len(keep),
        "removed": {"start": start, "end": end, "count": count, "how": "explicit" if args.layers else "measured"},
        "keep_first": args.keep_first, "keep_last": args.keep_last,
        "samples": len(samples), "skipped_rows": skipped, "tokens": sum(map(len, samples)), "max_seq": args.max_seq,
        "seed": args.seed, "precision": args.precision, "distances": table,
        "parameters_before": before, "parameters_after": after, "config_changed": sorted(changed),
        "check": {"rows": min(16, len(samples)), "loss_in_memory": round(pruned_loss, 5),
                  "loss_reloaded": round(reloaded_loss, 5),
                  "same": abs(pruned_loss - reloaded_loss) <= 1e-3 * max(1.0, abs(pruned_loss))},
        "seconds": round(time.monotonic() - began, 1),
    }
    (args.out / "prune.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    lib.say(f"removed layers {start}-{end} ({count} of {total_layers}, {report['removed']['how']}); "
            f"{before['total']:,} -> {after['total']:,} parameters (embedding {after['embedding']:,}); "
            f"reloaded from {args.out}: loss {reloaded_loss:.4f} vs {pruned_loss:.4f} in memory; "
            f"report {args.out / 'prune.json'}; {report['seconds']} s")
    return 0 if report["check"]["same"] else 1


if __name__ == "__main__":
    sys.exit(main())
