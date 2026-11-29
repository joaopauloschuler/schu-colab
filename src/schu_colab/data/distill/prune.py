"""Remove one contiguous block of transformer layers from a causal language model (run on the VM).

Every block of the chosen length is measured two ways: the mean token loss of the model with the block
skipped, on rows before the held-out tail (``--choose loss``, the default, removes the allowed block with
the lowest), and the mean angular distance between the last token's hidden state entering its first
layer and leaving its last (Gromov et al. 2024, "The Unreasonable Ineffectiveness of the Deeper
Layers"; ``--choose distance``). Writes the shorter model and its tokenizer to --out (save_pretrained,
float32) and --out/prune.json, then loads the saved folder with AutoModelForCausalLM and checks that it
loads every weight and equals the in-memory model. ``python3 prune.py --help`` lists the arguments.
"""

from __future__ import annotations

import contextlib
import json
import sys
import time
from collections.abc import Iterator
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


def apply_keep(model: Any, name: str, layers: Any, keep: list[int]) -> dict[str, Any]:
    """Point the module list ``name`` at the layers ``keep`` of ``layers`` (the same modules, no weight copies),
    number their ``layer_idx`` from 0 and set the config entries of :func:`distill_lib.shorten_config`, computed
    from the config as it is; return those entries."""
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


@contextlib.contextmanager
def skipping(model: Any, name: str, layers: Any, keep: list[int]) -> Iterator[None]:
    """:func:`apply_keep` for the ``with`` body; afterwards the full module list, every ``layer_idx`` and the
    config entries are as they were."""
    indices = [(module, module.layer_idx) for layer in layers for module in layer.modules()
               if isinstance(getattr(module, "layer_idx", None), int)]
    config = lib.shorten_config(dict(vars(model.config)), len(layers), list(range(len(layers))))
    apply_keep(model, name, layers, keep)
    try:
        yield
    finally:
        parent_name, _, attribute = name.rpartition(".")
        setattr(model.get_submodule(parent_name) if parent_name else model, attribute, layers)
        for module, index in indices:
            module.layer_idx = index
        for key, value in config.items():
            setattr(model.config, key, value)


def mean_loss(model: Any, samples: list[list[int]], where: str, precision: str) -> float:
    """The mean next-token cross-entropy of ``model`` over ``samples`` (the loss itself in float32)."""
    import torch
    total, tokens = 0.0, 0
    with torch.no_grad():
        for ids in samples:
            batch = torch.tensor([ids], device=where)
            with lib.autocast(precision, where):
                logits = model(input_ids=batch, use_cache=False).logits
            total += float(torch.nn.functional.cross_entropy(logits[0, :-1].float(), batch[0, 1:], reduction="sum"))
            tokens += len(ids) - 1
    return total / max(tokens, 1)


def encode_samples(tokenizer: Any, rows: Any, indices: list[int], max_seq: int,
                   kwargs: dict[str, Any]) -> tuple[list[list[int]], int]:
    """``(token id lists, rows skipped)`` of the rows ``indices`` (a row that is not ShareGPT, that the template
    refuses or that gives under 2 tokens is skipped)."""
    samples, skipped = [], 0
    for index in indices:
        try:
            ids = lib.tokenize_row(tokenizer, rows[index], max_seq, kwargs)[0]["input_ids"]
        except Exception:  # a row that is not ShareGPT, or a template that refuses its role order
            skipped += 1
            continue
        if len(ids) >= 2:
            samples.append(ids)
        else:
            skipped += 1
    return samples, skipped


def reload_check(model: Any, folder: Any, samples: list[list[int]], where: str) -> dict[str, Any]:
    """Load ``folder`` with AutoModelForCausalLM and compare it with ``model``: loading problems (missing,
    unexpected or mismatched keys), whether every tensor of the state dicts is equal, and the largest logit
    difference on ``samples``."""
    import torch
    from transformers import AutoModelForCausalLM
    reloaded, info = AutoModelForCausalLM.from_pretrained(folder, dtype=torch.float32, output_loading_info=True)
    reloaded.to(where).eval()
    problems = {key: [str(item) for item in value] for key, value in info.items() if value}
    ours, theirs = model.state_dict(), reloaded.state_dict()
    equal = ours.keys() == theirs.keys() and all(torch.equal(ours[key], theirs[key]) for key in ours)
    difference = 0.0
    with torch.no_grad():
        for ids in samples:
            batch = torch.tensor([ids], device=where)
            difference = max(difference, float((model(input_ids=batch, use_cache=False).logits
                                                - reloaded(input_ids=batch, use_cache=False).logits).abs().max()))
    return {"loading_problems": problems, "state_dict_equal": equal, "max_logit_difference": difference,
            "ok": not problems and equal}


def main(argv: list[str] | None = None) -> int:
    """Measure, choose, remove, save and check; see the module docstring."""
    args = lib.prune_parser().parse_args(argv)
    lib.offline()
    began = time.monotonic()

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
    allowed = lib.candidate_starts(total_layers, count, args.keep_first, args.keep_last)
    if args.layers is None and not allowed:
        raise SystemExit(f"no block of {count} layers fits between the first {args.keep_first} and the last "
                         f"{args.keep_last} of {total_layers}; lower --keep-first or the count")
    rows = lib.open_dataset(args.data)
    train, held_out = lib.split_rows(len(rows))
    samples, skipped = encode_samples(tokenizer, rows, lib.sample_rows(train, args.samples, args.seed), args.max_seq,
                                      kwargs)
    choose_samples, choose_skipped = encode_samples(tokenizer, rows, lib.sample_rows(train, args.choose_rows,
                                                                                     args.seed + 1), args.max_seq, kwargs)
    if not samples or not choose_samples:
        raise SystemExit(f"{args.data}: no ShareGPT row before the held-out tail renders with the chat template")
    lib.say(f"{name}: {total_layers} layers; distances on {len(samples)} rows ({sum(map(len, samples))} tokens), "
            f"losses on {len(choose_samples)} rows, of the {len(train)} before the held-out {len(held_out)}")
    distances = block_distances(measure(model, layers, samples, where, args.precision), count)
    if args.layers is None and args.choose == "distance":
        start = lib.choose_block(distances, total_layers, count, args.keep_first, args.keep_last)
    scanned = [start] if args.layers is not None or args.choose == "distance" else allowed
    scan_began = time.monotonic()
    losses = {}
    for first in scanned:
        keep = [index for index in range(total_layers) if not first <= index < first + count]
        with skipping(model, name, layers, keep):
            losses[first] = mean_loss(model, choose_samples, where, args.precision)
    scan_seconds = round(time.monotonic() - scan_began, 1)
    if args.layers is None and args.choose == "loss":
        start = lib.choose_block(losses, total_layers, count, args.keep_first, args.keep_last)
    end = start + count - 1
    how = "explicit" if args.layers is not None else args.choose
    table = [{"start": first, "end": first + count - 1, "distance": round(value, 5),
              "loss": None if first not in losses else round(losses[first], 5), "allowed": first in allowed}
             for first, value in sorted(distances.items())]
    for row in table:
        mark = "<- removed" if row["start"] == start else ("" if row["allowed"] else "(protected)")
        loss = "" if row["loss"] is None else f"loss {row['loss']:.4f}"
        print(f"  layers {row['start']:>2}-{row['end']:<2}  distance {row['distance']:.4f}  {loss:<12} {mark}",
              flush=True)
    before = lib.count_parameters(model)
    keep = [index for index in range(total_layers) if not start <= index <= end]
    changed = apply_keep(model, name, layers, keep)
    after = lib.count_parameters(model)
    pruned_loss = mean_loss(model, choose_samples, where, args.precision)
    if abs(pruned_loss - losses[start]) > 1e-6 * max(1.0, abs(pruned_loss)):
        raise SystemExit(f"the pruned model's loss {pruned_loss} differs from the scan's {losses[start]} for layers "
                         f"{start}-{end}")
    args.out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)
    check = reload_check(model, args.out, choose_samples[:4], where)
    report = {
        "model": str(args.model), "out": str(args.out), "layer_list": name,
        "layers_before": total_layers, "layers_after": len(keep), "keep": keep,
        "removed": {"start": start, "end": end, "count": count, "how": how},
        "keep_first": args.keep_first, "keep_last": args.keep_last,
        "distance_rows": len(samples), "distance_tokens": sum(map(len, samples)),
        "loss_rows": len(choose_samples), "loss_tokens": sum(map(len, choose_samples)),
        "skipped_rows": skipped + choose_skipped, "max_seq": args.max_seq, "seed": args.seed,
        "precision": args.precision, "blocks": table, "pruned_loss": round(pruned_loss, 5),
        "parameters_before": before, "parameters_after": after,
        "config_cut": sorted(key for key in changed if key != "num_hidden_layers"),
        "check": check, "scan_seconds": scan_seconds, "seconds": round(time.monotonic() - began, 1),
    }
    (args.out / "prune.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    lib.say(f"removed layers {start}-{end} ({count} of {total_layers}, by {how}); kept {keep}; "
            f"{before['total']:,} -> {after['total']:,} parameters (embedding {after['embedding']:,}); "
            f"loss {pruned_loss:.4f}; reload {'ok' if check['ok'] else 'FAILED'} {check}; scan {scan_seconds} s; "
            f"report {args.out / 'prune.json'}; {report['seconds']} s")
    return 0 if check["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
