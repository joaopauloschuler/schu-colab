"""Remove transformer layers from a causal language model (run on the VM): one contiguous block, or layers
dropped one at a time (``--choose greedy``).

Every block of the chosen length is measured two ways: the mean token loss of the model with the block
skipped, on rows outside the held-out rows (``--choose loss``, the default, removes the allowed block with
the lowest), and the mean angular distance between the last token's hidden state entering its first
layer and leaving its last (Gromov et al. 2024, "The Unreasonable Ineffectiveness of the Deeper
Layers"; ``--choose distance``). ``--choose greedy`` drops one layer per round, the one whose removal gives
the lowest loss on the same rows, until ``--max-drops``, ``--max-loss`` or ``--max-loss-ratio`` (times the
teacher's loss) stops it (:func:`distill_lib.greedy_rounds`). Writes the shorter model and its tokenizer to
--out (save_pretrained, float32) and --out/prune.json, then loads the saved folder with AutoModelForCausalLM
and checks that it loads every weight and equals the in-memory model. ``python3 prune.py --help`` lists the arguments.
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
    """The mean next-token cross-entropy of ``model`` over ``samples`` (the loss itself in float32), scored in
    right-padded batches of rows of similar length (:func:`distill_lib.pack_batches`) whose logits hold at most
    :data:`distill_lib.SCORE_ELEMENTS` values; padding is masked out of the attention and the loss."""
    import torch
    budget = max(max(map(len, samples)), lib.SCORE_ELEMENTS // model.get_output_embeddings().weight.shape[0])
    total, tokens = 0.0, 0
    with torch.no_grad():
        for batch in lib.pack_batches([len(ids) for ids in samples], budget):
            ids, mask, labels = lib.padded_batch([samples[position] for position in batch], 0, where)
            with lib.autocast(precision, where):
                logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
            total += float(torch.nn.functional.cross_entropy(logits.flatten(0, 1).float(), labels.flatten(),
                                                             reduction="sum"))
            tokens += int((labels != -100).sum())
    return total / max(tokens, 1)


def choose_block_layers(args: Any, model: Any, name: str, layers: Any, samples: list[list[int]],
                        choose_samples: list[list[int]], where: str) -> tuple[list[int], float, dict[str, Any]]:
    """The block modes (``--choose loss``/``distance``, ``--layers``): ``(keep, the scan's loss of the removed
    block, report entries)``; prints the block table."""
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
    keep = [index for index in range(total_layers) if not start <= index <= end]
    removed = {"layers": list(range(start, end + 1)), "start": start, "end": end, "count": count, "how": how}
    report = {"removed": removed,
              "distance_rows": len(samples), "distance_tokens": sum(map(len, samples)), "blocks": table,
              "scan_seconds": scan_seconds}
    return keep, losses[start], report


def choose_greedy_layers(args: Any, model: Any, name: str, layers: Any, choose_samples: list[list[int]],
                         where: str) -> tuple[list[int], float, dict[str, Any]]:
    """``--choose greedy`` (:func:`distill_lib.greedy_rounds`): ``(keep, the loss after the last drop, report
    entries)``; prints one line per round. Stops the script, saving nothing, when no layer can be dropped."""
    total_layers = len(layers)
    teacher_loss = mean_loss(model, choose_samples, where, args.precision)
    threshold, rule = lib.loss_threshold(args.max_loss, args.max_loss_ratio, teacher_loss)
    problem = lib.threshold_problem(threshold, rule, teacher_loss)
    if problem:
        raise SystemExit(f"{problem}; nothing dropped, no model saved")
    removable = len(lib.greedy_candidates(total_layers, range(total_layers), args.keep_first, args.keep_last))
    limit = "none" if threshold is None else f"{threshold:.5f} ({rule})"
    lib.say(f"greedy: teacher loss {teacher_loss:.5f}; loss limit {limit}; --max-drops {args.max_drops or 'none'}; "
            f"{removable} removable layers (--keep-first {args.keep_first}, --keep-last {args.keep_last})")

    def score(keep: list[int]) -> float:
        with skipping(model, name, layers, keep):
            return mean_loss(model, choose_samples, where, args.precision)

    def show(record: dict[str, Any], stopped: dict[str, Any]) -> None:
        ranked = sorted((item for item in record["candidates"] if item["loss"] is not None),
                        key=lambda item: (item["loss"], item["layer"]))
        others = ", ".join(f"{item['layer']}: {item['loss']:.4f}" for item in ranked[:4])
        head = (f"stopped ({stopped['rule']}): {stopped['why']}" if stopped else
                f"dropped layer {record['dropped']:>2}, loss {record['loss']:.4f} "
                f"({record['loss'] / teacher_loss:.3f} x teacher)")
        print(f"  round {record['round']:>2}: {head}; {len(record['candidates'])} candidates, lowest {others}; "
              f"{record['seconds']} s", flush=True)

    scan_began = time.monotonic()
    result = lib.greedy_rounds(score, total_layers, args.keep_first, args.keep_last, args.max_drops, threshold, rule,
                               on_round=show)
    scan_seconds = round(time.monotonic() - scan_began, 1)
    if not result["rounds"] or result["rounds"][-1]["dropped"] is not None:
        lib.say(f"stopped ({result['stopped']['rule']}): {result['stopped']['why']}")
    if not result["dropped"]:
        raise SystemExit(f"no layer dropped: {result['stopped']['why']}; no model saved (scan {scan_seconds} s); "
                         f"{lib.no_drop_advice(result['stopped'], teacher_loss, args.precision)}")
    keep = result["keep"]
    runs = lib.removed_runs(keep, total_layers)
    report = {"removed": {"layers": sorted(result["dropped"]), "order": result["dropped"],
                          "runs": [list(run) for run in runs], "count": len(result["dropped"]), "how": "greedy"},
              "greedy": {"teacher_loss": round(teacher_loss, 5), "max_drops": args.max_drops, "max_loss": args.max_loss,
                         "max_loss_ratio": args.max_loss_ratio,
                         "threshold": None if threshold is None else round(threshold, 5), "threshold_rule": rule,
                         "removable": removable, "stopped": result["stopped"], "rounds": result["rounds"]},
              "scan_seconds": scan_seconds}
    return keep, result["loss"], report


def main(argv: list[str] | None = None) -> int:
    """Measure, choose, remove, save and check; see the module docstring."""
    args = lib.prune_parser().parse_args(argv)
    lib.hub_access(args.data)
    began = time.monotonic()
    greedy = args.choose == "greedy"

    where = lib.device()
    kwargs = lib.template_kwargs(args.template_arg)
    rows, layout, dataset = lib.open_rows(args)
    lib.say(f"loading {args.model} on {where}")
    model, tokenizer = lib.load_model(args.model, where)
    name, layers = lib.decoder_layers(model)
    total_layers = len(layers)
    train, held_out = lib.split_rows(len(rows))
    skips = lib.Skips(f"{args.data}, rows outside the held-out rows")
    with lib.data_errors(args.data):
        samples = [] if greedy else [tokens["input_ids"] for _, tokens, _, _ in lib.encode(
            tokenizer, rows, lib.sample_rows(train, args.samples, args.seed), layout, args.max_seq, kwargs, skips)]
        choose_samples = [tokens["input_ids"] for _, tokens, _, _ in lib.encode(
            tokenizer, rows, lib.sample_rows(train, args.choose_rows, args.seed + 1), layout, args.max_seq, kwargs,
            skips)]
    lib.say(skips.summary())
    skips.check()
    if (not samples and not greedy) or not choose_samples:
        raise SystemExit(f"{skips.summary()}: no row left for the distances or the losses")
    distances = "" if greedy else f"distances on {len(samples)} rows ({sum(map(len, samples))} tokens), "
    lib.say(f"{name}: {total_layers} layers; {distances}losses on {len(choose_samples)} rows "
            f"({sum(map(len, choose_samples))} tokens), of the {len(train)} rows outside the {len(held_out)} held out")
    if greedy:
        keep, scan_loss, chosen = choose_greedy_layers(args, model, name, layers, choose_samples, where)
    else:
        keep, scan_loss, chosen = choose_block_layers(args, model, name, layers, samples, choose_samples, where)
    before = lib.count_parameters(model)
    changed = apply_keep(model, name, layers, keep)
    after = lib.count_parameters(model)
    pruned_loss = mean_loss(model, choose_samples, where, args.precision)
    removed = chosen["removed"]
    if abs(pruned_loss - scan_loss) > 1e-6 * max(1.0, abs(pruned_loss)):
        raise SystemExit(f"the pruned model's loss {pruned_loss} differs from the scan's {scan_loss} for layers "
                         f"{removed['layers']}")
    args.out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)
    check = lib.reload_check(model, args.out, choose_samples[:4], where)
    report = {
        "model": str(args.model), "out": str(args.out), "data": lib.data_text(args.data), "layout": layout.as_dict(),
        "max_rows": args.max_rows, "rows": len(rows), "dataset": dataset, "layer_list": name,
        "layers_before": total_layers, "layers_after": len(keep), "keep": keep, "removed": removed,
        "keep_first": args.keep_first, "keep_last": args.keep_last,
        **{key: value for key, value in chosen.items() if key in ("distance_rows", "distance_tokens")},
        "loss_rows": len(choose_samples), "loss_tokens": sum(map(len, choose_samples)),
        "skipped_rows": skips.skipped, "skips": skips.as_dict(), "max_seq": args.max_seq, "seed": args.seed,
        "precision": args.precision,
        **{key: value for key, value in chosen.items() if key in ("blocks", "greedy")},
        "pruned_loss": round(pruned_loss, 5),
        "parameters_before": before, "parameters_after": after,
        "config_cut": sorted(key for key in changed if key != "num_hidden_layers"),
        "check": check, "scan_seconds": chosen["scan_seconds"], "seconds": round(time.monotonic() - began, 1),
    }
    (args.out / "prune.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    what = (f"layers {removed['start']}-{removed['end']}" if "start" in removed else
            "layers " + ", ".join(f"{first}" if first == last else f"{first}-{last}"
                                  for first, last in removed["runs"]))
    lib.say(f"removed {what} ({removed['count']} of {total_layers}, by {removed['how']}); kept {keep}; "
            f"{before['total']:,} -> {after['total']:,} parameters (embedding {after['embedding']:,}); "
            f"loss {pruned_loss:.4f}; reload {'ok' if check['ok'] else 'FAILED'} {check}; "
            f"scan {chosen['scan_seconds']} s; report {args.out / 'prune.json'}; {report['seconds']} s")
    return 0 if check["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
