"""Train every weight of a student to reproduce a frozen teacher (run on the VM).

The student (usually ``prune``'s output) trains in float32 with AdamW; ``--precision`` sets the autocast
of the forward passes (bf16 by default; fp16 adds a GradScaler). Per real (non-padding) token the loss is
``kl_weight * T^2 * KL(teacher_T || student_T)`` of the next-token distributions, plus ``hidden_weight``
times the mean cosine distance ``1 - cos`` between the student and teacher hidden states that
:func:`distill_lib.hidden_pairs` maps through prune.json's ``keep``, plus ``ce_weight`` times the
cross-entropy on the data. The logit terms run in chunks of token positions and compute their
gradient in the forward pass, written over the teacher's logits, so one ``[tokens, vocabulary]`` tensor
of each model exists at a time and the float32 temporaries never span the whole batch. When
``--precision`` is 16-bit the frozen teacher's weights are held in that type.

Rows come only from the part of the dataset before the held-out tail, in seeded epochs of
length-packed batches (:func:`distill_lib.epoch_batches`). The budget is ``--minutes`` of the training
loop (checkpoint writing not counted, :class:`distill_lib.BudgetClock`) and/or ``--steps``; the learning
rate follows :func:`distill_lib.lr_factor` (a warmup, then a cosine over the rest of the budget share). Checkpoints (``OUT/checkpoints/step-N.pt``, written to ``.tmp``
and renamed) hold the weights, the optimizer, the scaler, the step, the end of the warmup, the seconds
trained, the data position, the RNG states and the histories; ``--resume`` continues the newest one that
loads. At the end the student goes to OUT (``save_pretrained``,
float32, with the tokenizer and a copy of prune.json), is reloaded and compared, and OUT/train.json is
written. ``python3 train.py --help`` lists the arguments.
"""

from __future__ import annotations

import contextlib
import functools
import json
import os
import random
import shutil
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import distill_lib as lib


def _hidden(value: Any) -> Any:
    return value[0] if isinstance(value, (tuple, list)) else value


@contextlib.contextmanager
def capturing(layers: Any, states: set[int]) -> Iterator[dict[int, Any]]:
    """Record the hidden states ``states`` of one forward pass (state ``j`` enters layer ``j``; state
    ``len(layers)`` leaves the last layer) into the yielded dict."""
    found: dict[int, Any] = {}
    handles = []

    def entering(index: int) -> Any:
        def hook(module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            found[index] = _hidden(args[0]) if args else kwargs["hidden_states"]
        return hook

    def leaving(index: int) -> Any:
        def hook(module: Any, args: Any, output: Any) -> None:
            found[index] = _hidden(output)
        return hook

    for index in states:
        if index < len(layers):
            handles.append(layers[index].register_forward_pre_hook(entering(index), with_kwargs=True))
        else:
            handles.append(layers[len(layers) - 1].register_forward_hook(leaving(index)))
    try:
        yield found
    finally:
        for handle in handles:
            handle.remove()


@functools.cache
def _logit_function() -> Any:
    import torch
    functional = torch.nn.functional

    def log_probs(logits: Any, temperature: float) -> Any:
        if temperature == 1.0:
            return functional.log_softmax(logits, dim=-1, dtype=torch.float32)
        return functional.log_softmax(logits.float() / temperature, dim=-1)

    def label_loss(found: Any, labels: Any) -> Any:
        picked = found.gather(1, labels.clamp(min=0).unsqueeze(1)).squeeze(1)
        return -torch.where(labels != -100, picked, 0.0).sum()

    class LogitLosses(torch.autograd.Function):
        """See :func:`logit_losses`."""

        @staticmethod
        def forward(ctx: Any, student: Any, teacher: Any, labels: Any, weights: Any, temperature: float,
                    kl_scale: float, ce_scale: float, chunk: int) -> tuple[Any, Any, Any, Any]:
            gradient = ctx.needs_input_grad[0]
            base = kl_scale or ce_scale or 1.0
            sums = torch.zeros(3, device=student.device)
            for begin in range(0, student.shape[0], chunk):
                rows = slice(begin, begin + chunk)
                log_student, log_teacher = log_probs(student[rows], temperature), log_probs(teacher[rows], temperature)
                teacher_probs = log_teacher.exp()
                terms = torch.where(teacher_probs > 0, teacher_probs * (log_teacher - log_student), 0.0)
                sums[0] += (terms.sum(-1) * weights[rows]).sum() * temperature ** 2
                del terms
                if temperature != 1.0:
                    log_student_1, log_teacher_1 = log_probs(student[rows], 1.0), log_probs(teacher[rows], 1.0)
                else:
                    log_student_1, log_teacher_1 = log_student, log_teacher
                sums[1] += label_loss(log_student_1, labels[rows])
                sums[2] += label_loss(log_teacher_1, labels[rows])
                if not gradient:
                    continue
                part = log_student.exp_() if temperature != 1.0 or not ce_scale else log_student.exp()
                part.sub_(teacher_probs).mul_((weights[rows] * (kl_scale * temperature / base)).unsqueeze(1))
                if ce_scale:
                    found = log_student_1.exp_()
                    valid = labels[rows] != -100
                    found.mul_(valid.unsqueeze(1))
                    hit = valid.nonzero().squeeze(1)
                    found[hit, labels[rows][hit]] -= 1.0
                    part.add_(found.mul_(ce_scale / base))
                teacher[rows].copy_(part)
            if gradient:
                ctx.save_for_backward(teacher)
                ctx.base = base
            kl, ce, teacher_ce = (value.clone() for value in sums)
            ctx.mark_non_differentiable(kl, ce, teacher_ce)
            return kl_scale * kl + ce_scale * ce, kl, ce, teacher_ce

        @staticmethod
        def backward(ctx: Any, grad: Any, *_: Any) -> tuple[Any, ...]:
            (found,) = ctx.saved_tensors
            return (found.mul_((grad * ctx.base).to(found.dtype)),) + (None,) * 7

    return LogitLosses


def logit_losses(student: Any, teacher: Any, labels: Any, weights: Any, temperature: float, kl_scale: float,
                 ce_scale: float, chunk: int) -> tuple[Any, Any, Any, Any]:
    """``(objective, kl, ce, teacher_ce)`` over ``[positions, vocabulary]`` logits, in float32, computed in chunks
    of ``chunk`` positions: ``kl`` is ``T^2 * KL(teacher_T || student_T)`` summed over positions weighted by
    ``weights`` (1 for a real token, 0 for padding; a teacher probability of 0 adds nothing), ``ce`` and
    ``teacher_ce`` the cross-entropies on ``labels`` (-100 is no label) at temperature 1, and ``objective`` is
    ``kl_scale * kl + ce_scale * ce``, the only output with a gradient. The gradient with respect to
    ``student`` is computed in the forward pass and written over ``teacher`` (which is consumed), so no
    other ``[positions, vocabulary]`` tensor outlives the forward pass."""
    return _logit_function().apply(student, teacher, labels, weights, temperature, kl_scale, ce_scale, chunk)


class Distiller:
    """The teacher, the student, their layer lists and hidden-state pairs, and the losses of a batch."""

    def __init__(self, teacher: Any, student: Any, pairs: list[tuple[int, int]], args: Any, where: str,
                 pad: int) -> None:
        self.teacher, self.student, self.pairs, self.args, self.where, self.pad = teacher, student, pairs, args, where, pad
        self.teacher_layers = lib.decoder_layers(teacher)[1]
        self.student_layers = lib.decoder_layers(student)[1]
        self.chunk = lib.chunk_rows(student.get_output_embeddings().weight.shape[0])

    def tensors(self, id_lists: list[list[int]]) -> tuple[Any, Any, Any]:
        """``(ids, mask, labels)`` of a right-padded batch; ``labels`` is the next token, -100 where there is none."""
        import torch
        longest = max(map(len, id_lists))
        ids = torch.full((len(id_lists), longest), self.pad, dtype=torch.long)
        mask = torch.zeros((len(id_lists), longest), dtype=torch.long)
        for row, found in enumerate(id_lists):
            ids[row, :len(found)] = torch.tensor(found, dtype=torch.long)
            mask[row, :len(found)] = 1
        labels = torch.full_like(ids, -100)
        labels[:, :-1] = torch.where(mask[:, 1:].bool(), ids[:, 1:], -100)
        return ids.to(self.where), mask.to(self.where), labels.to(self.where)

    def losses(self, id_lists: list[list[int]], scales: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> dict[str, Any]:
        """Loss sums over the real tokens of one batch: ``kl``, ``hidden`` (cosine distance summed over tokens, the
        mean over the pairs), ``ce`` and ``teacher_ce`` as floats, with ``tokens`` and ``labels`` (positions with a
        next token), and ``objective``: ``scales`` (KL, hidden, CE) times those sums, carrying the student's
        graph when gradients are on."""
        import torch
        ids, mask, labels = self.tensors(id_lists)
        real = mask.bool()
        student_states = {pair[0] for pair in self.pairs}
        teacher_states = {pair[1] for pair in self.pairs}
        with lib.autocast(self.args.precision, self.where):
            with torch.no_grad(), capturing(self.teacher_layers, teacher_states) as teacher_found:
                teacher_logits = self.teacher(input_ids=ids, attention_mask=mask, use_cache=False).logits
            with capturing(self.student_layers, student_states) as student_found:
                student_logits = self.student(input_ids=ids, attention_mask=mask, use_cache=False).logits
        vocabulary = student_logits.shape[-1]
        kl_scale, hidden_scale, ce_scale = scales
        if teacher_logits.dtype != student_logits.dtype:
            teacher_logits = teacher_logits.to(student_logits.dtype)
        objective, kl, ce, teacher_ce = logit_losses(
            student_logits.view(-1, vocabulary), teacher_logits.view(-1, vocabulary), labels.view(-1),
            mask.view(-1).float(), self.args.temperature, kl_scale, ce_scale, self.chunk)
        del student_logits, teacher_logits
        hidden = torch.zeros((), device=self.where)
        for student_state, teacher_state in self.pairs:
            cosine = torch.nn.functional.cosine_similarity(student_found[student_state][real].float(),
                                                           teacher_found[teacher_state][real].float(), dim=-1)
            hidden = hidden + (1.0 - cosine).sum() / len(self.pairs)
        return {"objective": objective + hidden_scale * hidden, "kl": float(kl), "hidden": float(hidden.detach()),
                "ce": float(ce), "teacher_ce": float(teacher_ce), "tokens": int(real.sum()),
                "labels": int((labels != -100).sum())}

    def scales(self, tokens: int, labels: int) -> tuple[float, float, float]:
        """The factors of the KL, hidden and CE sums in the loss of a step of ``tokens`` real tokens and ``labels``
        positions with a next token: each weight per token (per label for CE)."""
        args = self.args
        return (args.kl_weight / max(tokens, 1), args.hidden_weight / max(tokens, 1), args.ce_weight / max(labels, 1))

    def held_out(self, encoded: list[list[int]]) -> dict[str, float]:
        """Mean losses of the student (and the teacher's cross-entropy) on held-out rows, without gradients."""
        import torch
        totals = {"kl": 0.0, "hidden": 0.0, "ce": 0.0, "teacher_ce": 0.0, "tokens": 0, "labels": 0}
        self.student.eval()
        try:
            with torch.no_grad():
                for batch in lib.pack_batches([len(ids) for ids in encoded], self.args.batch_tokens):
                    found = self.losses([encoded[position] for position in batch])
                    for key in totals:
                        totals[key] += found[key]
        finally:
            self.student.train()
        return {"kl": totals["kl"] / max(totals["tokens"], 1), "hidden": totals["hidden"] / max(totals["tokens"], 1),
                "ce": totals["ce"] / max(totals["labels"], 1),
                "teacher_ce": totals["teacher_ce"] / max(totals["labels"], 1), "tokens": int(totals["tokens"])}


def check_pair(teacher: Any, student: Any, teacher_tokenizer: Any, tokenizer: Any, hidden: bool) -> None:
    """Refuse a teacher and student whose vocabularies differ, or whose hidden sizes differ when hidden states
    are matched."""
    teacher_vocabulary = teacher.get_output_embeddings().weight.shape[0]
    student_vocabulary = student.get_output_embeddings().weight.shape[0]
    same_tokens = teacher_tokenizer.get_vocab() == tokenizer.get_vocab()
    if teacher_vocabulary != student_vocabulary or not same_tokens:
        raise SystemExit(f"the teacher and the student do not share one vocabulary (output sizes {teacher_vocabulary} "
                         f"and {student_vocabulary}; tokenizers {'equal' if same_tokens else 'different'}): the KL term "
                         "compares their next-token distributions token by token")
    teacher_size = teacher.get_input_embeddings().weight.shape[1]
    student_size = student.get_input_embeddings().weight.shape[1]
    if hidden and teacher_size != student_size:
        raise SystemExit(f"hidden sizes differ (teacher {teacher_size}, student {student_size}): the hidden-state "
                         "loss needs equal sizes; pass --hidden-weight 0 to train without it")


def hidden_map(args: Any, teacher_layers: int, student_layers: int) -> tuple[list[tuple[int, int]], list[int] | None]:
    """``(pairs, keep)``: the hidden-state pairs from the student's prune.json (none with ``--hidden-weight 0``)."""
    if args.hidden_weight == 0:
        return [], None
    path = args.student / "prune.json"
    if not path.is_file():
        raise SystemExit(f"{path} is missing: the hidden-state loss maps student layers to teacher layers with its "
                         "'keep' list; pass --hidden-weight 0 to train without it")
    found = json.loads(path.read_text(encoding="utf-8"))
    keep = found.get("keep")
    if found.get("layers_before", teacher_layers) != teacher_layers:
        raise SystemExit(f"{path} comes from a {found['layers_before']}-layer model and --teacher has {teacher_layers} "
                         "layers: give the teacher the student was pruned from")
    if not isinstance(keep, list) or len(keep) != student_layers:
        raise SystemExit(f"{path}: 'keep' must list the {student_layers} student layers' teacher indices, not {keep!r}")
    try:
        return lib.hidden_pairs(keep, teacher_layers, args.hidden_states), keep
    except ValueError as error:
        raise SystemExit(f"{path}: {error}") from None


def save_checkpoint(folder: Path, state: dict[str, Any]) -> Path:
    """Write ``state`` as ``folder/step-N.pt`` (to a ``.tmp`` file first, synced, then renamed) and delete all but
    the newest :data:`distill_lib.KEEP_CHECKPOINTS`."""
    import torch
    folder.mkdir(parents=True, exist_ok=True)
    final = folder / lib.checkpoint_name(state["step"])
    partial = final.with_name(final.name + ".tmp")
    with partial.open("wb") as handle:
        torch.save(state, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(partial, final)
    for name in lib.stale_checkpoints(path.name for path in folder.iterdir()):
        (folder / name).unlink()
    return final


def load_newest(folder: Path, names: list[str]) -> dict[str, Any]:
    """The newest checkpoint among ``names`` in ``folder`` that loads, with its ``path``; one that does not load is
    renamed with :func:`distill_lib.unreadable_name` and the next older one is tried."""
    import torch
    failed = []
    for name in lib.resume_order(names):
        try:
            state = torch.load(folder / name, map_location="cpu", weights_only=False)
        except Exception as error:  # a truncated or corrupt file: any unpickling or zip error
            failed.append(name)
            (folder / name).rename(folder / lib.unreadable_name(name))
            lib.say(f"{folder / name} does not load ({type(error).__name__}: {error}); renamed to "
                    f"{lib.unreadable_name(name)}, trying the next older checkpoint")
            continue
        state["path"] = str(folder / name)
        return state
    raise SystemExit(f"--resume: no checkpoint in {folder} loads ({', '.join(failed)}, now *.unreadable); start "
                     "again without --resume and with another --out, or copy a good checkpoint back into the folder")


def rng_state(where: str) -> dict[str, Any]:
    """The Python and torch random states."""
    import torch
    return {"python": random.getstate(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if where == "cuda" else None}


def set_rng_state(state: dict[str, Any], where: str) -> None:
    """Restore :func:`rng_state`."""
    import torch
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])
    if where == "cuda" and state.get("cuda") is not None:
        torch.cuda.set_rng_state_all(state["cuda"])


def optimizer_for(student: Any, args: Any, where: str) -> Any:
    """AdamW over every student parameter; weight decay only on matrices (not on norms and biases)."""
    import torch
    parameters = [parameter for parameter in student.parameters() if parameter.requires_grad]
    groups = [{"params": [p for p in parameters if p.ndim >= 2], "weight_decay": args.weight_decay},
              {"params": [p for p in parameters if p.ndim < 2], "weight_decay": 0.0}]
    groups = [group for group in groups if group["params"]]
    return torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, 0.95), eps=1e-8, fused=where == "cuda")


def main(argv: list[str] | None = None) -> int:
    """Distil, checkpoint, save and check; see the module docstring."""
    args = lib.train_parser().parse_args(argv)
    lib.offline()
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    began = time.monotonic()
    import torch

    where = lib.device()
    kwargs = lib.template_kwargs(args.template_arg)
    rows, layout = lib.open_rows(args)
    train, held_out = lib.split_rows(len(rows))
    if not held_out:
        raise SystemExit(f"{args.data}: {len(rows)} rows leave no held-out rows")
    lib.check_run(args.student, args.data, layout, args.max_rows)
    record = json.loads(json.dumps(vars(args), default=str))
    record.update(format=layout.format, column=layout.column)
    folder = args.out / "checkpoints"
    existing = lib.checkpoints_by_step(path.name for path in folder.iterdir()) if folder.is_dir() else []
    if args.resume and not existing:
        raise SystemExit(f"--resume: no checkpoint in {folder}")
    if existing and not args.resume:
        raise SystemExit(f"{folder} holds {existing[-1]}: pass --resume to continue that run, or choose another --out")
    state: dict[str, Any] | None = None
    if args.resume:
        state = load_newest(folder, existing)
        conflicts = lib.resume_conflicts(state["args"], record)
        if conflicts:
            raise SystemExit("--resume needs the arguments of the run that wrote the checkpoint; these differ: "
                             + ", ".join(f"--{key.replace('_', '-')} {state['args'].get(key)!r} (now {record.get(key)!r})"
                                         for key in conflicts))
        lib.say(f"resuming {state['path']}: step {state['step']}, {state['seconds']:.0f} s trained")
    for name in lib.partial_checkpoints(path.name for path in folder.iterdir()) if folder.is_dir() else ():
        (folder / name).unlink()

    lib.say(f"loading the teacher {args.teacher} and the student {args.student} on {where}")
    teacher, teacher_tokenizer = lib.load_model(args.teacher, where)
    teacher.requires_grad_(False)
    if args.precision != "fp32":
        teacher.to(torch.bfloat16 if args.precision == "bf16" else torch.float16)
    student, tokenizer = lib.load_model(args.student, where)
    student.requires_grad_(True)
    student.train()
    check_pair(teacher, student, teacher_tokenizer, tokenizer, args.hidden_weight > 0)
    teacher_layers = len(lib.decoder_layers(teacher)[1])
    student_layers = len(lib.decoder_layers(student)[1])
    pairs, keep = hidden_map(args, teacher_layers, student_layers)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0)
    distiller = Distiller(teacher, student, pairs, args, where, pad)
    optimizer = optimizer_for(student, args, where)
    scaler = torch.amp.GradScaler(where, enabled=args.precision == "fp16")

    lib.say(f"models ready after {time.monotonic() - began:.0f} s; tokenizing the training rows")
    with lib.data_errors(args.data):
        tokenized = lib.tokenize_rows(rows, train, tokenizer, layout, args.max_seq, kwargs)
    found = tokenized.select_columns(["length", "skip"])[:]
    skips = lib.Skips(f"{args.data}, training rows")
    usable = []
    for index, reason in enumerate(found["skip"]):
        if reason:
            skips.skip(reason, train.start + index)
        else:
            skips.kept()
            usable.append(index)
    lengths = [found["length"][index] for index in usable]
    lib.say(skips.summary())
    skips.check()
    held_skips = lib.Skips(f"{args.data}, the first {args.eval_rows} held-out rows")
    with lib.data_errors(args.data):
        evaluation = [tokens["input_ids"] for _, tokens, _, _ in lib.encode(
            tokenizer, rows, held_out[:args.eval_rows], layout, args.max_seq, kwargs, held_skips)]
    held_skips.check()
    parameters = lib.count_parameters(student)
    lib.say(f"student {parameters['total']:,} parameters, {student_layers} layers; teacher {teacher_layers} layers; "
            f"hidden pairs (student state, teacher state) {pairs}; {len(usable)} training rows of {len(train)} "
            f"({sum(lengths):,} tokens), held-out rows {held_out.start}-{held_out.stop - 1}, {len(evaluation)} scored; "
            f"{args.precision}; logit chunk {distiller.chunk} positions; set up in {time.monotonic() - began:.0f} s")

    step, seconds, tokens, padded = 0, 0.0, 0, 0
    epoch, position = 0, 0
    warmup_end: float | None = None
    history: list[dict[str, Any]] = []
    held_out_history: list[dict[str, Any]] = []
    runs: list[dict[str, Any]] = []
    if state is not None:
        student.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        set_rng_state(state["rng"], where)
        step, seconds, tokens, padded = state["step"], state["seconds"], state["tokens"], state["padded_tokens"]
        epoch, position = state["position"]["epoch"], state["position"]["batch"]
        warmup_end = state["warmup_end"]
        history, held_out_history, runs = state["history"], state["held_out"], state["runs"]
        del state
    plan = lib.epoch_batches(lengths, args.batch_tokens, args.seed, epoch)
    setup_seconds = round(time.monotonic() - began, 1)
    if where == "cuda":
        torch.cuda.reset_peak_memory_stats()

    clock = lib.BudgetClock(seconds)
    elapsed = clock.elapsed

    def evaluate() -> None:
        found = distiller.held_out(evaluation)
        held_out_history.append({"step": step, "seconds": round(elapsed(), 1), **{key: round(value, 5) if
                                 isinstance(value, float) else value for key, value in found.items()}})
        lib.say(f"held-out step {step}: ce {found['ce']:.4f} (teacher {found['teacher_ce']:.4f}) kl {found['kl']:.4f} "
                f"hidden {found['hidden']:.4f} over {found['tokens']} tokens")

    def save() -> tuple[Path, float]:
        """Write a checkpoint; return its path and the seconds the writing took."""
        writing = time.monotonic()
        with clock.excluded():
            path = save_checkpoint(folder, {
                "model": student.state_dict(), "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                "step": step, "warmup_end": warmup_end, "seconds": elapsed(), "tokens": tokens, "padded_tokens": padded,
                "position": {"epoch": epoch, "batch": position}, "rng": rng_state(where), "history": history,
                "held_out": held_out_history, "args": record,
                "runs": runs + [{**run, "checkpoint_step": step, "checkpoint_seconds": round(elapsed(), 1)}]})
        written = time.monotonic() - writing
        run["save_seconds"] = round(run.get("save_seconds", 0.0) + written, 1)
        lib.say(f"checkpoint {path} (step {step}, {elapsed():.0f} s trained; written in {written:.0f} s)")
        return path, written

    run = {"began_step": step, "began_seconds": round(seconds, 1), "setup_seconds": setup_seconds}
    if not held_out_history:
        evaluate()
    next_eval = elapsed() + args.eval_minutes * 60
    next_save = elapsed() + args.save_minutes * 60
    window = {"kl": 0.0, "hidden": 0.0, "ce": 0.0, "loss": 0.0, "grad": 0.0, "steps": 0, "tokens": 0,
              "began": elapsed()}
    last_checkpoint: Path | None = None
    try:
        while lib.budget_progress(step, elapsed(), args.steps, args.minutes) < 1.0:
            batches = []
            for _ in range(args.accumulate):
                if position >= len(plan):
                    epoch, position = epoch + 1, 0
                    plan = lib.epoch_batches(lengths, args.batch_tokens, args.seed, epoch)
                batches.append(tokenized[[usable[index] for index in plan[position]]]["input_ids"])
                position += 1
            step_tokens = sum(len(ids) for batch in batches for ids in batch)
            step_labels = step_tokens - sum(len(batch) for batch in batches)
            progress = lib.budget_progress(step, elapsed(), args.steps, args.minutes)
            factor = lib.lr_factor(step, progress, args.warmup_steps, args.min_lr_ratio, warmup_end)
            if warmup_end is None and factor >= 1.0:
                warmup_end = progress
            for group in optimizer.param_groups:
                group["lr"] = args.lr * factor
            sums = {"kl": 0.0, "hidden": 0.0, "ce": 0.0}
            for batch in batches:
                found = distiller.losses(batch, distiller.scales(step_tokens, step_labels))
                scaler.scale(found["objective"]).backward()
                for key in sums:
                    sums[key] += found[key]
                padded += len(batch) * max(map(len, batch))
                del found
            scaler.unscale_(optimizer)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(student.parameters(), args.clip))
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            tokens += step_tokens
            kl, hidden, ce = (sums["kl"] / step_tokens, sums["hidden"] / step_tokens, sums["ce"] / max(step_labels, 1))
            total = args.kl_weight * kl + args.hidden_weight * hidden + args.ce_weight * ce
            for key, value in (("kl", kl), ("hidden", hidden), ("ce", ce), ("loss", total), ("grad", grad_norm)):
                window[key] += value
            window["steps"] += 1
            window["tokens"] += step_tokens
            if step % args.log_steps == 0 or step == 1:
                count = window["steps"]
                rate = window["tokens"] / max(elapsed() - window["began"], 1e-9)
                memory = torch.cuda.max_memory_allocated() / 2 ** 30 if where == "cuda" else 0.0
                entry = {"step": step, "seconds": round(elapsed(), 1), "epoch": round(epoch + position / len(plan), 3),
                         "tokens": tokens, "loss": round(window["loss"] / count, 5), "kl": round(window["kl"] / count, 5),
                         "hidden": round(window["hidden"] / count, 5), "ce": round(window["ce"] / count, 5),
                         "lr": args.lr * factor, "grad_norm": round(window["grad"] / count, 4),
                         "tokens_per_second": round(rate)}
                history.append(entry)
                lib.say(f"step {step} {entry['seconds']:.0f}s epoch {entry['epoch']:.2f} loss {entry['loss']:.4f} "
                        f"kl {entry['kl']:.4f} hidden {entry['hidden']:.4f} ce {entry['ce']:.4f} lr {entry['lr']:.2e} "
                        f"grad {entry['grad_norm']:.2f} tok/s {rate:,.0f} mem {memory:.1f} GiB")
                window = {key: 0.0 for key in ("kl", "hidden", "ce", "loss", "grad")} | {
                    "steps": 0, "tokens": 0, "began": elapsed()}
            if elapsed() >= next_eval:
                evaluate()
                next_eval = elapsed() + args.eval_minutes * 60
            if elapsed() >= next_save and lib.budget_progress(step, elapsed(), args.steps, args.minutes) < 1.0:
                last_checkpoint, written = save()
                next_save = lib.next_save_at(elapsed(), args.save_minutes, written)
    except torch.OutOfMemoryError:
        raise SystemExit(f"out of GPU memory at step {step + 1}: lower --batch-tokens (now {args.batch_tokens}) and raise "
                         f"--accumulate (now {args.accumulate}) to keep the tokens per step, or lower --max-seq; "
                         f"{'add --resume to continue the last checkpoint' if last_checkpoint or existing else 'start again'}"
                         ) from None

    evaluate()
    run.update(ended_step=step, ended_seconds=round(elapsed(), 1),
               peak_memory_gib=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if where == "cuda" else None)
    last_checkpoint = save()[0]
    runs.append(run)
    trained = elapsed()

    student.eval()
    args.out.mkdir(parents=True, exist_ok=True)
    student.save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)
    if (args.student / "prune.json").is_file():
        shutil.copyfile(args.student / "prune.json", args.out / "prune.json")
    check = lib.reload_check(student, args.out, evaluation[:4], where)
    report = {
        "args": record, "teacher": str(args.teacher), "student": str(args.student), "out": str(args.out),
        "layout": layout.as_dict(), "rows": len(rows),
        "parameters": parameters, "layers": {"teacher": teacher_layers, "student": student_layers}, "keep": keep,
        "hidden_pairs": pairs, "training_rows": len(usable), "skipped_rows": skips.skipped,
        "skips": {"training": skips.as_dict(), "held_out": held_skips.as_dict()},
        "held_out": {"start": held_out.start, "stop": held_out.stop, "scored_rows": len(evaluation)},
        "steps": step, "tokens": tokens, "padded_tokens": padded, "epochs": round(epoch + position / len(plan), 3),
        "seconds": round(trained, 1), "tokens_per_second": round(tokens / max(trained, 1e-9)),
        "runs": runs, "final": history[-1] if history else None, "held_out_final": held_out_history[-1],
        "history": history, "held_out_history": held_out_history,
        "checkpoints": {"folder": str(folder), "last": str(last_checkpoint),
                        "kept": lib.checkpoints_by_step(path.name for path in folder.iterdir())},
        "saved": {"dtype": "float32", "check": check}, "total_seconds": round(time.monotonic() - began, 1),
    }
    (args.out / "train.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    lib.say(f"trained {step} steps, {tokens:,} tokens in {trained:.0f} s ({report['tokens_per_second']:,} tok/s); "
            f"held-out ce {held_out_history[0]['ce']:.4f} -> {held_out_history[-1]['ce']:.4f} "
            f"(teacher {held_out_history[-1]['teacher_ce']:.4f}); saved {args.out} (float32); "
            f"reload {'ok' if check['ok'] else 'FAILED'}; report {args.out / 'train.json'}")
    return 0 if check["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
