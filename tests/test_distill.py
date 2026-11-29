"""``schu-colab distill``: the shipped scripts' standard-library part (arguments, help, the pure logic), the
recipe, and the command with faked transfer and job functions. No torch here: the VM-only parts are not run."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from schu_colab import cli, distill, files, jobs
from schu_colab.errors import SchuColabError
from schu_colab.jobs import JobStatus
from schu_colab.recipes import load_recipe

ROOT = Path(__file__).resolve().parent.parent
FOLDER = ROOT / "src" / "schu_colab" / "data" / "distill"
lib = distill.script_library()
PRUNE_ARGS = ["--model", "/content/models/M", "--data", "/content/data/D", "--out", "/content/students/S"]
TRAIN_ARGS = ["--teacher", "/content/models/M", "--student", "/content/students/S", "--data", "/content/data/D",
              "--out", "/content/students/T", "--minutes", "60"]


# -- the scripts' standard-library part --------------------------------------------------------------

@pytest.mark.parametrize("script", distill.SCRIPTS)
def test_each_script_prints_its_help_with_the_standard_library_only(script: str) -> None:
    result = subprocess.run([sys.executable, "-B", str(FOLDER / f"{script}.py"), "--help"], capture_output=True,
                            text=True, timeout=60, encoding="utf-8")
    assert result.returncode == 0, result.stderr
    assert f"usage: {script}.py" in result.stdout and "--data DIR" in result.stdout
    assert distill.script_help(script) == lib.PARSERS[script]().format_help()


def test_the_scripts_are_package_data_and_found_by_importlib() -> None:
    assert '"data/distill/*.py"' in (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert distill.scripts_folder() == FOLDER
    assert {f"{script}.py" for script in distill.SCRIPTS} | {"distill_lib.py"} <= {
        path.name for path in FOLDER.glob("*.py")}
    assert set(lib.PARSERS) == set(distill.SCRIPTS)


def test_prune_arguments_and_defaults() -> None:
    parsed = lib.prune_parser().parse_args(PRUNE_ARGS)
    assert (parsed.fraction, parsed.remove, parsed.layers, parsed.choose, parsed.choose_rows, parsed.samples,
            parsed.keep_first, parsed.keep_last, parsed.max_seq, parsed.precision) == (
        0.25, None, None, "loss", 64, 256, 1, 1, 512, "fp32")
    assert lib.prune_parser().parse_args([*PRUNE_ARGS, "--choose", "distance"]).choose == "distance"
    assert lib.prune_parser().parse_args([*PRUNE_ARGS, "--layers", "12-19"]).layers == (12, 19)
    parsed = lib.prune_parser().parse_args([*PRUNE_ARGS, "--template-arg", "enable_thinking=false",
                                            "--template-arg", "n=3"])
    assert lib.template_kwargs(parsed.template_arg) == {"enable_thinking": False, "n": 3}
    for bad in (["--fraction", "1.5"], ["--layers", "9-3"], ["--remove", "2", "--layers", "1-2"], ["--keep-last", "0"],
                ["--choose", "size"], ["--choose-rows", "0"]):
        with pytest.raises(SystemExit):
            lib.prune_parser().parse_args([*PRUNE_ARGS, *bad])


def test_evaluate_takes_several_models() -> None:
    parsed = lib.evaluate_parser().parse_args(["--model", "a", "--model", "b", "--data", "d", "--out", "r.json"])
    assert parsed.model == [Path("a"), Path("b")] and parsed.rows == 200


def test_held_out_rows_are_one_fixed_tail() -> None:
    assert lib.split_rows(100_000) == (range(0, 99_000), range(99_000, 100_000))
    assert lib.split_rows(500) == (range(0, 450), range(450, 500))
    train, held = lib.split_rows(100_000)
    picked = lib.sample_rows(train, 256, 0)
    assert picked == lib.sample_rows(train, 256, 0) == sorted(picked) and len(set(picked)) == 256
    assert max(picked) < held.start
    assert lib.sample_rows(range(5), 10, 0) == [0, 1, 2, 3, 4]
    assert lib.split_rows(5) == (range(0, 5), range(5, 5))  # too small for a held-out row: evaluate refuses it


SHAREGPT = lib.Layout("sharegpt", "conversations")
MESSAGES = lib.Layout("messages", "messages")
TEXT = lib.Layout("text", "text")
FINETOME = [{"conversations": [{"from": "human", "value": "Hi"}, {"from": "gpt", "value": "Hello.", "weight": None}],
             "source": "x", "score": 4.5}]
SMOLTALK = [{"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello."}],
             "source": "y"}]
COSMOPEDIA = [{"text": "A textbook page."}, {"text": ""}]


def test_sharegpt_rows_become_chat_messages() -> None:
    row = {"conversations": [{"from": "system", "value": "Be brief."}, {"from": "human", "value": "Hi"},
                             {"from": "gpt", "value": "Hello."}, {"from": "tool", "value": "x"},
                             {"from": "user", "value": "  "}, {"from": "assistant", "value": "Bye."}]}
    assert lib.to_messages(row, SHAREGPT) == [
        {"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello."}, {"role": "assistant", "content": "Bye."}]
    with pytest.raises(lib.SkipRow, match="no message with text"):
        lib.to_messages({"conversations": [{"from": "human", "value": ""}]}, SHAREGPT)
    with pytest.raises(lib.SkipRow, match="empty"):
        lib.to_messages({"conversations": []}, SHAREGPT)


def test_messages_rows_become_chat_messages() -> None:
    row = {"messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"},
                        {"role": "tool", "content": "x"}, {"role": "assistant", "content": "Hello."}]}
    assert lib.to_messages(row, MESSAGES) == [{"role": "system", "content": "Be brief."},
                                              {"role": "user", "content": "Hi"},
                                              {"role": "assistant", "content": "Hello."}]


def test_a_row_of_another_shape_stops_instead_of_being_skipped() -> None:
    with pytest.raises(lib.LayoutError, match="holds a list of .role, content., not the sharegpt layout"):
        lib.to_messages(SMOLTALK[0] | {"conversations": SMOLTALK[0]["messages"]}, SHAREGPT)
    with pytest.raises(lib.LayoutError, match="'text' holds int, not the text layout"):
        lib.row_text({"text": 3}, TEXT)
    assert not issubclass(lib.LayoutError, lib.SkipRow) and not issubclass(lib.SkipRow, lib.LayoutError)


def test_text_rows_are_tokenized_as_raw_text_without_a_template() -> None:
    class Tokenizer:
        def __init__(self) -> None:
            self.calls: list[tuple[str, dict[str, Any]]] = []

        def __call__(self, text: str, **kwargs: Any) -> dict[str, Any]:
            self.calls.append((text, kwargs))
            return {"input_ids": [1, *range(10, 10 + len(text.split()))][:kwargs["max_length"]]}

        def apply_chat_template(self, *args: Any, **kwargs: Any) -> str:
            raise AssertionError("no chat template for text rows")

    tokenizer = Tokenizer()
    tokens, text, messages = lib.tokenize_row(tokenizer, {"text": "one two three four"}, TEXT, 3,
                                              {"enable_thinking": False})
    assert tokens["input_ids"] == [1, 10, 11] and text == "one two three four" and messages == []
    assert tokenizer.calls == [("one two three four", {"truncation": True, "max_length": 3,
                                                       "return_offsets_mapping": False})]
    with pytest.raises(lib.SkipRow):
        lib.tokenize_row(tokenizer, {"text": "  "}, TEXT, 3, {})


def test_a_template_refusal_skips_the_row() -> None:
    class Tokenizer:
        def apply_chat_template(self, *args: Any, **kwargs: Any) -> str:
            raise RuntimeError("Conversation roles must alternate")

    with pytest.raises(lib.SkipRow, match="refuses the row: RuntimeError: Conversation roles must alternate"):
        lib.tokenize_row(Tokenizer(), SMOLTALK[0], MESSAGES, 8, {})


@pytest.mark.parametrize(("sample", "layout"), [
    (FINETOME, lib.Layout("sharegpt", "conversations")),
    (SMOLTALK, lib.Layout("messages", "messages")),
    (COSMOPEDIA, lib.Layout("text", "text")),
    ([{"id": 1, "body": "only one string"}], lib.Layout("text", "body")),
    ([{"chat": SMOLTALK[0]["messages"], "text": "a summary"}], lib.Layout("messages", "chat")),
    ([{"messages": [], "text": "t"}, {"messages": SMOLTALK[0]["messages"], "text": "u"}],
     lib.Layout("messages", "messages"))])
def test_the_layout_is_detected_from_the_columns_and_the_first_rows(sample: list[dict[str, Any]],
                                                                    layout: Any) -> None:
    assert lib.detect_layout(list(sample[0]), sample) == layout


def test_format_and_column_override_the_detection_and_are_checked() -> None:
    assert lib.detect_layout(["conversations", "source", "score"], FINETOME, "text") == lib.Layout(
        "text", "source", detected=False)
    assert lib.detect_layout(["messages", "source"], SMOLTALK, column="source") == lib.Layout(
        "text", "source", detected=False)
    assert lib.detect_layout(["messages", "source"], SMOLTALK, "messages", "messages").detected is False
    with pytest.raises(lib.LayoutError, match=r"--column chat is not a column of the dataset; its columns: "
                                              r"messages \(a list of \{role, content\}\), source \(a string\)"):
        lib.detect_layout(["messages", "source"], SMOLTALK, column="chat")
    with pytest.raises(lib.LayoutError, match="--column messages does not hold the sharegpt layout"):
        lib.detect_layout(["messages", "source"], SMOLTALK, "sharegpt", "messages")
    with pytest.raises(lib.LayoutError, match=r"no column holds the sharegpt layout .* --column NAME"):
        lib.detect_layout(["messages", "source"], SMOLTALK, "sharegpt")
    with pytest.raises(lib.LayoutError, match=r"--column score holds none of the layouts"):
        lib.detect_layout(["conversations", "source", "score"], FINETOME, column="score")


def test_an_undecidable_layout_fails_naming_the_columns_and_the_flags() -> None:
    sample = [{"id": 1, "prompt": "a", "answer": "b", "tags": ["x"]}]
    with pytest.raises(lib.LayoutError) as error:
        lib.detect_layout(list(sample[0]), sample)
    assert str(error.value) == (
        "cannot tell the dataset's layout: several columns (prompt, answer) could hold a conversation or a text; "
        "its columns: id (int), prompt (a string), answer (a string), tags (a list of str); "
        "give it with --format sharegpt|messages|text and --column NAME")
    with pytest.raises(lib.LayoutError, match=r"no column holds a conversation or a text; its columns: "
                                              r"turns \(a list of \{speaker, words\}\)"):
        lib.detect_layout(["turns"], [{"turns": [{"speaker": "a", "words": "b"}]}])
    with pytest.raises(lib.LayoutError, match="no rows"):
        lib.detect_layout(["text"], [])


def test_text_rows_have_no_assistant_score_and_say_why() -> None:
    scores = lib.part_scores({"all": 20.0, "assistant": 0.0}, {"all": 10, "assistant": 0}, TEXT)
    assert scores["all"] == {"loss": 2.0, "perplexity": round(math.exp(2.0), 3), "tokens": 10}
    assert scores["assistant"] == {"loss": None, "perplexity": None, "tokens": 0, "why": lib.NO_TURNS}
    chat = lib.part_scores({"all": 20.0, "assistant": 4.0}, {"all": 10, "assistant": 4}, MESSAGES)
    assert chat["assistant"] == {"loss": 1.0, "perplexity": round(math.exp(1.0), 3), "tokens": 4}


def test_the_folder_listing_names_the_files_and_their_sizes(tmp_path: Path) -> None:
    assert lib.folder_listing(tmp_path) == "no files"
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "train.bin").write_bytes(b"x" * 1500)
    (tmp_path / ".cache").mkdir()
    (tmp_path / ".cache" / "lock").write_text("", encoding="utf-8")
    (tmp_path / "README.md").write_text("hi", encoding="utf-8")
    assert lib.folder_listing(tmp_path) == "README.md (2 bytes), data/train.bin (1,500 bytes)"
    assert lib.folder_listing(tmp_path, shown=1) == "README.md (2 bytes) and 1 more"


def test_the_dataset_arguments_of_every_script() -> None:
    for script, args in (("prune", PRUNE_ARGS), ("train", TRAIN_ARGS),
                         ("evaluate", ["--model", "m", "--data", "d", "--out", "r.json"])):
        parsed = lib.PARSERS[script]().parse_args(args)
        assert (parsed.format, parsed.column, parsed.max_rows) == (None, None, None)
        parsed = lib.PARSERS[script]().parse_args([*args, "--format", "text", "--column", "body", "--max-rows", "5000"])
        assert (parsed.format, parsed.column, parsed.max_rows) == ("text", "body", 5000)
        for bad in (["--format", "alpaca"], ["--max-rows", "0"]):
            with pytest.raises(SystemExit):
                lib.PARSERS[script]().parse_args([*args, *bad])


def test_assistant_tokens_are_found_in_the_rendered_text_with_their_end_of_turn_token() -> None:
    messages = [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hello back"}]
    text = "<u>Hello</u><a>Hello back</a>\n"
    assert lib.content_spans(text, messages) == ([(text.index("Hello back"), text.index("</a>"))], 0)
    spans, missing = lib.content_spans(text, messages, ["</a>"])
    assert (spans, missing) == ([(text.index("Hello back"), text.index("\n"))], 0)
    offsets = [(0, 3), (3, 8), (8, 12), (12, 15), (15, 20), (20, 25), (25, 29), (29, 30), (30, 30)]
    assert lib.mask_from_offsets(offsets, spans) == [False, False, False, False, True, True, True, False, False]


def test_end_of_turn_after_whitespace_and_messages_not_found() -> None:
    text = "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\nYes.  \n<|im_end|>\n"
    messages = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": " Yes. "},
                {"role": "assistant", "content": "rewritten by the template"}]
    spans, missing = lib.content_spans(text, messages, ["<|im_end|>"])
    assert [text[start:end] for start, end in spans] == ["Yes.  \n<|im_end|>"] and missing == 1


def test_end_markers_are_the_eos_token_and_the_known_end_of_turn_tokens() -> None:
    class Tokenizer:
        eos_token = "<|endoftext|>"

        def get_vocab(self) -> dict[str, int]:
            return {"<|im_end|>": 2, "<|endoftext|>": 0, "a": 5}

    assert lib.end_markers(Tokenizer()) == ["<|endoftext|>", "<|im_end|>"]


def test_the_number_of_layers_to_remove() -> None:
    assert lib.remove_count(30, 0.25) == 8  # 7.5 rounds up: 30 -> 22
    assert lib.remove_count(28, 0.25) == 7
    assert lib.remove_count(30, remove=3) == 3
    with pytest.raises(ValueError, match="leaves no model"):
        lib.remove_count(4, remove=4)


def test_the_block_with_the_smallest_allowed_score_is_chosen() -> None:
    losses = {start: 5.0 for start in range(1, 22)} | {12: 2.9, 2: 7.6}
    assert lib.choose_block(losses, 30, 8, 1, 1) == 12  # 0-7 and 22-29 are protected and not scored
    assert lib.choose_block({0: 0.1, **losses}, 30, 8, 1, 1) == 12
    assert lib.candidate_starts(30, 8, 4, 1) == list(range(4, 22))
    distances = {start: 0.5 - start * 0.01 for start in range(23)}
    distances[2] = 0.01  # smaller, but in the protected first layers
    assert lib.choose_block(distances, 30, 8, 4, 1) == 21  # 21-28 spares layer 29
    distances[10] = distances[21]
    assert lib.choose_block(distances, 30, 8, 4, 1) == 10  # a tie goes to the earlier block
    with pytest.raises(ValueError, match="no block of 8 layers fits"):
        lib.choose_block(distances, 12, 8, 4, 1)


def test_the_config_loses_the_removed_layers_entries() -> None:
    values = {"num_hidden_layers": 6, "hidden_size": 6, "layer_types": ["m", "a", "m", "m", "a", "m"],
              "pair": (1, 2), "name": "llama", "Layers_Block_Type": ("m",) * 6, "eos_token_id": [1, 2, 3, 4, 5, 6]}
    assert lib.shorten_config(values, 6, [0, 1, 5]) == {"layer_types": ["m", "a", "m"],
                                                        "Layers_Block_Type": ("m",) * 3, "num_hidden_layers": 3}
    two = {"num_hidden_layers": 2, "eos_token_id": [7, 8], "layer_types": ["a", "b"], "layer_note": "ab"}
    assert lib.shorten_config(two, 2, [1]) == {"layer_types": ["b"], "num_hidden_layers": 1}


def test_parameter_report() -> None:
    assert lib.parameter_report(1000, 250) == {"total": 1000, "embedding": 250, "non_embedding": 750,
                                               "embedding_share": 0.25}


# -- train: arguments and pure logic -----------------------------------------------------------------

def test_train_arguments_and_defaults() -> None:
    parsed = lib.train_parser().parse_args(TRAIN_ARGS)
    assert (parsed.minutes, parsed.steps, parsed.batch_tokens, parsed.accumulate, parsed.precision, parsed.max_seq) == (
        60.0, None, 4096, 4, "bf16", 512)
    assert (parsed.kl_weight, parsed.temperature, parsed.hidden_weight, parsed.hidden_states, parsed.ce_weight) == (
        1.0, 1.0, 1.0, "boundary", 0.0)
    assert (parsed.lr, parsed.min_lr_ratio, parsed.warmup_steps, parsed.weight_decay, parsed.clip) == (
        2e-4, 0.1, 100, 0.0, 1.0)
    assert (parsed.save_minutes, parsed.eval_minutes, parsed.eval_rows, parsed.log_steps, parsed.resume) == (
        10.0, 5.0, 64, 25, False)
    short = lib.train_parser().parse_args([*TRAIN_ARGS, "--minutes", "9"])
    assert short.save_minutes == 3.0
    assert lib.train_parser().parse_args([*TRAIN_ARGS, "--save-minutes", "2"]).save_minutes == 2.0
    steps_only = [word for word in TRAIN_ARGS if word not in ("--minutes", "60")] + ["--steps", "500"]
    assert lib.train_parser().parse_args(steps_only).steps == 500
    assert lib.train_parser().parse_args([*TRAIN_ARGS, "--resume", "--precision", "fp16"]).resume


@pytest.mark.parametrize(("bad", "message"), [
    (["--minutes", "0"], "is not above 0"),
    (["--hidden-states", "middle"], "invalid choice"),
    (["--batch-tokens", "256"], "--batch-tokens 256 is below --max-seq 512"),
    (["--kl-weight", "-1"], "is less than 0"),
    (["--precision", "fp8"], "invalid choice"),
])
def test_train_refuses_bad_arguments(bad: list[str], message: str) -> None:
    with pytest.raises(SchuColabError, match=message):
        distill.check_args("vm1", "train", [*TRAIN_ARGS, *bad])


def test_train_needs_a_budget() -> None:
    no_budget = [word for word in TRAIN_ARGS if word not in ("--minutes", "60")]
    with pytest.raises(SchuColabError, match="give the training budget: --minutes M, --steps N or both") as error:
        distill.check_args("vm1", "train", no_budget)
    assert error.value.next_command == "schu-colab distill vm1 train -- --help"


def test_the_warmup_ends_at_its_steps_or_at_five_percent_of_the_budget() -> None:
    assert lib.warmup_factor(0, 0.0, 100) == pytest.approx(0.01)
    assert lib.warmup_factor(99, 0.0, 100) == 1.0
    assert lib.warmup_factor(9, 0.025, 100) == pytest.approx(0.5)  # a short budget: the 5 % share is reached first
    assert lib.warmup_factor(0, lib.WARMUP_SHARE, 100) == 1.0
    assert lib.warmup_factor(0, 0.0, 0) == 1.0


def test_the_cosine_starts_where_the_warmup_ended() -> None:
    assert lib.lr_factor(3, 0.02, 100, 0.1, None) == pytest.approx(0.4)
    assert lib.lr_factor(10, 0.05, 100, 0.1, 0.05) == pytest.approx(1.0)
    assert lib.lr_factor(500, 0.525, 100, 0.1, 0.05) == pytest.approx(0.55)
    assert lib.lr_factor(500, 1.0, 100, 0.1, 0.05) == pytest.approx(0.1)
    assert lib.lr_factor(500, 1.7, 100, 0.1, 0.05) == pytest.approx(0.1)  # past the budget: the floor
    assert lib.lr_factor(5, 1.0, 100, 0.1, 1.0) == pytest.approx(0.1)
    values = [lib.lr_factor(1000, 0.05 + share * 0.095, 100, 0.1, 0.05) for share in range(11)]
    assert values == sorted(values, reverse=True) and values[0] == pytest.approx(1.0)


def test_a_twenty_step_budget_reaches_the_peak_rate() -> None:
    warmup_end, factors = None, []
    for step in range(20):
        progress = lib.budget_progress(step, 0.0, 20, None)
        factors.append(lib.lr_factor(step, progress, 100, 0.1, warmup_end))
        if warmup_end is None and factors[-1] >= 1.0:
            warmup_end = progress
    assert factors[0] == pytest.approx(0.01) and factors[1] == 1.0 and warmup_end == 0.05
    assert factors == [factors[0]] + sorted(factors[1:], reverse=True)


def test_the_budget_is_the_larger_share_of_steps_and_time() -> None:
    assert lib.budget_progress(50, 600, 100, None) == 0.5
    assert lib.budget_progress(50, 600, None, 60) == pytest.approx(1 / 6)
    assert lib.budget_progress(50, 1800, 100, 60) == 0.5
    assert lib.budget_progress(10, 3600, 100, 60) == 1.0  # the clock ends it first
    with pytest.raises(ValueError, match="no budget"):
        lib.budget_progress(1, 1, None, None)


def test_a_resumed_run_counts_the_time_already_trained() -> None:
    saved_seconds = 40 * 60
    assert lib.budget_progress(900, saved_seconds, None, 60) == pytest.approx(2 / 3)
    assert lib.budget_progress(900, saved_seconds + 20 * 60, None, 60) == 1.0
    resumed = lib.lr_factor(900, lib.budget_progress(900, saved_seconds, None, 60), 100, 0.1, 0.05)
    assert resumed == pytest.approx(0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (2 / 3 - 0.05) / 0.95)))


def test_batches_pack_rows_by_padded_token_budget() -> None:
    lengths = [100, 400, 120, 390, 50, 512, 110]
    batches = lib.pack_batches(lengths, 1024)
    assert batches == [[5, 1], [3, 2], [6, 0, 4]]
    for batch in batches:
        assert len(batch) * max(lengths[position] for position in batch) <= 1024
    assert sorted(position for batch in batches for position in batch) == list(range(len(lengths)))
    assert lib.pack_batches([900, 10], 512) == [[0], [1]]  # an over-long row gets a batch of its own


def test_epoch_batches_are_seeded_complete_and_differ_by_epoch() -> None:
    lengths = [((index * 37) % 500) + 2 for index in range(1000)]
    first = lib.epoch_batches(lengths, 2048, seed=0, epoch=0, window=256)
    assert first == lib.epoch_batches(lengths, 2048, seed=0, epoch=0, window=256)
    assert sorted(row for batch in first for row in batch) == list(range(1000))
    assert all(len(batch) * max(lengths[row] for row in batch) <= 2048 for batch in first)
    assert first != lib.epoch_batches(lengths, 2048, seed=0, epoch=1, window=256)
    assert first != lib.epoch_batches(lengths, 2048, seed=1, epoch=0, window=256)


def test_checkpoints_rotate_and_the_newest_complete_one_is_chosen() -> None:
    assert lib.checkpoint_name(42) == "step-00000042.pt"
    names = ["step-00000900.pt", "step-00000300.pt", "step-00001200.pt.tmp", "step-00000600.pt", "notes.txt",
             "step-x.pt"]
    assert lib.checkpoints_by_step(names) == ["step-00000300.pt", "step-00000600.pt", "step-00000900.pt"]
    assert lib.stale_checkpoints(names) == ["step-00000300.pt"]
    assert lib.stale_checkpoints(names, keep=1) == ["step-00000300.pt", "step-00000600.pt"]
    assert lib.stale_checkpoints(["step-00000001.pt"]) == []
    assert lib.checkpoints_by_step([lib.checkpoint_name(9), lib.checkpoint_name(10)])[-1] == "step-00000010.pt"
    assert lib.resume_order(names) == ["step-00000900.pt", "step-00000600.pt", "step-00000300.pt"]
    assert lib.partial_checkpoints(names + ["notes.tmp", "step-00000007.pt.tmp"]) == [
        "step-00000007.pt.tmp", "step-00001200.pt.tmp"]
    bad = lib.unreadable_name("step-00000900.pt")
    assert lib.resume_order([*names, bad]) == lib.resume_order(names) and bad not in lib.stale_checkpoints([*names, bad])
    assert lib.save_minutes_default(None) == 10.0 and lib.save_minutes_default(60) == 10.0
    assert lib.save_minutes_default(3) == 1.0


def test_resume_refuses_changed_data_arguments_and_allows_a_new_budget() -> None:
    saved = vars(lib.train_parser().parse_args(TRAIN_ARGS))
    longer = vars(lib.train_parser().parse_args([*TRAIN_ARGS, "--minutes", "90", "--resume"]))
    assert lib.resume_conflicts(saved, longer) == []
    other = vars(lib.train_parser().parse_args([*TRAIN_ARGS, "--seed", "3", "--batch-tokens", "2048"]))
    assert lib.resume_conflicts(saved, other) == ["batch_tokens", "seed"]
    fp16 = vars(lib.train_parser().parse_args([*TRAIN_ARGS, "--precision", "fp16"]))
    assert lib.resume_conflicts(saved, fp16) == ["precision"]
    layout = vars(lib.train_parser().parse_args([*TRAIN_ARGS, "--format", "text", "--column", "body",
                                                 "--max-rows", "9000"]))
    assert lib.resume_conflicts(saved, layout) == ["format", "column", "max_rows"]
    older = {key: value for key, value in saved.items() if key not in ("format", "column", "max_rows")}
    assert lib.resume_conflicts(older, saved) == []  # a checkpoint written before these arguments existed


def test_hidden_states_follow_the_kept_layers() -> None:
    keep = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29]  # 12-19 removed of 30
    assert lib.hidden_pairs(keep, 30) == [(12, 20), (22, 30)]
    assert lib.hidden_pairs(keep, 30, "final") == [(22, 30)]
    every = lib.hidden_pairs(keep, 30, "all")
    assert every[0] == (1, 1) and (11, 11) in every and (12, 20) in every and every[-1] == (22, 30)
    assert len(every) == 22
    assert lib.hidden_pairs([0, 3, 4, 7], 9) == [(1, 3), (3, 7), (4, 9)]  # two removed blocks, the last layer too
    assert lib.hidden_pairs([4, 5, 6], 7) == [(3, 7)]  # a block removed at the start has no state to match
    for bad in ([], [3, 2], [0, 0, 1], [0, 9]):
        with pytest.raises(ValueError, match="not an increasing list"):
            lib.hidden_pairs(bad, 9)


def test_the_budget_clock_leaves_checkpoint_writing_out() -> None:
    now = [100.0]
    clock = lib.BudgetClock(30.0, lambda: now[0])
    now[0] = 110.0
    assert clock.elapsed() == 40.0
    with clock.excluded():
        now[0] = 200.0
    assert clock.elapsed() == 40.0
    now[0] = 205.0
    with pytest.raises(OSError), clock.excluded():
        now[0] = 215.0
        raise OSError("disk full")
    assert clock.elapsed() == 45.0


def test_a_slow_checkpoint_write_pushes_the_next_one_back() -> None:
    assert lib.SAVE_SHARE == 0.1
    assert lib.next_save_at(100.0, 2.0, 5.0) == 220.0
    assert lib.next_save_at(100.0, 2.0, 30.0) == 400.0
    assert lib.next_save_at(0.0, 10.0, 150.0, share=0.5) == 600.0


def test_logit_chunks_bound_the_float32_temporaries() -> None:
    assert lib.chunk_rows(49_152) == 682
    assert lib.chunk_rows(151_936) == 220
    assert lib.chunk_rows(10 ** 9) == 16


# -- the recipe -------------------------------------------------------------------------------------

@pytest.mark.parametrize(("name", "repo"), [
    ("distill-smollm2-135m.yaml", "HuggingFaceTB/SmolLM2-135M-Instruct"),
    ("distill-qwen3-0.6b.yaml", "unsloth/Qwen3-0.6B"),
    ("distill-granite-4.0-350m.yaml", "ibm-granite/granite-4.0-350m")])
def test_the_distill_recipes_lay_out_the_model_and_the_dataset(name: str, repo: str) -> None:
    recipe = load_recipe(ROOT / "recipes" / name)
    assert recipe.description
    assert [(item.repo, item.type, item.file, item.dest) for item in recipe.hf] == [
        (repo, "model", None, "/content/models/"),
        ("mlabonne/FineTome-100k", "dataset", None, "/content/data/")]


@pytest.mark.parametrize(("name", "repo", "file", "dest"), [
    ("dataset-smol-smoltalk.yaml", "HuggingFaceTB/smol-smoltalk", "data/train-00000-of-00004.parquet",
     "/content/data/smol-smoltalk/"),
    ("dataset-cosmopedia-v2-textbook-and-howto.yaml", "schuler/cosmopedia-v2-textbook-and-howto-2.3m",
     "cosmopedia-v2-textbook-and-howto-00-to-25-b.txt.zip", "/content/data/cosmopedia-v2-textbook-and-howto/")])
def test_the_dataset_recipes_download_one_file_into_its_own_folder(name: str, repo: str, file: str, dest: str) -> None:
    recipe = load_recipe(ROOT / "recipes" / name)
    assert recipe.description
    assert [(item.repo, item.type, item.file, item.dest) for item in recipe.hf] == [(repo, "dataset", file, dest)]


# -- the command ------------------------------------------------------------------------------------

@pytest.fixture
def fake_vm(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Fake the sync and the job functions; record what they were asked."""
    calls: dict[str, Any] = {}

    def sync(session: Any, local: Any, remote: str, **kwargs: Any) -> files.Transfer:
        calls["sync"] = (str(local), remote, kwargs)
        return files.Transfer("sync", "up", session.name, str(local), remote, "folder")

    def start(session: Any, command: Any, cwd: Any, job_id: str) -> JobStatus:
        calls["start"] = (command, cwd, job_id)
        return JobStatus(job_id, "running", pid=7, cmd=" ".join(command))

    def follow(session: Any, job_id: str, offset: int, out: Any) -> None:
        calls["follow"] = job_id
        if out:
            out("log text\n")

    monkeypatch.setattr(files, "sync", sync)
    monkeypatch.setattr(jobs, "start", start)
    monkeypatch.setattr(jobs, "follow", follow)
    monkeypatch.setattr(jobs, "wait", lambda session, job_id: JobStatus(job_id, "done", 3, seconds=9.0))
    real_check = distill.check_args

    def check_args(name: str, script: str, args: list[str]) -> Any:
        calls["parses"] = calls.get("parses", 0) + 1
        return real_check(name, script, args)

    monkeypatch.setattr(distill, "check_args", check_args)
    return calls


def test_distill_syncs_the_scripts_and_starts_a_job(fake_vm: dict[str, Any],
                                                    capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["distill", "vm1", "prune", "--json", "--", *PRUNE_ARGS]) == 0
    document = json.loads(capsys.readouterr().out)
    assert document["ok"] and document["state"] == "running" and document["out"] == "/content/students/S"
    assert fake_vm["parses"] == 1
    assert document["id"].startswith("prune-")
    local, remote, options = fake_vm["sync"]
    assert (local, remote) == (str(FOLDER), distill.REMOTE_DIR)
    assert options == {"delete": True, "exclude": ("__pycache__/",), "sha256": True}
    command, cwd, job_id = fake_vm["start"]
    assert command == ["python3", "-u", f"{distill.REMOTE_DIR}/prune.py", *PRUNE_ARGS] and cwd is None
    assert job_id == document["id"]


def test_distill_wait_prints_the_log_and_exits_with_the_job_code(fake_vm: dict[str, Any],
                                                                 capsys: pytest.CaptureFixture[str]) -> None:
    code = cli.main(["distill", "vm1", "evaluate", "--id", "ev1", "--wait", "--", "--model", "a", "--data", "d",
                     "--out", "/content/r.json"])
    out = capsys.readouterr().out
    assert code == 3 and fake_vm["start"][2] == "ev1" and fake_vm["follow"] == "ev1" and fake_vm["parses"] == 1
    assert out.startswith("log text\nev1 done exit 3") and "output: vm1:/content/r.json" in out


def test_distill_wait_json_waits_without_reading_the_log(fake_vm: dict[str, Any],
                                                         capsys: pytest.CaptureFixture[str]) -> None:
    code = cli.main(["distill", "vm1", "prune", "--wait", "--json", "--", *PRUNE_ARGS])
    document = json.loads(capsys.readouterr().out)
    assert code == 3 and "follow" not in fake_vm and fake_vm["parses"] == 1
    assert (document["ok"], document["state"], document["exit"]) == (False, "done", 3)


def test_script_help_is_printed_here_and_starts_nothing(fake_vm: dict[str, Any],
                                                        capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["distill", "vm1", "prune", "--", "--help"]) == 0
    assert "usage: prune.py" in capsys.readouterr().out and "--choose {loss,distance}" in distill.script_help("prune")
    assert not fake_vm


def test_bad_script_arguments_fail_before_anything_runs(fake_vm: dict[str, Any],
                                                        capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["distill", "vm1", "prune", "--json", "--", "--model", "m"]) == 2
    document = json.loads(capsys.readouterr().out)
    assert "the following arguments are required: --out, --data" in document["error"]
    assert document["next"] == "schu-colab distill vm1 prune -- --help" and set(fake_vm) == {"parses"}
    assert cli.main(["distill", "vm1", "tune", "--", "--help"]) == 2 and set(fake_vm) == {"parses"}


def test_the_session_api_starts_the_same_job(fake_vm: dict[str, Any]) -> None:
    from schu_colab.ssh import Session
    job = Session("vm1").distill("prune", PRUNE_ARGS, id="p1")
    assert job.id == "p1" and fake_vm["start"][0][2].endswith("/prune.py")
    with pytest.raises(SchuColabError, match="no distill script 'tune'"):
        Session("vm1").distill("tune")


def test_distill_starts_train_with_its_arguments(fake_vm: dict[str, Any], capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["distill", "vm1", "train", "--id", "t1", "--json", "--", *TRAIN_ARGS, "--resume"]) == 0
    document = json.loads(capsys.readouterr().out)
    assert document["ok"] and document["id"] == "t1" and document["out"] == "/content/students/T"
    assert fake_vm["start"][0] == ["python3", "-u", f"{distill.REMOTE_DIR}/train.py", *TRAIN_ARGS, "--resume"]
    assert cli.main(["distill", "vm1", "train", "--", "--help"]) == 0
    assert "usage: train.py" in capsys.readouterr().out and set(fake_vm) == {"parses", "sync", "start"}
