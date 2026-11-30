"""``schu-colab distill``: the shipped scripts' standard-library part (arguments, help, the pure logic), the
recipe, and the command with faked transfer and job functions. No torch here: the VM-only parts are not run."""

from __future__ import annotations

import contextlib
import json
import math
import random
import re
import subprocess
import sys
import types
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from schu_colab import benchmark, cli, distill, scripts
from schu_colab.errors import SchuColabError
from schu_colab.recipes import load_recipe
from schu_colab.setupscript import hf_check

ROOT = Path(__file__).resolve().parent.parent
FOLDER = ROOT / "src" / "schu_colab" / "data" / "distill"
lib = scripts.library(distill.FOLDER)
PRUNE_ARGS = ["--model", "/content/models/M", "--data", "/content/data/D", "--out", "/content/students/S"]
BENCHMARK_ARGS = ["--model", "/content/models/T", "--model", "/content/students/S", "--tasks", "quick",
                  "--out", "/content/b.json"]
TRAIN_ARGS = ["--teacher", "/content/models/M", "--student", "/content/students/S", "--data", "/content/data/D",
              "--out", "/content/students/T", "--minutes", "60"]


# -- the scripts' standard-library part --------------------------------------------------------------

@pytest.mark.parametrize("script", distill.SCRIPTS)
def test_each_script_prints_its_help_with_the_standard_library_only(script: str) -> None:
    folder = distill.folder_of(script)
    result = subprocess.run([sys.executable, "-B", str(folder.local() / f"{script}.py"), "--help"],
                            capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert result.returncode == 0, result.stderr
    assert f"usage: {script}.py" in result.stdout and "--out" in result.stdout
    assert scripts.script_help(folder, script) == scripts.library(folder).PARSERS[script]().format_help()


def test_the_scripts_are_package_data_and_found_by_importlib() -> None:
    assert '"data/distill/*.py"' in (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert distill.FOLDER.local() == FOLDER and distill.REMOTE_DIR == "/content/.schu-colab/distill"
    assert {"prune.py", "train.py", "evaluate.py", "distill_lib.py"} == {path.name for path in FOLDER.glob("*.py")}
    assert set(lib.PARSERS) == {"prune", "train", "evaluate"}
    assert distill.folder_of("benchmark") == benchmark.FOLDER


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


@pytest.mark.parametrize("extra, message", [
    (["--choose", "greedy"], "--choose greedy needs a stop rule"),
    (["--choose", "greedy", "--max-drops", "8", "--remove", "6"], "use --max-drops 6 instead of --remove 6:"),
    (["--choose", "greedy", "--max-loss", "3", "--fraction", "0.3"],
     "use --max-drops N instead of --fraction 0.3 (N layers: 0.3 times the layer count)"),
    (["--choose", "greedy", "--max-drops", "2", "--layers", "3-4"], "--layers names the block to remove; --choose "
                                                                    "greedy chooses the layers itself"),
    (["--choose", "greedy", "--max-loss-ratio", "0.9"], "--max-loss-ratio 0.9 is below 1"),
    (["--max-drops", "8"], "--max-drops is a stop rule of --choose greedy; with --choose loss"),
    (["--choose", "distance", "--max-loss", "3"], "--max-loss is a stop rule of --choose greedy; with --choose distance"),
    (["--choose", "greedy", "--max-drops", "0"], "0 is not 1 or more"),
    (["--choose", "greedy", "--max-loss", "0"], "0.0 is not above 0"),
])
def test_greedy_needs_a_stop_rule_and_no_block_size(extra: list[str], message: str,
                                                    capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        lib.prune_parser().parse_args([*PRUNE_ARGS, *extra])
    assert message in capsys.readouterr().err


def test_greedy_takes_any_stop_rules_and_the_block_modes_keep_their_defaults() -> None:
    parsed = lib.prune_parser().parse_args([*PRUNE_ARGS, "--choose", "greedy", "--max-drops", "8",
                                            "--max-loss-ratio", "1.5", "--keep-first", "2"])
    assert (parsed.choose, parsed.max_drops, parsed.max_loss, parsed.max_loss_ratio, parsed.fraction, parsed.remove,
            parsed.keep_first) == ("greedy", 8, None, 1.5, None, None, 2)
    assert lib.prune_parser().parse_args([*PRUNE_ARGS, "--choose", "greedy", "--max-loss-ratio", "1"]).max_loss_ratio == 1
    assert lib.prune_parser().parse_args([*PRUNE_ARGS, "--remove", "3"]).fraction is None
    assert lib.prune_parser().parse_args([*PRUNE_ARGS, "--choose", "distance"]).fraction == lib.DEFAULT_FRACTION
    assert lib.prune_parser().parse_args([*PRUNE_ARGS, "--fraction", "0.4"]).fraction == 0.4


def test_greedy_candidates_spare_the_protected_and_the_dropped_layers() -> None:
    assert lib.greedy_candidates(8, range(8), 1, 1) == [1, 2, 3, 4, 5, 6]
    assert lib.greedy_candidates(8, [0, 1, 3, 4, 7], 2, 2) == [3, 4]
    assert lib.greedy_candidates(8, [0, 7], 1, 1) == []
    assert lib.greedy_candidates(8, range(8), 0, 8) == []


def test_greedy_picks_the_lowest_finite_loss_and_the_lowest_layer_on_a_tie() -> None:
    assert lib.greedy_pick({3: 2.0, 1: 2.5, 5: 1.9}) == 5
    assert lib.greedy_pick({4: 2.0, 2: 2.0, 6: 3.0}) == 2
    assert lib.greedy_pick({1: math.nan, 2: math.inf, 3: 9.0}) == 3
    assert lib.greedy_pick({1: math.nan, 2: -math.inf}) is None
    assert lib.greedy_pick({}) is None


def test_the_loss_threshold_is_the_lower_rule() -> None:
    assert lib.loss_threshold(None, None, 1.6) == (None, None)
    assert lib.loss_threshold(3.0, None, 1.6) == (3.0, "max_loss")
    assert lib.loss_threshold(None, 1.5, 2.0) == (3.0, "max_loss_ratio")
    assert lib.loss_threshold(2.5, 1.5, 2.0) == (2.5, "max_loss")
    assert lib.loss_threshold(3.5, 1.5, 2.0) == (3.0, "max_loss_ratio")
    assert lib.loss_threshold(3.0, 1.5, 2.0) == (3.0, "max_loss")  # a tie names --max-loss
    assert lib.threshold_problem(3.0, "max_loss", 1.6) is None and lib.threshold_problem(None, None, 1.6) is None
    assert "1.60000, is above the threshold 1.50000 (--max-loss)" in lib.threshold_problem(1.5, "max_loss", 1.6)
    assert "is nan" in lib.threshold_problem(None, None, math.nan)


def additive_loss(costs: dict[int, float], base: float = 1.0, calls: list[list[int]] | None = None) -> Any:
    """A hand-made scorer: the loss of ``keep`` is ``base`` plus the cost of every layer left out (a missing cost
    is 10), recording each ``keep`` it is asked for in ``calls``."""
    def score(keep: list[int]) -> float:
        if calls is not None:
            calls.append(list(keep))
        layers = max(costs) + 2
        return base + sum(costs.get(index, 10.0) for index in range(layers) if index not in keep)
    return score


def test_greedy_rounds_drop_the_cheapest_layer_each_round_until_max_drops() -> None:
    costs = {1: 0.5, 2: 0.1, 3: 0.3, 4: 0.2, 5: 0.9, 6: 0.05}  # 8 layers, 0 and 7 protected
    calls: list[list[int]] = []
    seen: list[tuple[int, dict[str, Any]]] = []
    result = lib.greedy_rounds(additive_loss(costs, calls=calls), 8, 1, 1, 3, None, None,
                               on_round=lambda record, stopped: seen.append((record["round"], stopped)))
    assert result["dropped"] == [6, 2, 4] and result["keep"] == [0, 1, 3, 5, 7]
    assert result["loss"] == pytest.approx(1.35)
    assert result["stopped"] == {"rule": "max_drops", "why": "3 layers dropped (--max-drops 3)"}
    assert [len(record["candidates"]) for record in result["rounds"]] == [6, 5, 4]  # no round 4 is scored
    assert len(calls) == 15 and [0, 1, 2, 3, 4, 5, 7] in calls[:6]
    first = result["rounds"][0]
    assert first["dropped"] == 6 and first["loss"] == 1.05
    assert {"layer": 5, "loss": 1.9} in first["candidates"]
    assert [round_ for round_, _ in seen] == [1, 2, 3] and all(stopped == {} for _, stopped in seen)


def test_greedy_rounds_stop_before_the_drop_that_passes_the_threshold() -> None:
    costs = {1: 0.5, 2: 0.1, 3: 0.3, 4: 0.2}  # 6 layers; cumulative losses 1.1, 1.3, 1.6, 2.1
    seen: list[dict[str, Any]] = []
    result = lib.greedy_rounds(additive_loss(costs), 6, 1, 1, None, 1.5, "max_loss_ratio",
                               on_round=lambda record, stopped: seen.append(stopped))
    assert result["dropped"] == [2, 4] and result["loss"] == pytest.approx(1.3)
    assert result["stopped"]["rule"] == "max_loss_ratio"
    assert "the best drop, layer 3, would give loss 1.60000, above 1.50000 (--max-loss-ratio)" in result["stopped"]["why"]
    assert result["rounds"][-1]["dropped"] is None and result["rounds"][-1]["loss"] is None
    assert seen[-1] == result["stopped"] and seen[0] == {}
    exact = lib.greedy_rounds(additive_loss(costs), 6, 1, 1, None, 1.6, "max_loss")
    assert exact["dropped"] == [2, 4, 3]  # a loss equal to the threshold is not above it


def test_greedy_drops_nothing_when_round_one_passes_the_threshold() -> None:
    result = lib.greedy_rounds(additive_loss({1: 0.5, 2: 0.4}), 4, 1, 1, 5, 1.2, "max_loss")
    assert result["dropped"] == [] and result["loss"] is None and result["keep"] == [0, 1, 2, 3]
    assert len(result["rounds"]) == 1 and result["stopped"]["rule"] == "max_loss"


def test_greedy_stops_when_every_removable_layer_is_dropped() -> None:
    result = lib.greedy_rounds(additive_loss({1: 0.1, 2: 0.2, 3: 0.3}), 5, 1, 1, 40, None, None)
    assert result["dropped"] == [1, 2, 3] and result["keep"] == [0, 4]
    assert result["stopped"]["rule"] == "no_candidates" and len(result["rounds"]) == 3
    none = lib.greedy_rounds(additive_loss({1: 0.1}), 3, 2, 1, 4, None, None)
    assert none["dropped"] == [] and none["rounds"] == [] and none["stopped"]["rule"] == "no_candidates"


def test_greedy_skips_non_finite_losses_and_stops_when_none_is_finite() -> None:
    def score(keep: list[int]) -> float:
        missing = set(range(5)) - set(keep)
        if missing == {2}:
            return math.nan
        return math.inf if 1 in missing or 3 in missing else 1.0 + 0.1 * len(missing)
    result = lib.greedy_rounds(score, 5, 1, 1, None, None, None)
    first = result["rounds"][0]
    assert first["dropped"] is None
    assert [item["loss"] for item in first["candidates"]] == [None, None, None]
    assert result["dropped"] == [] and result["stopped"]["rule"] == "no_finite_loss"
    json.dumps(result, allow_nan=False)  # prune.json stays valid JSON

    def partly(keep: list[int]) -> float:
        return math.nan if 2 not in keep else 1.0 + 0.1 * (5 - len(keep)) + (0.05 if 3 not in keep else 0.0)
    mixed = lib.greedy_rounds(partly, 5, 1, 1, 1, None, None)
    assert mixed["dropped"] == [1] and mixed["rounds"][0]["candidates"][1] == {"layer": 2, "loss": None}


def test_greedy_rounds_record_seconds_per_round() -> None:
    clock = iter([0.0, 2.5, 3.0, 4.0])
    result = lib.greedy_rounds(additive_loss({1: 0.1, 2: 0.2}), 4, 1, 1, 2, None, None, now=lambda: next(clock))
    assert [record["seconds"] for record in result["rounds"]] == [2.5, 1.0]


@pytest.fixture
def prune(monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    """The VM script imported from the shipped folder with a fake model: the loss is 1.5 plus the cost of every
    layer the ``skipping`` block leaves out (removed from ``sys.modules`` again afterwards)."""
    monkeypatch.syspath_prepend(str(FOLDER))
    import prune as module
    costs = {1: 0.4, 2: 0.05, 3: 0.3, 4: 0.1, 5: 0.6, 6: 0.2}

    @contextlib.contextmanager
    def skipping(model: Any, name: str, layers: Any, keep: list[int]) -> Iterator[None]:
        model.keep = keep
        yield
        model.keep = None

    def mean_loss(model: Any, samples: Any, where: str, precision: str) -> float:
        kept = range(len(model.layers)) if model.keep is None else model.keep
        return 1.5 + sum(costs[index] for index in range(len(model.layers)) if index not in kept)

    monkeypatch.setattr(module, "skipping", skipping)
    monkeypatch.setattr(module, "mean_loss", mean_loss)
    yield module
    for name in ("prune", "distill_lib"):
        sys.modules.pop(name, None)


def greedy_args(*extra: str) -> Any:
    return lib.prune_parser().parse_args([*PRUNE_ARGS, "--choose", "greedy", *extra])


def test_prune_greedy_logs_a_line_per_round_and_records_the_rounds(prune: Any,
                                                                  capsys: pytest.CaptureFixture[str]) -> None:
    model = types.SimpleNamespace(keep=None, layers=list(range(8)))
    keep, loss, report = prune.choose_greedy_layers(greedy_args("--max-loss-ratio", "1.2", "--max-drops", "5"), model,
                                                    "model.layers", model.layers, [[1, 2]], "cpu")
    assert keep == [0, 1, 3, 5, 6, 7] and loss == pytest.approx(1.65)
    removed, greedy = report["removed"], report["greedy"]
    assert removed == {"layers": [2, 4], "order": [2, 4], "runs": [[2, 2], [4, 4]], "count": 2, "how": "greedy"}
    assert (greedy["teacher_loss"], greedy["threshold"], greedy["threshold_rule"], greedy["removable"]) == (
        1.5, 1.8, "max_loss_ratio", 6)
    assert greedy["stopped"]["rule"] == "max_loss_ratio" and len(greedy["rounds"]) == 3
    assert greedy["rounds"][2]["dropped"] is None and report["scan_seconds"] >= 0
    out = capsys.readouterr().out
    assert "round  1: dropped layer  2, loss 1.5500 (1.033 x teacher); 6 candidates, lowest 2: 1.5500, 4: 1.6000" in out
    assert "round  3: stopped (max_loss_ratio): the best drop, layer 6, would give loss 1.85000, above 1.80000" in out
    json.dumps(report, allow_nan=False)


def test_prune_greedy_saves_nothing_when_no_layer_can_be_dropped(prune: Any) -> None:
    model = types.SimpleNamespace(keep=None, layers=list(range(8)))
    with pytest.raises(SystemExit, match="no layer dropped: the best drop, layer 2, would give loss 1.55000, above "
                                         "1.52000 .--max-loss.; no model saved .scan .* s.; give --max-loss 1.55000 or "
                                         "more to allow that drop$"):
        prune.choose_greedy_layers(greedy_args("--max-loss", "1.52"), model, "model.layers", model.layers, [[1]], "cpu")
    with pytest.raises(SystemExit, match="give --max-loss-ratio 1.0334 or more to allow that drop"):
        prune.choose_greedy_layers(greedy_args("--max-loss-ratio", "1.01"), model, "model.layers", model.layers, [[1]],
                                   "cpu")
    with pytest.raises(SystemExit, match="teacher's own loss on the scoring rows, 1.50000, is above the threshold "
                                         "1.40000 .--max-loss.: give a threshold above it; nothing dropped"):
        prune.choose_greedy_layers(greedy_args("--max-loss", "1.4"), model, "model.layers", model.layers, [[1]], "cpu")


def test_prune_greedy_beyond_the_removable_layers_stops_when_none_is_left(prune: Any,
                                                                         capsys: pytest.CaptureFixture[str]) -> None:
    model = types.SimpleNamespace(keep=None, layers=list(range(8)))
    keep, _, report = prune.choose_greedy_layers(greedy_args("--max-drops", "40", "--keep-first", "2"), model,
                                                 "model.layers", model.layers, [[1]], "cpu")
    assert keep == [0, 1, 7] and report["removed"]["runs"] == [[2, 6]]
    assert report["greedy"]["stopped"]["rule"] == "no_candidates"
    assert "stopped (no_candidates): no layer left outside the first 2 and the last 1" in capsys.readouterr().out


def test_removed_layers_are_listed_as_runs() -> None:
    assert lib.removed_runs([0, 1, 5, 7, 9], 10) == [(2, 4), (6, 6), (8, 8)]
    assert lib.removed_runs(list(range(10)), 10) == []
    assert lib.removed_runs([3, 9], 10) == [(0, 2), (4, 8)]


def test_evaluate_takes_several_models() -> None:
    parsed = lib.evaluate_parser().parse_args(["--model", "a", "--model", "b", "--data", "d", "--out", "r.json"])
    assert parsed.model == [Path("a"), Path("b")] and parsed.rows == 200


def test_held_out_rows_are_a_fixed_sample_spread_over_every_stretch() -> None:
    train, held = lib.split_rows(100_000)
    assert len(held) == 1000 and held == sorted(set(held)) and held == lib.held_out_rows(100_000)
    assert all(stretch * 100 <= row < (stretch + 1) * 100 for stretch, row in enumerate(held))
    assert held[:5] != [0, 100, 200, 300, 400] and held[-1] < 100_000  # a seeded position in each stretch
    assert len(lib.split_rows(500)[1]) == 50 and lib.split_rows(5)[1] == []  # too small: evaluate refuses it
    assert len(lib.held_out_rows(9_999)) == 999
    assert list(train) == [index for index in range(100_000) if index not in set(held)]
    assert len(train) == 99_000 and train[0] == 0 and train[-1] == list(train)[-1]
    assert [train[position] for position in (0, 150, 98_999)] == [list(train)[position] for position in (0, 150, 98_999)]
    with pytest.raises(IndexError):
        train[99_000]


def test_the_held_out_sample_does_not_depend_on_the_seeds_and_training_samples_avoid_it() -> None:
    train, held = lib.split_rows(100_000)
    picked = lib.sample_rows(train, 256, 0)
    assert picked == lib.sample_rows(train, 256, 0) == sorted(picked) and len(set(picked)) == 256
    assert not set(picked) & set(held) and picked != lib.sample_rows(train, 256, 1)
    assert lib.sample_rows(range(5), 10, 0) == [0, 1, 2, 3, 4]
    random_state = random.getstate()
    assert lib.held_out_rows(100_000) == held and random.getstate() == random_state


def test_scored_held_out_rows_are_spread_over_them() -> None:
    _, held = lib.split_rows(100_000)
    picked = lib.spread_rows(held, 200)
    assert len(picked) == 200 and picked[0] == held[0] and set(picked) <= set(held)
    assert picked[99] < 50_000 <= picked[100] and picked[-1] >= 99_000
    assert lib.spread_rows(held, 5000) == held and lib.spread_rows([], 3) == []


def test_row_quotas_share_max_rows_out_by_weight_and_respect_row_counts() -> None:
    assert lib.row_quotas([3, 1, 1], 10) == [6, 2, 2]
    assert lib.row_quotas([1, 1, 1], 10) == [4, 3, 3]  # the earlier file takes the extra row on a tie
    assert lib.row_quotas([100, 1, 1], 10, [2, None, None]) == [2, 4, 4]  # a full file's excess goes to the others
    assert lib.row_quotas([5, 5], 100, [30, 20]) == [30, 20]  # fewer rows than asked for
    assert lib.row_quotas([0, 2, 0], 7) == [0, 7, 0]
    sizes = [899_491, 5_342_845] + [230_000_000] * 6 + [38_520_379, 117_437_641, 47_169_730]
    quotas = lib.row_quotas(sizes, 20_000)
    assert sum(quotas) == 20_000 and all(quotas) and quotas[0] < quotas[1] < quotas[8] < quotas[2]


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
                             {"from": "gpt", "value": "Hello."}, {"from": "assistant", "value": "Bye."}]}
    assert lib.to_messages(row, SHAREGPT) == [
        {"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello."}, {"role": "assistant", "content": "Bye."}]
    with pytest.raises(lib.SkipRow, match="turn 0 .human. has no text .blank."):
        lib.to_messages({"conversations": [{"from": "human", "value": ""}]}, SHAREGPT)
    with pytest.raises(lib.SkipRow, match="empty"):
        lib.to_messages({"conversations": []}, SHAREGPT)


def test_messages_rows_become_chat_messages() -> None:
    row = {"messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"},
                        {"role": "assistant", "content": "Hello."}]}
    assert lib.to_messages(row, MESSAGES) == row["messages"]


@pytest.mark.parametrize("speaker", ["tool", "function_call", "observation", "ipython", "developer",
                                     "function_response"])
def test_a_row_with_an_unknown_speaker_is_skipped_naming_it(speaker: str) -> None:
    row = {"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "u"},
                        {"role": "assistant", "content": "call"}, {"role": speaker, "content": "result"},
                        {"role": "assistant", "content": "answer"}]}
    with pytest.raises(lib.SkipRow, match=f"turn 3 has the speaker '{speaker}', not one of assistant, "):
        lib.to_messages(row, MESSAGES)


def test_a_turn_without_text_skips_the_row() -> None:
    row = {"messages": [{"role": "user", "content": "u"}, {"role": "assistant", "content": None}]}
    with pytest.raises(lib.SkipRow, match="turn 1 .assistant. has no text .null."):
        lib.to_messages(row, MESSAGES)


def test_a_null_or_blank_text_row_is_skipped() -> None:
    with pytest.raises(lib.SkipRow, match="'text' is null"):
        lib.row_text({"text": None}, TEXT)
    with pytest.raises(lib.SkipRow, match="'text' is blank"):
        lib.row_text({"text": " \n"}, TEXT)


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
    ([{"chat": SMOLTALK[0]["messages"], "text": "a summary"}], lib.Layout("messages", "chat")),
    ([{"messages": [], "text": "t"}, {"messages": SMOLTALK[0]["messages"], "text": "u"}],
     lib.Layout("messages", "messages"))])
def test_the_layout_is_detected_from_the_columns_and_the_first_rows(sample: list[dict[str, Any]],
                                                                    layout: Any) -> None:
    assert lib.detect_layout(list(sample[0]), sample) == layout


def test_format_and_column_override_the_detection_and_are_checked() -> None:
    assert lib.detect_layout(["conversations", "source", "score"], FINETOME, "text", "source") == lib.Layout(
        "text", "source", detected=False)
    with pytest.raises(lib.LayoutError, match="no column named text holds a string; .* --column NAME"):
        lib.detect_layout(["conversations", "source", "score"], FINETOME, "text")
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
        "cannot tell the dataset's layout: no column holds a conversation (a list of {from, value} or {role, content}) "
        "and no string column is named text; its columns: id (int), prompt (a string), answer (a string), "
        "tags (a list of str); give it with --format sharegpt|messages|text and --column NAME")
    with pytest.raises(lib.LayoutError, match="no string column is named text"):  # a lone string column is not text
        lib.detect_layout(["id", "dialog"], [{"id": "a1", "dialog": [{"speaker": "a", "words": "b"}]}])
    with pytest.raises(lib.LayoutError, match=r"several columns \(chat, talk\) hold a conversation"):
        lib.detect_layout(["chat", "talk"], [{"chat": SMOLTALK[0]["messages"], "talk": SMOLTALK[0]["messages"]}])
    with pytest.raises(lib.LayoutError, match="no rows"):
        lib.detect_layout(["text"], [])


def test_turns_with_arrow_unified_keys_are_judged_by_the_keys_that_hold_values() -> None:
    unified = [{"role": "user", "content": "Hi", "from": None, "value": None},
               {"role": "assistant", "content": "Yes", "from": None, "value": None}]
    assert lib.value_layout(unified) == "messages"
    assert lib.to_messages({"messages": unified}, MESSAGES) == [{"role": "user", "content": "Hi"},
                                                                {"role": "assistant", "content": "Yes"}]
    other = [{"role": None, "content": None, "from": "human", "value": "Hi"}]
    assert lib.value_layout(other) == "sharegpt" and lib.describe_value([{"a": None, "b": 1}]) == "a list of {b}"
    with pytest.raises(lib.LayoutError, match="^row 600: 'messages' holds a list of .from, value., not the messages"):
        lib.row_content({"messages": other}, MESSAGES, 600)


def test_a_column_of_mixed_shapes_is_described_as_mixed() -> None:
    sample = [{"chat": SMOLTALK[0]["messages"]}, {"chat": "plain"}, {"chat": None}]
    assert lib.describe_columns(["chat"], sample) == "chat (mixed: a list of {role, content}, a string)"
    assert lib.describe_columns(["chat"], [{"chat": None}, {"chat": []}]) == "chat (empty)"
    with pytest.raises(lib.LayoutError, match=r"chat \(mixed: "):
        lib.detect_layout(["chat"], sample)


def test_both_flags_are_taken_as_given_when_the_sampled_values_are_empty() -> None:
    sample = [{"messages": None, "text": "t"}, {"messages": [], "text": "u"}]
    assert lib.detect_layout(["messages", "text"], sample, "messages", "messages") == lib.Layout(
        "messages", "messages", detected=False)
    with pytest.raises(lib.LayoutError, match="holds none of the layouts"):
        lib.detect_layout(["messages", "text"], sample, column="messages")


def test_a_shape_error_names_the_row() -> None:
    with pytest.raises(lib.LayoutError, match="^row 412: 'messages' holds a string, not the messages layout"):
        lib.row_content({"messages": "oops"}, MESSAGES, 412)
    assert lib.row_content({"text": "t"}, TEXT, 3) == "t"


def test_skips_count_keep_the_first_reason_and_stop_above_half() -> None:
    skips = lib.Skips("D, training rows")
    skips.kept()
    skips.skip("turn 3 has the speaker 'tool'", 7)
    skips.skip("fewer than 2 tokens", 9)
    skips.kept()
    assert skips.as_dict() == {"read": 4, "skipped": 2, "share": 0.5, "first_reason": "row 7: turn 3 has the speaker 'tool'"}
    assert skips.summary() == "D, training rows: 2 of 4 rows skipped (50.0 %); the first: row 7: turn 3 has the speaker 'tool'"
    skips.check()  # half is allowed
    skips.skip("the chat template refuses the row: TemplateError: roles must alternate", 11)
    with pytest.raises(SystemExit, match=r"3 of 5 rows skipped \(60.0 %\); the first: row 7: .*more than 50 % skipped"):
        skips.check()
    every = lib.Skips("E")
    every.skip("the chat template refuses the row: TemplateError: System role not supported", 0)
    with pytest.raises(SystemExit, match="TemplateError: System role not supported"):
        every.check()
    with pytest.raises(SystemExit, match="no rows to read"):
        lib.Skips("F").check()


def test_encode_counts_skips_and_short_rows() -> None:
    class Tokenizer:
        def __call__(self, text: str, **kwargs: Any) -> dict[str, Any]:
            return {"input_ids": list(range(len(text.split())))}

    rows = [{"text": "one two"}, {"text": "one"}, {"text": ""}, {"text": "a b c"}]
    skips = lib.Skips("D")
    found = [(index, tokens["input_ids"]) for index, tokens, _, _ in
             lib.encode(Tokenizer(), rows, range(4), TEXT, 8, {}, skips)]
    assert found == [(0, [0, 1]), (3, [0, 1, 2])]
    assert skips.as_dict() == {"read": 4, "skipped": 2, "share": 0.5, "first_reason": "row 1: fewer than 2 tokens"}
    with pytest.raises(lib.LayoutError, match="^row 1: "):
        list(lib.encode(Tokenizer(), [{"text": "a b"}, {"text": 5}], range(2), TEXT, 8, {}, lib.Skips("D")))


def test_the_batch_tokenizer_names_the_row_of_a_shape_error_and_returns_skip_reasons() -> None:
    class Tokenizer:
        def __call__(self, text: str, **kwargs: Any) -> dict[str, Any]:
            return {"input_ids": list(range(len(text.split())))}

    found = lib._tokenize_batch({"text": ["a b", None, "a"]}, [0, 1, 2], Tokenizer(), TEXT, 8, {}, 100)
    assert found == {"input_ids": [[0, 1], [], [0]], "length": [2, 0, 1],
                     "skip": ["", "the row's 'text' is null", "fewer than 2 tokens"]}
    with pytest.raises(lib.LayoutError, match="^row 105: 'text' holds int"):
        lib._tokenize_batch({"text": ["a b", 3]}, [4, 5], Tokenizer(), TEXT, 8, {}, 100)


DATASET = {"rows": 100000, "files": 2, "bytes": 5000, "signature": "0123456789abcdef",
           "held_out": {"scheme": lib.HELD_OUT_SCHEME, "count": 1000}}


def test_the_dataset_record_names_the_files_and_the_held_out_scheme(tmp_path: Path) -> None:
    (tmp_path / "a.parquet").write_bytes(b"x" * 10)
    (tmp_path / ".cache").mkdir()
    (tmp_path / ".cache" / "lock").write_text("", encoding="utf-8")
    first = lib.dataset_record(tmp_path, 40)
    assert first == {**first, "rows": 40, "files": 1, "bytes": 10,
                     "held_out": {"scheme": lib.HELD_OUT_SCHEME, "count": 4}} and len(first["signature"]) == 16
    assert lib.dataset_change(first, lib.dataset_record(tmp_path, 40)) is None
    (tmp_path / "b.parquet").write_bytes(b"y" * 30)
    change = lib.dataset_change(first, lib.dataset_record(tmp_path, 120))
    assert change.startswith("the dataset is not the one that run read: 40 rows from 1 files in the folder of 10 "
                             "bytes ")
    assert "4 held out then, 120 rows from 2 files in the folder of 40 bytes" in change and "12 held out now" in change
    assert change.endswith("on the dataset as it is") and lib.HELD_OUT_SCHEME not in change
    other = {**first, "held_out": {"scheme": "the last rows", "count": 4}}
    assert "4 held out (the last rows) then" in lib.dataset_change(other, first)


def test_the_dataset_record_of_the_data_files_read_leaves_other_files_out(tmp_path: Path) -> None:
    (tmp_path / "data").mkdir()
    train, test = tmp_path / "data" / "train-0.parquet", tmp_path / "data" / "test-0.parquet"
    train.write_bytes(b"x" * 10)
    test.write_bytes(b"y" * 7)
    (tmp_path / "README.md").write_text("one", encoding="utf-8")
    read = lib.dataset_record(tmp_path, 40, [train])
    assert (read["files"], read["bytes"], read["scope"]) == (1, 10, "data files read")
    (tmp_path / "README.md").write_text("a new card", encoding="utf-8")
    test.write_bytes(b"z" * 9)
    assert lib.dataset_change(read, lib.dataset_record(tmp_path, 40, [train])) is None
    assert lib.dataset_record(tmp_path, 40)["scope"] == "files in the folder"
    assert lib.dataset_record(tmp_path, 40)["files"] == 3


def test_plan_quotas_by_row_counts_by_sizes_or_one_file() -> None:
    assert lib.plan_quotas(1, [None], [5], 300) == ([300], "from the start of its one file")
    assert lib.plan_quotas(2, [30, 10], [1, 1], 20) == ([15, 5], "from the start of each of 2 files, by their row counts")
    assert lib.plan_quotas(2, [30, None], [300, 100], 20) == ([15, 5], "from the start of each of 2 files, by their sizes")
    with pytest.raises(ValueError, match="the split streams as 3 shards but has 2 data files"):
        lib.plan_quotas(3, [None, None], [1, 1], 20)


def fake_read(shards: list[list[str]]) -> Any:
    calls: list[tuple[int, int, int]] = []

    def read(shard: int, skip: int, count: int) -> list[str]:
        calls.append((shard, skip, count))
        return shards[shard][skip:skip + count]

    read.calls = calls  # type: ignore[attr-defined]
    return read


def test_read_quotas_passes_a_short_file_on_and_continues_the_first_files() -> None:
    short = [f"a{index}" for index in range(15)]  # few long rows in a file as large as the other
    many = [f"b{index}" for index in range(2000)]
    quotas = lib.row_quotas([1, 1], 1500)
    assert quotas == [750, 750]
    read = fake_read([short, many])
    rows = list(lib.read_quotas(quotas, read))
    assert len(rows) == 1500 and rows[:15] == short and rows[15:] == many[:1485]
    assert read.calls == [(0, 0, 750), (1, 0, 1485)]
    read = fake_read([many, short])
    rows = list(lib.read_quotas(quotas, read))
    assert len(rows) == 1500 and rows == many[:750] + short + many[750:1485]
    assert read.calls == [(0, 0, 750), (1, 0, 750), (0, 750, 735)]
    assert list(lib.read_quotas(quotas, fake_read([short, many[:20]]))) == short + many[:20]
    assert list(lib.read_quotas(quotas, fake_read([short, many]))) == list(lib.read_quotas(quotas, fake_read([short, many])))
    assert list(lib.read_quotas([0, 3], fake_read([short, many]))) == many[:3]


def test_the_max_rows_line_says_what_was_read() -> None:
    assert lib.max_rows_line(1500, 1500, [750, 750], "from the start of each of 2 files, by their sizes") == (
        "--max-rows 1500: 1,500 rows read from the start of each of 2 files, by their sizes (shares of 750 to 750)")
    assert lib.max_rows_line(5000, 2015, [2500, 2500], "by sizes").endswith(
        "; the dataset holds only 2,015 rows, all read")
    assert lib.max_rows_line(10, 10, [10], "from the start of its one file") == (
        "--max-rows 10: 10 rows read from the start of its one file")


def test_a_model_from_a_run_on_other_rows_is_refused(tmp_path: Path) -> None:
    prune = {"data": "/content/data/D", "layout": {"format": "text", "column": "text", "detected": True},
             "max_rows": 100000, "dataset": DATASET}
    assert lib.run_conflicts(prune, Path("/content/data/D/"), TEXT, 100000) == []
    assert lib.run_conflicts(prune, Path("/content/data/E"), MESSAGES, None) == [
        "--data /content/data/D (now /content/data/E)",
        "--format text --column text (now messages/messages)",
        "--max-rows 100000 (now left out)"]
    train = {"args": {"data": "/content/data/D", "max_rows": None}, "layout": prune["layout"], "dataset": DATASET}
    assert lib.run_conflicts(train, Path("/content/data/D"), TEXT, 100000) == ["--max-rows left out (now 100000)"]
    assert lib.check_run(tmp_path, Path("/content/data/D"), TEXT, None, DATASET) is None
    (tmp_path / "prune.json").write_text(json.dumps(prune), encoding="utf-8")
    assert lib.check_run(tmp_path, Path("/content/data/D"), TEXT, 100000, DATASET) == tmp_path / "prune.json"
    grown = {**DATASET, "rows": 460341, "files": 5, "signature": "fedcba9876543210"}
    with pytest.raises(SystemExit, match=r"prune.json: the dataset is not the one that run read: 100,000 rows from "
                                         r"2 data files read .* then, 460,341 rows from 5 data files read"):
        lib.check_run(tmp_path, Path("/content/data/D"), TEXT, 100000, grown)
    (tmp_path / "train.json").write_text(json.dumps(train), encoding="utf-8")
    with pytest.raises(SystemExit, match=r"train.json comes from a run on other rows: pass --max-rows left out "
                                         r"\(now 100000\)\. The held-out rows are drawn from the rows read"):
        lib.check_run(tmp_path, Path("/content/data/D"), TEXT, 100000, DATASET)


def test_a_model_from_a_run_that_held_out_the_last_rows_is_refused(tmp_path: Path) -> None:
    old = {"data": "/content/data/D", "layout": {"format": "text", "column": "text", "detected": True},
           "max_rows": None, "keep": [0, 1]}
    (tmp_path / "prune.json").write_text(json.dumps(old), encoding="utf-8")
    with pytest.raises(SystemExit, match=r"prune.json records no dataset \(rows read, files, held-out rows\), so the "
                                         r"rows it was trained or measured on cannot be told apart from the held-out "
                                         r"rows: prune the teacher again with these scripts \(and train the new "
                                         r"student\)$"):
        lib.check_run(tmp_path, Path("/content/data/D"), TEXT, None, DATASET)


def test_load_errors_suggest_the_row_limit_and_data_files_only() -> None:
    config = "ValueError: Config name is missing. Please pick one among the available configs: ['a', 'b']"
    assert "download only the data files you want" in lib.load_hint(config, 10, 0)
    assert lib.load_hint(config, 10, 0).endswith("or give --data the folder of one config inside it")
    assert lib.load_hint("FileNotFoundError: x", None, 5 << 30) == (
        "; the folder holds 5.0 GiB: --max-rows N reads only the first N rows")
    assert lib.load_hint("FileNotFoundError: x", 1000, 5 << 30) == ""


def test_the_folder_signature_changes_with_a_file(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("one\n", encoding="utf-8")
    first = lib.folder_signature(tmp_path)
    (tmp_path / "a.txt").write_text("one\ntwo\n", encoding="utf-8")
    assert lib.folder_signature(tmp_path) != first and first.startswith("a.txt:4:")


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
        scripts.check_args(distill.FOLDER, "train", [*TRAIN_ARGS, *bad], "help")


def test_train_needs_a_budget() -> None:
    no_budget = [word for word in TRAIN_ARGS if word not in ("--minutes", "60")]
    with pytest.raises(SchuColabError, match="give the training budget: --minutes M, --steps N or both") as error:
        scripts.check_args(distill.FOLDER, "train", no_budget, distill.help_command("vm1", "train"))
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
    def record(*extra: str) -> dict[str, Any]:
        return vars(lib.train_parser().parse_args([*TRAIN_ARGS, *extra])) | {"dataset": DATASET}

    saved = record()
    assert lib.resume_conflicts(saved, record("--minutes", "90", "--resume")) == []
    assert lib.resume_conflicts(saved, record("--seed", "3", "--batch-tokens", "2048")) == [
        "--batch-tokens 4096 (now 2048)", "--seed 0 (now 3)"]
    assert lib.resume_conflicts(saved, record("--precision", "fp16")) == ["--precision 'bf16' (now 'fp16')"]
    layout = record("--format", "text", "--column", "body", "--max-rows", "9000")
    assert lib.resume_conflicts(saved, layout) == ["--format None (now 'text')", "--column None (now 'body')",
                                                   "--max-rows None (now 9000)"]
    older = {key: value for key, value in saved.items() if key not in ("format", "column", "max_rows")}
    assert lib.resume_conflicts(older, saved) == []  # a checkpoint written before these arguments existed
    detected = saved | {"format": "messages", "column": "messages"}  # train records the resolved layout
    given = record("--format", "messages") | {"column": "messages"}
    assert lib.resume_conflicts(detected, given) == []
    changed = lib.resume_conflicts(saved, saved | {"dataset": {**DATASET, "rows": 5}})
    assert len(changed) == 1 and changed[0].startswith("the dataset is not the one that run read")


def test_resume_refuses_a_checkpoint_from_a_run_that_held_out_the_last_rows() -> None:
    now = vars(lib.train_parser().parse_args(TRAIN_ARGS)) | {"dataset": DATASET}
    old = {key: value for key, value in now.items() if key != "dataset"}
    assert lib.resume_conflicts(old, now) == [
        "the checkpoint records no dataset (rows read, files, held-out rows), so the rows it was trained on cannot be "
        "told apart from the held-out rows: start again without --resume, with another --out"]


def test_no_drop_advice_says_what_to_change() -> None:
    assert lib.no_drop_advice({"rule": "max_loss", "loss": 1.550001}, 1.5, "fp32") == (
        "give --max-loss 1.55001 or more to allow that drop")
    assert lib.no_drop_advice({"rule": "max_loss_ratio", "loss": 1.65}, 1.5, "fp32").startswith(
        "give --max-loss-ratio 1.1000 or more")
    assert "lower --keep-first or --keep-last" in lib.no_drop_advice({"rule": "no_candidates"}, 1.5, "fp32")
    assert lib.no_drop_advice({"rule": "no_finite_loss"}, 1.5, "bf16") == "try --precision fp32 (now bf16)"
    assert "not finite in fp32 either" in lib.no_drop_advice({"rule": "no_finite_loss"}, 1.5, "fp32")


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


def test_hidden_states_after_greedy_drops_with_several_gaps() -> None:
    # 30 layers; dropped: 5 alone, 12 and 13 adjacent, 17, 28 next to the protected last layer, 1 next to the
    # protected first layer.
    keep = [index for index in range(30) if index not in {1, 5, 12, 13, 17, 28}]
    assert lib.hidden_pairs(keep, 30) == [(1, 2), (4, 6), (10, 14), (13, 18), (23, 29), (24, 30)]
    assert lib.hidden_pairs(keep, 30, "final") == [(24, 30)]
    every = lib.hidden_pairs(keep, 30, "all")
    assert every == [(j, keep[j]) for j in range(1, 24)] + [(24, 30)]
    # Every odd layer but the protected last dropped: a boundary at every student layer but the last.
    sparse = [0, *range(2, 29, 2), 29]
    assert lib.hidden_pairs(sparse, 30) == [pair for pair in lib.hidden_pairs(sparse, 30, "all") if pair != (15, 29)]
    assert lib.hidden_pairs(sparse, 30)[:2] == [(1, 2), (2, 4)] and lib.hidden_pairs(sparse, 30)[-1] == (16, 30)
    # A greedy result maps the same way (the pairs depend only on keep).
    result = lib.greedy_rounds(additive_loss({1: 0.01, 2: 0.5, 3: 0.02, 4: 0.5, 5: 0.03, 6: 0.5}), 8, 0, 1, 3,
                               None, None)
    assert result["keep"] == [0, 2, 4, 6, 7]
    assert lib.hidden_pairs(result["keep"], 8) == [(1, 2), (2, 4), (3, 6), (5, 8)]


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


DATASET_RECIPE_FILES = sorted((ROOT / "recipes").glob("dataset-*.yaml"), key=lambda path: path.name)


def test_there_are_dataset_recipes() -> None:
    assert DATASET_RECIPE_FILES


@pytest.mark.parametrize("path", DATASET_RECIPE_FILES, ids=lambda path: path.name)
def test_a_dataset_recipe_downloads_only_dataset_items_into_content_data(path: Path) -> None:
    recipe = load_recipe(path)
    assert recipe.description
    assert recipe.hf and not (recipe.apt or recipe.pip or recipe.git or recipe.url or recipe.run)
    for item in recipe.hf:
        assert item.type == "dataset"
        assert item.dest is not None and item.dest.startswith("/content/data/")
        assert item.file is None or not item.file.endswith("README.md")
    if recipe.hf[0].repo == "HuggingFaceTB/smoltalk2":
        assert all(item.file is not None and item.file.startswith("SFT/smoltalk_smollm3_") and "_no_think" in item.file
                   for item in recipe.hf)


@pytest.mark.parametrize("path", DATASET_RECIPE_FILES, ids=lambda path: path.name)
def test_a_dataset_recipe_comment_gives_the_data_folder_setup_links(path: Path) -> None:
    recipe = load_recipe(path)
    given = re.findall(r"--data (/content/data/[^\s`]+)", path.read_text(encoding="utf-8"))
    assert given
    file_folders = {hf_check(item).rsplit("/", 1)[0] for item in recipe.hf if item.file is not None}
    repo_links = [hf_check(item) for item in recipe.hf if item.file is None]
    for data in given:
        assert data in file_folders or any(data == link or data.startswith(link + "/") for link in repo_links)


# -- the command ------------------------------------------------------------------------------------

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
    assert "usage: prune.py" in capsys.readouterr().out and "--choose {loss,distance,greedy}" in scripts.script_help(distill.FOLDER, "prune")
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
    assert "usage: train.py" in capsys.readouterr().out and set(fake_vm) == {"parses", "sync", "synced", "start"}


def test_answers_continue_the_raw_prompt_when_the_tokenizer_has_no_chat_template(
        monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(FOLDER))
    import evaluate

    class Tokenizer:
        chat_template: str | None = None

        def __call__(self, text: str, **kwargs: Any) -> dict[str, Any]:
            return {"input_ids": [1, len(text), int(kwargs.get("add_special_tokens", True))]}

        def apply_chat_template(self, messages: list[dict[str, str]], **kwargs: Any) -> str:
            return f"<u>{messages[0]['content']}</u><a>"

    base = Tokenizer()
    assert evaluate.prompt_ids(base, "Hi", {}) == [1, 2, 1]
    chat = Tokenizer()
    chat.chat_template = "{{ messages }}"
    assert evaluate.prompt_ids(chat, "Hi", {}) == [1, len("<u>Hi</u><a>"), 0]


def test_distill_starts_benchmark_with_its_arguments(fake_vm: dict[str, Any],
                                                     capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["distill", "vm1", "benchmark", "--id", "b1", "--json", "--", *BENCHMARK_ARGS]) == 0
    document = json.loads(capsys.readouterr().out)
    assert document["ok"] and document["id"] == "b1" and document["out"] == "/content/b.json"
    assert fake_vm["start"][0] == ["python3", "-u", f"{benchmark.REMOTE_DIR}/benchmark.py", *BENCHMARK_ARGS]
    assert fake_vm["sync"][:2] == (str(benchmark.FOLDER.local()), "/content/.schu-colab/benchmark")
    assert cli.main(["distill", "vm1", "benchmark", "--json", "--", "--model", "m", "--tasks", "a b", "--out", "x"]) == 2
    assert "'a b' is not a task or group name" in json.loads(capsys.readouterr().out)["error"]
    assert cli.main(["distill", "vm1", "benchmark", "--", "--help"]) == 0
    assert "usage: benchmark.py" in capsys.readouterr().out
