"""``schu-colab benchmark`` and its script ``benchmark.py``: the command, the arguments, the task groups, the
gated-dataset and model-repo checks with an injected fetcher, the report logic on hand-made lm-eval results and
sample records, and the script's main with fake lm_eval, torch and transformers modules (remote code, the batch size
halved after an out-of-memory error). No torch, no lm_eval, no network."""

from __future__ import annotations

import json
import math
import os
import sys
import urllib.error
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from schu_colab import benchmark as command
from schu_colab import cli, scripts
from schu_colab.errors import SchuColabError

FOLDER = command.FOLDER.local()
lib = scripts.library(command.FOLDER)
ARGS = ["--model", "/content/models/T", "--model", "/content/students/S", "--tasks", "quick", "--out", "/content/b.json"]


def test_benchmark_arguments_and_defaults() -> None:
    parsed = lib.benchmark_parser().parse_args(ARGS)
    assert parsed.model == ["/content/models/T", "/content/students/S"] and parsed.tasks == ["quick"]
    assert (parsed.num_fewshot, parsed.limit, parsed.precision, parsed.batch_size, parsed.max_batch_size,
            parsed.trust_remote_code) == (None, None, "fp32", 32, 64, False)
    assert lib.benchmark_parser().parse_args(ARGS).pct_limit is None
    assert lib.benchmark_parser().parse_args([*ARGS, "--trust-remote-code"]).trust_remote_code
    assert lib.benchmark_parser().parse_args([*ARGS, "--batch-size", "auto"]).batch_size == "auto"
    assert lib.benchmark_parser().parse_args([*ARGS, "--batch-size", "8"]).batch_size == 8
    parsed = lib.benchmark_parser().parse_args([*ARGS[:-4], "--tasks", "quick, mmlu,gsm8k", "--out", "b.json",
                                                "--num-fewshot", "0", "--limit", "50"])
    assert parsed.tasks == ["quick", "mmlu", "gsm8k"] and (parsed.num_fewshot, parsed.limit) == (0, 50)
    for bad in (["--tasks", "quick,,mmlu"], ["--tasks", "bad name"], ["--limit", "0"], ["--num-fewshot", "-1"],
                ["--precision", "int8"], ["--batch-size", "0"], ["--batch-size", "big"]):
        with pytest.raises(SystemExit):
            lib.benchmark_parser().parse_args([*ARGS, *bad])
    with pytest.raises(SystemExit):
        lib.benchmark_parser().parse_args(["--model", "m", "--out", "b.json"])


def test_pct_limit_takes_a_percent_above_0_up_to_100_and_not_with_limit(capsys: pytest.CaptureFixture[str]) -> None:
    for given, value in (("12.5", 12.5), ("100", 100.0), ("0.01", 0.01), ("50", 50.0)):
        assert lib.benchmark_parser().parse_args([*ARGS, "--pct-limit", given]).pct_limit == value
    for bad in ("0", "-5", "100.5", "abc", "nan", "inf", "1e-323"):
        with pytest.raises(SystemExit):
            lib.benchmark_parser().parse_args([*ARGS, "--pct-limit", bad])
    capsys.readouterr()
    with pytest.raises(SystemExit):
        lib.benchmark_parser().parse_args([*ARGS, "--pct-limit", "1e-323"])
    assert "argument --pct-limit: 1e-323 is too small: lm-eval would score no document" in capsys.readouterr().err
    assert lib.lm_eval_limit(None, lib.benchmark_parser().parse_args([*ARGS, "--pct-limit", "1e-300"]).pct_limit) > 0
    with pytest.raises(SystemExit):
        lib.benchmark_parser().parse_args([*ARGS, "--limit", "5", "--pct-limit", "10"])
    assert "argument --pct-limit: not allowed with argument --limit" in capsys.readouterr().err


def test_pct_limit_is_a_fraction_for_lm_eval_and_100_is_every_document() -> None:
    assert lib.lm_eval_limit(None, 12.5) == pytest.approx(0.125) and lib.lm_eval_limit(None, 99.9) < 1
    assert lib.lm_eval_limit(None, 100.0) is None and lib.lm_eval_limit(None, None) is None
    assert lib.lm_eval_limit(50, None) == 50
    assert lib.limit_notice(None, 12.3456789) == "--pct-limit 12.3456789: a quick check, not the full test sets"
    assert lib.limit_notice(None, 7.0).startswith("--pct-limit 7: ")
    assert lib.limit_notice(None, 12.5) == "--pct-limit 12.5: a quick check, not the full test sets"
    assert lib.limit_notice(50, None) == "--limit 50: a quick check, not the full test sets"
    assert lib.limit_notice(None, 100.0) == "" and lib.limit_notice(None, None) == ""


def test_pct_limit_gives_lm_eval_the_true_round_up_of_the_documents() -> None:
    # lm-eval's own arithmetic (evaluator_utils.get_sample_size): ceil(documents * limit) for a limit below 1.0
    assert math.ceil(100 * lib.lm_eval_limit(None, 7.0)) == 7 and 100 * (7 / 100) > 7
    assert math.ceil(100 * lib.lm_eval_limit(None, 7.5)) == 8 and math.ceil(3 * lib.lm_eval_limit(None, 0.01)) == 1
    for tenths in range(1, 1000, 7):
        fraction = lib.lm_eval_limit(None, tenths / 10)
        for documents in (*range(1, 600), 1000, 5000, 20000):
            assert math.ceil(documents * fraction) == -(-documents * tenths // 1000), (tenths, documents)


def test_the_help_lists_the_groups_and_calls_limit_a_quick_check() -> None:
    text = " ".join(lib.benchmark_parser().format_help().split())
    assert "quick: boolq, piqa, truthfulqa_mc2, arc_easy, winogrande, hellaswag, openbookqa, arc_challenge, " \
           "lambada_openai (0-shot)" in text and "long: mmlu, gsm8k (5-shot)" in text
    assert "a quick check only" in text and "--preset lm-eval" in text and "gated" in text
    assert "first P percent of each task's documents" in text and "100 scores every document" in text
    assert "default fp32" in text and "depends on which documents share a batch" in text
    assert "depend on the batch composition" in text
    assert "the reference" not in text and "a Hugging Face model repo id such as HuggingFaceTB/SmolLM2-135M" in text
    assert "every model after the first is compared with the first" in text and "at half the batch size" in text
    assert "--trust-remote-code" in text and "that code runs on the VM" in text


def test_groups_expand_to_their_tasks_with_their_shots() -> None:
    chosen = lib.expand_tasks(["quick", "long"])
    assert [task.name for task in chosen] == [*lib.TASK_GROUPS["quick"].tasks, "mmlu", "gsm8k"]
    assert {task.shots for task in chosen[:9]} == {0} and {task.shots for task in chosen[9:]} == {5}
    assert chosen[0] == lib.ChosenTask("boolq", "quick", "quick", 0)


def test_a_mix_of_groups_and_task_names_keeps_the_first_mention_and_any_task() -> None:
    chosen = lib.expand_tasks(["hellaswag", "quick", "sciq"])
    assert chosen[0] == lib.ChosenTask("hellaswag", "hellaswag", None, None)
    assert [task.name for task in chosen].count("hellaswag") == 1 and chosen[-1].name == "sciq"
    assert len(chosen) == 10


def test_num_fewshot_overrides_every_task() -> None:
    assert {task.shots for task in lib.expand_tasks(["quick", "long", "sciq"], num_fewshot=3)} == {3}


def test_unknown_names_are_reported_with_close_ones() -> None:
    known = ["hellaswag", "hellaswag_vi", "mmlu", "gsm8k"]
    assert lib.unknown_tasks(["hellaswg", "mmlu", "zzz"], known) == [
        "'hellaswg' is not an lm-eval task, group or tag (close: hellaswag, hellaswag_vi)",
        "'zzz' is not an lm-eval task, group or tag"]


INDEX = {
    "mmlu": lib.TaskEntry("group", {"group": "mmlu", "task": ["mmlu_stem", "mmlu_other"]}),
    "mmlu_stem": lib.TaskEntry("group", {"group": "mmlu_stem", "task": ["mmlu_stem_tasks"]}),
    "mmlu_stem_tasks": lib.TaskEntry("tag", None),
    "mmlu_algebra": lib.TaskEntry("task", {"task": "mmlu_algebra", "dataset_path": "cais/mmlu"},
                                  frozenset({"mmlu_stem_tasks"})),
    "mmlu_physics": lib.TaskEntry("task", {"task": "mmlu_physics", "dataset_path": "cais/mmlu"},
                                  frozenset({"mmlu_stem_tasks"})),
    "mmlu_other": lib.TaskEntry("group", {"group": "mmlu_other",
                                          "task": [{"task": "mmlu_inline", "dataset_path": "cais/mmlu"}]}),
    "boolq": lib.TaskEntry("task", {"task": "boolq", "dataset_path": "aps/super_glue"}),
    "gpqa_main_zeroshot": lib.TaskEntry("task", {"task": "gpqa_main_zeroshot", "dataset_path": "Idavidrein/gpqa"}),
    "local": lib.TaskEntry("py_task", {"task": "local", "dataset_path": "json"}),
}


def test_a_group_stands_for_its_nested_tasks_tags_and_inline_configs() -> None:
    assert [name for name, _ in lib.leaf_tasks("mmlu", INDEX)] == ["mmlu_algebra", "mmlu_physics", "mmlu_inline"]
    assert lib.leaf_tasks("boolq", INDEX) == [("boolq", INDEX["boolq"].config)]
    assert [name for name, _ in lib.leaf_tasks("local", INDEX)] == ["local"]
    with pytest.raises(KeyError):
        lib.leaf_tasks("nope", INDEX)


def test_the_dataset_repo_of_a_config() -> None:
    assert lib.dataset_repo({"dataset_path": "cais/mmlu"}) == "cais/mmlu"
    assert lib.dataset_repo({"dataset_path": "gsm8k"}) == "gsm8k"
    for config in ({}, {"dataset_path": "json"}, {"dataset_path": "/data/x"}, {"dataset_path": None}):
        assert lib.dataset_repo(config) is None


def hub(answers: dict[str, Any]) -> tuple[Any, list[str]]:
    """A fake Hub API: the JSON or exception for each repo, and the URLs asked."""
    asked: list[str] = []

    def fetch(url: str) -> Any:
        asked.append(url)
        found = answers[url.removeprefix(lib.hub_lib.HF_DATASET_API).removeprefix(lib.hub_lib.HF_MODEL_API)]
        if isinstance(found, Exception):
            raise found
        return found

    return fetch, asked


def http_error(code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("https://huggingface.co/api/x", code, "Unauthorized", {}, None)  # type: ignore[arg-type]


def test_gated_private_missing_and_unknown_datasets_are_refused_and_each_repo_is_asked_once() -> None:
    fetch, asked = hub({"cais/mmlu": {"gated": False, "private": False}, "Idavidrein/gpqa": {"gated": "auto"},
                        "me/private": {"gated": False, "private": True}, "gone/repo": http_error(401)})
    problems = lib.gated_problems({"a": "cais/mmlu", "b": "cais/mmlu", "gpqa_main_zeroshot": "Idavidrein/gpqa",
                                   "p": "me/private", "g": "gone/repo", "n": None}, fetch)
    assert problems == {
        "gpqa_main_zeroshot": "the dataset Idavidrein/gpqa is gated (auto)",
        "p": "the dataset me/private is private",
        "g": "the dataset gone/repo cannot be read without a token or is missing (HTTP 401)",
        "n": "its lm-eval config names no Hub dataset repo, so it cannot be checked for gating"}
    assert asked.count(lib.hub_lib.HF_DATASET_API + "cais/mmlu") == 1 and len(asked) == 4


@pytest.mark.parametrize("error", [OSError("Network is unreachable"), TimeoutError("timed out"),
                                   urllib.error.URLError("Name or service not known"), ValueError("not JSON")])
def test_an_unreachable_hub_api_stops_and_is_never_read_as_public(error: Exception) -> None:
    fetch, _ = hub({"cais/mmlu": error, SMOL: error})
    with pytest.raises(lib.hub_lib.HubUnreachable, match="the Hub API could not be reached .*; check the VM's network and "
                                                 "run the same command again"):
        lib.gated_problems({"a": "cais/mmlu"}, fetch)
    with pytest.raises(lib.hub_lib.HubUnreachable):
        lib.check_model_repos([lib.ModelSource(SMOL, "hub")], fetch)


@pytest.mark.parametrize("code", [429, 503])
def test_a_busy_hub_api_is_unreachable_not_a_refusal(code: int) -> None:
    fetch, _ = hub({"cais/mmlu": http_error(code), SMOL: http_error(code)})
    with pytest.raises(lib.hub_lib.HubUnreachable, match=f"HTTP {code}"):
        lib.gated_problems({"a": "cais/mmlu"}, fetch)
    with pytest.raises(lib.hub_lib.HubUnreachable, match=f"HTTP {code}"):
        lib.check_model_repos([lib.ModelSource(SMOL, "hub")], fetch)


def test_python_class_and_file_builder_tasks_cannot_be_checked() -> None:
    assert lib.uncheckable({"task": "squadv2", "class": "lm_eval.tasks.squadv2.task.SQuAD2"}).startswith(
        "a Python-class task")
    assert "names no Hub dataset repo" in lib.uncheckable({"task": "w", "dataset_path": "json"})
    assert lib.uncheckable({"task": "boolq", "dataset_path": "aps/super_glue"}) is None


def test_no_token_removes_the_token_and_offline_variables() -> None:
    environ = {"HF_TOKEN": "x", "HUGGING_FACE_HUB_TOKEN": "y", "HF_HUB_OFFLINE": "1", "PATH": "/bin"}
    lib.hub_lib.no_token(environ)
    assert environ == {"PATH": "/bin", "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1", "HF_TOKEN_PATH": lib.hub_lib.NO_TOKEN_FILE,
                       "HF_STORED_TOKENS_PATH": lib.hub_lib.NO_TOKEN_FILE}
    assert not Path(lib.hub_lib.NO_TOKEN_FILE).exists()


def test_the_headline_metric_and_its_stderr() -> None:
    assert lib.headline_metric({"alias": "h", "acc,none": 0.3, "acc_stderr,none": 0.01, "acc_norm,none": 0.4,
                                "acc_norm_stderr,none": 0.01}) == "acc_norm,none"
    assert lib.headline_metric({"exact_match,flexible-extract": 0.02, "exact_match,strict-match": 0.01,
                                "exact_match_stderr,strict-match": 0.003}) == "exact_match,strict-match"
    assert lib.headline_metric({"perplexity,none": 20.0, "acc,none": 0.3}) == "acc,none"
    assert lib.headline_metric({"word_perplexity,none": 30.0, "alias": "w"}) == "word_perplexity,none"
    assert lib.headline_metric({"alias": "x"}) is None
    assert lib.stderr_key("exact_match,strict-match") == "exact_match_stderr,strict-match"
    assert lib.score_of({"acc,none": 0.5, "acc_stderr,none": "N/A"}, "acc,none") == {"score": 0.5, "stderr": None}


MEAN_ACC = [{"metric": "acc", "aggregation": "mean", "higher_is_better": True}]


def mc(task: str, targets: list[int], correct: list[int], choices: tuple[str, ...] = ("no", "yes"),
       metric: str = "acc") -> list[dict[str, Any]]:
    """lm-eval sample records of a multiple-choice task, as ``simple_evaluate(log_samples=True)`` gives them."""
    return [{"doc_id": index, "target": target, "arguments": [["ctx", f" {choice}"] for choice in choices],
             "filter": "none", "metrics": [metric], metric: float(right)}
            for index, (target, right) in enumerate(zip(targets, correct))]


def run(boolq: list[int], algebra: list[int], physics: list[int], gsm: list[int]) -> list[dict[str, Any]]:
    """Two lm-eval results documents (0-shot: boolq and an mmlu-like group of two subtasks; 5-shot: gsm8k with two
    filters) from per-document correctness lists."""
    mean = lambda values: sum(values) / len(values)  # noqa: E731
    group = algebra + physics
    zero = {"results": {"boolq": {"alias": "boolq", "acc,none": mean(boolq), "acc_stderr,none": 0.1},
                        "m_algebra": {"acc,none": mean(algebra), "acc_stderr,none": 0.1},
                        "m_physics": {"acc,none": mean(physics), "acc_stderr,none": 0.1}},
            "groups": {"m": {"acc,none": mean(group), "acc_stderr,none": 0.05}},
            "group_subtasks": {"m": ["m_algebra", "m_physics"]},
            "n-shot": {"boolq": 0, "m_algebra": 0, "m_physics": 0, "m": 0},
            "n-samples": {"boolq": {"original": 3270, "effective": 4}, "m_algebra": {"original": 100, "effective": 2},
                          "m_physics": {"original": 100, "effective": 3}},
            "configs": {"boolq": {"output_type": "multiple_choice", "dataset_path": "aps/super_glue",
                                  "metric_list": [{"metric": "acc"}]},
                        "m_algebra": {"output_type": "multiple_choice", "metric_list": MEAN_ACC},
                        "m_physics": {"output_type": "multiple_choice", "metric_list": MEAN_ACC}},
            "higher_is_better": {"boolq": {"acc": True}, "m": {"acc": True}},
            "samples": {"boolq": mc("boolq", [1, 1, 0, 1], boolq),
                        "m_algebra": mc("m_algebra", [0, 2], algebra, ("A", "B", "C", "D")),
                        "m_physics": mc("m_physics", [1, 1, 3], physics, ("A", "B", "C", "D"))},
            "config": {"model_num_parameters": 10}}
    gsm_records = [{"doc_id": index, "target": "#### 1", "arguments": [["q", {"until": ["Question:"]}]],
                    "filter": name, "exact_match": float(value if name == "strict-match" else 1)}
                   for index, value in enumerate(gsm) for name in ("strict-match", "flexible-extract")]
    five = {"results": {"gsm8k": {"exact_match,strict-match": mean(gsm), "exact_match_stderr,strict-match": 0.2,
                                  "exact_match,flexible-extract": 1.0, "exact_match_stderr,flexible-extract": 0.0}},
            "n-shot": {"gsm8k": 5}, "n-samples": {"gsm8k": {"original": 1319, "effective": 3}},
            "configs": {"gsm8k": {"output_type": "generate_until", "dataset_path": "openai/gsm8k",
                                  "metric_list": [{"metric": "exact_match", "aggregation": "mean"}]}},
            "higher_is_better": {"gsm8k": {"exact_match": True}}, "samples": {"gsm8k": gsm_records}}
    return [zero, five]


CHOSEN = [lib.ChosenTask("boolq", "quick", "quick", 0), lib.ChosenTask("m", "m", None, None),
          lib.ChosenTask("gsm8k", "long", "long", 5)]


def summaries(merged: dict[str, Any], pooled: bool = True) -> list[dict[str, Any]]:
    return [lib.task_summary(task, merged, repos, pooled or task.name != "m") for task, repos in
            zip(CHOSEN, [["aps/super_glue"], ["cais/mmlu", "cais/mmlu"], ["openai/gsm8k"]])]


def models(teacher: dict[str, Any], student: dict[str, Any], tasks: list[dict[str, Any]]) -> tuple[Any, Any]:
    return ({"scores": lib.model_scores(teacher, tasks), "docs": lib.model_docs(teacher, tasks)},
            {"scores": lib.model_scores(student, tasks), "docs": lib.model_docs(student, tasks)})


def test_runs_with_different_shot_counts_merge_and_a_task_in_two_runs_is_refused() -> None:
    merged = lib.merge_runs(run([1, 0, 1, 1], [1, 0], [0, 1, 1], [1, 0, 0]))
    assert set(merged["results"]) == {"boolq", "m_algebra", "m_physics", "gsm8k"} and set(merged["groups"]) == {"m"}
    assert merged["n-shot"]["gsm8k"] == 5 and merged["n-shot"]["boolq"] == 0
    assert lib.task_values(merged, "m") == {"acc,none": 0.6, "acc_stderr,none": 0.05}
    with pytest.raises(ValueError, match="boolq is in two lm-eval runs"):
        lib.merge_runs([run([1], [1], [1], [1])[0]] * 2)


def test_task_summaries_give_shots_metric_documents_and_chance_levels() -> None:
    boolq, group, gsm = summaries(lib.merge_runs(run([1, 0, 1, 1], [1, 0], [0, 1, 1], [1, 0, 0])))
    assert boolq == {"task": "boolq", "given": "quick", "group": "quick", "shots": 0, "metric": "acc,none",
                     "higher_is_better": True, "datasets": ["aps/super_glue"], "documents": 4, "subtasks": 0,
                     "chance": 0.5, "majority": 0.75, "paired": True}
    assert (group["documents"], group["subtasks"], group["chance"], group["datasets"]) == (5, 2, 0.25, ["cais/mmlu"])
    assert group["majority"] == pytest.approx(2 / 5)
    assert (gsm["shots"], gsm["metric"], gsm["documents"], gsm["chance"], gsm["majority"]) == (
        5, "exact_match,strict-match", 3, None, None)


def test_no_chance_level_for_a_task_with_its_own_scoring() -> None:
    merged = lib.merge_runs(run([1, 0, 1, 1], [1, 0], [0, 1, 1], [1, 0, 0]))
    merged["configs"]["boolq"]["process_results"] = "utils.process_results_mc2"
    assert summaries(merged)[0]["chance"] is None
    assert lib.chance_levels([{"target": 0, "choices": ["a", "b"]}, {"target": 1, "choices": ["a", "b", "c"]}]) == {
        "chance": pytest.approx((1 / 2 + 1 / 3) / 2), "majority": None}
    winogrande = [{"target": "got the cases.", "choices": [" got the cases.", " got the cases."]}] * 3
    assert lib.chance_levels(winogrande) == {"chance": 0.5, "majority": None}
    assert lib.chance_levels([{"target": None, "choices": []}]) == {"chance": None, "majority": None}


def test_the_paired_stderr_is_the_spread_of_per_document_differences() -> None:
    assert lib.paired_difference({"t/0": 1, "t/1": 0, "t/2": 1, "t/3": 1}, {"t/0": 0, "t/1": 0, "t/2": 1, "t/3": 1,
                                                                            "t/9": 1}) == {
        "difference": -0.25, "stderr": 0.25, "documents": 4}
    assert lib.paired_difference({"t/0": 1}, {"t/0": 0}) == {"difference": None, "stderr": None, "documents": 1}


def test_models_are_compared_document_by_document_over_groups_and_filters() -> None:
    teacher = lib.merge_runs(run([1, 0, 1, 1], [1, 0], [0, 1, 1], [1, 0, 0]))
    student = lib.merge_runs(run([0, 0, 1, 1], [1, 1], [0, 0, 1], [0, 0, 0]))
    tasks = summaries(teacher)
    first = {"scores": lib.model_scores(teacher, tasks), "docs": lib.model_docs(teacher, tasks)}
    second = {"scores": lib.model_scores(student, tasks), "docs": lib.model_docs(student, tasks)}
    assert first["scores"]["boolq"] == {"score": 0.75, "stderr": 0.1}
    assert set(first["docs"]["m"]) == {"m_algebra/0", "m_algebra/1", "m_physics/0", "m_physics/1", "m_physics/2"}
    assert first["docs"]["gsm8k"] == {"gsm8k/0": 1.0, "gsm8k/1": 0.0, "gsm8k/2": 0.0}
    found = lib.compare(first, second, tasks)
    assert found["boolq"] == {"difference": -0.25, "stderr": 0.25, "documents": {"first": 4, "this": 4}}
    differences = [0, 1, 0, -1, 0]
    spread = math.sqrt(sum(value ** 2 for value in differences) / 4)
    assert found["m"]["difference"] == pytest.approx(0.0) and found["m"]["stderr"] == pytest.approx(spread / math.sqrt(5))
    assert found["gsm8k"]["difference"] == pytest.approx(-1 / 3) and found["gsm8k"]["documents"] == {"first": 3,
                                                                                                     "this": 3}


def test_a_metric_that_is_not_a_mean_gets_no_paired_stderr() -> None:
    configs = {"w": {"metric_list": [{"metric": "word_perplexity", "aggregation": "weighted_perplexity"}]}}
    merged = {"results": {"w": {"word_perplexity,none": 30.0}}, "samples": {"w": []}, "group_subtasks": {},
              "configs": configs, "n-samples": {}, "n-shot": {}, "higher_is_better": {}}
    other = {**merged, "results": {"w": {"word_perplexity,none": 40.0}}}
    summary = [lib.task_summary(lib.ChosenTask("w", "w", None, None), merged, [])]
    assert summary[0]["paired"] is False
    first, second = models(merged, other, summary)
    assert lib.compare(first, second, summary)["w"] == {
        "difference": 10.0, "stderr": None, "documents": {"first": 0, "this": 0},
        "why": "word_perplexity,none is not a mean of per-document values in its lm-eval config: no paired stderr"}
    nothing = lib.task_summary(lib.ChosenTask("x", "x", None, None), {**merged, "results": {"x": {}}}, [])
    assert (nothing["paired"], nothing["why_unpaired"]) == (False, "lm-eval reports no metric for it")


def test_a_per_document_mean_is_read_from_the_metric_list() -> None:
    assert lib.mean_metric("acc,none", [{"metric_list": [{"metric": "acc"}]}, {"metric_list": MEAN_ACC}])
    assert not lib.mean_metric("perplexity,none", [{"metric_list": [{"metric": "perplexity"}]}])
    assert not lib.mean_metric("acc,none", [{"metric_list": [{"metric": "acc", "aggregation": "median"}]}])
    assert not lib.mean_metric("f1,none", [{"metric_list": [{"metric": "acc"}]}])
    assert not lib.mean_metric("acc,none", [])


def test_a_group_averaging_its_subtasks_equally_gets_no_pooled_chance_or_paired_stderr() -> None:
    teacher = lib.merge_runs(run([1, 0, 1, 1], [1, 0], [0, 1, 1], [1, 0, 0]))
    student = lib.merge_runs(run([0, 0, 1, 1], [1, 1], [0, 0, 1], [0, 0, 0]))
    tasks = summaries(teacher, pooled=False)
    group = tasks[1]
    assert (group["chance"], group["majority"], group["paired"], group["why_unpaired"]) == (
        None, None, False, lib.EQUAL_WEIGHTS)
    first, second = models(teacher, student, tasks)
    found = lib.compare(first, second, tasks)["m"]
    assert found["stderr"] is None and found["why"] == lib.EQUAL_WEIGHTS and found["difference"] == pytest.approx(0)
    assert tasks[0]["paired"] and lib.compare(first, second, tasks)["boolq"]["stderr"] == 0.25


def test_models_that_scored_different_documents_get_no_paired_stderr() -> None:
    teacher = lib.merge_runs(run([1, 0, 1, 1], [1, 0], [0, 1, 1], [1, 0, 0]))
    student = lib.merge_runs(run([0, 0, 1], [1, 1], [0, 0, 1], [0, 0, 0]))
    tasks = summaries(teacher)
    first, second = models(teacher, student, tasks)
    found = lib.compare(first, second, tasks)["boolq"]
    assert found["stderr"] is None and found["documents"] == {"first": 4, "this": 3}
    assert found["why"] == "the models scored different documents (4 and 3, 3 shared): no paired stderr"


def test_the_table_shows_scores_differences_chance_and_majority() -> None:
    teacher = lib.merge_runs(run([1, 0, 1, 1], [1, 0], [0, 1, 1], [1, 0, 0]))
    student = lib.merge_runs(run([0, 0, 1, 1], [1, 1], [0, 0, 1], [0, 0, 0]))
    tasks = summaries(teacher)
    first = {"scores": lib.model_scores(teacher, tasks), "docs": lib.model_docs(teacher, tasks)}
    second = {"scores": lib.model_scores(student, tasks), "docs": lib.model_docs(student, tasks)}
    report = {"tasks": tasks, "models": [{"label": "teacher", "scores": first["scores"], "differences": {}},
                                         {"label": "student", "scores": second["scores"],
                                          "differences": lib.compare(first, second, tasks)}]}
    lines = lib.benchmark_table(report).splitlines()
    assert lines[0].split() == ["task", "shots", "metric", "docs", "chance", "teacher", "student", "diff"]
    assert lines[1].split() == ["boolq", "0", "acc,none", "4", "50.0", "75.0", "±", "10.0", "50.0", "±", "10.0",
                                "-25.0", "±", "25.0"]
    assert lines[3].split()[:5] == ["gsm8k", "5", "exact_match,strict-mat", "3", "-"]
    assert lines[-1] == "majority-class rate (always the most common answer): boolq 75.0, m 40.0"
    report["tasks"] = summaries(teacher, pooled=False)
    first, second = models(teacher, student, report["tasks"])
    report["models"][1]["differences"] = lib.compare(first, second, report["tasks"])
    assert lib.benchmark_table(report).splitlines()[-1] == f"note: m: {lib.EQUAL_WEIGHTS}"


# -- the script's VM side with a fake lm-eval task manager --------------------------------------------

def plain(name: str, repo: str | None = None, **more: Any) -> lib.TaskEntry:
    return lib.TaskEntry("task", {"task": name, "dataset_path": repo or f"public/{name}", **more},
                         frozenset(more.pop("tags", ())))


INDEX2 = {
    **{name: plain(name) for group in lib.TASK_GROUPS.values() for name in group.tasks if name not in ("mmlu",)},
    "gsm8k": plain("gsm8k", num_fewshot=5),
    "arc_easy": lib.TaskEntry("task", {"task": "arc_easy", "dataset_path": "public/arc"}, frozenset({"ai2_arc"})),
    "arc_challenge": lib.TaskEntry("task", {"task": "arc_challenge", "dataset_path": "public/arc"},
                                   frozenset({"ai2_arc"})),
    "ai2_arc": lib.TaskEntry("tag", None),
    "mmlu": lib.TaskEntry("group", {"group": "mmlu", "task": ["mmlu_stem", "mmlu_law"],
                                    "aggregate_metric_list": [{"metric": "acc", "weight_by_size": True}]}),
    "mmlu_stem": lib.TaskEntry("group", {"group": "mmlu_stem", "task": ["mmlu_math"],
                                         "aggregate_metric_list": [{"metric": "acc", "weight_by_size": True}]}),
    "mmlu_math": plain("mmlu_math", "cais/mmlu"), "mmlu_law": plain("mmlu_law", "cais/mmlu"),
    "blimp": lib.TaskEntry("group", {"group": "blimp", "task": ["blimp_a", "blimp_b"],
                                     "aggregate_metric_list": [{"metric": "acc", "weight_by_size": False}]}),
    "blimp_a": plain("blimp_a", "nyu-mll/blimp"), "blimp_b": plain("blimp_b", "nyu-mll/blimp"),
    "both": lib.TaskEntry("group", {"group": "both", "task": ["blimp_a", "mmlu_law"]}),
    "gpqa_main_zeroshot": plain("gpqa_main_zeroshot", "Idavidrein/gpqa"),
    "squadv2": lib.TaskEntry("py_task", {"task": "squadv2", "class": "lm_eval.tasks.squadv2.task.SQuAD2"}),
}


def test_a_tag_becomes_one_row_per_member_task() -> None:
    plan = lib.plan_tasks(["ai2_arc"], None, INDEX2)
    assert [(row.name, row.given) for row in plan.rows] == [("arc_easy", "ai2_arc"), ("arc_challenge", "ai2_arc")]
    assert plan.runs == {None: ["arc_easy", "arc_challenge"]}


def test_a_task_given_twice_is_scored_once_inside_the_largest_item() -> None:
    plan = lib.plan_tasks(["quick", "ai2_arc"], None, INDEX2)
    assert [row.name for row in plan.rows] == list(lib.TASK_GROUPS["quick"].tasks)
    assert plan.runs == {0: list(lib.TASK_GROUPS["quick"].tasks)}
    plan = lib.plan_tasks(["long", "mmlu_stem"], 5, INDEX2)
    assert [row.name for row in plan.rows] == ["mmlu", "gsm8k", "mmlu_stem"]
    assert plan.runs == {5: ["mmlu", "gsm8k"]} and plan.leaves["mmlu_stem"].keys() == {"mmlu_math"}
    assert lib.plan_tasks(["quick", "long"], None, INDEX2).runs == {0: list(lib.TASK_GROUPS["quick"].tasks),
                                                                    5: ["mmlu", "gsm8k"]}
    assert lib.plan_tasks(["gsm8k", "long"], None, INDEX2).runs == {None: ["gsm8k"], 5: ["mmlu"]}


def test_conflicting_shot_counts_and_partial_overlaps_are_refused() -> None:
    with pytest.raises(lib.PlanError, match="^mmlu_math would be scored 5-shot \\(from long\\) and 0-shot \\(from "
                                            "mmlu_stem\\): give only one of long, mmlu_stem, or --num-fewshot N for "
                                            "all$"):
        lib.plan_tasks(["long", "mmlu_stem"], None, INDEX2)
    with pytest.raises(lib.PlanError, match="^both and mmlu share the tasks mmlu_law but neither holds all"):
        lib.plan_tasks(["mmlu", "both"], None, INDEX2)


def test_only_groups_weighted_by_size_at_every_level_are_pooled() -> None:
    plan = lib.plan_tasks(["mmlu", "blimp", "boolq"], None, INDEX2)
    assert plan.pooled == {"mmlu": True, "blimp": False, "boolq": True}
    assert not lib.size_weighted("both", INDEX2)
    default = {"g": lib.TaskEntry("group", {"group": "g", "task": ["boolq"], "aggregate_metric_list": [{"metric": "acc"}]})}
    assert lib.size_weighted("g", {**INDEX2, **default})


def test_a_refusal_keeps_every_other_task_of_a_group() -> None:
    plan = lib.plan_tasks(["quick", "gpqa_main_zeroshot", "blimp"], None, INDEX2)
    assert lib.remaining_tasks(plan, {"gpqa_main_zeroshot"}) == (["quick", "blimp"], [])
    rest, notes = lib.remaining_tasks(plan, {"hellaswag", "blimp_b"})
    assert rest == [name for name in lib.TASK_GROUPS["quick"].tasks if name != "hellaswag"] + [
        "gpqa_main_zeroshot", "blimp_a"]
    assert notes == ["add --num-fewshot 0 for quick's 0-shot"]


class Kind:
    def __init__(self, name: str) -> None:
        self.name = name


class Entry:
    def __init__(self, entry: lib.TaskEntry) -> None:
        self.kind, self.cfg, self.tags = Kind(entry.kind.upper()), entry.config, set(entry.tags)


class Manager:
    task_index = {name: Entry(entry) for name, entry in INDEX2.items()}


@pytest.fixture
def benchmark(monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    """The VM script imported from the shipped folder (removed from ``sys.modules`` again afterwards)."""
    monkeypatch.syspath_prepend(str(FOLDER))
    import benchmark as module
    repos = {config["dataset_path"] for entry in INDEX2.values() if entry.config and "dataset_path" in entry.config
             for config in [entry.config]}
    fetch, _ = hub({**{repo: {"gated": False} for repo in repos}, "Idavidrein/gpqa": {"gated": "auto"}})
    monkeypatch.setattr(module, "fetch_json", fetch)
    yield module
    for name in ("benchmark", "benchmark_lib"):
        sys.modules.pop(name, None)


def test_the_tasks_are_checked_and_a_gated_one_is_refused_naming_the_tasks_left(benchmark: Any) -> None:
    args = lib.benchmark_parser().parse_args([*ARGS[:-4], "--tasks", "quick,long", "--out", "b.json"])
    plan = benchmark.check_tasks(args, Manager())
    assert len(plan.rows) == 11 and plan.leaves["boolq"] == {"boolq": INDEX2["boolq"].config}
    assert plan.runs == {0: list(lib.TASK_GROUPS["quick"].tasks), 5: ["mmlu", "gsm8k"]}
    args.tasks = ["quick", "gpqa_main_zeroshot", "squadv2"]
    with pytest.raises(SystemExit) as stop:
        benchmark.check_tasks(args, Manager())
    assert str(stop.value) == (
        "refused: squadv2: a Python-class task: its dataset is set in code, so it cannot be checked for gating; "
        "gpqa_main_zeroshot: the dataset Idavidrein/gpqa is gated (auto). schu-colab never uses a Hugging Face "
        "token, so only tasks on public ungated Hub datasets are run; run the same command with --tasks quick")
    args.tasks = ["hellaswg"]
    with pytest.raises(SystemExit, match="'hellaswg' is not an lm-eval task, group or tag \\(close: hellaswag\\)"):
        benchmark.check_tasks(args, Manager())
    args.tasks = ["mmlu", "both"]
    with pytest.raises(SystemExit, match="^--tasks mmlu,both: both and mmlu share the tasks mmlu_law"):
        benchmark.check_tasks(args, Manager())


def test_a_folder_without_config_json_and_a_missing_path_are_refused(benchmark: Any, tmp_path: Path) -> None:
    (tmp_path / "model").mkdir()
    (tmp_path / "model" / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "empty").mkdir()
    assert benchmark.check_models([str(tmp_path / "model")]) == [lib.ModelSource(str(tmp_path / "model"), "folder")]
    with pytest.raises(SystemExit, match="empty: no config.json"):
        benchmark.check_models([str(tmp_path / "model"), str(tmp_path / "empty")])
    with pytest.raises(SystemExit, match="nope: no such folder on the VM"):
        benchmark.check_models([str(tmp_path / "nope")])


def test_the_script_without_lm_eval_names_the_preset(benchmark: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(__import__("sys").modules, "lm_eval", None)
    monkeypatch.setattr(os, "environ", {"HF_TOKEN": "x"})
    with pytest.raises(SystemExit, match="schu-colab setup NAME --preset lm-eval"):
        benchmark.main(ARGS)
    assert os.environ == {"HF_HUB_DISABLE_IMPLICIT_TOKEN": "1", "HF_TOKEN_PATH": lib.hub_lib.NO_TOKEN_FILE,
                          "HF_STORED_TOKENS_PATH": lib.hub_lib.NO_TOKEN_FILE}


# -- models: folders, Hub repo ids, remote code, the batch size --------------------------------------

SMOL = "HuggingFaceTB/SmolLM2-135M"
SHA = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"


def test_a_path_that_exists_is_a_folder_and_other_text_a_repo_id_or_an_error() -> None:
    assert lib.model_source("/content/models/M", True) == lib.ModelSource("/content/models/M", "folder")
    assert lib.model_source("models/M", True).kind == "folder"
    assert lib.model_source(SMOL, False) == lib.ModelSource(SMOL, "hub") and lib.model_source("gpt2", False).kind == "hub"
    assert lib.model_source(SMOL, False).label == "SmolLM2-135M"
    for missing in ("/content/models/Nope", "./m", "~/m", "a/b/c", "a/../b"):
        with pytest.raises(ValueError, match="no such folder on the VM"):
            lib.model_source(missing, False)
    with pytest.raises(ValueError, match="a revision suffix \\(@REV\\) is not supported"):
        lib.model_source(f"{SMOL}@main", False)
    for bad in ("a b", "owner/", "-x/y", "x/y."):
        with pytest.raises(ValueError, match="neither a folder on the VM nor a Hugging Face repo id"):
            lib.model_source(bad, False)


def test_repo_ids_are_checked_once_and_gated_private_and_unknown_repos_are_refused() -> None:
    fetch, asked = hub({SMOL: {"id": SMOL, "sha": SHA, "gated": False, "private": False},
                        "meta-llama/Llama-3.2-1B": {"sha": "4e20", "gated": "manual", "private": False},
                        "me/secret": {"sha": "1", "gated": False, "private": True},
                        "nobody/nothing": http_error(401), "me/lora": {"sha": "2", "gated": False,
                                                                   "siblings": [{"rfilename": "adapter_config.json"}]}})
    folder = lib.ModelSource("/content/models/M", "folder")
    sources, problems = lib.check_model_repos([folder, lib.ModelSource(SMOL, "hub"), lib.ModelSource(SMOL, "hub")],
                                              fetch)
    assert sources == [folder, lib.ModelSource(SMOL, "hub", SHA), lib.ModelSource(SMOL, "hub", SHA)] and not problems
    assert asked == [lib.hub_lib.HF_MODEL_API + SMOL]
    _, problems = lib.check_model_repos([lib.ModelSource(name, "hub") for name in (
        "meta-llama/Llama-3.2-1B", "me/secret", "nobody/nothing", "me/lora")], fetch)
    assert problems == [
        "--model meta-llama/Llama-3.2-1B: the model repo is gated (manual); schu-colab never uses a Hugging Face "
        "token, so only public ungated model repos are loaded: give another model, or a model folder on the VM",
        "--model me/secret: the model repo is private; schu-colab never uses a Hugging Face token, so only public "
        "ungated model repos are loaded: give another model, or a model folder on the VM",
        "--model nobody/nothing: no folder of that name on the VM, and the Hub API lists no public model repo "
        "nobody/nothing (HTTP 401); check the spelling, or give a model folder on the VM",
        "--model me/lora: an adapter (adapter_config.json), not a full model: transformers would load the base model "
        "it names, which is not checked; merge the adapter into its base model and give that folder, or give the "
        "base model"]


def test_folders_load_offline_and_repos_at_their_commit() -> None:
    assert lib.load_options(lib.ModelSource("/m", "folder"), False) == {"local_files_only": True,
                                                                         "trust_remote_code": False}
    assert lib.load_options(lib.ModelSource(SMOL, "hub", SHA), True) == {"revision": SHA, "trust_remote_code": True}


def test_a_remote_code_refusal_names_the_flag_and_a_failure_in_that_code_names_its_line() -> None:
    error = ValueError("The repository `x/y` contains custom code ... pass the argument `trust_remote_code=True`")
    assert lib.remote_code_refusal("x/y", error) == (
        "--model x/y: its architecture is code shipped in the model's repository or folder (auto_map), which is not "
        "run by default; to run that code on the VM, run the same command with --trust-remote-code")
    assert lib.remote_code_refusal("x/y", OSError("no file")) is None
    frames = [("/usr/lib/transformers/auto_factory.py", 389),
              ("/root/.cache/huggingface/modules/transformers_modules/x/y/abc/modeling_k.py", 1554),
              ("/root/.cache/huggingface/modules/transformers_modules/x/y/abc/modeling_k.py", 330),
              ("/usr/lib/torch/nn/module.py", 10)]
    assert lib.remote_code_failure("x/y", KeyError("type"), frames, "5.1.0") == (
        "--model x/y: the model's own code failed while loading (KeyError: 'type', at modeling_k.py line 330) with "
        "transformers 5.1.0 on this VM; that code comes from the model's repository, so it may need another "
        "transformers version or a fix there")
    assert lib.remote_code_failure("x/y", KeyError("type"), frames[:1], "5.1.0") is None
    assert lib.out_of_memory_message("x/y", ["boolq"], 1) == (
        "--model x/y: out of GPU memory even at batch size 1 on boolq; try --precision bf16, --limit N or --pct-limit "
        "P, or a session "
        "with a larger GPU")


def test_auto_map_entries_and_code_from_another_repo() -> None:
    config = {"auto_map": {"AutoConfig": "configuration_k.KConfig", "AutoModelForCausalLM": "x/y--modeling_k.K"}}
    tokenizer = {"auto_map": {"AutoTokenizer": ["other/repo--tokenization_k.KTokenizer", None]}}
    references = lib.code_references(config, tokenizer, {})
    assert references == ["configuration_k.KConfig", "x/y--modeling_k.K", "other/repo--tokenization_k.KTokenizer"]
    assert lib.code_references({}, {"auto_map": None}) == []
    assert lib.foreign_code(lib.ModelSource("x/y", "hub"), references) == ["other/repo"]
    assert lib.foreign_code(lib.ModelSource("/m", "folder"), references) == ["x/y", "other/repo"]
    assert lib.foreign_code(lib.ModelSource("x/y", "hub"), references[:2]) == []
    assert lib.foreign_code_refusal("x/y", ["other/repo"]).startswith(
        "--model x/y: its auto_map takes code from another repository (other/repo)")
    assert lib.remote_code_line("x/y", references[:1]) == (
        "--trust-remote-code: x/y runs code from its repository or folder on this VM (configuration_k.KConfig)")
    assert "ships no code" in lib.remote_code_line("x/y", [])


def test_the_batch_size_halves_down_to_one_and_a_smaller_one_and_eager_attention_are_noted() -> None:
    assert [lib.halved(size) for size in (32, 16, 3, 1)] == [16, 8, 1, None]
    models = [{"model": "a", "batch_sizes": {"0": 32}}, {"model": "b", "batch_sizes": {"0": 8, "5": 8}}]
    assert lib.model_notes(models, 32, "fp32") == ["b: out of GPU memory at batch size 32, scored at batch size 8"]
    assert lib.model_notes(models, 32, "bf16") == [
        "b: out of GPU memory at batch size 32, scored at batch size 8; in bf16 a score depends on which documents "
        "share a batch, so its scores are not strictly comparable with those of a model scored at 32"]
    assert lib.model_notes([{"model": "a", "batch_sizes": {"0": [12]}}], "auto", "bf16") == []
    assert lib.model_notes([{"model": "a", "batch_sizes": {"0": 32}, "attn_implementation": "eager"}], 32, "fp32") == [
        "a: loaded with eager attention (its architecture has no sdpa)"]
    assert lib.no_sdpa(ValueError("KPhi3ForCausalLM does not support an attention implementation through "
                                  "torch.nn.functional.scaled_dot_product_attention yet"))
    assert not lib.no_sdpa(ValueError("does not support bf16"))


def test_a_single_model_table_has_no_comparison() -> None:
    teacher = lib.merge_runs(run([1, 0, 1, 1], [1, 0], [0, 1, 1], [1, 0, 0]))
    tasks = summaries(teacher)
    report = {"tasks": tasks, "notes": ["a: a note"],
              "models": [{"label": "only", "scores": lib.model_scores(teacher, tasks), "differences": {}}]}
    lines = lib.benchmark_table(report).splitlines()
    assert lines[0].split() == ["task", "shots", "metric", "docs", "chance", "only"]
    assert lines[1].split() == ["boolq", "0", "acc,none", "4", "50.0", "75.0", "±", "10.0"]
    assert "scores in percent where the metric is 0-1" in lines and lines[-1] == "note: a: a note"


class OutOfMemory(RuntimeError):
    pass


class Dtype:
    def __init__(self, name: str) -> None:
        self.name = name

    def __str__(self) -> str:
        return f"torch.{self.name}"


@pytest.fixture
def vm(benchmark: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Any]:
    """Fake lm_eval, torch and transformers for ``benchmark.main``; record the loads and the batch sizes tried.
    ``state["oom_above"]``: a model whose name holds a key runs out of memory above that batch size;
    ``state["remote"]``: per model, the loaders (``config``, ``tokenizer``, ``model``) that need
    ``trust_remote_code``; ``state["eager"]``: models without sdpa; ``state["files"]``: per Hub repo, the
    ``config.json``/``tokenizer_config.json`` contents; ``state["cuda"]``: a GPU whose peak memory is the batch
    size in GiB."""
    import types
    state: dict[str, Any] = {"loads": [], "batches": [], "oom_above": {}, "remote": {}, "eager": set(),
                             "files": {}, "cuda": False, "peak": 0.0, "limits": []}

    class Loader:
        def __init__(self, kind: str) -> None:
            self.kind = kind

        def from_pretrained(self, name: str, **options: Any) -> Any:
            state["loads"].append((self.kind, name, options))
            if self.kind in state["remote"].get(name, ()) and not options.get("trust_remote_code"):
                raise ValueError(f"The repository {name} contains custom code: pass `trust_remote_code=True`")
            if name in state["eager"] and options.get("attn_implementation") == "sdpa":
                raise ValueError("X does not support an attention implementation through "
                                 "torch.nn.functional.scaled_dot_product_attention yet")
            model = types.SimpleNamespace(name=name)
            model.to = lambda where: model
            model.eval = lambda: model
            return model

    class HFLM:
        def __init__(self, pretrained: Any, tokenizer: Any, batch_size: Any, max_batch_size: int, device: str) -> None:
            self.name, self.batch_size = pretrained.name, batch_size

    def simple_evaluate(model: HFLM, tasks: list[str], **options: Any) -> dict[str, Any]:
        state["batches"].append((model.name, model.batch_size))
        state["limits"].append(options["limit"])
        state["peak"] = max(state["peak"], float(model.batch_size))
        limit = next((size for key, size in state["oom_above"].items() if key in model.name), None)
        if limit is not None and model.batch_size > limit:
            raise OutOfMemory("CUDA out of memory")
        correct = [1, 0, 1, 1] if model.name.endswith("/T") else [0, 0, 1, 1]
        return {"results": {"boolq": {"acc,none": sum(correct) / 4, "acc_stderr,none": 0.1}}, "group_subtasks": {},
                "n-shot": {"boolq": 0}, "n-samples": {"boolq": {"original": 3270, "effective": 4}},
                "configs": {"boolq": {"output_type": "multiple_choice", "metric_list": [{"metric": "acc"}]}},
                "higher_is_better": {"boolq": {"acc": True}}, "samples": {"boolq": mc("boolq", [1, 1, 0, 1], correct)},
                "config": {"model_num_parameters": 10}}

    def download_file(repo: str, name: str, revision: str | None) -> Path | None:
        found = state["files"].get(repo, {}).get(name)
        if found is None:
            return None
        path = tmp_path / "hub" / repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(found), encoding="utf-8")
        return path

    cuda = types.SimpleNamespace(is_available=lambda: state["cuda"], is_bf16_supported=lambda: False,
                                 OutOfMemoryError=OutOfMemory, empty_cache=lambda: None,
                                 reset_peak_memory_stats=lambda: state.update(peak=0.0),
                                 max_memory_allocated=lambda: state["peak"] * 2 ** 30)
    fakes = {"torch": types.SimpleNamespace(cuda=cuda, float32=Dtype("float32"), bfloat16=Dtype("bfloat16"),
                                            float16=Dtype("float16")),
             "transformers": types.SimpleNamespace(AutoConfig=Loader("config"), AutoModelForCausalLM=Loader("model"),
                                                   AutoTokenizer=Loader("tokenizer")),
             "lm_eval": types.SimpleNamespace(evaluator=types.SimpleNamespace(simple_evaluate=simple_evaluate)),
             "lm_eval.models.huggingface": types.SimpleNamespace(HFLM=HFLM),
             "lm_eval.tasks": types.SimpleNamespace(TaskManager=Manager)}
    for name, module in fakes.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setitem(sys.modules, "lm_eval.models", types.SimpleNamespace())
    monkeypatch.setattr(benchmark, "versions", lambda: {})
    monkeypatch.setattr(benchmark, "download_file", download_file)
    repos = {config["dataset_path"] for entry in INDEX2.values() if entry.config and "dataset_path" in entry.config
             for config in [entry.config]}
    fetch, _ = hub({**{repo: {"gated": False} for repo in repos}, SMOL: {"sha": SHA, "gated": False},
                    "schuler/remote": {"sha": "abc", "gated": False}, "me/tok": {"sha": "def", "gated": False},
                    "me/borrow": {"sha": "0a", "gated": False},
                    "meta-llama/Llama-3.2-1B": {"sha": "4e20", "gated": "manual"}})
    monkeypatch.setattr(benchmark, "fetch_json", fetch)
    for name in ("T", "S"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "config.json").write_text("{}", encoding="utf-8")
    state["folder"] = tmp_path
    return state


def bench_args(state: dict[str, Any], *models: str, more: tuple[str, ...] = ()) -> list[str]:
    words = [word for model in models for word in ("--model", model)]
    return [*words, "--tasks", "boolq", "--out", str(state["folder"] / "out" / "r.json"), *more]


def report_of(state: dict[str, Any]) -> dict[str, Any]:
    return json.loads((state["folder"] / "out" / "r.json").read_text(encoding="utf-8"))


def test_one_model_gives_scores_with_stderr_and_no_comparison(benchmark: Any, vm: dict[str, Any],
                                                              capsys: pytest.CaptureFixture[str]) -> None:
    assert benchmark.main(bench_args(vm, str(vm["folder"] / "T"))) == 0
    report = report_of(vm)
    (model,) = report["models"]
    assert model["scores"] == {"boolq": {"score": 0.75, "stderr": 0.1}} and model["differences"] == {}
    assert (model["model"], model["source"], model["revision"], model["batch_sizes"], model["remote_code"]) == (
        str(vm["folder"] / "T"), "folder", None, {"None": 32}, False)
    assert report["notes"] == [] and report["settings"]["trust_remote_code"] is False
    assert "attn_implementation" not in report["settings"] and model["attn_implementation"] == "sdpa"
    offline = {"local_files_only": True, "trust_remote_code": False}
    assert [(kind, {key: options[key] for key in offline}) for kind, _, options in vm["loads"]] == [
        ("config", offline), ("tokenizer", offline), ("model", offline)]
    assert vm["loads"][2][2]["attn_implementation"] == "sdpa" and str(vm["loads"][2][2]["dtype"]) == "torch.float32"
    assert "diff" not in capsys.readouterr().out.split("\n", 2)[1]


def test_a_folder_and_a_repo_id_are_compared_and_out_of_memory_halves_the_batch(
        benchmark: Any, vm: dict[str, Any], capsys: pytest.CaptureFixture[str]) -> None:
    vm["oom_above"] = {"Smol": 8}
    vm["cuda"] = True
    assert benchmark.main(bench_args(vm, str(vm["folder"] / "T"), SMOL)) == 0
    report = report_of(vm)
    first, second = report["models"]
    assert (second["model"], second["source"], second["revision"], second["label"]) == (SMOL, "hub", SHA,
                                                                                        "SmolLM2-135M")
    assert second["differences"]["boolq"]["difference"] == pytest.approx(-0.25)
    assert first["batch_sizes"] == {"None": 32} and second["batch_sizes"] == {"None": 8}
    assert (first["peak_gpu_memory_gib"], second["peak_gpu_memory_gib"]) == (32, 8)  # the scoring run's peak
    assert [size for name, size in vm["batches"] if name == SMOL] == [32, 16, 8]
    assert report["notes"] == [f"{SMOL}: out of GPU memory at batch size 32, scored at batch size 8"]
    repo_loads = [(kind, options) for kind, name, options in vm["loads"] if name == SMOL]
    assert {kind for kind, _ in repo_loads} == {"config", "model", "tokenizer"}
    assert all(options["revision"] == SHA and "local_files_only" not in options for _, options in repo_loads)
    out = capsys.readouterr().out
    assert f"{SMOL}: out of GPU memory at batch size 32; boolq again at batch size 16" in out
    assert f"{SMOL}: Hub model repo at commit {SHA}" in out and f"note: {SMOL}: out of GPU memory" in out


@pytest.mark.parametrize(("more", "limit", "settings", "notice"), [
    ((), None, (None, None), None),
    (("--limit", "50"), 50, (50, None), "--limit 50: a quick check, not the full test sets"),
    (("--pct-limit", "12.5"), lib.lm_eval_limit(None, 12.5), (None, 12.5),
     "--pct-limit 12.5: a quick check, not the full test sets"),
    (("--pct-limit", "100"), None, (None, 100.0), None)])
def test_limit_and_pct_limit_reach_simple_evaluate_the_settings_and_the_log(
        benchmark: Any, vm: dict[str, Any], capsys: pytest.CaptureFixture[str], more: tuple[str, ...],
        limit: float | None, settings: tuple[Any, Any], notice: str | None) -> None:
    assert benchmark.main(bench_args(vm, str(vm["folder"] / "T"), more=more)) == 0
    assert vm["limits"] == [limit]
    found = report_of(vm)["settings"]
    assert (found["limit"], found["pct_limit"]) == settings
    out = capsys.readouterr().out
    assert (notice in out) if notice else ("a quick check" not in out)


def test_out_of_memory_at_batch_size_one_stops_naming_what_to_try(benchmark: Any, vm: dict[str, Any]) -> None:
    vm["oom_above"] = {"T": 0}
    with pytest.raises(SystemExit, match="out of GPU memory even at batch size 1 on boolq; try --precision bf16"):
        benchmark.main(bench_args(vm, str(vm["folder"] / "T")))
    assert [size for _, size in vm["batches"]] == [32, 16, 8, 4, 2, 1]


def test_remote_code_is_refused_without_the_flag_and_reaches_every_load_with_it(
        benchmark: Any, vm: dict[str, Any], capsys: pytest.CaptureFixture[str]) -> None:
    vm["remote"] = {"schuler/remote": {"config", "tokenizer", "model"}}
    vm["eager"] = {"schuler/remote"}
    vm["files"] = {"schuler/remote": {"config.json": {"auto_map": {"AutoModelForCausalLM": "modeling_k.K"}}}}
    with pytest.raises(SystemExit, match="--model schuler/remote: its architecture is code .* --trust-remote-code"):
        benchmark.main(bench_args(vm, str(vm["folder"] / "T"), "schuler/remote"))
    assert [kind for kind, name, _ in vm["loads"] if name == "schuler/remote"] == ["config"] and not vm["batches"]
    vm["loads"].clear()
    assert benchmark.main(bench_args(vm, "schuler/remote", str(vm["folder"] / "T"), more=("--trust-remote-code",))) == 0
    remote_loads = [(kind, options) for kind, name, options in vm["loads"] if name == "schuler/remote"]
    assert {kind for kind, _ in remote_loads} == {"config", "model", "tokenizer"}
    assert all(options["trust_remote_code"] is True and options["revision"] == "abc" for _, options in remote_loads)
    report = report_of(vm)
    assert report["settings"]["trust_remote_code"] is True and report["models"][0]["attn_implementation"] == "eager"
    assert [model["remote_code"] for model in report["models"]] == [True, False]
    assert report["notes"] == ["schuler/remote: loaded with eager attention (its architecture has no sdpa)"]
    assert [options["attn_implementation"] for kind, options in remote_loads if kind == "model"] == ["sdpa", "eager"]
    out = capsys.readouterr().out
    assert "--trust-remote-code: schuler/remote runs code from its repository or folder on this VM (modeling_k.K)" in out
    assert f"--trust-remote-code: {vm['folder'] / 'T'} ships no code" in out


def test_a_tokenizer_that_is_remote_code_is_refused_before_any_weights_load(benchmark: Any, vm: dict[str, Any]) -> None:
    vm["remote"] = {"me/tok": {"tokenizer"}}
    with pytest.raises(SystemExit, match="--model me/tok: its architecture is code .* --trust-remote-code"):
        benchmark.main(bench_args(vm, str(vm["folder"] / "T"), "me/tok"))
    assert "model" not in {kind for kind, _, _ in vm["loads"]}


def test_code_from_another_repo_is_refused_before_any_load(benchmark: Any, vm: dict[str, Any]) -> None:
    vm["files"] = {"me/borrow": {"config.json": {"auto_map": {"AutoConfig": "me/borrow--c.C"}},
                                 "tokenizer_config.json": {"auto_map": {"AutoTokenizer": ["else/where--t.T", None]}}}}
    with pytest.raises(SystemExit, match="--model me/borrow: its auto_map takes code from another repository "
                                         "\\(else/where\\)"):
        benchmark.main(bench_args(vm, "me/borrow", more=("--trust-remote-code",)))
    assert not vm["loads"]


def test_a_gated_model_repo_an_adapter_folder_and_an_unreachable_hub_stop_before_any_load(
        benchmark: Any, vm: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(SystemExit, match="--model meta-llama/Llama-3.2-1B: the model repo is gated \\(manual\\)"):
        benchmark.main(bench_args(vm, "meta-llama/Llama-3.2-1B"))
    (vm["folder"] / "S" / "adapter_config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="S: an adapter \\(adapter_config.json\\), not a full model"):
        benchmark.main(bench_args(vm, str(vm["folder"] / "S")))
    monkeypatch.setattr(benchmark, "fetch_json", hub({SMOL: OSError("Network is unreachable")})[0])
    with pytest.raises(SystemExit, match="^--model: the Hub API could not be reached"):
        benchmark.main(bench_args(vm, SMOL))
    assert not vm["loads"]


# -- the command ------------------------------------------------------------------------------------

def test_benchmark_syncs_its_folder_and_starts_a_job(fake_vm: dict[str, Any],
                                                     capsys: pytest.CaptureFixture[str]) -> None:
    words = ["--model", SMOL, "--tasks", "arc_easy,piqa", "--out", "/content/bench/r.json"]
    assert cli.main(["benchmark", "vm1", "--json", "--", *words]) == 0
    document = json.loads(capsys.readouterr().out)
    assert document["ok"] and document["command"] == "benchmark" and document["id"].startswith("benchmark-")
    assert document["out"] == "/content/bench/r.json" and fake_vm["parses"] == 1
    local, remote, options = fake_vm["sync"]
    assert (local, remote) == (str(FOLDER), "/content/.schu-colab/benchmark") == (str(FOLDER), command.REMOTE_DIR)
    assert options == {"delete": True, "exclude": ("__pycache__/",), "sha256": True}
    assert fake_vm["start"][0] == ["python3", "-u", "/content/.schu-colab/benchmark/benchmark.py", *words]
    assert {path.name for path in FOLDER.glob("*.py")} == {"benchmark.py", "benchmark_lib.py"}
    assert '"data/benchmark/*.py"' in (FOLDER.parents[3] / "pyproject.toml").read_text(encoding="utf-8")


def test_benchmark_wait_help_and_bad_arguments(fake_vm: dict[str, Any], capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["benchmark", "vm1", "--id", "b1", "--wait", "--", *ARGS]) == 3
    out = capsys.readouterr().out
    assert out.startswith("log text\nb1 done exit 3") and "output: vm1:/content/b.json" in out
    fake_vm.clear()
    assert cli.main(["benchmark", "vm1", "--", "--help"]) == 0
    assert "usage: benchmark.py" in capsys.readouterr().out and not fake_vm
    assert cli.main(["benchmark", "vm1", "--json", "--", "--model", "m", "--out", "x"]) == 2
    document = json.loads(capsys.readouterr().out)
    assert "the following arguments are required: --tasks" in document["error"]
    assert document["next"] == "schu-colab benchmark vm1 -- --help" and set(fake_vm) == {"parses"}
    assert cli.main(["benchmark", "vm1", "--json", "--", *ARGS, "--limit", "5", "--pct-limit", "10"]) == 2
    document = json.loads(capsys.readouterr().out)
    assert document["error"] == "benchmark.py: error: argument --pct-limit: not allowed with argument --limit"
    assert "start" not in fake_vm


def test_the_session_api_starts_the_benchmark(fake_vm: dict[str, Any]) -> None:
    from schu_colab.ssh import Session
    job = Session("vm1").benchmark(ARGS, id="b2")
    assert job.id == "b2" and fake_vm["start"][0][2] == f"{command.REMOTE_DIR}/benchmark.py"
    with pytest.raises(SchuColabError, match="'a b' is not a task or group name"):
        Session("vm1").benchmark(["--model", "m", "--tasks", "a b", "--out", "x"])


def test_an_unreachable_hub_during_the_task_check_stops_naming_the_network(benchmark: Any,
                                                                          monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(benchmark, "fetch_json", hub({"public/boolq": TimeoutError("timed out")})[0])
    args = lib.benchmark_parser().parse_args([*ARGS[:-4], "--tasks", "boolq", "--out", "b.json"])
    with pytest.raises(SystemExit, match="^--tasks boolq: the Hub API could not be reached .* check the VM's network"):
        benchmark.check_tasks(args, Manager())
