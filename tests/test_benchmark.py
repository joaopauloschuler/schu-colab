"""``benchmark.py`` (``schu-colab distill NAME benchmark``): its arguments, the task groups, the gated-dataset check
with an injected fetcher, and the report logic on hand-made lm-eval results and sample records. No torch, no
lm_eval, no network."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import pytest

from schu_colab import distill

FOLDER = distill.scripts_folder()
lib = distill.script_library()
ARGS = ["--model", "/content/models/T", "--model", "/content/students/S", "--tasks", "quick", "--out", "/content/b.json"]


def test_benchmark_arguments_and_defaults() -> None:
    parsed = lib.benchmark_parser().parse_args(ARGS)
    assert parsed.model == [Path("/content/models/T"), Path("/content/students/S")] and parsed.tasks == ["quick"]
    assert (parsed.num_fewshot, parsed.limit, parsed.precision, parsed.batch_size, parsed.max_batch_size) == (
        None, None, "fp32", 32, 64)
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


def test_the_help_lists_the_groups_and_calls_limit_a_quick_check() -> None:
    text = " ".join(lib.benchmark_parser().format_help().split())
    assert "quick: boolq, piqa, truthfulqa_mc2, arc_easy, winogrande, hellaswag, openbookqa, arc_challenge, " \
           "lambada_openai (0-shot)" in text and "long: mmlu, gsm8k (5-shot)" in text
    assert "a quick check only" in text and "--preset lm-eval" in text and "gated" in text
    assert "default fp32" in text and "depends on which documents share a batch" in text
    assert "depend on the batch composition" in text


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
        found = answers[url.removeprefix(lib.HF_DATASET_API)]
        if isinstance(found, Exception):
            raise found
        return found

    return fetch, asked


def test_gated_private_unreachable_and_unknown_datasets_are_refused_and_each_repo_is_asked_once() -> None:
    fetch, asked = hub({"cais/mmlu": {"gated": False, "private": False}, "Idavidrein/gpqa": {"gated": "auto"},
                        "me/private": {"gated": False, "private": True}, "gone/repo": OSError("HTTP Error 401")})
    problems = lib.gated_problems({"a": "cais/mmlu", "b": "cais/mmlu", "gpqa_main_zeroshot": "Idavidrein/gpqa",
                                   "p": "me/private", "g": "gone/repo", "n": None}, fetch)
    assert problems == {
        "gpqa_main_zeroshot": "the dataset Idavidrein/gpqa is gated (auto)",
        "p": "the dataset me/private is private",
        "g": "the dataset gone/repo cannot be read without a token or is unreachable (OSError: HTTP Error 401)",
        "n": "its lm-eval config names no Hub dataset repo, so it cannot be checked for gating"}
    assert asked.count(lib.HF_DATASET_API + "cais/mmlu") == 1 and len(asked) == 4


def test_python_class_and_file_builder_tasks_cannot_be_checked() -> None:
    assert lib.uncheckable({"task": "squadv2", "class": "lm_eval.tasks.squadv2.task.SQuAD2"}).startswith(
        "a Python-class task")
    assert "names no Hub dataset repo" in lib.uncheckable({"task": "w", "dataset_path": "json"})
    assert lib.uncheckable({"task": "boolq", "dataset_path": "aps/super_glue"}) is None


def test_no_token_removes_the_token_and_offline_variables() -> None:
    environ = {"HF_TOKEN": "x", "HUGGING_FACE_HUB_TOKEN": "y", "HF_HUB_OFFLINE": "1", "PATH": "/bin"}
    lib.no_token(environ)
    assert environ == {"PATH": "/bin", "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1", "HF_TOKEN_PATH": lib.NO_TOKEN_FILE,
                       "HF_STORED_TOKENS_PATH": lib.NO_TOKEN_FILE}
    assert not Path(lib.NO_TOKEN_FILE).exists()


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

class Kind:
    def __init__(self, name: str) -> None:
        self.name = name


class Entry:
    def __init__(self, kind: str, cfg: dict[str, Any] | None, tags: set[str] | None = None) -> None:
        self.kind, self.cfg, self.tags = Kind(kind), cfg, tags or set()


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
def benchmark(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.syspath_prepend(str(FOLDER))
    import benchmark as module
    repos = {config["dataset_path"] for entry in INDEX2.values() if entry.config and "dataset_path" in entry.config
             for config in [entry.config]}
    fetch, _ = hub({**{repo: {"gated": False} for repo in repos}, "Idavidrein/gpqa": {"gated": "auto"}})
    monkeypatch.setattr(module, "fetch_json", fetch)
    return module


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


def test_a_folder_without_config_json_is_refused(benchmark: Any, tmp_path: Path) -> None:
    (tmp_path / "model").mkdir()
    (tmp_path / "model" / "config.json").write_text("{}", encoding="utf-8")
    benchmark.check_models([tmp_path / "model"])
    with pytest.raises(SystemExit, match="no config.json"):
        benchmark.check_models([tmp_path / "model", tmp_path / "nope"])


def test_the_script_without_lm_eval_names_the_preset(benchmark: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(__import__("sys").modules, "lm_eval", None)
    monkeypatch.setattr(os, "environ", {"HF_TOKEN": "x"})
    with pytest.raises(SystemExit, match="schu-colab setup NAME --preset lm-eval"):
        benchmark.main(ARGS)
    assert os.environ == {"HF_HUB_DISABLE_IMPLICIT_TOKEN": "1", "HF_TOKEN_PATH": lib.NO_TOKEN_FILE,
                          "HF_STORED_TOKENS_PATH": lib.NO_TOKEN_FILE}
