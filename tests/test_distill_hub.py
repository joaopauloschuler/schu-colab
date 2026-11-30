"""``--data hf:OWNER/REPO[/SUBFOLDER]`` of the distill scripts: the address, the access check, the files chosen, the
row-group and line reads, the rows kept on the VM and the dataset record, with fakes for the Hub API, the file reads
and the datasets library (no network, no pyarrow); and the shared ``hub`` folder synced beside the script folders."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import types
import urllib.error
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml

from schu_colab import benchmark, cli, distill, scripts
from schu_colab.errors import SchuColabError

ROOT = Path(__file__).resolve().parent.parent
lib = scripts.library(distill.FOLDER)
SHA = "a" * 40
SMOL = lib.hub_address("hf:HuggingFaceTB/smoltalk2/SFT")
TOME = lib.hub_address("hf:arcee-ai/The-Tome")


def sibling(name: str, size: int | None = 100, lfs: bool = False) -> dict[str, Any]:
    return {"rfilename": name, "lfs": {"size": size}} if lfs else {"rfilename": name, "size": size}


def http_error(code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("https://huggingface.co", code, "error", {}, None)  # type: ignore[arg-type]


# -- the address and the arguments ------------------------------------------------------------------

def test_a_hub_address_is_owner_repo_and_an_optional_subfolder() -> None:
    assert lib.hub_address("hf:HuggingFaceTB/smoltalk2") == lib.HubAddress("HuggingFaceTB/smoltalk2", "")
    assert lib.hub_address("hf:HuggingFaceTB/smoltalk/data/all/") == lib.HubAddress("HuggingFaceTB/smoltalk", "data/all")
    assert str(SMOL) == "hf:HuggingFaceTB/smoltalk2/SFT" and lib.data_text(SMOL) == str(SMOL)
    assert lib.data_text(Path("/content/data/x/")) == "/content/data/x"
    assert lib.data_source("/content/data/x") == Path("/content/data/x")
    with pytest.raises(ValueError, match=r"a revision \(@REV\) is not supported"):
        lib.hub_address("hf:HuggingFaceTB/smoltalk2@main")
    for bad in ("hf:smoltalk2", "hf:", "hf:-a/b", "hf:a/.."):
        with pytest.raises(ValueError, match="is not a Hugging Face dataset address"):
            lib.hub_address(bad)
    for bad in ("hf:a/b//c", "hf:a/b/../c", "hf:a/b/./c"):
        with pytest.raises(ValueError, match="the subfolder has an empty, . or .. part"):
            lib.hub_address(bad)


@pytest.mark.parametrize("script, args", [
    ("prune", ["--model", "/content/models/M", "--out", "/content/s"]),
    ("train", ["--teacher", "/content/models/M", "--student", "/content/s", "--out", "/content/t", "--steps", "5"]),
    ("evaluate", ["--model", "/content/models/M", "--out", "/content/e.json"]),
])
def test_every_script_takes_a_hub_address_only_with_max_rows(script: str, args: list[str]) -> None:
    with pytest.raises(SchuColabError, match=r"--data hf:a/b needs --max-rows N") as caught:
        scripts.check_args(distill.FOLDER, script, [*args, "--data", "hf:a/b"], "help")
    assert caught.value.next_command == "help"
    with pytest.raises(SchuColabError, match="revision"):
        scripts.check_args(distill.FOLDER, script, [*args, "--data", "hf:a/b@v1", "--max-rows", "9"], "help")
    parsed = scripts.check_args(distill.FOLDER, script, [*args, "--data", "hf:a/b/c", "--max-rows", "9"], "help")
    assert type(parsed.data).__name__ == "HubAddress" and (parsed.data.repo, parsed.data.subfolder) == ("a/b", "c")
    assert json.loads(json.dumps(vars(parsed), default=str))["data"] == "hf:a/b/c"
    assert scripts.check_args(distill.FOLDER, script, [*args, "--data", "/content/d"], "help").data == Path("/content/d")


def test_the_command_refuses_a_hub_address_without_max_rows_before_anything_runs(
        fake_vm: dict[str, Any], capsys: pytest.CaptureFixture[str]) -> None:
    code = cli.main(["distill", "vm1", "prune", "--json", "--", "--model", "m", "--out", "o",
                     "--data", "hf:HuggingFaceTB/smoltalk2/SFT"])
    document = json.loads(capsys.readouterr().out)
    assert code == 2 and "needs --max-rows N" in document["error"]
    assert document["next"] == "schu-colab distill vm1 prune -- --help" and "start" not in fake_vm


def test_hub_access_goes_offline_for_a_folder_and_online_without_a_token_for_the_hub(
        monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(os, "environ", {"HF_TOKEN": "secret"})
    lib.hub_access(Path("/content/d"))
    assert os.environ["HF_HUB_OFFLINE"] == "1" and os.environ["HF_TOKEN"] == "secret"
    lib.hub_access(SMOL)
    assert "HF_TOKEN" not in os.environ and "HF_HUB_OFFLINE" not in os.environ
    assert os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] == "1"


# -- the access check and the files -----------------------------------------------------------------

def hub(answers: dict[str, Any]) -> tuple[Any, list[str]]:
    asked: list[str] = []

    def fetch(url: str) -> Any:
        asked.append(url)
        answer = answers[url]
        if isinstance(answer, Exception):
            raise answer
        return answer

    return fetch, asked


def test_the_commit_and_files_are_asked_once_without_a_token_and_a_recorded_commit_is_kept() -> None:
    latest = lib.hub_lib.HF_DATASET_API + "HuggingFaceTB/smoltalk2?blobs=true"
    pinned = lib.hub_lib.HF_DATASET_API + f"HuggingFaceTB/smoltalk2/revision/{SHA}?blobs=true"
    files = [sibling("SFT/a.parquet")]
    fetch, asked = hub({latest: {"sha": "b" * 40, "siblings": files}, pinned: {"sha": SHA, "siblings": files}})
    assert lib.hub_commit(SMOL, None, fetch) == ("b" * 40, files) and asked == [latest]
    assert lib.hub_commit(SMOL, SHA, fetch) == (SHA, files) and asked == [latest, pinned]


@pytest.mark.parametrize("answer, revision, message", [
    ({"sha": SHA, "gated": "manual"}, None, r"the dataset repo HuggingFaceTB/smoltalk2 is gated \(manual\); "
                                            "schu-colab never uses a Hugging Face token, so only public ungated "
                                            "dataset repos are read"),
    ({"sha": SHA, "private": True}, None, "is private; schu-colab never uses a Hugging Face token"),
    (http_error(401), None, r"lists no public dataset repo HuggingFaceTB/smoltalk2 \(HTTP 401\)"),
    (http_error(404), SHA, rf"does not list the commit {SHA} .* \(HTTP 404\).*prune the teacher again"),
    ({"siblings": []}, None, "lists no commit for the dataset repo"),
    ({"sha": "c" * 40}, SHA, f"lists no commit {SHA} for the dataset repo"),
])
def test_gated_private_unknown_and_commitless_repos_are_refused(answer: Any, revision: str | None,
                                                                message: str) -> None:
    fetch, _ = hub({lib.hub_info_url(SMOL, revision): answer})
    with pytest.raises(ValueError, match=message):
        lib.hub_commit(SMOL, revision, fetch)


def test_an_unreachable_hub_api_is_never_read_as_public() -> None:
    fetch, _ = hub({lib.hub_info_url(SMOL): TimeoutError("timed out")})
    with pytest.raises(lib.hub_lib.HubUnreachable, match="check the VM's network and run the same command again"):
        lib.hub_commit(SMOL, None, fetch)


@pytest.mark.parametrize("code", [429, 500, 502, 503])
def test_a_busy_or_failing_hub_is_unreachable_not_a_refusal(code: int) -> None:
    fetch, _ = hub({lib.hub_info_url(SMOL): http_error(code), lib.hub_info_url(SMOL, SHA): http_error(code)})
    for revision in (None, SHA):
        with pytest.raises(lib.hub_lib.HubUnreachable, match=rf"did not answer .*HTTP {code}\); run the same command "
                                                             "again later"):
            lib.hub_commit(SMOL, revision, fetch)


def test_a_forbidden_repo_is_refused() -> None:
    fetch, _ = hub({lib.hub_info_url(SMOL): http_error(403)})
    with pytest.raises(ValueError, match=r"lists no public dataset repo HuggingFaceTB/smoltalk2 \(HTTP 403\)"):
        lib.hub_commit(SMOL, None, fetch)


def test_the_files_are_the_train_split_under_the_subfolder_sorted() -> None:
    siblings = [sibling(".gitattributes"), sibling("README.md"), sibling("data/test-0.parquet"),
                sibling("data/train-1.parquet", 7, lfs=True), sibling("data/train-0.parquet", 5),
                sibling("other/train-0.parquet")]
    files, split = lib.hub_files(lib.hub_address("hf:o/r/data"), siblings)
    assert split == "train" and files == [lib.HubFile("data/train-0.parquet", 5, "parquet"),
                                          lib.HubFile("data/train-1.parquet", 7, "parquet")]
    files, split = lib.hub_files(SMOL, [sibling("SFT/b_no_think-00000-of-00001.parquet"), sibling("SFT/a.parquet")])
    assert split is None and [file.name for file in files] == ["SFT/a.parquet", "SFT/b_no_think-00000-of-00001.parquet"]
    files, split = lib.hub_files(TOME, [sibling("the_tome.jsonl"), sibling("x/validation.json")])
    assert split == "validation" and files == [lib.HubFile("x/validation.json", 100, "jsonl")]
    assert lib.split_of("interval/data.parquet") is None and lib.split_of("eval_set.json") == "test"
    files, _ = lib.hub_files(lib.hub_address("hf:o/r"), [sibling("data/a.parquet"), sibling("data/dataset_info.json"),
                                                         sibling("state.json"), sibling("dataset_infos.json")])
    assert [file.name for file in files] == ["data/a.parquet"]


@pytest.mark.parametrize("address, siblings, message", [
    ("hf:o/r/none", [sibling("data/a.parquet")], "the repo o/r has no files under none/"),
    ("hf:o/r", [], "the repo o/r has no files$"),
    ("hf:o/r", [sibling("a.parquet"), sibling("b.jsonl")], r"both parquet and JSON lines files \(a.parquet, b.jsonl\); "
                                                           "give hf:o/r/SUBFOLDER"),
    ("hf:o/r", [sibling("a.parquet", None)], "the Hub API lists no size for a.parquet"),
    ("hf:o/r", [sibling("a.csv"), sibling("README.md")], r"parquet and JSON lines files \(.parquet, .jsonl, .json\) "
                                                         r"only, and it holds a.csv; download it with a recipe hf item "
                                                         r"\{repo: o/r, type: dataset, dest: /content/data/\}"),
    ("hf:schuler/TinyStories4PascalTxt", [sibling("tinystories.txt.zip")],
     r"it holds tinystories.txt.zip; download it with its dataset recipe, `schu-colab setup NAME "
     r"recipes/dataset-tinystories4pascaltxt.yaml`"),
    ("hf:o/r", [sibling("README.md")], "it holds no data files"),
])
def test_a_repo_without_one_kind_of_parquet_or_json_lines_files_is_refused(address: str, siblings: list[Any],
                                                                           message: str) -> None:
    with pytest.raises(ValueError, match=message):
        lib.hub_files(lib.hub_address(address), siblings)


def test_every_dataset_recipe_repo_names_its_recipe() -> None:
    found = {}
    for path in sorted((ROOT / "recipes").glob("dataset-*.yaml")):
        for item in yaml.safe_load(path.read_text(encoding="utf-8"))["hf"]:
            found[item["repo"]] = path.name
    assert lib.DATASET_RECIPES == found


# -- reading ----------------------------------------------------------------------------------------

def test_row_groups_are_read_only_where_the_rows_lie() -> None:
    assert lib.row_group_slices([10, 10, 10], 0, 4) == [(0, 0, 4)]
    assert lib.row_group_slices([10, 10, 10], 5, 12) == [(0, 5, 10), (1, 0, 7)]
    assert lib.row_group_slices([10, 10, 10], 10, 100) == [(1, 0, 10), (2, 0, 10)]
    assert lib.row_group_slices([10], 20, 5) == [] and lib.row_group_slices([10], 0, 0) == []


def test_parquet_rows_come_from_as_many_files_as_a_typical_first_row_group_asks_for() -> None:
    groups = [((1000, 19_000_000), (1000, 19_000_000))] * 150
    quotas, how = lib.parquet_quotas(groups, [1] * 150, 3000)
    assert {index: quota for index, quota in enumerate(quotas) if quota} == {0: 1000, 50: 1000, 100: 1000}
    assert how.endswith(": 3 of 150 files, spread evenly in name order (a typical first row group holds 1,000 rows, "
                        "and each share is read in whole row groups)")
    assert lib.read_size(groups, quotas) == (57_000_000, 3)
    assert lib.max_rows_line(3000, 3000, quotas, "how").endswith("how (shares of 1,000 to 1,000)")
    assert lib.parquet_quotas([((10, 1),), ((10, 1),), ((5, 1),)], [1, 1, 1], 20)[0] == [10, 10, 0]
    quotas, how = lib.parquet_quotas([((10, 1),), ((1, 1),), ((10, 1),)], [1, 1, 1], 15)  # files 0 and 1 hold 11
    assert quotas == [7, 1, 7] and "spread evenly" not in how
    assert lib.parquet_quotas([((10, 1),)] * 2, [1, 1], 5) == ([5, 0], "from the start of its one file: 1 of 2 files, "
                                                                      "spread evenly in name order (a typical first row "
                                                                      "group holds 10 rows, and each share is read in "
                                                                      "whole row groups)")
    assert lib.size_problem(lib.MAX_READ_BYTES, 3, 9) is None and "would read" in lib.size_problem(lib.MAX_READ_BYTES + 1, 3, 9)


def test_json_lines_are_read_from_the_start_and_reading_stops_at_the_count() -> None:
    read: list[int] = []

    def lines() -> Iterator[bytes]:
        for number, line in enumerate([b'{"a": 1}\n', b"\n", b'{"a": 2}\n', b'{"a": 3}\n', b"[4]\n"]):
            read.append(number)
            yield line

    assert list(lib.jsonl_rows(lines(), 1, 2, "f.jsonl")) == [{"a": 2}, {"a": 3}] and read == [0, 1, 2, 3]
    assert list(lib.jsonl_rows(iter([]), 0, 5, "f.jsonl")) == [] and list(lib.jsonl_rows(lines(), 0, 0, "f")) == []
    with pytest.raises(lib.HubReadError, match="f.jsonl line 5 holds list, not a JSON object"):
        list(lib.jsonl_rows(lines(), 0, 9, "f.jsonl"))
    with pytest.raises(lib.HubReadError, match="f.jsonl line 2 is not JSON"):
        list(lib.jsonl_rows(iter(['{"a": 1}', "{oops"]), 0, 9, "f.jsonl"))
    with pytest.raises(lib.HubReadError, match="f.json is a JSON array, not JSON lines") as caught:
        list(lib.jsonl_rows(iter([b"\n", b'  [{"a": 1},\n', b'{"a": 2}]\n']), 0, 9, "f.json"))
    assert not caught.value.network


FILES = [lib.HubFile("a.jsonl", 300, "jsonl"), lib.HubFile("b.jsonl", 100, "jsonl")]


def fake_files(monkeypatch: pytest.MonkeyPatch, content: dict[str, list[dict[str, Any]]], fail_after: int | None = None,
               calls: list[Any] | None = None) -> None:
    def read_hub_file(repo: str, revision: str, file: Any, skip: int, count: int) -> Iterator[dict[str, Any]]:
        if calls is not None:
            calls.append((file.name, skip, count))
        for index, row in enumerate(content[file.name][skip:skip + count]):
            if fail_after is not None and index == fail_after:
                raise ConnectionError("connection reset")
            yield row

    monkeypatch.setattr(lib, "read_hub_file", read_hub_file)


def test_hub_rows_follow_the_quotas_and_count_what_each_file_gave(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[Any] = []
    fake_files(monkeypatch, {"a.jsonl": [{"i": n} for n in range(2)], "b.jsonl": [{"i": 10 + n} for n in range(9)]},
               calls=calls)
    taken = [0, 0]
    rows = list(lib.read_hub_rows("o/r", SHA, FILES, [4, 2], taken))
    assert rows == [{"i": 0}, {"i": 1}, *({"i": 10 + n} for n in range(4))] and taken == [2, 4]
    assert calls == [("a.jsonl", 0, 4), ("b.jsonl", 0, 4)]


def test_a_failure_mid_read_names_the_file_and_survives_the_datasets_wrapper(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_files(monkeypatch, {"a.jsonl": [{"i": n} for n in range(9)], "b.jsonl": []}, fail_after=3)
    with pytest.raises(lib.HubReadError) as caught:
        list(lib.read_hub_rows("o/r", SHA, FILES, [5, 0], [0, 0]))
    assert str(caught.value) == (f"reading a.jsonl at commit {SHA} failed after 3 rows (ConnectionError: connection "
                                 "reset)") and caught.value.network
    try:
        try:
            raise caught.value
        except lib.HubReadError as error:
            raise RuntimeError("An error occurred while generating the dataset") from error
    except RuntimeError as wrapped:
        assert lib.read_failure(wrapped) == f"{caught.value}; nothing was kept: run the same command again"


class ArrowInvalid(ValueError):
    pass


class RemoteDisconnected(Exception):
    pass


RemoteDisconnected.__module__ = "requests.exceptions"


def wrapped(error: BaseException) -> RuntimeError:
    try:
        try:
            raise error
        except BaseException as inner:
            raise RuntimeError("An error occurred while generating the dataset") from inner
    except RuntimeError as outer:
        return outer


def test_only_failures_that_may_pass_say_to_run_again() -> None:
    assert lib.read_failure(wrapped(ArrowInvalid("cannot cast string to int64"))) == (
        "the rows read cannot be stored as one dataset (ArrowInvalid: cannot cast string to int64); nothing was kept: "
        + lib.DOWNLOAD_ADVICE)
    assert lib.read_failure(wrapped(RemoteDisconnected("gone"))) == (
        "RemoteDisconnected: gone; nothing was kept: run the same command again")
    assert lib.read_failure(wrapped(TimeoutError("slow"))) == "TimeoutError: slow; nothing was kept: run the same command again"
    assert lib.read_failure(wrapped(lib.HubReadError("f.json is a JSON array"))).endswith(lib.DOWNLOAD_ADVICE)
    assert lib.network_error(ConnectionError()) and lib.network_error(RemoteDisconnected())
    assert not lib.network_error(ArrowInvalid()) and not lib.network_error(KeyError("x"))


# -- the record and the run checks ------------------------------------------------------------------

def read_record(revision: str = SHA, taken: tuple[int, int] = (6, 4)) -> dict[str, Any]:
    return lib.hub_read(SMOL, revision, 10, [lib.HubFile("SFT/a.parquet", 300, "parquet"),
                                             lib.HubFile("SFT/b.parquet", 100, "parquet")],
                        [50, 4], [6, 4], list(taken), "how")


def test_the_hub_record_names_the_commit_and_the_rows_from_each_file() -> None:
    record = lib.hub_record(read_record(taken=(10, 0)), 10)
    assert record["source"] == "hf:HuggingFaceTB/smoltalk2/SFT" and record["revision"] == SHA
    assert (record["rows"], record["files"], record["bytes"], record["taken"]) == (10, 1, 300, {"SFT/a.parquet": 10})
    assert record["held_out"]["count"] == 1 and record["scope"] == "data files read"
    assert lib.dataset_change(record, lib.hub_record(read_record(taken=(10, 0)), 10)) is None
    other = lib.hub_record(read_record(revision="b" * 40, taken=(10, 0)), 10)
    change = lib.dataset_change(record, other)
    assert change and f"of hf:HuggingFaceTB/smoltalk2/SFT at commit {SHA}" in change and "b" * 40 in change
    change = lib.dataset_change(lib.hub_record(read_record(taken=(6, 4)), 10),
                                {**lib.hub_record(read_record(taken=(6, 4)), 10), "taken": {"SFT/a.parquet": 10}})
    assert change and "; SFT/a.parquet: 6 rows then, 10 now; SFT/b.parquet: 4 rows then, 0 now; the held-out" in change


def test_a_folder_record_never_matches_a_hub_record(tmp_path: Path) -> None:
    (tmp_path / "SFT").mkdir()
    (tmp_path / "SFT" / "a.parquet").write_bytes(b"x" * 300)
    folder = lib.dataset_record(tmp_path, 10, [tmp_path / "SFT" / "a.parquet"])
    hub_record = lib.hub_record(read_record(taken=(10, 0)), 10)
    assert {key: folder[key] for key in ("rows", "files", "bytes", "signature")} == {
        key: hub_record[key] for key in ("rows", "files", "bytes", "signature")}
    assert lib.dataset_change(folder, hub_record) and lib.dataset_change(hub_record, folder)


def write_report(folder: Path, name: str, data: str, dataset: dict[str, Any]) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    report = {"data": data, "layout": {"format": "messages", "column": "messages"}, "max_rows": 10, "dataset": dataset}
    (folder / name).write_text(json.dumps(report), encoding="utf-8")
    return folder / name


def test_a_model_report_pins_the_commit_and_check_run_compares_it(tmp_path: Path) -> None:
    record = lib.hub_record(read_record(), 10)
    teacher, pruned, trained = tmp_path / "teacher", tmp_path / "pruned", tmp_path / "trained"
    teacher.mkdir()
    path = write_report(pruned, "prune.json", str(SMOL), record)
    write_report(trained, "train.json", "/content/data/smoltalk2", lib.dataset_record(tmp_path, 10))
    assert lib.recorded_revision([teacher, trained, pruned], SMOL) == (SHA, path)
    assert lib.recorded_revision([teacher, pruned], TOME) is None
    assert lib.recorded_revision([pruned], Path("/content/data/smoltalk2")) is None
    layout = lib.Layout("messages", "messages")
    assert lib.check_run(pruned, SMOL, layout, 10, record) == path
    with pytest.raises(SystemExit, match=r"pass --data hf:HuggingFaceTB/smoltalk2/SFT \(now /content/data/x\)"):
        lib.check_run(pruned, Path("/content/data/x"), layout, 10, record)
    with pytest.raises(SystemExit, match=r"pass --data /content/data/smoltalk2 \(now hf:HuggingFaceTB/smoltalk2/SFT\)"):
        lib.check_run(trained, SMOL, layout, 10, record)
    with pytest.raises(SystemExit, match="the dataset is not the one that run read"):
        lib.check_run(pruned, SMOL, layout, 10, lib.hub_record(read_record(revision="b" * 40), 10))


def test_models_read_at_different_commits_are_refused_naming_each(tmp_path: Path) -> None:
    first = write_report(tmp_path / "a", "prune.json", str(SMOL), lib.hub_record(read_record(), 10))
    write_report(tmp_path / "b", "train.json", str(SMOL), lib.hub_record(read_record(revision="b" * 40), 10))
    with pytest.raises(ValueError, match=rf"the models read hf:HuggingFaceTB/smoltalk2/SFT at different commits "
                                         rf"\({tmp_path / 'a'}: commit {SHA}; {tmp_path / 'b'}: commit {'b' * 40}\).*"
                                         "evaluate them in separate runs"):
        lib.recorded_revision([tmp_path / "a", tmp_path / "b"], SMOL)
    assert lib.recorded_revision([tmp_path / "a", tmp_path / "a"], SMOL) == (SHA, first)


def test_open_rows_refuses_another_data_or_max_rows_before_any_read(tmp_path: Path,
                                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    write_report(tmp_path / "pruned", "prune.json", str(SMOL), lib.hub_record(read_record(), 10))
    monkeypatch.setattr(lib, "open_hub", lambda *args: pytest.fail("read the Hub"))
    monkeypatch.setattr(lib, "open_dataset", lambda *args: pytest.fail("read the folder"))
    for data, rows, message in ((SMOL, 20, r"pass --max-rows 10 \(now 20\)"),
                                (Path("/content/data/x"), 10, r"pass --data hf:HuggingFaceTB/smoltalk2/SFT")):
        args = types.SimpleNamespace(data=data, max_rows=rows, format=None, column=None)
        with pytest.raises(SystemExit, match=message):
            lib.open_rows(args, [tmp_path / "pruned"])


def test_resume_refuses_a_checkpoint_of_another_commit() -> None:
    record = lib.hub_record(read_record(), 10)
    saved = {"data": str(SMOL), "max_rows": 10, "dataset": record}
    assert lib.resume_conflicts(saved, {**saved}) == []
    found = lib.resume_conflicts(saved, {**saved, "dataset": lib.hub_record(read_record(revision="b" * 40), 10)})
    assert len(found) == 1 and "at commit " + "b" * 40 in found[0]


def test_the_cache_key_changes_with_what_decides_the_rows() -> None:
    files = [lib.HubFile("SFT/a.parquet", 300, "parquet")]
    key = lib.hub_cache_key(SMOL, SHA, 100, files)
    assert key.startswith("HuggingFaceTB--smoltalk2-") and key == lib.hub_cache_key(SMOL, SHA, 100, list(files))
    assert len({key, lib.hub_cache_key(SMOL, "b" * 40, 100, files), lib.hub_cache_key(SMOL, SHA, 101, files),
                lib.hub_cache_key(lib.hub_address("hf:HuggingFaceTB/smoltalk2"), SHA, 100, files),
                lib.hub_cache_key(SMOL, SHA, 100, [lib.HubFile("SFT/a.parquet", 301, "parquet")])}) == 5


# -- open_hub with a fake datasets library -----------------------------------------------------------

class Rows(list):  # type: ignore[type-arg]
    def save_to_disk(self, path: str) -> None:
        Path(path).mkdir(parents=True)
        (Path(path) / "rows.json").write_text(json.dumps(self), encoding="utf-8")


@pytest.fixture
def fake_datasets(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Any]:
    """A datasets module whose ``from_generator`` runs the generator and records its ``features``; and a Hub API
    answering for SMOL and TOME at :data:`SHA`."""
    seen: dict[str, Any] = {"features": []}
    module = types.ModuleType("datasets")
    module.config = types.SimpleNamespace(HF_DATASETS_CACHE=str(tmp_path / "cache"))  # type: ignore[attr-defined]

    def from_generator(generator: Any, features: Any, cache_dir: str, gen_kwargs: dict[str, Any]) -> Rows:
        seen["features"].append(features)
        assert all(not isinstance(value, list) for value in gen_kwargs.values())
        return Rows(generator(**gen_kwargs))

    module.Dataset = types.SimpleNamespace(from_generator=from_generator)  # type: ignore[attr-defined]
    module.load_from_disk = lambda path: Rows(json.loads((Path(path) / "rows.json").read_text(encoding="utf-8")))  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "datasets", module)
    answers = {lib.hub_info_url(TOME): {"sha": SHA, "siblings": [sibling("a.jsonl", 300), sibling("b.jsonl", 100)]},
               lib.hub_info_url(SMOL): {"sha": SHA, "siblings": [sibling("SFT/a.parquet", 300),
                                                                  sibling("SFT/b.parquet", 100)]}}
    fetch, seen["asked"] = hub(answers)
    monkeypatch.setattr(lib.hub_lib, "fetch_json", fetch)
    seen["cache"] = tmp_path / "cache" / lib.HUB_CACHE
    return seen


def test_open_hub_reads_once_and_a_second_run_takes_the_kept_rows(
        fake_datasets: dict[str, Any], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    calls: list[Any] = []
    fake_files(monkeypatch, {"a.jsonl": [{"t": f"a{n}"} for n in range(2)],
                             "b.jsonl": [{"t": f"b{n}"} for n in range(9)]}, calls=calls)
    rows, record = lib.open_hub(TOME, 8)
    assert [row["t"] for row in rows] == ["a0", "a1", "b0", "b1", "b2", "b3", "b4", "b5"]
    assert calls == [("a.jsonl", 0, 6), ("b.jsonl", 0, 6)] and fake_datasets["features"] == [None]
    assert record["revision"] == SHA and record["taken"] == {"a.jsonl": 2, "b.jsonl": 6} and record["rows"] == 8
    log = capsys.readouterr().out
    assert f"hf:arcee-ai/The-Tome: commit {SHA} (the repo's latest); 2 JSON lines files, 400 bytes" in log
    assert ("--max-rows 8: 8 rows read from the start of each of 2 files, by their sizes (JSON lines files record no "
            "row count: each file is read from its start) (shares of 2 to 6)") in log
    kept = sorted(path.name for path in fake_datasets["cache"].iterdir())
    assert kept == [lib.hub_cache_key(TOME, SHA, 8, FILES)]
    calls.clear()
    again, same = lib.open_hub(TOME, 8)
    assert again == rows and same == record and calls == [] and len(fake_datasets["features"]) == 1
    assert "the rows of an earlier read with --max-rows 8 at this commit, kept in" in capsys.readouterr().out
    assert len(fake_datasets["asked"]) == 2


def test_open_hub_shares_parquet_rows_by_footer_counts_and_refuses_other_columns(
        fake_datasets: dict[str, Any], monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
        capsys: pytest.CaptureFixture[str]) -> None:
    columns = {"messages": "list<...>", "source": "string"}
    footers = {"SFT/a.parquet": lib.Footer(30, columns, ((4, 400), (26, 2600)), "features-a"),
               "SFT/b.parquet": lib.Footer(10, dict(reversed(columns.items())), ((4, 400), (6, 600)), "features-b")}
    monkeypatch.setattr(lib, "parquet_footer", lambda repo, revision, name: footers[name])
    fake_files(monkeypatch, {"SFT/a.parquet": [{"n": n} for n in range(30)],
                             "SFT/b.parquet": [{"n": 100 + n} for n in range(10)]})
    pinned = (SHA, tmp_path / "prune.json")
    fake_datasets["asked"].clear()
    monkeypatch.setattr(lib.hub_lib, "fetch_json", hub({lib.hub_info_url(SMOL, SHA): {
        "sha": SHA, "siblings": [sibling("SFT/a.parquet", 300), sibling("SFT/b.parquet", 100)]}})[0])
    rows, record = lib.open_hub(SMOL, 8, pinned)
    assert record["taken"] == {"SFT/a.parquet": 6, "SFT/b.parquet": 2} and fake_datasets["features"] == ["features-a"]
    files = [lib.HubFile("SFT/a.parquet", 300, "parquet"), lib.HubFile("SFT/b.parquet", 100, "parquet")]
    folder = fake_datasets["cache"] / lib.hub_cache_key(SMOL, SHA, 8, files)
    read = json.loads((folder / "read.json").read_text(encoding="utf-8"))
    assert [item["rows"] for item in read["files"]] == [30, 10] and read["how"].endswith("by their row counts")
    assert "reading 3,400 bytes: 3 row groups of 2 files" in capsys.readouterr().out
    footers["SFT/b.parquet"] = lib.Footer(10, {"messages": "list<...>", "source": "int64"}, ((10, 500),), None)
    with pytest.raises(SystemExit, match=r"the files do not share their columns: column source is string in "
                                         r"SFT/a.parquet, int64 in SFT/b.parquet"):
        lib.open_hub(SMOL, 9, pinned)
    footers["SFT/b.parquet"] = lib.Footer(10, {"text": "string"}, ((10, 500),), None)
    with pytest.raises(SystemExit, match=r"SFT/a.parquet has messages, source, SFT/b.parquet has text"):
        lib.open_hub(SMOL, 9, pinned)
    footers["SFT/b.parquet"] = lib.Footer(10, columns, ((4, lib.MAX_READ_BYTES), (6, 1)), None)
    with pytest.raises(SystemExit, match=r"--max-rows 10 would read 2,147,48\d,\d+ bytes of row groups from 2 files, "
                                         "more than 2,147,483,648"):
        lib.open_hub(SMOL, 10, pinned)
    (folder / "read.json").unlink()
    with pytest.raises(SystemExit, match=rf"{folder} holds no complete read .*: remove it \(rm -rf {folder}\)"):
        lib.open_hub(SMOL, 8, pinned)


def test_a_network_failure_keeps_nothing_and_says_what_to_run(fake_datasets: dict[str, Any],
                                                              monkeypatch: pytest.MonkeyPatch) -> None:
    fake_files(monkeypatch, {"a.jsonl": [{"t": n} for n in range(9)], "b.jsonl": []}, fail_after=2)
    with pytest.raises(SystemExit) as caught:
        lib.open_hub(TOME, 5)
    assert str(caught.value) == (f"--data hf:arcee-ai/The-Tome: reading a.jsonl at commit {SHA} failed after 2 rows "
                                 "(ConnectionError: connection reset); nothing was kept: run the same command again")
    assert list(fake_datasets["cache"].iterdir()) == []


def test_a_new_read_removes_the_temporary_folders_a_killed_read_left(fake_datasets: dict[str, Any],
                                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    fake_files(monkeypatch, {"a.jsonl": [{"t": n} for n in range(9)], "b.jsonl": [{"t": n} for n in range(9)]})
    stale = fake_datasets["cache"] / (lib.hub_cache_key(TOME, SHA, 4, FILES) + ".tmp-99999")
    (stale / "build").mkdir(parents=True)
    lib.open_hub(TOME, 4)
    assert sorted(path.name for path in fake_datasets["cache"].iterdir()) == [lib.hub_cache_key(TOME, SHA, 4, FILES)]


def test_open_hub_stops_on_a_refused_repo_before_reading(fake_datasets: dict[str, Any],
                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lib.hub_lib, "fetch_json", hub({lib.hub_info_url(TOME): {"sha": SHA, "gated": "auto"}})[0])
    fake_files(monkeypatch, {})
    with pytest.raises(SystemExit, match="--data hf:arcee-ai/The-Tome: the dataset repo arcee-ai/The-Tome is gated"):
        lib.open_hub(TOME, 5)


# -- the shared hub folder --------------------------------------------------------------------------

def test_the_script_folders_sync_the_shared_hub_folder_first(fake_vm: dict[str, Any],
                                                             capsys: pytest.CaptureFixture[str]) -> None:
    assert distill.FOLDER.shared == benchmark.FOLDER.shared == ("hub",)
    assert '"data/hub/*.py"' in (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert cli.main(["distill", "vm1", "prune", "--json", "--", "--model", "m", "--out", "o", "--data", "d"]) == 0
    assert [(local, remote) for local, remote, _ in fake_vm["synced"]] == [
        (str(scripts.data_folder("hub")), "/content/.schu-colab/hub"), (str(distill.FOLDER.local()), distill.REMOTE_DIR)]


def test_a_library_that_fails_to_load_leaves_no_module_behind(tmp_path: Path) -> None:
    (tmp_path / "broken_lib.py").write_text("raise ImportError('no')\n", encoding="utf-8")

    class Broken(scripts.ScriptFolder):
        def local(self) -> Path:
            return tmp_path

    with pytest.raises(ImportError):
        scripts.library(Broken("broken", "broken_lib"))
    assert "schu_colab_broken_lib" not in sys.modules


def test_the_scripts_import_the_hub_folder_in_the_vm_layout(tmp_path: Path) -> None:
    remote = tmp_path / ".schu-colab"
    for name in ("distill", "benchmark", "hub"):
        shutil.copytree(scripts.data_folder(name), remote / name, ignore=shutil.ignore_patterns("__pycache__"))
    for folder, script in (("distill", "prune"), ("benchmark", "benchmark")):
        result = subprocess.run([sys.executable, "-B", str(remote / folder / f"{script}.py"), "--help"],
                                capture_output=True, text=True, timeout=60, encoding="utf-8", cwd=tmp_path)
        assert result.returncode == 0 and f"usage: {script}.py" in result.stdout, result.stderr
    shutil.rmtree(remote / "hub")
    result = subprocess.run([sys.executable, "-B", str(remote / "distill" / "prune.py"), "--help"],
                            capture_output=True, text=True, timeout=60, encoding="utf-8", cwd=tmp_path)
    assert result.returncode == 1 and "No module named 'hub_lib'" in result.stderr
