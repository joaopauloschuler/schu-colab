"""``schu-colab distill``: the shipped scripts' standard-library part (arguments, help, the pure logic), the
recipe, and the command with faked transfer and job functions. No torch here: the VM-only parts are not run."""

from __future__ import annotations

import json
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


def test_sharegpt_rows_become_chat_messages() -> None:
    row = {"conversations": [{"from": "system", "value": "Be brief."}, {"from": "human", "value": "Hi"},
                             {"from": "gpt", "value": "Hello."}, {"from": "tool", "value": "x"},
                             {"from": "user", "value": "  "}, {"from": "assistant", "value": "Bye."}]}
    assert lib.to_messages(row) == [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"},
                                    {"role": "assistant", "content": "Hello."}, {"role": "assistant", "content": "Bye."}]
    with pytest.raises(ValueError, match="no 'conversations' list of .from, value. .its keys: text"):
        lib.to_messages({"text": "plain"})
    with pytest.raises(ValueError, match="no message with text"):
        lib.to_messages({"conversations": [{"from": "human", "value": ""}]})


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


# -- the recipe -------------------------------------------------------------------------------------

def test_the_smollm2_recipe_lays_out_the_model_and_the_dataset() -> None:
    recipe = load_recipe(ROOT / "recipes" / "distill-smollm2-135m.yaml")
    assert recipe.description
    assert [(item.repo, item.type, item.file, item.dest) for item in recipe.hf] == [
        ("HuggingFaceTB/SmolLM2-135M-Instruct", "model", None, "/content/models/"),
        ("mlabonne/FineTome-100k", "dataset", None, "/content/data/")]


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
    assert cli.main(["distill", "vm1", "train", "--", "--help"]) == 2 and set(fake_vm) == {"parses"}


def test_the_session_api_starts_the_same_job(fake_vm: dict[str, Any]) -> None:
    from schu_colab.ssh import Session
    job = Session("vm1").distill("prune", PRUNE_ARGS, id="p1")
    assert job.id == "p1" and fake_vm["start"][0][2].endswith("/prune.py")
    with pytest.raises(SchuColabError, match="no distill script 'train'"):
        Session("vm1").distill("train")
