"""``schu-colab presets``: the listing, one preset, an unknown name, and the options kept next to the presets."""

from __future__ import annotations

import json
import subprocess
from typing import Any

import pytest

from schu_colab import cli, machine_setup, presets, presets_command
from schu_colab.errors import SchuColabError

UNSLOTH_LABELS = ("check for an NVIDIA GPU", "datasets==4.3.0, sentencepiece, protobuf, hf tools",
                  "unsloth, unsloth_zoo and their libraries, --no-deps", "install-kernels", "torchao>=0.16.0, --no-deps",
                  "transformers==4.57.6", "trl==0.22.2, --no-deps")
LM_EVAL_LABELS = ("constraints: every package of the image", "lm-eval[hf]==0.4.13 under those constraints",
                  "import check, packages unchanged")


@pytest.fixture(autouse=True)
def _no_process(monkeypatch: pytest.MonkeyPatch) -> None:
    """The command is local: any process start fails the test."""
    def refuse(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("schu-colab presets started a process")

    monkeypatch.setattr(subprocess, "Popen", refuse)
    monkeypatch.setattr("schu_colab.process.run_command", refuse)


def test_every_preset_has_a_description_and_is_listed() -> None:
    listed = presets_command.list_presets()
    assert [found["name"] for found in listed] == list(presets.PRESETS)
    assert presets.PRESETS == tuple(presets.REGISTRY)
    for name in presets.PRESETS:
        assert presets.preset(name).name == name, f"preset {name} builds another preset"
        assert presets.preset(name).description.strip(), f"preset {name} has no description"
    assert all(found["description"] and found["items"] for found in listed)


def test_presets_json_lists_name_description_options_and_items(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["presets", "--json"]) == 0
    document = json.loads(capsys.readouterr().out)
    assert document["ok"] is True and document["command"] == "presets"
    comfyui, webgl, lazarus, unsloth, lm_eval = document["presets"]
    assert set(comfyui) == {"name", "description", "options", "items"}
    assert comfyui["name"] == "comfyui" and comfyui["description"] == presets.COMFYUI_DESCRIPTION
    assert comfyui["options"] == [{"flag": "--nodes", "value": "OWNER/REPO[@REF],...",
                                   "description": presets.NODES.description}]
    assert comfyui["items"] == [{"section": "git", "label": "git ComfyUI"}]
    assert webgl == {"name": "gpu-webgl", "description": presets.GPU_WEBGL_DESCRIPTION, "options": [],
                     "items": [{"section": "run", "label": "run NVIDIA Vulkan and EGL vendor files"}]}
    assert lazarus == {"name": "lazarus", "description": presets.LAZARUS_DESCRIPTION, "options": [],
                       "items": [{"section": "apt", "label": f"apt {package} (with recommends)"}
                                 for package in ("fpc", "fpc-source", "lazarus", "git-lfs", "subversion", "zip", "unzip")]}
    assert unsloth == {"name": "unsloth", "description": presets.UNSLOTH_DESCRIPTION, "options": [],
                       "items": [{"section": "run", "label": f"run unsloth: {what}"} for what in UNSLOTH_LABELS]}
    assert lm_eval == {"name": "lm-eval", "description": presets.LM_EVAL_DESCRIPTION, "options": [],
                       "items": [{"section": "run", "label": f"run lm-eval: {what}"} for what in LM_EVAL_LABELS]}


def test_presets_text_has_one_block_per_preset(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["presets"]) == 0
    blocks = capsys.readouterr().out.rstrip("\n").split("\n\n")
    assert len(blocks) == len(presets.PRESETS)
    comfyui = blocks[0].splitlines()
    assert comfyui[0] == "comfyui" and comfyui[1] == f"  {presets.COMFYUI_DESCRIPTION}"
    assert f"    --nodes OWNER/REPO[@REF],...  {presets.NODES.description}" in comfyui
    assert comfyui[-2:] == ["    git ComfyUI", "  use: schu-colab setup NAME --preset comfyui [--nodes OWNER/REPO[@REF],...]"]
    assert blocks[1].splitlines() == ["gpu-webgl", f"  {presets.GPU_WEBGL_DESCRIPTION}", "  installs:",
                                      "    run NVIDIA Vulkan and EGL vendor files",
                                      "  use: schu-colab setup NAME --preset gpu-webgl"]
    assert blocks[2].splitlines() == ["lazarus", f"  {presets.LAZARUS_DESCRIPTION}", "  installs:",
                                      *(f"    apt {package} (with recommends)" for package in presets.LAZARUS_APT),
                                      "  use: schu-colab setup NAME --preset lazarus"]
    assert blocks[3].splitlines() == ["unsloth", f"  {presets.UNSLOTH_DESCRIPTION}", "  installs:",
                                      *(f"    run unsloth: {what}" for what in UNSLOTH_LABELS),
                                      "  use: schu-colab setup NAME --preset unsloth"]
    assert blocks[4].splitlines() == ["lm-eval", f"  {presets.LM_EVAL_DESCRIPTION}", "  installs:",
                                      *(f"    run lm-eval: {what}" for what in LM_EVAL_LABELS),
                                      "  use: schu-colab setup NAME --preset lm-eval"]


def test_one_preset_unsloth(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["presets", "unsloth"]) == 0
    assert capsys.readouterr().out.splitlines()[:2] == ["unsloth", f"  {presets.UNSLOTH_DESCRIPTION}"]
    for words in ("GPU session", "--no-deps", "Downloads no model", "install-kernels", "transformers 4.57.6",
                  "datasets 4.3.0", "huggingface_hub below 1.0", "gradio, gradio-client and diffusers",
                  "win over a recipe's pip items", "before installing any of its packages"):
        assert words in presets.UNSLOTH_DESCRIPTION


def test_the_lm_eval_preset_installs_under_constraints_of_the_image_versions() -> None:
    recipe = presets.preset("lm-eval")
    assert recipe.run == presets.LM_EVAL_RUN and not (recipe.apt or recipe.pip or recipe.git or recipe.hf)
    write, install, check = presets.LM_EVAL_RUN
    assert f"pip list --format=freeze > {presets.LM_EVAL_DIR}/freeze.txt" in write and presets.LM_EVAL_WRITER in write
    assert install.splitlines()[1] == (f"pip install -q -c {presets.LM_EVAL_CONSTRAINTS} "
                                       f"'lm-eval[hf]=={presets.LM_EVAL_VERSION}'")
    assert presets.LM_EVAL_CHECKER in check and "import lm_eval, lm_eval.models.huggingface" in check
    assert repr(presets.LM_EVAL_PROTECTED) in check and "assert not core" in check and "assert not others" in check
    for words in ("constraints file", "every package of the image", "fails rather than change", "lm_eval imports",
                  "schu-colab benchmark NAME", "Downloads no model or dataset"):
        assert words in presets.LM_EVAL_DESCRIPTION


FREEZE = """torch==2.14.1+cu130
huggingface_hub==1.33.0
lm_eval==0.4.13
-e git+https://example.org/x.git#egg=x
mypkg @ file:///tmp/mypkg.whl
Numpy==2.4.6
"""


def test_the_constraint_writer_keeps_every_pinned_package_but_lm_eval(tmp_path: Any) -> None:
    found: dict[str, Any] = {}
    exec(presets.LM_EVAL_WRITER, found)
    path = tmp_path / "lm-eval" / "constraints.txt"
    assert found["write_constraints"](FREEZE, str(path)) == 3
    assert path.read_text(encoding="utf-8") == "torch==2.14.1+cu130\nhuggingface_hub==1.33.0\nNumpy==2.4.6\n"


def test_the_checker_names_changed_and_missing_packages_core_ones_apart() -> None:
    found: dict[str, Any] = {}
    exec(presets.LM_EVAL_CHECKER, found)
    installed = {"torch": "2.14.1+cu130", "huggingface-hub": "1.40.0"}

    def version(name: str) -> str:
        return installed[name.replace("_", "-").lower()]

    constraints = "torch==2.14.1+cu130\nhuggingface_hub==1.33.0\nNumpy==2.4.6\n"
    assert found["changed_packages"](constraints, version, presets.LM_EVAL_PROTECTED) == [
        "huggingface_hub 1.33.0 -> 1.40.0", "Numpy 2.4.6 -> None"]
    assert found["changed_packages"](constraints, version, ("torch",)) == []
    assert found["changed_packages"]("torch==2.14.1+cu130\n", version) == []


def test_one_preset(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["presets", "gpu-webgl", "--json"]) == 0
    assert [found["name"] for found in json.loads(capsys.readouterr().out)["presets"]] == ["gpu-webgl"]
    assert cli.main(["presets", "gpu-webgl"]) == 0
    assert capsys.readouterr().out.startswith("gpu-webgl\n")


KNOWN = "comfyui, gpu-webgl, lazarus, unsloth, lm-eval"


@pytest.mark.parametrize("name", ["nope", ""])
def test_an_unknown_preset_names_the_known_ones(capsys: pytest.CaptureFixture[str], name: str) -> None:
    assert cli.main(["presets", name]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == f"error: no preset {name!r} (presets: {KNOWN})\nnext: schu-colab presets\n"
    assert cli.main(["presets", name, "--json"]) == 2
    assert json.loads(capsys.readouterr().out) == {"ok": False, "error": f"no preset {name!r} (presets: {KNOWN})",
                                                   "next": "schu-colab presets"}


def test_setup_with_an_unknown_preset_names_the_known_ones_before_any_session_call(
        capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    def no_session(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("setup made a Session for an unknown preset")

    monkeypatch.setattr("schu_colab.ssh.Session", no_session)
    error = f"no preset 'nope' (presets: {KNOWN})"
    for words in (["setup", "s", "--preset", "nope"], ["setup", "s", "--preset", "comfyui", "--preset", "nope",
                                                       "--nodes", "a/b"], ["setup", "s", "--preset", "nope", "--nodes", "a/b"]):
        assert cli.main(words) == 2
        assert capsys.readouterr().err == f"error: {error}\nnext: schu-colab presets\n"
        assert cli.main(["--json", *words]) == 2
        assert json.loads(capsys.readouterr().out) == {"ok": False, "error": error, "next": "schu-colab presets"}


def test_the_no_preset_error_of_setup_points_to_presets() -> None:
    with pytest.raises(SchuColabError, match="no preset 'nope'") as error:
        presets.preset("nope")
    assert error.value.next_command == "schu-colab presets"


def test_nodes_go_only_with_a_preset_that_takes_them() -> None:
    assert presets.taking(presets.NODES) == ["comfyui"]
    with pytest.raises(SchuColabError, match="^--nodes goes with --preset comfyui$"):
        presets.preset("gpu-webgl", ["a/b"])
    for name in ("gpu-webgl", "lazarus", "unsloth", "lm-eval"):
        with pytest.raises(SchuColabError, match="^--nodes goes with --preset comfyui$"):
            presets.preset(name, ["a/b"])
        with pytest.raises(SchuColabError, match="^--nodes goes with --preset comfyui$"):
            machine_setup.gather([], [name], ["a/b"])
    recipes = machine_setup.gather([], ["gpu-webgl", "comfyui"], ["a/b"])
    assert [len(recipe.git) for recipe in recipes] == [0, 2]


def test_setup_help_names_the_presets_command(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        cli.main(["setup", "--help"])
    assert "schu-colab presets" in " ".join(capsys.readouterr().out.split())
