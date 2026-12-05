"""Setup recipes: parsing and checks, presets, the generated script (run by a local ``bash`` with fake
``apt-get``/``pip``/``hf`` and a real local ``git``), the timing lines, and the setup operation with faked jobs."""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from schu_colab import cli, jobs, machine_setup, presets, setupscript
from schu_colab.errors import SchuColabError
from schu_colab.jobs import JobStatus
from schu_colab.recipes import GitItem, HfItem, Recipe, UrlItem, describe, item_key, load_recipe, parse_recipe

REPO_ROOT = Path(__file__).resolve().parents[1]


# -- the format -------------------------------------------------------------------------------------

def test_a_full_recipe_parses() -> None:
    recipe = parse_recipe({
        "apt": ["ffmpeg"], "pip": ["huggingface_hub[hf_xet]"],
        "git": [{"url": "https://github.com/a/B", "dest": "/content/B", "ref": "v1", "requirements": True}],
        "hf": [{"repo": "o/m", "file": "vae/x.safetensors", "dest": "/content/models/vae/"}],
        "run": ["nvidia-smi"]}, "tiny")
    assert recipe.git == (GitItem("https://github.com/a/B", "/content/B", "v1", True),)
    assert recipe.hf == (HfItem("o/m", "vae/x.safetensors", "/content/models/vae/"),)
    assert (recipe.apt, recipe.pip, recipe.run) == (("ffmpeg",), ("huggingface_hub[hf_xet]",), ("nvidia-smi",))
    assert parse_recipe(None, "empty") == Recipe("empty")


@pytest.mark.parametrize(("data", "message"), [
    ({"apt": ["x"], "models": []}, "unknown key 'models' .known: description, apt, pip, git, hf, url, run"),
    ({"description": ["a", "b"]}, "description must be a non-empty string, not ['a', 'b']"),
    ({"description": None}, "description must be a non-empty string, not None"),
    ({"git": [{"url": "u", "dest": "d", "branch": "x"}]}, "git[0] has unknown key 'branch'"),
    ({"git": [{"url": "u"}]}, "git[0] needs 'dest'"),
    ({"hf": [{"file": "f"}]}, "hf[0] needs 'repo'"),
    ({"hf": [{"repo": "o/m", "type": "space"}]}, "hf[0].type 'space' is not one of model, dataset"),
    ({"hf": [{"repo": "datasets/x", "file": "f"}]}, "has the owner 'datasets'; for a dataset write type: dataset"),
    ({"hf": [{"repo": "o/m", "file": None}]}, "hf[0].file must be a non-empty string"),
    ({"hf": [{"repo": "no-owner", "file": "f"}]}, "is not OWNER/NAME$"),
    ({"hf": [{"repo": "datasets/o/d"}]}, "hf[0].repo 'datasets/o/d' is not OWNER/NAME; for a dataset write type: "
                                          "dataset and repo: OWNER/NAME"),
    ({"hf": [{"repo": "o/m", "file": "../etc/passwd"}]}, "must be a path inside the repo"),
    ({"apt": "ffmpeg"}, "apt must be a list"),
    ({"apt": ["ffmpeg; rm -rf /"]}, "is not a Debian package name"),
    ({"run": [""]}, "run[0] must be a non-empty string"),
    ({"git": [{"url": "u", "dest": "d", "requirements": "yes"}]}, "requirements must be true or false"),
    (["apt"], "a recipe is a mapping"),
])
def test_mistakes_are_errors(data: Any, message: str) -> None:
    with pytest.raises(SchuColabError, match="my.yaml: .*" + message.replace("[", r"\[").replace("]", r"\]")):
        parse_recipe(data, "my", "my.yaml")


def test_a_description_is_read_and_enters_no_item_key(tmp_path: Path) -> None:
    body = "apt: [ffmpeg]\nhf:\n  - {repo: o/m, file: f.bin}\nrun: [nvidia-smi]\n"
    (tmp_path / "plain.yaml").write_text(body, encoding="utf-8")
    (tmp_path / "told.yaml").write_text("description: >\n  Tools and\n  one model file.\n" + body, encoding="utf-8")
    plain, told = load_recipe(tmp_path / "plain.yaml"), load_recipe(tmp_path / "told.yaml")
    assert plain.description == "" and told.description == "Tools and one model file."
    assert told.as_dict()["description"] == "Tools and one model file."
    assert [item.key for item in setupscript.merged_items([told])] == [
        item.key for item in setupscript.merged_items([plain])]
    assert item_key("hf", told.hf[0]) == "hf-9b41cc8c52ae398e"  # the pinned key of e31e204
    assert load_recipe(REPO_ROOT / "recipes" / "example.yaml").description


def test_load_recipe_reads_yaml_and_json(tmp_path: Path) -> None:
    (tmp_path / "a.yaml").write_text("apt: [ffmpeg]\nhf:\n  - {repo: o/m, file: f.bin}\n", encoding="utf-8")
    (tmp_path / "b.json").write_text(json.dumps({"pip": ["x"]}), encoding="utf-8")
    (tmp_path / "bad.yaml").write_text("apt: [ffmpeg\n", encoding="utf-8")
    assert load_recipe(tmp_path / "a.yaml").hf == (HfItem("o/m", "f.bin"),)
    assert load_recipe(tmp_path / "b.json").name == "b"
    with pytest.raises(SchuColabError, match="not valid YAML"):
        load_recipe(tmp_path / "bad.yaml")
    with pytest.raises(SchuColabError, match="cannot read the recipe"):
        load_recipe(tmp_path / "missing.yaml")
    assert load_recipe(REPO_ROOT / "recipes" / "example.yaml").hf[0].repo == "Comfy-Org/Qwen-Image"


def test_item_keys_and_labels() -> None:
    git = GitItem("https://github.com/o/ComfyUI-GGUF.git", "/content/x")
    assert item_key("git", git) == item_key("git", GitItem("https://github.com/o/ComfyUI-GGUF.git", "/content/x"))
    assert item_key("git", git) != item_key("git", GitItem("https://github.com/o/ComfyUI-GGUF.git", "/content/y"))
    assert item_key("apt", "x").startswith("apt-") and item_key("apt", "x") != item_key("pip", "x")
    assert describe("git", git) == "git ComfyUI-GGUF"
    assert describe("hf", HfItem("o/m", "vae/a.st")) == "hf o/m/vae/a.st"
    assert describe("run", "# link the models\nln -s a b") == "run link the models"
    assert describe("run", "echo " + "x" * 80).endswith("...")


def test_hf_types_and_whole_repos_parse() -> None:
    recipe = parse_recipe({"hf": [{"repo": "o/d", "type": "dataset", "file": "train.csv", "dest": "/content/d"},
                                  {"repo": "o/d", "type": "dataset"}, {"repo": "o/m", "type": "model"}]}, "t")
    assert recipe.hf == (HfItem("o/d", "train.csv", "/content/d", "dataset"), HfItem("o/d", None, None, "dataset"),
                         HfItem("o/m"))
    assert [describe("hf", item) for item in recipe.hf] == ["hf dataset o/d/train.csv", "hf dataset o/d", "hf o/m"]
    assert recipe.as_dict()["hf"][0] == {"repo": "o/d", "file": "train.csv", "dest": "/content/d", "type": "dataset"}
    model, dataset = HfItem("o/d", "train.csv", "/content/d"), recipe.hf[0]
    assert item_key("hf", model) != item_key("hf", dataset) and describe("hf", model) != describe("hf", dataset)
    assert item_key("hf", HfItem("o/d")) != item_key("hf", HfItem("o/d", None, None, "dataset"))
    assert [item.label for item in setupscript.merged_items([recipe, Recipe("r", apt=("x",))], ["hf"])] == [
        "hf dataset o/d/train.csv", "hf dataset o/d", "hf o/m"]


def test_marker_keys_of_items_without_a_type_are_the_ones_of_e31e204() -> None:
    """The literal keys were computed by the code at commit e31e204, before ``hf`` items had a type: a VM with
    those markers must not download its model files again."""
    assert item_key("hf", HfItem("Comfy-Org/Qwen-Image", "split_files/vae/qwen_image_vae.safetensors",
                                 "/content/ComfyUI/models/vae/")) == "hf-130f209fd01d7a1b"
    assert item_key("hf", parse_recipe({"hf": [{"repo": "o/m", "file": "f.bin"}]}, "t").hf[0]) == "hf-9b41cc8c52ae398e"
    assert item_key("apt", "ffmpeg") == "apt-607cabedeeec080b"
    assert item_key("pip", "huggingface_hub[hf_xet]") == "pip-e74dadfcdba95413"
    assert item_key("git", GitItem("https://github.com/comfyanonymous/ComfyUI", "/content/ComfyUI", "master",
                                   True)) == "git-119b4243a00e16d7"
    assert item_key("url", UrlItem("https://example.org/data.tar.gz", "/content/data", "a" * 64,
                                   "tar")) == "url-ef1365f409a6157c"
    assert item_key("run", "nvidia-smi") == "run-142691da63229fbb"


@pytest.mark.parametrize(("item", "gate", "download", "check"), [
    (HfItem("o/m", "v/a.st", "/content/x/"), "https://huggingface.co/api/models/o/m",
     "hf download o/m v/a.st --local-dir /content/hf/o/m 2>&1", "/content/x/a.st"),
    (HfItem("o/m", None, "/content/x"), "https://huggingface.co/api/models/o/m",
     "hf download o/m --local-dir /content/hf/o/m 2>&1", "/content/x/m"),
    (HfItem("o/d", "data/t.csv", None, "dataset"), "https://huggingface.co/api/datasets/o/d",
     "hf download o/d data/t.csv --local-dir /content/hf/datasets/o/d --repo-type dataset 2>&1",
     "/content/hf/datasets/o/d/data/t.csv"),
    (HfItem("o/d", None, "/content/data/", "dataset"), "https://huggingface.co/api/datasets/o/d",
     "hf download o/d --local-dir /content/hf/datasets/o/d --repo-type dataset 2>&1", "/content/data/d"),
])
def test_hf_lines_for_models_and_datasets_files_and_whole_repos(item: HfItem, gate: str, download: str,
                                                                check: str) -> None:
    script = setupscript.setup_script([Recipe("t", hf=(item,))])
    assert f'python3 -c "$GATE" {gate} o/' in script
    assert "HF_XET_HIGH_PERFORMANCE=1 " + download in script
    assert setupscript.hf_check(item) == check
    assert f"item {item_key('hf', item)} {shlex.quote(describe('hf', item))} {check} hf_0" in script
    if item.dest:
        assert f"if [ -e {check} ] && [ ! -L {check} ]; then echo 'cannot link {check}: a real file or" in script
        assert f"ln -sfnT {setupscript.hf_path(item)} {check} || return" in script
    if item.file is None:
        assert f"ls -A {setupscript.hf_path(item)} 2>/dev/null | grep -qvx .cache" in script


@pytest.mark.parametrize(("first", "second"), [
    (HfItem("o/d", None, "/content/x", "dataset"), HfItem("o/d", None, "/content/x")),
    (HfItem("a/x", None, "/content/m/"), HfItem("b/x", None, "/content/m")),
    (HfItem("o/m", "one/f.bin", "/content/m"), HfItem("p/n", "two/f.bin", "/content/m")),
])
def test_two_hf_items_with_one_link_and_two_targets_are_an_error(first: HfItem, second: HfItem) -> None:
    recipes = [Recipe("a", hf=(first,)), Recipe("b", hf=(second,))]
    with pytest.raises(SchuColabError, match=f"would both be linked as {setupscript.hf_check(second)}; give one of "
                                             "them another dest") as error:
        setupscript.setup_script(recipes)
    assert error.value.next_command == "schu-colab setup --help"
    setupscript.setup_script(recipes, ["apt"])  # no hf item is applied: nothing to refuse


@pytest.mark.parametrize("dest", ["/content//m", "/content/./m", "m", "./m/", "/content/x/../m", "//content/m"])
def test_spellings_of_one_dest_folder_are_one_link(dest: str) -> None:
    with pytest.raises(SchuColabError, match="would both be linked as /content/m/f.bin;"):
        setupscript.setup_script([Recipe("a", hf=(HfItem("o/m", "f.bin", "/content/m"),)),
                                  Recipe("b", hf=(HfItem("p/n", "f.bin", dest),))])


def test_the_same_link_and_target_twice_is_not_an_error() -> None:
    setupscript.setup_script([Recipe("a", hf=(HfItem("o/m", "f.bin", "/content/m/"),
                                              HfItem("o/m", "f.bin", "/content/m"), HfItem("o/m", "f.bin")))])
    setupscript.setup_script([Recipe("a", hf=(HfItem("o/m", "a/f.bin", "/content/m"),)),
                              Recipe("b", hf=(HfItem("o/m", "./a/f.bin", "m/"),)),
                              Recipe("c", hf=(HfItem("o/m", "a//f.bin", "/content/./m"),))])


# -- presets ----------------------------------------------------------------------------------------

def test_comfyui_preset_with_nodes() -> None:
    recipe = presets.preset("comfyui", ["city96/ComfyUI-GGUF", "https://github.com/kijai/ComfyUI-KJNodes.git@187868f"])
    assert recipe.git == (
        GitItem(presets.COMFYUI_URL, "/content/ComfyUI", None, True),
        GitItem("https://github.com/city96/ComfyUI-GGUF", "/content/ComfyUI/custom_nodes/ComfyUI-GGUF", None, True),
        GitItem("https://github.com/kijai/ComfyUI-KJNodes.git", "/content/ComfyUI/custom_nodes/ComfyUI-KJNodes",
                "187868f", True))
    with pytest.raises(SchuColabError, match="bad custom node"):
        presets.node_item("not a node")
    with pytest.raises(SchuColabError, match="--nodes goes with --preset comfyui"):
        machine_setup.gather([], ["gpu-webgl"], ["a/b"])


def test_gpu_webgl_skips_without_nvidia_smi(tmp_path: Path) -> None:
    run = subprocess.run(["/bin/bash", "-c", presets.GPU_WEBGL], capture_output=True, text=True, timeout=30,
                         env={"PATH": str(tmp_path)}, check=True)
    assert "no nvidia-smi (no GPU): nothing to do" in run.stdout
    assert describe("run", presets.GPU_WEBGL) == "run NVIDIA Vulkan and EGL vendor files"


def test_lazarus_preset_is_seven_apt_packages_in_order(tmp_path: Path) -> None:
    recipe = presets.preset("lazarus")
    assert recipe == Recipe("lazarus", apt=("fpc", "fpc-source", "lazarus", "git-lfs", "subversion", "zip", "unzip"),
                            apt_recommends=True)
    assert "recommended packages" in recipe.description
    assert recipe.source == "preset lazarus" and recipe.description == presets.LAZARUS_DESCRIPTION
    assert [recipe.name for recipe in machine_setup.gather([], ["lazarus"])] == ["lazarus"]
    with pytest.raises(SchuColabError, match="^--nodes goes with --preset comfyui$") as error:
        machine_setup.gather([], ["lazarus"], ["x"])
    assert error.value.next_command == "schu-colab setup NAME --preset comfyui --nodes ..."
    (tmp_path / "m.yaml").write_text("apt: [zip, ffmpeg]\n", encoding="utf-8")
    recipes = machine_setup.gather([tmp_path / "m.yaml"], ["comfyui", "lazarus", "gpu-webgl"], ["x/y"])
    assert machine_setup.job_id(recipes) == "setup-comfyui-lazarus-gpu-webgl-m"
    assert [item.label for item in setupscript.merged_items(recipes)] == [
        *(f"apt {package} (with recommends)" for package in presets.LAZARUS_APT),  # zip once, with recommends
        "apt ffmpeg", "git ComfyUI", "git y", "run NVIDIA Vulkan and EGL vendor files"]
    script = setupscript.setup_script([recipe])
    assert script.count("want apt-") == 7 and "batch 'apt with recommends' apt_install_recommends" in script
    assert "batch apt apt_install" not in script


def test_marker_keys_of_the_other_presets_are_the_ones_of_06bf312() -> None:
    def keys(name: str, nodes: tuple[str, ...] = ()) -> list[str]:
        return [item.key for item in setupscript.merged_items([presets.preset(name, nodes)])]

    assert keys("comfyui") == ["git-bcc3d89a76c22a99"]
    assert keys("comfyui", ("city96/ComfyUI-GGUF",)) == ["git-bcc3d89a76c22a99", "git-fa629967f472f2e0"]
    assert keys("gpu-webgl") == ["run-a36925d662300261"]


def test_presets_come_first_and_items_are_merged_once(tmp_path: Path) -> None:
    (tmp_path / "m.yaml").write_text("git:\n  - {url: https://github.com/Comfy-Org/ComfyUI, dest: /content/ComfyUI, "
                                     "requirements: true}\napt: [ffmpeg]\n", encoding="utf-8")
    recipes = machine_setup.gather([tmp_path / "m.yaml"], ["comfyui", "gpu-webgl"])
    assert [recipe.name for recipe in recipes] == ["comfyui", "gpu-webgl", "m"]
    items = setupscript.merged_items(recipes)
    assert [item.label for item in items] == ["apt ffmpeg", "git ComfyUI", "run NVIDIA Vulkan and EGL vendor files"]
    assert [item.section for item in setupscript.merged_items(recipes, ["run"])] == ["run"]
    assert machine_setup.job_id(recipes) == "setup-comfyui-gpu-webgl-m"
    long = [Recipe("r" * 40), Recipe("s" * 40)]
    assert machine_setup.job_id(long).startswith("setup-") and len(machine_setup.job_id(long)) == 18


# -- the unsloth preset -------------------------------------------------------------------------------

#: The commands the unsloth preset runs on a GPU VM, in order, as the fake programs log them.
UNSLOTH_CALLS = [
    "nvidia-smi -L",
    "pip install -q sentencepiece protobuf datasets==4.3.0 huggingface_hub>=0.34.0 hf_transfer",
    "pip install -q --no-deps unsloth_zoo bitsandbytes accelerate peft trl triton unsloth",
    "unsloth install-kernels",
    "pip install -q --no-deps --upgrade torchao>=0.16.0",
    "pip install -q transformers==4.57.6",
    "pip install -q --no-deps trl==0.22.2",
]


def test_unsloth_preset_is_run_items_only() -> None:
    recipe = presets.preset("unsloth")
    assert recipe == Recipe("unsloth", run=presets.UNSLOTH_RUN)
    assert recipe.source == "preset unsloth" and recipe.description == presets.UNSLOTH_DESCRIPTION
    assert [recipe.name for recipe in machine_setup.gather([], ["unsloth"])] == ["unsloth"]
    with pytest.raises(SchuColabError, match="^--nodes goes with --preset comfyui$"):
        machine_setup.gather([], ["unsloth"], ["x"])
    items = setupscript.merged_items([recipe])
    assert [item.section for item in items] == ["run"] * 7
    assert items[0].label == "run unsloth: check for an NVIDIA GPU"
    # every pip call that can resolve dependencies names no torch package: Colab's torch stays
    for entry in presets.UNSLOTH_RUN:
        command = entry.splitlines()[-1]
        if command.startswith("pip install") and "--no-deps" not in command:
            assert not {"torch", "torchvision", "torchaudio", "xformers"} & {word.split("=")[0].split(">")[0].strip("'")
                                                                            for word in command.split()}


def test_marker_keys_of_the_unsloth_preset() -> None:
    assert [item.key for item in setupscript.merged_items([presets.preset("unsloth")])] == [
        "run-7265167d2f5e2c56", "run-17c7563b794b6276", "run-dee2f593814798cf", "run-587bb887f6bd4447",
        "run-ca36029271277254", "run-9c107635e7e86557", "run-c6b4338d3773677b"]


def _unsloth_vm(tmp_path: Path, gpu: bool) -> dict[str, Path]:
    bin_dir, log = tmp_path / "bin", tmp_path / "calls.log"
    bin_dir.mkdir(exist_ok=True)
    bodies = {"nvidia-smi": 'echo "GPU 0: Tesla T4 (UUID: GPU-0)"' if gpu else "exit 9",
              "pip": "true", "unsloth": f'[ -f "{tmp_path}/fail" ] && exit 3; true'}
    for name, body in bodies.items():
        (bin_dir / name).write_text(FAKE.format(log=log, body=body), encoding="utf-8")
        (bin_dir / name).chmod(0o755)
    return {"root": tmp_path, "bin": bin_dir, "log": log, "markers": tmp_path / "markers"}


def test_unsloth_runs_the_colab_install_in_order_and_skips_it_the_second_time(tmp_path: Path) -> None:
    vm = _unsloth_vm(tmp_path, gpu=True)
    run, calls = _apply_apt(vm, presets.unsloth())
    assert run.returncode == 0, run.stdout + run.stderr
    assert calls == UNSLOTH_CALLS
    assert {item.state for item in setupscript.parse_timings(run.stdout)[0]} == {"done"}
    assert len(_markers(vm)) == 7
    run, calls = _apply_apt(vm, presets.unsloth())
    assert run.returncode == 0 and calls == [] and run.stdout.count("(done before)") == 7


def test_unsloth_resumes_after_a_failed_command(tmp_path: Path) -> None:
    vm = _unsloth_vm(tmp_path, gpu=True)
    (tmp_path / "fail").write_text("", encoding="utf-8")
    run, calls = _apply_apt(vm, presets.unsloth())
    assert run.returncode == 1 and calls == UNSLOTH_CALLS[:4]
    assert run.stdout.count("blocked run unsloth:") == 3 and len(_markers(vm)) == 3
    (tmp_path / "fail").unlink()
    run, calls = _apply_apt(vm, presets.unsloth())
    assert run.returncode == 0 and calls == UNSLOTH_CALLS[3:]


def test_unsloth_installs_nothing_without_a_gpu(tmp_path: Path) -> None:
    vm = _unsloth_vm(tmp_path, gpu=False)
    run, calls = _apply_apt(vm, presets.unsloth())
    assert run.returncode == 1 and calls == ["nvidia-smi -L"]
    assert "nvidia-smi -L lists no GPU: unsloth needs a GPU session (schu-colab new NAME --gpu T4)" in run.stdout
    assert run.stdout.count("blocked run unsloth:") == 6 and _markers(vm) == set()


# -- apt packages with recommends ---------------------------------------------------------------------

def test_apt_recommends_parses_and_is_checked() -> None:
    assert parse_recipe({"apt": ["fpc"], "apt_recommends": True}, "t").apt_recommends is True
    assert parse_recipe({"apt": ["fpc"]}, "t").apt_recommends is False
    assert parse_recipe({"apt": ["fpc"], "apt_recommends": True}, "t").as_dict()["apt_recommends"] is True
    with pytest.raises(SchuColabError, match="my.yaml: apt_recommends must be true or false, not 'yes'") as error:
        parse_recipe({"apt": ["fpc"], "apt_recommends": "yes"}, "my", "my.yaml")
    assert error.value.next_command == "schu-colab setup --help"


def test_a_package_with_recommends_has_its_own_key_and_label() -> None:
    assert item_key("apt", "ffmpeg") == "apt-607cabedeeec080b"  # unchanged without the flag
    assert item_key("apt", "ffmpeg", recommends=True).startswith("apt-")
    assert item_key("apt", "ffmpeg", recommends=True) != item_key("apt", "ffmpeg")
    assert describe("apt", "fpc", recommends=True) == "apt fpc (with recommends)"


def _apt_lines(*recipes: Recipe) -> list[str]:
    return [line for line in setupscript.setup_script(recipes).splitlines()
            if line.startswith(("want apt-", "batch ", "todo="))]


def test_apt_script_lines_for_recommends_off_on_and_mixed() -> None:
    plain, rec = item_key("apt", "zip"), item_key("apt", "zip", recommends=True)
    assert _apt_lines(Recipe("a", apt=("zip",))) == [
        "todo=(); keys=()", f"want {plain} 'apt zip' zip", "batch apt apt_install"]
    assert _apt_lines(Recipe("a", apt=("zip",), apt_recommends=True)) == [
        "todo=(); keys=()", f"want {rec} 'apt zip (with recommends)' zip {plain}",
        "batch 'apt with recommends' apt_install_recommends"]
    mixed = _apt_lines(Recipe("a", apt=("ffmpeg", "zip")), Recipe("b", apt=("zip", "fpc"), apt_recommends=True))
    assert mixed == [
        "todo=(); keys=()", f"want {item_key('apt', 'ffmpeg')} 'apt ffmpeg' ffmpeg", "batch apt apt_install",
        "todo=(); keys=()", f"want {rec} 'apt zip (with recommends)' zip {plain}",
        f"want {item_key('apt', 'fpc', recommends=True)} 'apt fpc (with recommends)' fpc {item_key('apt', 'fpc')}",
        "batch 'apt with recommends' apt_install_recommends"]
    script = setupscript.setup_script([Recipe("a", apt=("x",))])
    assert 'apt-get install -y -qq --no-install-recommends "$@"' in script
    assert "batch 'apt with recommends'" not in script
    script = setupscript.setup_script([Recipe("a", apt=("x",), apt_recommends=True)])
    assert 'apt-get install -y -qq --install-recommends "$@"' in script and "batch apt apt_install" not in script


#: ``apt-get`` of ``apt_vm``: fails (exit 100) while the file ``fail`` exists beside the log.
FAKE_APT = """[ -f "$(dirname {log})/fail" ] && exit 100
true"""


@pytest.fixture
def apt_vm(tmp_path: Path) -> dict[str, Path]:
    bin_dir, log = tmp_path / "bin", tmp_path / "calls.log"
    bin_dir.mkdir()
    (bin_dir / "apt-get").write_text(FAKE.format(log=log, body=FAKE_APT.format(log=log)), encoding="utf-8")
    (bin_dir / "apt-get").chmod(0o755)
    return {"root": tmp_path, "bin": bin_dir, "log": log, "markers": tmp_path / "markers"}


def _apply_apt(apt_vm: dict[str, Path], *recipes: Recipe,
               force: bool = False) -> tuple[subprocess.CompletedProcess[str], list[str]]:
    """Run the script for ``recipes``; return the run and the apt-get calls it made (the log is then emptied)."""
    script = setupscript.setup_script(recipes, (), force, str(apt_vm["markers"]), str(apt_vm["root"] / "hf"))
    env = {**os.environ, "PATH": f"{apt_vm['bin']}:{os.environ['PATH']}"}
    run = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=60, env=env,
                         cwd=apt_vm["root"])
    log = apt_vm["log"]
    calls = log.read_text(encoding="utf-8").splitlines() if log.exists() else []
    log.unlink(missing_ok=True)
    return run, calls


def _markers(apt_vm: dict[str, Path]) -> set[str]:
    return {path.name for path in apt_vm["markers"].iterdir()} if apt_vm["markers"].exists() else set()


def test_apt_with_and_without_recommends_runs_one_update_and_two_installs(apt_vm: dict[str, Path]) -> None:
    plain, lazarus = Recipe("a", apt=("ffmpeg", "zip")), Recipe("b", apt=("zip", "fpc"), apt_recommends=True)
    run, calls = _apply_apt(apt_vm, plain, lazarus)
    assert run.returncode == 0, run.stdout + run.stderr
    assert calls == ["apt-get update -qq", "apt-get install -y -qq --no-install-recommends ffmpeg",
                     "apt-get install -y -qq --install-recommends zip fpc"]
    assert {item.what: item.state for item in setupscript.parse_timings(run.stdout)[0]} == {
        "apt ffmpeg": "done", "apt with recommends zip fpc": "done"}
    assert _markers(apt_vm) == {item_key("apt", "ffmpeg"), *(item_key("apt", word, recommends) for word in ("zip", "fpc")
                                                             for recommends in (False, True))}
    run, calls = _apply_apt(apt_vm, Recipe("c", apt=("zip",)))  # done with recommends counts without them
    assert run.returncode == 0 and calls == [] and "skip apt zip (done before)" in run.stdout


def test_a_package_done_without_recommends_is_installed_again_with_the_recommends_flag(apt_vm: dict[str, Path]) -> None:
    run, calls = _apply_apt(apt_vm, Recipe("old", apt=("fpc", "zip")))
    assert run.returncode == 0 and calls[-1] == "apt-get install -y -qq --no-install-recommends fpc zip"
    run, calls = _apply_apt(apt_vm, presets.lazarus())
    assert run.returncode == 0, run.stdout + run.stderr
    assert calls == ["apt-get update -qq", "apt-get install -y -qq --install-recommends " + " ".join(presets.LAZARUS_APT)]
    assert "start apt with recommends fpc fpc-source lazarus git-lfs subversion zip unzip" in run.stdout


def test_force_installs_packages_with_recommends_again(apt_vm: dict[str, Path]) -> None:
    assert _apply_apt(apt_vm, presets.lazarus())[0].returncode == 0
    run, calls = _apply_apt(apt_vm, presets.lazarus())
    assert calls == [] and run.stdout.count("(with recommends) (done before)") == len(presets.LAZARUS_APT)
    run, calls = _apply_apt(apt_vm, presets.lazarus(), force=True)
    assert run.returncode == 0 and "skip " not in run.stdout
    assert calls == ["apt-get update -qq", "apt-get install -y -qq --install-recommends " + " ".join(presets.LAZARUS_APT)]


def test_a_failed_apt_batch_writes_no_marker_and_the_next_run_does(apt_vm: dict[str, Path]) -> None:
    (apt_vm["root"] / "fail").write_text("", encoding="utf-8")
    recipes = (Recipe("a", apt=("ffmpeg",)), presets.lazarus())
    run, calls = _apply_apt(apt_vm, *recipes)
    assert run.returncode == 1 and "SETUP FAILED" in run.stdout
    assert _markers(apt_vm) == set()
    assert calls == ["apt-get update -qq", "apt-get update -qq"]  # each batch tries the update; no install ran
    (apt_vm["root"] / "fail").unlink()
    run, calls = _apply_apt(apt_vm, *recipes)
    assert run.returncode == 0 and "SETUP DONE" in run.stdout
    assert calls == ["apt-get update -qq", "apt-get install -y -qq --no-install-recommends ffmpeg",
                     "apt-get install -y -qq --install-recommends " + " ".join(presets.LAZARUS_APT)]
    assert len(_markers(apt_vm)) == 1 + 2 * len(presets.LAZARUS_APT)
    run, calls = _apply_apt(apt_vm, *recipes)
    assert run.returncode == 0 and calls == []
    assert {item.state for item in setupscript.parse_timings(run.stdout)[0]} == {"skipped"}


# -- the script, run here with fake apt-get, pip and hf ---------------------------------------------

FAKE = """#!/bin/bash
echo "$(basename "$0") $*" >> {log}
{body}
"""
#: ``hf download REPO [FILE...] --local-dir DIR [--repo-type T]``: writes each FILE (without one, a whole repo of
#: two files) as the line "T REPO", and the ``.cache`` folder the real ``hf`` keeps in DIR.
FAKE_HF = """[ "$1" = download ] || exit 2
[ -z "${HF_TOKEN:-}" ] || { echo "a token reached hf"; exit 9; }
repo=$2; shift 2; files=(); dir=; kind=model
while [ $# -gt 0 ]; do
  case "$1" in --local-dir) dir=$2; shift 2;; --repo-type) kind=$2; shift 2;; *) files+=("$1"); shift;; esac
done
[ ${#files[@]} -gt 0 ] || files=(README.md "data/$kind.bin")
mkdir -p "$dir/.cache/huggingface"
for f in "${files[@]}"; do mkdir -p "$(dirname "$dir/$f")" && echo "$kind $repo" > "$dir/$f"; done
"""
FAKE_PIP = """for a in "$@"; do [ -f "$a" ] && sed 's/^/  req: /' "$a" >> {log}; done
true
"""


@pytest.fixture
def vm(tmp_path: Path) -> dict[str, Path]:
    """A fake VM: a bin folder with apt-get, pip and hf; a git repo to clone; a Hugging Face API folder."""
    bin_dir, log = tmp_path / "bin", tmp_path / "calls.log"
    bin_dir.mkdir()
    bodies = {"apt-get": "true", "pip": FAKE_PIP.format(log=log), "hf": FAKE_HF}
    for name, body in bodies.items():
        path = bin_dir / name
        path.write_text(FAKE.format(log=log, body=body), encoding="utf-8")
        path.chmod(0o755)
    source = tmp_path / "src-repo"
    source.mkdir()
    (source / "requirements.txt").write_text("torch>=2\nnumpy\ntorchvision\ntorchsde\n", encoding="utf-8")
    git = ["git", "-C", str(source), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run(["git", "init", "-q", str(source)], check=True, timeout=30)
    subprocess.run([*git, "add", "."], check=True, timeout=30)
    subprocess.run([*git, "commit", "-q", "-m", "one"], check=True, timeout=30)
    subprocess.run([*git, "tag", "v1"], check=True, timeout=30)
    api = tmp_path / "api"
    for path, gated in (("models/o/open", False), ("models/o/closed", "manual"), ("models/o/whole", False),
                        ("datasets/o/data", False), ("datasets/o/closed", "auto")):
        (api / path).parent.mkdir(parents=True, exist_ok=True)
        (api / path).write_text(json.dumps({"id": path.split("/", 1)[1], "gated": gated}), encoding="utf-8")
    return {"root": tmp_path, "bin": bin_dir, "log": log, "source": source, "api": api}


def _recipe(vm: dict[str, Path], hf_repo: str = "o/open") -> Recipe:
    root = vm["root"]
    return parse_recipe({
        "apt": ["ffmpeg", "espeak-ng"], "pip": ["numpy"],
        "git": [{"url": str(vm["source"]), "dest": str(root / "clone"), "ref": "v1", "requirements": True}],
        "hf": [{"repo": hf_repo, "file": "vae/v.safetensors", "dest": str(root / "clone" / "models" / "vae")}],
        "run": ["echo ran >> ran.txt"]}, "t")


def _apply(vm: dict[str, Path], recipe: Recipe, force: bool = False) -> subprocess.CompletedProcess[str]:
    script = setupscript.setup_script([recipe], (), force, str(vm["root"] / "markers"), str(vm["root"] / "hf"),
                                      f"file://{vm['api']}")
    env = {**os.environ, "PATH": f"{vm['bin']}:{os.environ['PATH']}", "HF_TOKEN": "secret"}
    return subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=60, env=env,
                          cwd=vm["root"])


def test_script_installs_then_skips_then_forces(vm: dict[str, Path]) -> None:
    first = _apply(vm, _recipe(vm))
    assert first.returncode == 0, first.stdout + first.stderr
    items, total = setupscript.parse_timings(first.stdout)
    assert {item.what: item.state for item in items} == {
        "hf tool": "done", "apt ffmpeg espeak-ng": "done", "pip numpy": "done", "git src-repo": "done",
        "hf o/open/vae/v.safetensors": "done", "run echo ran >> ran.txt": "done"}
    assert total is not None and all(item.seconds is not None for item in items)
    link = vm["root"] / "clone" / "models" / "vae" / "v.safetensors"  # inside the clone
    assert link.is_symlink() and link.read_text(encoding="utf-8") == "model o/open\n"
    calls = vm["log"].read_text(encoding="utf-8")
    assert calls.count("apt-get install") == 1 and "ffmpeg espeak-ng" in calls
    assert "req: numpy" in calls and "req: torchsde" in calls and "req: torch>=2" not in calls
    assert "req: torchvision" not in calls and "a token reached hf" not in first.stdout
    assert (vm["root"] / "clone" / "requirements.txt").exists()

    again = _apply(vm, _recipe(vm))
    assert again.returncode == 0
    states = {item.what: item.state for item in setupscript.parse_timings(again.stdout)[0]}
    assert states.pop("hf tool") == "done"  # the tool check is cheap and always runs
    assert set(states.values()) == {"skipped"}
    assert len(states) == 6  # the two apt packages are two items
    assert (vm["root"] / "ran.txt").read_text(encoding="utf-8") == "ran\n"

    link.unlink()  # a marker without its file does not count
    third = _apply(vm, _recipe(vm))
    assert {item.what: item.state for item in setupscript.parse_timings(third.stdout)[0]}[
        "hf o/open/vae/v.safetensors"] == "done"
    forced = _apply(vm, _recipe(vm), force=True)
    assert "skipped" not in {item.state for item in setupscript.parse_timings(forced.stdout)[0]}


def test_a_gated_repo_fails_its_item_and_blocks_the_run_lines(vm: dict[str, Path]) -> None:
    result = _apply(vm, _recipe(vm, "o/closed"))
    assert result.returncode == 1
    states = {item.what: item.state for item in setupscript.parse_timings(result.stdout)[0]}
    assert states["hf o/closed/vae/v.safetensors"] == "failed"
    assert states["git src-repo"] == "done"
    assert states["run echo ran >> ran.txt"] == "blocked"
    assert "o/closed is gated ('manual')" in result.stdout + result.stderr
    assert "SETUP FAILED" in result.stdout
    missing = _apply(vm, _recipe(vm, "o/missing"))
    assert missing.returncode == 1 and "cannot read" in missing.stdout + missing.stderr


def test_dataset_files_and_whole_repos_install_skip_and_come_back(vm: dict[str, Path]) -> None:
    root = vm["root"]
    recipe = parse_recipe({"hf": [
        {"repo": "o/data", "type": "dataset", "file": "rows/train.csv", "dest": str(root / "data")},
        {"repo": "o/data", "type": "dataset", "dest": str(root / "data")},
        {"repo": "o/whole"}]}, "t")
    first = _apply(vm, recipe)
    assert first.returncode == 0, first.stdout + first.stderr
    assert {what: state for what, state in _states(first).items() if what != "hf tool"} == {
        "hf dataset o/data/rows/train.csv": "done", "hf dataset o/data": "done", "hf o/whole": "done"}
    hf = root / "hf"
    assert (hf / "datasets" / "o" / "data" / "rows" / "train.csv").read_text(encoding="utf-8") == "dataset o/data\n"
    assert (root / "data" / "train.csv").resolve() == hf / "datasets" / "o" / "data" / "rows" / "train.csv"
    assert (root / "data" / "data").is_symlink() and (root / "data" / "data").resolve() == hf / "datasets" / "o" / "data"
    assert (hf / "o" / "whole" / "data" / "model.bin").read_text(encoding="utf-8") == "model o/whole\n"
    assert not (hf / "o" / "data").exists()  # a dataset never lands where a model of that name would
    calls = vm["log"].read_text(encoding="utf-8")
    assert "hf download o/data rows/train.csv --local-dir " in calls and calls.count("--repo-type dataset") == 2

    again = _apply(vm, recipe)
    assert again.returncode == 0 and {state for what, state in _states(again).items() if what != "hf tool"} == {
        "skipped"}
    assert vm["log"].read_text(encoding="utf-8") == calls  # no download the second time

    for folder in (hf / "datasets" / "o" / "data", hf / "o" / "whole"):  # emptied, .cache included
        shutil.rmtree(folder)
        folder.mkdir()
    third = _apply(vm, recipe)
    assert third.returncode == 0, third.stdout + third.stderr
    assert {what: state for what, state in _states(third).items() if what != "hf tool"} == {
        "hf dataset o/data/rows/train.csv": "done", "hf dataset o/data": "done", "hf o/whole": "done"}
    assert (root / "data" / "data" / "README.md").exists() and (hf / "o" / "whole" / "README.md").exists()
    labels = [item.what for item in setupscript.parse_timings(third.stdout)[0]]
    assert labels.index("hf dataset o/data") < labels.index("hf dataset o/data/rows/train.csv")  # whole repos first


def test_a_dataset_is_gate_checked_on_the_datasets_api(vm: dict[str, Path]) -> None:
    gated = _apply(vm, parse_recipe({"hf": [{"repo": "o/closed", "type": "dataset"}]}, "t"))
    assert gated.returncode == 1 and "o/closed is gated ('auto')" in gated.stdout + gated.stderr
    model_only = _apply(vm, parse_recipe({"hf": [{"repo": "o/open", "type": "dataset", "file": "f"}]}, "t"))
    assert model_only.returncode == 1 and "o/open: cannot read" in model_only.stdout + model_only.stderr
    assert not (vm["root"] / "hf" / "datasets" / "o" / "open").exists()


def test_a_real_folder_where_the_link_goes_fails_the_item_and_a_stale_link_is_replaced(
        vm: dict[str, Path]) -> None:
    models = vm["root"] / "models"
    (models / "whole").mkdir(parents=True)  # a real folder named like the repo, as ComfyUI's models/vae/
    (models / "whole" / "own.txt").write_text("mine\n", encoding="utf-8")
    recipe = parse_recipe({"hf": [{"repo": "o/whole", "dest": str(models)},
                                  {"repo": "o/open", "file": "vae/v.safetensors", "dest": str(models)}]}, "t")
    blocked = _apply(vm, recipe)
    assert blocked.returncode == 1 and _states(blocked)["hf o/whole"] == "failed"
    assert (f"cannot link {models / 'whole'}: a real file or folder of that name is in the way; move or delete it, "
            "or give the item another dest") in blocked.stdout
    assert sorted(path.name for path in (models / "whole").iterdir()) == ["own.txt"]  # nothing nested
    assert not (vm["root"] / "markers" / item_key("hf", recipe.hf[0])).exists()

    shutil.rmtree(models / "whole")
    (models / "v.safetensors").unlink()
    (models / "v.safetensors").symlink_to(vm["root"] / "gone")  # a stale link
    marker = vm["root"] / "markers" / item_key("hf", recipe.hf[1])
    marker.unlink()
    fixed = _apply(vm, recipe)
    assert fixed.returncode == 0, fixed.stdout + fixed.stderr
    hf = vm["root"] / "hf"
    assert (models / "whole").is_symlink() and (models / "whole").resolve() == hf / "o" / "whole"
    assert (models / "v.safetensors").resolve() == hf / "o" / "open" / "vae" / "v.safetensors"
    assert not (hf / "o" / "whole" / "whole").exists()


def test_a_real_file_where_the_link_goes_is_kept_and_fails_the_item(vm: dict[str, Path]) -> None:
    models = vm["root"] / "models"
    models.mkdir()
    (models / "v.safetensors").write_text("copied by hand\n", encoding="utf-8")
    recipe = parse_recipe({"hf": [{"repo": "o/open", "file": "vae/v.safetensors", "dest": str(models)}]}, "t")
    result = _apply(vm, recipe)
    assert result.returncode == 1 and _states(result)["hf o/open/vae/v.safetensors"] == "failed"
    assert (f"cannot link {models / 'v.safetensors'}: a real file or folder of that name is in the way; move or "
            "delete it, or give the item another dest") in result.stdout
    assert not (models / "v.safetensors").is_symlink()
    assert (models / "v.safetensors").read_text(encoding="utf-8") == "copied by hand\n"
    assert not (vm["root"] / "markers" / item_key("hf", recipe.hf[0])).exists()


def test_another_ln_failure_shows_lns_own_error_only(vm: dict[str, Path]) -> None:
    models = vm["root"] / "models"
    models.mkdir()
    (vm["bin"] / "ln").write_text("#!/bin/bash\necho \"ln: failed to create symbolic link: Permission denied\" >&2\n"
                                  "exit 1\n", encoding="utf-8")
    (vm["bin"] / "ln").chmod(0o755)
    result = _apply(vm, parse_recipe({"hf": [{"repo": "o/open", "file": "f.bin", "dest": str(models)}]}, "t"))
    assert result.returncode == 1 and _states(result)["hf o/open/f.bin"] == "failed"
    assert "Permission denied" in result.stderr and "in the way" not in result.stdout + result.stderr


def _states(result: subprocess.CompletedProcess[str]) -> dict[str, str]:
    return {item.what: item.state for item in setupscript.parse_timings(result.stdout)[0]}


def test_parse_timings() -> None:
    log = "\n".join(["### 10:00:00 +0s start apt ffmpeg", "noise", "### 10:00:01 +1s start hf o/m/f",
                     "### 10:00:05 +5s done apt ffmpeg in 5s", "### 10:00:09 +9s FAILED hf o/m/f in 8s (exit 1)",
                     "### 10:00:09 +9s skip pip x (done before)", "### 10:00:09 +9s blocked run y (an earlier item "
                     "failed)", "### 10:00:09 +9s SETUP FAILED in 9s (1 failed)"])
    items, total = setupscript.parse_timings(log)
    assert [(item.what, item.state, item.at, item.seconds) for item in items] == [
        ("apt ffmpeg", "done", 0, 5), ("hf o/m/f", "failed", 1, 8), ("pip x", "skipped", 9, None),
        ("run y", "blocked", 9, None)]
    assert total == 9
    assert setupscript.parse_timings("### 1 +2s start x")[1] is None


# -- the operation and the command (jobs faked) -----------------------------------------------------

class _FakeSession:
    name = "sc7"
    route = "ssh"

    def __init__(self) -> None:
        self.notes: list[str] = []

    def say(self, line: str) -> None:
        self.notes.append(line)


LOG = ("### 10:00:00 +0s start apt ffmpeg\napt says hi\n### 10:00:04 +4s done apt ffmpeg in 4s\n"
       "### 10:00:04 +4s SETUP DONE in 4s\n")


@pytest.fixture
def fake_jobs(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    seen: dict[str, Any] = {"exit": 0, "log": LOG}

    def follow(session: Any, job_id: str, offset: int, out: Any) -> None:
        text = seen["log"]
        out(text[:20])  # a line split across two chunks
        out(text[20:])

    monkeypatch.setattr(jobs, "remove", lambda session, job_id: seen.setdefault("removed", job_id))
    monkeypatch.setattr(jobs, "start", lambda session, script, cwd, job_id: seen.update(script=script, id=job_id))
    monkeypatch.setattr(jobs, "follow", follow)
    monkeypatch.setattr(jobs, "status", lambda session, job_id: JobStatus(job_id, "done", seen["exit"]))
    monkeypatch.setattr("schu_colab.ssh.Session.connect", lambda self: None)  # SSH opens
    return seen


def test_setup_runs_one_job_and_reports(fake_jobs: dict[str, Any]) -> None:
    lines: list[str] = []
    report = machine_setup.setup(_FakeSession(), [Recipe("t", apt=("ffmpeg",))], out=lines.append)
    assert fake_jobs["removed"] == fake_jobs["id"] == "setup-t"
    assert "apt_install" in fake_jobs["script"]
    assert lines == ["### 10:00:00 +0s start apt ffmpeg", "### 10:00:04 +4s done apt ffmpeg in 4s",
                     "### 10:00:04 +4s SETUP DONE in 4s"]
    assert report.ok and report.seconds == 4 and report.tail == []
    assert report.as_dict()["counts"] == {"done": 1, "skipped": 0, "failed": 0, "blocked": 0}
    with pytest.raises(SchuColabError, match="nothing to set up"):
        machine_setup.setup(_FakeSession(), [])
    with pytest.raises(SchuColabError, match="not a section"):
        machine_setup.setup(_FakeSession(), [Recipe("t")], only=["models"])


def test_setup_command_text_and_failure(fake_jobs: dict[str, Any], tmp_path: Path,
                                        capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "t.yaml").write_text("apt: [ffmpeg]\n", encoding="utf-8")
    assert cli.main(["setup", "sc7", "--preset", "gpu-webgl", str(tmp_path / "t.yaml")]) == 0
    out = capsys.readouterr().out
    assert out.startswith("### 10:00:00 +0s start apt ffmpeg\n")
    assert "setup-gpu-webgl-t on sc7 over SSH: done; 1 done, 0 skipped" in out and "+0         4s  done     apt ffmpeg" in out
    fake_jobs.update(exit=1, log="### 10:00:00 +0s start apt ffmpeg\nE: no package\n"
                                 "### 10:00:01 +1s FAILED apt ffmpeg in 1s (exit 100)\n")
    assert cli.main(["--json", "setup", "sc7", str(tmp_path / "t.yaml"), "--only", "apt"]) == 1
    document = json.loads(capsys.readouterr().out)
    assert document["ok"] is False and document["counts"]["failed"] == 1 and "E: no package" in document["tail"]
    assert cli.main(["setup", "sc7", str(tmp_path / "t.yaml")]) == 1
    assert "next: schu-colab job logs sc7 setup-t" in capsys.readouterr().out


def test_setup_over_the_kernel_route_runs_the_job_and_shares_its_markers_with_the_ssh_route(
        vm: dict[str, Path], local: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    from schu_colab import kernel
    root = vm["root"]
    real = setupscript.setup_script
    monkeypatch.setattr(setupscript, "setup_script", lambda recipes, only=(), force=False: real(
        recipes, only, force, str(root / "markers"), str(root / "hf"), f"file://{vm['api']}"))
    monkeypatch.setattr(kernel, "FOLLOW_PAUSE", 0.05)
    monkeypatch.setattr(jobs, "KERNEL_BACKLOG_PAUSE", 0.0)
    monkeypatch.setenv("PATH", f"{vm['bin']}:{os.environ['PATH']}")
    apt = vm["bin"] / "apt-get"  # fails while the file apt-fails exists
    apt.write_text(FAKE.format(log=vm["log"], body=f"[ ! -e {root / 'apt-fails'} ]"), encoding="utf-8")
    (root / "apt-fails").touch()
    recipe = root / "k.yaml"
    recipe.write_text(json.dumps({"apt": ["ffmpeg"], "pip": ["numpy"], "run": ["echo ran >> ran.txt"],
                                  "hf": [{"repo": "o/open", "file": "c.json", "dest": str(root / "models")}]}),
                      encoding="utf-8")

    assert cli.main(["setup", "sc7", "--route", "kernel", str(recipe)]) == 1  # apt fails: the run line is blocked
    captured = capsys.readouterr()
    assert "route: kernel (colab exec) to sc7" in captured.err
    assert "setup-k on sc7 over the kernel route (colab exec): FAILED (exit 1); 3 done, 0 skipped, 1 failed, " \
           "1 blocked" in captured.out
    assert "### " in captured.out.splitlines()[0] and "next: schu-colab job logs sc7 setup-k" in captured.out
    assert (root / "models" / "c.json").is_symlink() and not (root / "ran.txt").exists()
    assert (Path(jobs.JOBS_DIR) / "setup-k" / "exit").read_text(encoding="utf-8").strip() == "1"
    script = machine_setup.compile_script([load_recipe(recipe)])
    assert (Path(jobs.JOBS_DIR) / "setup-k" / "cmd").read_text(encoding="utf-8") == f"{script}\n"  # as over SSH
    [upload] = [args for args in local.copies if args[1] == "upload"]
    assert Path(upload[5]).parent == Path(jobs.COMMANDS_DIR) and not Path(upload[4]).exists()  # local file deleted
    assert list(Path(jobs.COMMANDS_DIR).iterdir()) == []  # the start deleted the uploaded script
    assert not any("echo ran" in entry or "c.json" in entry for entry in local.history)  # no cell holds the script
    assert max(local.code_sizes) < 8000

    (root / "apt-fails").unlink()  # the SSH route runs the same script as the same job: it goes on from the markers
    over_ssh = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=60, cwd=root)
    states = {item.what: item.state for item in setupscript.parse_timings(over_ssh.stdout)[0]}
    assert states == {"hf tool": "done", "apt ffmpeg": "done", "pip numpy": "skipped",
                      "hf o/open/c.json": "skipped", "run echo ran >> ran.txt": "done"}

    assert cli.main(["--json", "setup", "sc7", str(recipe), "--route", "kernel"]) == 0
    document = json.loads(capsys.readouterr().out)
    assert document["route"] == "kernel" and document["ok"] and document["counts"]["done"] == 1  # the hf tool check
    assert document["counts"]["skipped"] == 4 and (root / "ran.txt").read_text(encoding="utf-8") == "ran\n"
    assert local.overlaps == 0


def test_a_clone_into_a_folder_that_already_holds_files(vm: dict[str, Path]) -> None:
    dest = vm["root"] / "clone"
    (dest / "models" / "vae").mkdir(parents=True)
    (dest / "models" / "vae" / "v.safetensors").write_text("linked first\n", encoding="utf-8")
    recipe = parse_recipe({"git": [{"url": str(vm["source"]), "dest": str(dest)}]}, "t")
    result = _apply(vm, recipe)
    assert result.returncode == 0, result.stdout + result.stderr
    assert (dest / "requirements.txt").exists() and (dest / ".git").is_dir()
    assert (dest / "models" / "vae" / "v.safetensors").read_text(encoding="utf-8") == "linked first\n"


def test_remove_script_deletes_only_ended_jobs(tmp_path: Path) -> None:
    root = tmp_path / "jobs"
    for name, files in (("ended", {"exit": "0", "runner": "1"}), ("live", {"runner": str(os.getpid())})):
        (root / name).mkdir(parents=True)
        for file, text in files.items():
            (root / name / file).write_text(text, encoding="utf-8")

    def remove(job_id: str) -> str:
        return subprocess.run(["bash", "-c", jobs.remove_script(job_id, str(root))], capture_output=True, text=True,
                              timeout=30, check=True).stdout.strip()

    assert (remove("ended"), remove("live"), remove("nope")) == ("removed", "running", "gone")
    assert sorted(path.name for path in root.iterdir()) == ["live"]


def test_the_script_limit_is_the_argument_that_starts_it_over_ssh() -> None:
    """The longest script is the one whose SSH start fits in one argument: Linux runs it at the limit and refuses one
    byte more (E2BIG), and compile_script refuses exactly the scripts past it, on both routes."""
    from schu_colab.ssh import remote_command

    def recipe(length: int) -> Recipe:
        return parse_recipe({"run": ["echo " + "a" * length]}, "big")

    def size(length: int) -> int:
        recipes = [recipe(length)]
        return machine_setup.ssh_argument_bytes(setupscript.setup_script(recipes), machine_setup.job_id(recipes))

    low, high = 0, jobs.ARG_MAX
    while low < high:  # the longest run line that fits
        middle = (low + high + 1) // 2
        low, high = (middle, high) if size(middle) <= jobs.ARG_MAX else (low, middle - 1)
    fits = machine_setup.compile_script([recipe(low)])
    assert 60_000 < len(fits) < 66_000  # the script is twice in the argument
    line = remote_command(jobs.start_script("setup-big", fits, jobs.JOBS_DIR, once="0" * 16))
    assert len(line.encode("utf-8")) + 1 == size(low) <= jobs.ARG_MAX
    assert subprocess.run(["true", line], timeout=30).returncode == 0
    with pytest.raises(OSError) as refused:
        subprocess.run(["true", line + "a" * (jobs.ARG_MAX - size(low) + 1)], timeout=30)
    assert refused.value.errno == 7  # E2BIG
    with pytest.raises(SchuColabError) as error:
        machine_setup.compile_script([recipe(low + 1)], name="sc7")
    assert f"the setup script is {len(fits) + 1:,} bytes: started over SSH it is one argument of " \
           f"{size(low + 1):,} bytes, over the 131,072 bytes Linux passes in one argument" in error.value.message
    assert "Split the recipe into smaller recipe files" in error.value.message
