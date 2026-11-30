"""Recipes shipped with schu-colab (``schu-colab setup NAME --preset P``).

- **comfyui**: ComfyUI in ``/content/ComfyUI`` and the custom nodes named by ``nodes`` in its
  ``custom_nodes/``, each with its ``requirements.txt`` installed without the torch, torchvision and
  torchaudio lines, so pip does not reinstall them (pip can still change torch when another
  requirement demands it). Models come from a recipe of your own (``hf`` items with ``dest:
  /content/ComfyUI/models/<kind>/``) given in the same ``setup`` command.
- **gpu-webgl**: the NVIDIA Vulkan and EGL vendor files Colab leaves out, so Chromium (Playwright)
  started with ``--use-angle=vulkan`` can render WebGL on the GPU. The libraries stay in ``/usr/lib64-nvidia``,
  which is on ``LD_LIBRARY_PATH`` in a Colab SSH shell. Without ``nvidia-smi`` (a CPU VM) it
  writes nothing and succeeds.
- **lazarus**: Free Pascal (``fpc``, ``fpc-source``) and the Lazarus IDE and ``lazbuild``
  (``lazarus``), plus ``git-lfs``, ``subversion``, ``zip`` and ``unzip``, from Ubuntu's apt packages
  with their recommended packages (``apt_recommends``): one ``apt-get update -qq`` and one
  non-interactive ``apt-get install -y -qq --install-recommends`` of those packages whose marker is not
  yet written (no apt call when every one is done), as ``apt-get -y install`` does on Ubuntu (``gdb``,
  ``lazarus-doc-3.0`` and the ``-dev`` libraries Lazarus recommends come with it where the packages were
  not installed before; apt adds none to a package already installed).
- **unsloth**: Unsloth (LLM fine-tuning) in Colab's Python, as the install cell of Unsloth's official
  Colab notebooks does it (:data:`UNSLOTH_RUN`, one ``run`` item per command): ``unsloth``, ``unsloth_zoo``
  and the libraries it builds on with ``pip install --no-deps``, so pip leaves Colab's torch and its CUDA
  build alone; then ``unsloth install-kernels`` (prebuilt kernel wheels matching that torch) and the
  notebooks' pins of torchao, transformers and trl. It replaces the image's transformers, huggingface_hub and
  datasets with the notebooks' versions (transformers 4.57.6, datasets 4.3.0, huggingface_hub below 1.0, which
  transformers 4.57.6 requires); ``pip check`` then flags the image's gradio, gradio-client and diffusers, which
  require a newer huggingface_hub. ``run`` items run after every apt, pip, git and download item of the same
  ``setup``, so these pins win over a recipe's ``pip`` items. The first item stops the preset, before it
  installs any of its packages, on a VM whose ``nvidia-smi -L`` lists no GPU. It downloads no model.
- **lm-eval**: the lm-evaluation-harness (``lm-eval[hf]``, :data:`LM_EVAL_VERSION`) for ``schu-colab benchmark NAME``,
  installed under a pip constraints file of every package the image has (:data:`LM_EVAL_WRITER`), so pip fails
  rather than change one; the last item (:data:`LM_EVAL_CHECKER`) checks that ``lm_eval`` imports and that no
  constrained version changed, the :data:`LM_EVAL_PROTECTED` core packages named first.

:data:`REGISTRY` is the one list of presets: each name with its builder and the ``setup`` options
it takes. :func:`preset`, :data:`PRESETS`, the option checks of ``setup`` and ``schu-colab presets``
all read it. Each preset has a description (``Recipe.description``).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from schu_colab.errors import SchuColabError
from schu_colab.recipes import GitItem, Recipe

COMFYUI_URL = "https://github.com/Comfy-Org/ComfyUI"
COMFYUI_DIR = "/content/ComfyUI"
#: Where Colab puts the NVIDIA driver's user-space libraries.
NVIDIA_LIBS = "/usr/lib64-nvidia"
NODE_PATTERN = re.compile(r"(?P<url>https://\S+?|[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*)(?:@(?P<ref>[\w./-]+))?")

GPU_WEBGL = f"""# NVIDIA Vulkan and EGL vendor files
NV={NVIDIA_LIBS}
command -v nvidia-smi >/dev/null || {{ echo "no nvidia-smi (no GPU): nothing to do"; exit 0; }}
for f in libGLX_nvidia.so.0 libEGL_nvidia.so.0; do
  [ -f "$NV/$f" ] || {{ echo "no $NV/$f: nothing to do"; exit 0; }}
done
mkdir -p /etc/vulkan/icd.d /etc/glvnd/egl_vendor.d
echo '{{"file_format_version": "1.0.1", "ICD": {{"library_path": "'"$NV"'/libGLX_nvidia.so.0", "api_version": "1.3.0"}}}}' \\
  > /etc/vulkan/icd.d/nvidia_icd.json
echo '{{"file_format_version": "1.0.0", "ICD": {{"library_path": "'"$NV"'/libEGL_nvidia.so.0"}}}}' \\
  > /etc/glvnd/egl_vendor.d/10_nvidia.json
echo "wrote /etc/vulkan/icd.d/nvidia_icd.json and /etc/glvnd/egl_vendor.d/10_nvidia.json for $(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)"
"""


@dataclass(frozen=True)
class Option:
    """A ``setup`` option a preset takes: ``flag`` with its ``value`` form, and what it does."""

    flag: str
    value: str
    description: str

    def as_dict(self) -> dict[str, str]:
        return {"flag": self.flag, "value": self.value, "description": self.description}


NODES = Option("--nodes", "OWNER/REPO[@REF],...",
               "ComfyUI custom nodes (GitHub OWNER/REPO or an https URL, @REF a branch, tag or commit), cloned into "
               "/content/ComfyUI/custom_nodes/ with their requirements; comma-separated, repeatable")

COMFYUI_DESCRIPTION = (f"ComfyUI cloned from {COMFYUI_URL} into {COMFYUI_DIR} with its requirements.txt installed "
                       "without the torch, torchvision and torchaudio lines so pip does not reinstall them (pip can "
                       "still change torch if another requirement demands it), plus the custom nodes given by --nodes.")
GPU_WEBGL_DESCRIPTION = (f"The NVIDIA Vulkan ICD and EGL vendor files pointing at {NVIDIA_LIBS}, so Chromium started "
                         "with --use-angle=vulkan can render WebGL on the GPU; on a VM without nvidia-smi it writes "
                         "nothing and succeeds.")

#: The apt packages of the lazarus preset, in install order.
LAZARUS_APT = ("fpc", "fpc-source", "lazarus", "git-lfs", "subversion", "zip", "unzip")
LAZARUS_DESCRIPTION = ("Free Pascal (fpc, fpc-source), Lazarus with lazbuild (lazarus), git-lfs, subversion, zip and "
                       "unzip, installed from Ubuntu's apt packages with their recommended packages (gdb, the Lazarus "
                       "docs and -dev libraries), as apt-get -y install does.")

UNSLOTH_URL = "https://github.com/unslothai/unsloth"
#: The unsloth preset's ``run`` items, in order: a GPU check, then the install cell of Unsloth's Colab notebooks
#: (``nb/Llama3.2_(1B_and_3B)-Conversational.ipynb`` in github.com/unslothai/notebooks, 2026-11-28), Colab branch.
UNSLOTH_RUN = (
    "# unsloth: check for an NVIDIA GPU\n"
    "nvidia-smi -L 2>/dev/null | grep -q '^GPU ' || { echo 'nvidia-smi -L lists no GPU: unsloth needs a GPU session "
    "(schu-colab new NAME --gpu T4)'; exit 1; }",
    "# unsloth: datasets==4.3.0, sentencepiece, protobuf, hf tools\n"
    "pip install -q sentencepiece protobuf 'datasets==4.3.0' 'huggingface_hub>=0.34.0' hf_transfer",
    "# unsloth: unsloth, unsloth_zoo and their libraries, --no-deps\n"
    "pip install -q --no-deps unsloth_zoo bitsandbytes accelerate peft trl triton unsloth",
    "# unsloth: install-kernels\nunsloth install-kernels",
    "# unsloth: torchao>=0.16.0, --no-deps\npip install -q --no-deps --upgrade 'torchao>=0.16.0'",
    "# unsloth: transformers==4.57.6\npip install -q transformers==4.57.6",
    "# unsloth: trl==0.22.2, --no-deps\npip install -q --no-deps trl==0.22.2",
)
UNSLOTH_DESCRIPTION = (f"Unsloth ({UNSLOTH_URL}, LLM fine-tuning) in Colab's Python, installed as Unsloth's official "
                       "Colab notebooks do: unsloth, unsloth_zoo, bitsandbytes, accelerate, peft, trl and triton with "
                       "pip --no-deps so pip leaves Colab's torch and CUDA build alone, then `unsloth install-kernels` "
                       "(prebuilt xformers and other kernel wheels matching that torch), torchao>=0.16.0, transformers "
                       "4.57.6 and trl 0.22.2. It replaces the image's transformers, huggingface_hub and datasets "
                       "with those pins (transformers 4.57.6, datasets 4.3.0, huggingface_hub below 1.0); pip check "
                       "then flags the image's gradio, gradio-client and diffusers, which need a newer "
                       "huggingface_hub. Its run items come after every apt, pip, git and download item of the same "
                       "setup, so these pins win over a recipe's pip items. Needs a GPU session (it stops before "
                       "installing any of its packages when nvidia-smi -L lists no GPU). Downloads no model.")

LM_EVAL_URL = "https://github.com/EleutherAI/lm-evaluation-harness"
#: The lm-eval release the preset installs (task configs change between releases, and with them the scores).
LM_EVAL_VERSION = "0.4.13"
#: The core packages whose versions the lm-eval preset's last item asserts (every installed package is
#: constrained).
LM_EVAL_PROTECTED = ("torch", "torchvision", "torchaudio", "transformers", "tokenizers", "safetensors", "datasets",
                     "accelerate", "peft", "numpy", "huggingface_hub")
#: The folder of the lm-eval preset's files on the VM: ``freeze.txt`` (the image's ``pip list --format=freeze``)
#: and ``constraints.txt``.
LM_EVAL_DIR = "/content/.schu-colab/lm-eval"
LM_EVAL_CONSTRAINTS = f"{LM_EVAL_DIR}/constraints.txt"
#: Python run by the first item (and by the tests): ``write_constraints(freeze, path)`` keeps every ``NAME==VERSION``
#: line of a ``pip list --format=freeze`` text but lm-eval's own and writes them to ``path``.
LM_EVAL_WRITER = """import re
from pathlib import Path


def normal(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def write_constraints(freeze, path):
    lines = [line.strip() for line in freeze.splitlines()
             if "==" in line and normal(line.split("==")[0].strip()) != "lm-eval"]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("".join(line + chr(10) for line in lines), encoding="utf-8")
    return len(lines)
"""
#: Python run by the last item (and by the tests): ``changed_packages(constraints, version, names=None)`` lists
#: the ``NAME==VERSION`` lines of ``constraints`` (only ``names``, when given) whose installed version, by
#: ``version(name)``, differs or is gone.
LM_EVAL_CHECKER = """import re


def normal(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def changed_packages(constraints, version, names=None):
    wanted = None if names is None else {normal(name) for name in names}
    changed = []
    for line in constraints.split():
        name, _, pinned = line.partition("==")
        if wanted is not None and normal(name) not in wanted:
            continue
        try:
            now = version(name)
        except Exception:
            now = None
        if now != pinned:
            changed.append(f"{name} {pinned} -> {now}")
    return changed
"""
#: The lm-eval preset's ``run`` items, in order.
LM_EVAL_RUN = (
    "# lm-eval: constraints: every package of the image\n"
    f"mkdir -p {LM_EVAL_DIR}\n"
    f"pip list --format=freeze > {LM_EVAL_DIR}/freeze.txt\n"
    f"python3 - {LM_EVAL_DIR}/freeze.txt {LM_EVAL_CONSTRAINTS} <<'PY'\n"
    f"{LM_EVAL_WRITER}import sys\n"
    "print(write_constraints(open(sys.argv[1], encoding='utf-8').read(), sys.argv[2]), 'packages constrained')\n"
    "PY",
    f"# lm-eval: lm-eval[hf]=={LM_EVAL_VERSION} under those constraints\n"
    f"pip install -q -c {LM_EVAL_CONSTRAINTS} 'lm-eval[hf]=={LM_EVAL_VERSION}'",
    "# lm-eval: import check, packages unchanged\n"
    f"python3 - {LM_EVAL_CONSTRAINTS} <<'PY'\n"
    f"{LM_EVAL_CHECKER}import sys\n"
    "from importlib import metadata\n"
    "import lm_eval, lm_eval.models.huggingface\n"
    "constraints = open(sys.argv[1], encoding='utf-8').read()\n"
    f"core = changed_packages(constraints, metadata.version, {LM_EVAL_PROTECTED!r})\n"
    "assert not core, 'core packages changed: ' + ', '.join(core)\n"
    "others = changed_packages(constraints, metadata.version)\n"
    "assert not others, 'packages changed: ' + ', '.join(others)\n"
    "print('lm_eval', metadata.version('lm-eval'), 'imports;', len(constraints.split()), 'constrained packages unchanged')\n"
    "PY",
)
LM_EVAL_DESCRIPTION = (f"The lm-evaluation-harness ({LM_EVAL_URL}) with its Hugging Face backend, lm-eval[hf] "
                       f"{LM_EVAL_VERSION}, for `schu-colab benchmark NAME`. It first writes a pip constraints file "
                       f"({LM_EVAL_CONSTRAINTS}) pinning every package of the image at its installed version "
                       f"(from pip list --format=freeze), and installs under it, so pip fails rather than change any "
                       f"of them (torch, transformers, datasets and the other core packages among them); then checks "
                       "that lm_eval imports and that every constrained version is unchanged. Downloads no model or "
                       "dataset (lm-eval downloads a task's dataset when it runs).")

def node_item(spec: str) -> GitItem:
    """The git item of a ComfyUI custom node: ``OWNER/REPO`` (on GitHub) or an https URL, ``@REF`` optional."""
    match = NODE_PATTERN.fullmatch(spec.strip())
    if not match:
        raise SchuColabError(f"bad custom node {spec!r}: use OWNER/REPO[@REF] or https://...[@REF]",
                             "schu-colab setup NAME --preset comfyui --nodes city96/ComfyUI-GGUF")
    url = match["url"] if match["url"].startswith("https://") else f"https://github.com/{match['url']}"
    folder = url.rstrip("/").removesuffix(".git").rsplit("/", 1)[-1]
    return GitItem(url, f"{COMFYUI_DIR}/custom_nodes/{folder}", match["ref"], True)


def comfyui(nodes: Sequence[str] = ()) -> Recipe:
    """ComfyUI and the custom ``nodes``, each with its requirements without the torch lines."""
    return Recipe("comfyui", git=(GitItem(COMFYUI_URL, COMFYUI_DIR, None, True), *map(node_item, nodes)),
                  source="preset comfyui", description=COMFYUI_DESCRIPTION)


def gpu_webgl() -> Recipe:
    """The NVIDIA Vulkan and EGL vendor files (nothing on a VM without ``nvidia-smi``)."""
    return Recipe("gpu-webgl", run=(GPU_WEBGL,), source="preset gpu-webgl", description=GPU_WEBGL_DESCRIPTION)


def lazarus() -> Recipe:
    """Free Pascal, Lazarus, git-lfs, subversion, zip and unzip from Ubuntu's apt packages, with their recommends."""
    return Recipe("lazarus", apt=LAZARUS_APT, source="preset lazarus", description=LAZARUS_DESCRIPTION,
                  apt_recommends=True)


def unsloth() -> Recipe:
    """Unsloth as its official Colab notebooks install it, after a check for an NVIDIA GPU."""
    return Recipe("unsloth", run=UNSLOTH_RUN, source="preset unsloth", description=UNSLOTH_DESCRIPTION)


def lm_eval() -> Recipe:
    """lm-eval[hf] installed under constraints that keep the image's torch, transformers, datasets and the other
    :data:`LM_EVAL_PROTECTED` packages, then an import check."""
    return Recipe("lm-eval", run=LM_EVAL_RUN, source="preset lm-eval", description=LM_EVAL_DESCRIPTION)


@dataclass(frozen=True)
class Preset:
    """A registered preset: its ``build`` function and the ``setup`` options it takes besides ``--preset``.
    ``build`` takes the ``--nodes`` values when :data:`NODES` is among ``options``, else no argument."""

    build: Callable[..., Recipe]
    options: tuple[Option, ...] = ()


#: Every preset, by name, in listing order.
REGISTRY: dict[str, Preset] = {"comfyui": Preset(comfyui, (NODES,)), "gpu-webgl": Preset(gpu_webgl),
                               "lazarus": Preset(lazarus), "unsloth": Preset(unsloth), "lm-eval": Preset(lm_eval)}
PRESETS = tuple(REGISTRY)


def taking(option: Option) -> list[str]:
    """The presets that take ``option``."""
    return [name for name, found in REGISTRY.items() if option in found.options]


def nodes_error() -> SchuColabError:
    """The error for ``--nodes`` without a preset that takes it."""
    names = taking(NODES)
    return SchuColabError(f"--nodes goes with --preset {' or '.join(names)}",
                          f"schu-colab setup NAME --preset {names[0]} --nodes ...")


def registered(name: str) -> Preset:
    """The :data:`REGISTRY` entry of ``name``; an unknown name raises :class:`SchuColabError` naming the known
    presets (``next: schu-colab presets``)."""
    found = REGISTRY.get(name)
    if found is None:
        raise SchuColabError(f"no preset {name!r} (presets: {', '.join(PRESETS)})", "schu-colab presets")
    return found


def preset(name: str, nodes: Sequence[str] = ()) -> Recipe:
    """The preset ``name`` (one of :data:`PRESETS`); ``nodes`` only for a preset that takes :data:`NODES`."""
    found = registered(name)
    if NODES not in found.options:
        if nodes:
            raise nodes_error()
        return found.build()
    return found.build(nodes)
