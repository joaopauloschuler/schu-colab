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


@dataclass(frozen=True)
class Preset:
    """A registered preset: its ``build`` function and the ``setup`` options it takes besides ``--preset``.
    ``build`` takes the ``--nodes`` values when :data:`NODES` is among ``options``, else no argument."""

    build: Callable[..., Recipe]
    options: tuple[Option, ...] = ()


#: Every preset, by name, in listing order.
REGISTRY: dict[str, Preset] = {"comfyui": Preset(comfyui, (NODES,)), "gpu-webgl": Preset(gpu_webgl),
                               "lazarus": Preset(lazarus)}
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
