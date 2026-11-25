"""Setup recipes: a short YAML file that says what to install on a Colab VM.

The format (every key is optional; any other key is an error)::

    apt: [ffmpeg]                       # Debian packages (apt-get install --no-install-recommends)
    pip: ["huggingface_hub[hf_xet]"]    # one pip argument per entry (a requirement spec)
    git:                                # clones; ref (a branch, tag or commit) is checked out
      - {url: https://github.com/comfyanonymous/ComfyUI, dest: /content/ComfyUI, ref: master,
         requirements: true}            # requirements: pip install DEST/requirements.txt, torch lines left out
    hf:                                 # ungated Hugging Face files, downloaded without a token
      - {repo: unsloth/LTX-2.3-GGUF, file: vae/x.safetensors, dest: /content/ComfyUI/models/vae/}
    run:                                # shell lines, in order, after everything above
      - nvidia-smi                      # (a first line "# text" labels a multi-line entry)

An ``hf`` file goes to ``/content/hf/<repo>/<file>``; ``dest`` is a folder that gets a symlink to
it. A relative path is under ``/content``. A JSON file is valid YAML, so ``.json`` recipes load too.
Each entry is one *item*: :func:`item_key` hashes it, and the VM keeps a marker per finished item,
so a re-run skips what is done (see :mod:`schu_colab.setupscript`).
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from schu_colab.errors import SchuColabError

#: The sections of a recipe, in the order they appear in the file.
SECTIONS = ("apt", "pip", "git", "hf", "run")
GIT_KEYS = {"url": True, "dest": True, "ref": False, "requirements": False}
HF_KEYS = {"repo": True, "file": True, "dest": False}
REPO_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*")
APT_PATTERN = re.compile(r"[a-z0-9][a-z0-9+.:=~-]*")
NAME_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


@dataclass(frozen=True)
class GitItem:
    """A git clone: ``url`` into ``dest``, ``ref`` checked out, ``requirements`` installed (torch kept)."""

    url: str
    dest: str
    ref: str | None = None
    requirements: bool = False


@dataclass(frozen=True)
class HfItem:
    """One ungated Hugging Face file: ``file`` of the model repo ``repo``, linked into the folder ``dest``."""

    repo: str
    file: str
    dest: str | None = None


@dataclass(frozen=True)
class Recipe:
    """A parsed recipe: its ``name`` (the file's stem or the preset's name) and its five sections."""

    name: str
    apt: tuple[str, ...] = ()
    pip: tuple[str, ...] = ()
    git: tuple[GitItem, ...] = ()
    hf: tuple[HfItem, ...] = ()
    run: tuple[str, ...] = ()
    source: str = field(default="", compare=False)

    def as_dict(self) -> dict[str, Any]:
        return {"name": self.name, **{section: [asdict(item) if not isinstance(item, str) else item
                                                for item in getattr(self, section)] for section in SECTIONS}}


def _fail(source: str, message: str) -> SchuColabError:
    return SchuColabError(f"{source}: {message}", "schu-colab setup --help")


def _text(value: Any, source: str, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise _fail(source, f"{where} must be a non-empty string, not {value!r}")
    return value


def _strings(value: Any, source: str, section: str) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise _fail(source, f"{section} must be a list, not {type(value).__name__}")
    words = tuple(_text(item, source, f"{section}[{index}]") for index, item in enumerate(value))
    for word in words:
        if section == "apt" and not APT_PATTERN.fullmatch(word):
            raise _fail(source, f"apt package {word!r} is not a Debian package name")
        if section == "pip" and "\n" in word:
            raise _fail(source, f"pip entry {word!r} must be one line (one pip argument per entry)")
    return words


def _mapping(value: Any, keys: dict[str, bool], source: str, where: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise _fail(source, f"{where} must be a mapping like {{{', '.join(f'{key}: ...' for key in keys)}}}")
    unknown = sorted(set(map(str, value)) - set(keys))
    if unknown:
        raise _fail(source, f"{where} has unknown key {unknown[0]!r} (known: {', '.join(keys)})")
    missing = [key for key, required in keys.items() if required and key not in value]
    if missing:
        raise _fail(source, f"{where} needs {missing[0]!r}")
    return value


def _git(value: Any, source: str, where: str) -> GitItem:
    data = _mapping(value, GIT_KEYS, source, where)
    ref = data.get("ref")
    requirements = data.get("requirements", False)
    if not isinstance(requirements, bool):
        raise _fail(source, f"{where}.requirements must be true or false")
    return GitItem(_text(data["url"], source, f"{where}.url"), _text(data["dest"], source, f"{where}.dest"),
                   None if ref is None else _text(str(ref), source, f"{where}.ref"), requirements)


def _hf(value: Any, source: str, where: str) -> HfItem:
    data = _mapping(value, HF_KEYS, source, where)
    repo = _text(data["repo"], source, f"{where}.repo")
    if not REPO_PATTERN.fullmatch(repo):
        raise _fail(source, f"{where}.repo {repo!r} is not OWNER/NAME")
    file = _text(data["file"], source, f"{where}.file")
    if file.startswith("/") or ".." in file.split("/"):
        raise _fail(source, f"{where}.file {file!r} must be a path inside the repo")
    dest = data.get("dest")
    return HfItem(repo, file, None if dest is None else _text(dest, source, f"{where}.dest"))


def _list(value: Any, source: str, section: str) -> list[Any]:
    if not isinstance(value, list):
        raise _fail(source, f"{section} must be a list, not {type(value).__name__}")
    return value


def parse_recipe(data: Any, name: str, source: str = "recipe") -> Recipe:
    """Check ``data`` (a recipe's parsed YAML) and return the :class:`Recipe`; any mistake raises
    :class:`SchuColabError` naming ``source`` and the bad key."""
    if not NAME_PATTERN.fullmatch(name):
        raise _fail(source, f"recipe name {name!r} must use letters, digits, '.', '_' and '-'")
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise _fail(source, f"a recipe is a mapping with keys {', '.join(SECTIONS)}")
    unknown = sorted(set(map(str, data)) - set(SECTIONS))
    if unknown:
        raise _fail(source, f"unknown key {unknown[0]!r} (known: {', '.join(SECTIONS)})")
    return Recipe(
        name,
        apt=_strings(data.get("apt", []), source, "apt"),
        pip=_strings(data.get("pip", []), source, "pip"),
        git=tuple(_git(item, source, f"git[{index}]") for index, item in enumerate(_list(data.get("git", []),
                                                                                        source, "git"))),
        hf=tuple(_hf(item, source, f"hf[{index}]") for index, item in enumerate(_list(data.get("hf", []),
                                                                                     source, "hf"))),
        run=_strings(data.get("run", []), source, "run"),
        source=source,
    )


def load_recipe(path: str | Path) -> Recipe:
    """Read and check the recipe file ``path``; its name is the file's stem."""
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as error:
        raise SchuColabError(f"cannot read the recipe {path}: {error.strerror}", "ls recipes/") from error
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as error:
        raise _fail(str(path), f"not valid YAML: {error}") from error
    return parse_recipe(data, path.stem, str(path))


def item_key(section: str, item: str | GitItem | HfItem) -> str:
    """The marker name of one item: a short SHA-256 of its section and fields."""
    fields = item if isinstance(item, str) else asdict(item)
    text = json.dumps([section, fields], sort_keys=True, ensure_ascii=False)
    return f"{section}-{hashlib.sha256(text.encode('utf-8')).hexdigest()[:16]}"


def describe(section: str, item: str | GitItem | HfItem) -> str:
    """A short label for one item (``hf unsloth/X/vae/a.safetensors``), as the log and the summary show it.
    A ``run`` line whose first line is a ``# comment`` is labelled by that comment."""
    if isinstance(item, GitItem):
        return f"git {item.url.rstrip('/').removesuffix('.git').rsplit('/', 1)[-1]}"
    if isinstance(item, HfItem):
        return f"hf {item.repo}/{item.file}"
    first = item.strip().splitlines()[0]
    line = first.lstrip("#").strip() if first.startswith("#") else " ".join(item.split())
    return f"{section} {line if len(line) <= 60 else line[:57] + '...'}"
