"""Setup recipes: a short YAML file that says what to install on a Colab VM.

The format (every key is optional; any other key is an error)::

    description: Tools and one VAE.     # one line on what the recipe is for (never part of an item)
    apt: [ffmpeg]                       # Debian packages (apt-get install --no-install-recommends)
    apt_recommends: true                # install this recipe's apt packages with their recommended ones
    pip: ["huggingface_hub[hf_xet]"]    # one pip argument per entry (a requirement spec)
    git:                                # clones; ref (a branch, tag or commit) is checked out
      - {url: https://github.com/comfyanonymous/ComfyUI, dest: /content/ComfyUI, ref: master,
         requirements: true}            # requirements: pip install DEST/requirements.txt, torch lines left out
    hf:                                 # ungated Hugging Face files or whole repos, downloaded without a token
      - {repo: unsloth/LTX-2.3-GGUF, file: vae/x.safetensors, dest: /content/ComfyUI/models/vae/}
      - {repo: OWNER/DATA, type: dataset, dest: /content/data/}   # no file: the whole repo
    url:                                # https archives, checked with sha256 and unpacked into dest
      - {url: https://example.org/data.tar.gz, dest: /content/data, sha256: <64 hex>, extract: tar}
    run:                                # shell lines, in order, after everything above
      - nvidia-smi                      # (a first line "# text" labels a multi-line entry)

An ``hf`` item has ``type`` ``model`` (the default) or ``dataset``; without ``file`` the whole repo is
downloaded. A model goes to ``/content/hf/<repo>/``, a dataset to ``/content/hf/datasets/<repo>/``
(so ``datasets`` is not accepted as a model repo's owner). ``dest`` is always a folder that gets one
symlink: named like the file and pointing at it, or, for a whole repo, named like the repo (the part
after the ``/``) and pointing at the repo folder; two items whose links would collide with different
targets are refused when the script is made. A relative path is under ``/content``. A ``url`` item needs an ``https://`` URL that ends in a
file name, an absolute ``dest`` folder and the file's ``sha256``; ``extract`` (``tar``, ``zip``, ``gz``
or ``none``) defaults from the file name: ``.tar``, ``.tar.gz``, ``.tgz``, ``.tar.bz2``, ``.tar.xz``
and ``.tar.zst`` are ``tar``, ``.zip`` is ``zip``, any other ``.gz`` is ``gz``, the rest ``none``.
A zstd tar needs ``zstd`` on the VM (Colab has none; ``apt: [zstd]`` and a second ``setup`` run).
``apt_recommends`` (default false) installs the recipe's ``apt`` packages with ``--install-recommends``;
a package one recipe asks for with recommends and another without is installed once, with them.
apt adds no recommended packages to a package that is already installed, so a package installed earlier
without them (by the image or by a recipe without the flag) does not get them.
A JSON file is valid YAML, so ``.json`` recipes load too.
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
from urllib.parse import unquote, urlsplit

import yaml

from schu_colab.errors import SchuColabError

#: The sections of a recipe, in the order they appear in the file.
SECTIONS = ("apt", "pip", "git", "hf", "url", "run")
#: The top-level keys of a recipe file: an optional ``description`` and the sections.
RECIPE_KEYS = ("description", *SECTIONS, "apt_recommends")
GIT_KEYS = {"url": True, "dest": True, "ref": False, "requirements": False}
HF_KEYS = {"repo": True, "file": False, "dest": False, "type": False}
#: The Hugging Face repo types an ``hf`` item can name; the first is the default.
HF_TYPES = ("model", "dataset")
URL_KEYS = {"url": True, "dest": True, "sha256": True, "extract": False}
#: How a ``url`` item is unpacked: ``tar -xf``, unzip, ``gunzip``, or the file placed as it is.
EXTRACTS = ("tar", "zip", "gz", "none")
TAR_SUFFIXES = (".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tar.xz", ".tar.zst")
SHA256_PATTERN = re.compile(r"[0-9a-fA-F]{64}")
REPO_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*")
APT_PATTERN = re.compile(r"[a-z0-9][a-z0-9+.:=~-]*")
NAME_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


@dataclass(frozen=True)
class GitItem:
    """A git clone: ``url`` into ``dest``, ``ref`` checked out, ``requirements`` installed without the torch lines."""

    url: str
    dest: str
    ref: str | None = None
    requirements: bool = False


@dataclass(frozen=True)
class HfItem:
    """An ungated Hugging Face download: ``file`` of the repo ``repo`` (the whole repo when ``file`` is
    None), linked into the folder ``dest``; ``type`` is ``model`` or ``dataset``."""

    repo: str
    file: str | None = None
    dest: str | None = None
    type: str = "model"


@dataclass(frozen=True)
class UrlItem:
    """One archive: ``url`` downloaded, checked against ``sha256`` (lower-case hex) and unpacked into
    the folder ``dest`` as ``extract`` (``tar``, ``zip``, ``gz`` or ``none``). :func:`parse_recipe`
    checks the fields; an item built here directly is used as it is."""

    url: str
    dest: str
    sha256: str
    extract: str


@dataclass(frozen=True)
class Recipe:
    """A parsed recipe: its ``name`` (the file's stem or the preset's name), its six sections, a
    ``description`` (what it is for; not part of any :func:`item_key`) and ``apt_recommends`` (its ``apt``
    packages are installed with their recommended packages)."""

    name: str
    apt: tuple[str, ...] = ()
    pip: tuple[str, ...] = ()
    git: tuple[GitItem, ...] = ()
    hf: tuple[HfItem, ...] = ()
    url: tuple[UrlItem, ...] = ()
    run: tuple[str, ...] = ()
    source: str = field(default="", compare=False)
    description: str = field(default="", compare=False)
    apt_recommends: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {"name": self.name, "description": self.description, **{section: [asdict(item) if not isinstance(item, str) else item
                                                for item in getattr(self, section)] for section in SECTIONS},
                "apt_recommends": self.apt_recommends}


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
    kind = data.get("type", HF_TYPES[0])
    dataset_hint = "for a dataset write type: dataset and repo: OWNER/NAME"
    if not REPO_PATTERN.fullmatch(repo):
        hint = f"; {dataset_hint}" if repo.split("/", 1)[0] == "datasets" else ""
        raise _fail(source, f"{where}.repo {repo!r} is not OWNER/NAME{hint}")
    if kind not in HF_TYPES:
        raise _fail(source, f"{where}.type {kind!r} is not one of {', '.join(HF_TYPES)}")
    if kind == "model" and repo.split("/", 1)[0] == "datasets":
        raise _fail(source, f"{where}.repo {repo!r} has the owner 'datasets'; {dataset_hint}")
    file = None
    if "file" in data:
        file = _text(data["file"], source, f"{where}.file")
        if file.startswith("/") or ".." in file.split("/"):
            raise _fail(source, f"{where}.file {file!r} must be a path inside the repo")
    dest = data.get("dest")
    return HfItem(repo, file, None if dest is None else _text(dest, source, f"{where}.dest"), kind)


def url_name(url: str) -> str:
    """The file name at the end of ``url``'s path (``data.tar.gz``), percent-decoded; empty when there is none."""
    return unquote(urlsplit(url).path.rsplit("/", 1)[-1])


def default_extract(name: str) -> str:
    """The ``extract`` of a file called ``name`` when the recipe gives none."""
    lower = name.lower()
    if lower.endswith(TAR_SUFFIXES):
        return "tar"
    if lower.endswith(".zip"):
        return "zip"
    if lower.endswith(".gz"):
        return "gz"
    return "none"


def _url(value: Any, source: str, where: str) -> UrlItem:
    data = _mapping(value, URL_KEYS, source, where)
    url = _text(data["url"], source, f"{where}.url")
    if not url.startswith("https://") or any(char.isspace() for char in url):
        raise _fail(source, f"{where}.url {url!r} must be an https:// URL without spaces")
    name = url_name(url)
    if name in ("", ".", "..") or "/" in name or "\\" in name:
        raise _fail(source, f"{where}.url {url!r} must end in a file name")
    if any(ord(char) < 32 or ord(char) == 127 for char in url + name):
        raise _fail(source, f"{where}.url {url!r} must not hold control characters (also not %-encoded ones)")
    dest = _text(data["dest"], source, f"{where}.dest")
    if not dest.startswith("/") or ".." in dest.split("/"):
        raise _fail(source, f"{where}.dest {dest!r} must be an absolute folder path like /content/data")
    sha256 = data["sha256"]
    if not isinstance(sha256, str) or not SHA256_PATTERN.fullmatch(sha256):
        raise _fail(source, f"{where}.sha256 must be the file's SHA-256 as 64 hex characters (sha256sum FILE)")
    extract = data.get("extract", default_extract(name))
    if extract not in EXTRACTS:
        raise _fail(source, f"{where}.extract {extract!r} is not one of {', '.join(EXTRACTS)}")
    return UrlItem(url, dest, sha256.lower(), extract)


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
        raise _fail(source, f"a recipe is a mapping with keys {', '.join(RECIPE_KEYS)}")
    unknown = sorted(set(map(str, data)) - set(RECIPE_KEYS))
    if unknown:
        raise _fail(source, f"unknown key {unknown[0]!r} (known: {', '.join(RECIPE_KEYS)})")
    description = _text(data["description"], source, "description").strip() if "description" in data else ""
    apt_recommends = data.get("apt_recommends", False)
    if not isinstance(apt_recommends, bool):
        raise _fail(source, f"apt_recommends must be true or false, not {apt_recommends!r}")
    return Recipe(
        name,
        apt=_strings(data.get("apt", []), source, "apt"),
        pip=_strings(data.get("pip", []), source, "pip"),
        git=tuple(_git(item, source, f"git[{index}]") for index, item in enumerate(_list(data.get("git", []),
                                                                                        source, "git"))),
        hf=tuple(_hf(item, source, f"hf[{index}]") for index, item in enumerate(_list(data.get("hf", []),
                                                                                     source, "hf"))),
        url=tuple(_url(item, source, f"url[{index}]") for index, item in enumerate(_list(data.get("url", []),
                                                                                       source, "url"))),
        run=_strings(data.get("run", []), source, "run"),
        source=source,
        description=description,
        apt_recommends=apt_recommends,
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


def item_key(section: str, item: str | GitItem | HfItem | UrlItem, recommends: bool = False) -> str:
    """The marker name of one item: a short SHA-256 of its section and fields. An ``hf`` item of
    ``type`` ``model`` leaves ``type`` out, so a model file keeps the key it had before ``hf`` items
    had a type, and its marker on a VM still counts. ``recommends`` (an ``apt`` package installed with
    its recommended packages) gives another key than the plain package, so a package installed without
    them is installed again."""
    fields: Any = item if isinstance(item, str) else asdict(item)
    if isinstance(item, HfItem) and item.type == "model":
        del fields["type"]
    if recommends:
        fields = {"package": fields, "recommends": True}
    text = json.dumps([section, fields], sort_keys=True, ensure_ascii=False)
    return f"{section}-{hashlib.sha256(text.encode('utf-8')).hexdigest()[:16]}"


def describe(section: str, item: str | GitItem | HfItem | UrlItem, recommends: bool = False) -> str:
    """A short label for one item (``hf unsloth/X/vae/a.safetensors``, ``hf dataset o/d`` for a whole
    dataset repo, ``apt fpc (with recommends)``), as the log and the summary show it.
    A ``run`` line whose first line is a ``# comment`` is labelled by that comment."""
    if recommends:
        return f"{describe(section, item)} (with recommends)"
    if isinstance(item, GitItem):
        return f"git {item.url.rstrip('/').removesuffix('.git').rsplit('/', 1)[-1]}"
    if isinstance(item, HfItem):
        kind = "" if item.type == "model" else f"{item.type} "
        return f"hf {kind}{item.repo}" + ("" if item.file is None else f"/{item.file}")
    if isinstance(item, UrlItem):
        return f"url {url_name(item.url)}"
    first = item.strip().splitlines()[0]
    line = first.lstrip("#").strip() if first.startswith("#") else " ".join(item.split())
    return f"{section} {line if len(line) <= 60 else line[:57] + '...'}"
