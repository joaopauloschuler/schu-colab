"""The bash script that applies recipes on the VM, and the timing lines it logs.

Order: the ``hf`` CLI first (``huggingface_hub[hf_xet]`` when ``hf`` or the xet transfer is
missing), then the ``hf`` and then the ``url`` downloads start in one background subshell while
``apt``, ``pip`` and ``git`` run; then the script waits for the downloads and runs the ``run`` lines
in order (not after an earlier failure). ``apt`` and ``pip`` install every package not done before in one call;
``apt`` makes two calls when some packages come from a recipe with ``apt_recommends`` (those are installed
with ``--install-recommends``, the others with ``--no-install-recommends``), after one ``apt-get update``.
apt adds no recommends to a package already installed, so for such packages installed before (without
them) a third call installs the recommends they and their automatically installed dependencies lack
(:data:`RECOMMENDS`).
A package installed with recommends also writes the marker of the plain package, so a later setup that
asks for it without recommends skips it; the plain marker alone does not count for one with recommends.

Every item logs ``### HH:MM:SS +Ns VERB WHAT`` lines (:func:`parse_timings` reads them back):
``start``, ``done WHAT in Ns``, ``FAILED WHAT in Ns (exit N)``, ``skip WHAT (done before)`` and
``blocked WHAT (an earlier item failed)``; the last line is ``SETUP DONE in Ns`` or ``SETUP FAILED
in Ns (N failed)`` (exit 1). A finished item writes its marker ``MARKERS/<item_key>``; with a marker
(and, for ``git``, ``hf`` and ``url``, its check path still there, a folder not empty) it is skipped
unless ``force``.

An ``hf`` item first asks ``https://huggingface.co/api/models/<repo>`` (``/api/datasets/<repo>``
for a dataset) and fails unless ``gated`` is ``false``; downloads run with every token variable
removed (``HF_HUB_DISABLE_IMPLICIT_TOKEN=1``), into ``HF_DIR/<repo>`` (``HF_DIR/datasets/<repo>``),
one file or, without ``file``, the whole repo; whole repos download before single files, so an emptied
repo folder is filled again by its whole-repo item, not first by a file item of that repo. The link in
``dest`` is made with ``ln -sfnT``: an old link is replaced; a real file or folder of that name fails the item
and is kept.
Two ``hf`` items whose links in ``dest`` would have the same path but different targets are an error
before any script is made (:func:`check_hf_links`).

A ``url`` item downloads with ``curl`` (:data:`CURL`: fail on an HTTP error, follow redirects,
retry, give up on a stalled transfer) to ``DEST/.schu-colab-<item_key>.download``. A partial file
from an earlier run is resumed (``-C -``); when the server cannot resume (curl exit 33 or 36) or the
resumed file has the wrong hash, it is deleted and downloaded again from the start; any other curl
failure fails the item and keeps the partial file for the next run (``force`` deletes it first). The
file is checked with ``sha256sum`` (a mismatch prints both hashes, deletes the file and fails the
item), then unpacked into ``DEST`` (``tar -xf``; ``unzip -q -o``, or ``python3 -m zipfile -e``
without ``unzip``; ``gunzip`` to ``DEST/<name without .gz>``) and deleted, or with ``extract: none`` renamed to
``DEST/<name>``. ``unzip`` exits non-zero on warnings too (for example an absolute member path it
strips), and the item then fails. A zstd tar fails the item when the VM has no ``zstd``. A verified download whose
unpack failed is kept and used by the next run without downloading again.
"""

from __future__ import annotations

import re
import shlex
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

from schu_colab.errors import SchuColabError
from schu_colab.files import remote_path
from schu_colab.recipes import SECTIONS, GitItem, HfItem, Recipe, UrlItem, describe, item_key, url_name

#: Where the item markers and the Hugging Face downloads live on the VM.
MARKERS = "/content/.schu-colab/setup"
HF_DIR = "/content/hf"
#: The Hugging Face API; an item's gate check reads ``HF_API/models/<repo>`` or ``HF_API/datasets/<repo>``.
HF_API = "https://huggingface.co/api"
#: The curl call of a ``url`` item: no stall longer than 120 s under 1 KiB/s, 5 retries of transient errors.
CURL = "curl -fsSL --connect-timeout 30 --speed-limit 1024 --speed-time 120 --retry 5 --retry-delay 5"
#: The first four bytes of a zstd frame, as ``od -An -tx1`` prints them without spaces.
ZSTD_MAGIC = "28b52ffd"
#: The pip spec installed when ``hf`` or the xet transfer is missing.
HF_TOOL = "huggingface_hub[hf_xet]"
#: requirements.txt lines left out so pip does not reinstall Colab's torch, torchvision and torchaudio.
TORCH_LINES = r"^\s*(torch|torchvision|torchaudio)\s*([<>=~!;\[]|$)"

#: Run as ``python3 -c GATE URL REPO``: exit 0 only when the repo's API answer says ``"gated": false``.
GATE = """import json, sys, urllib.error, urllib.request
url, repo = sys.argv[1], sys.argv[2]
try:
    with urllib.request.urlopen(url, timeout=30) as answer:
        info = json.load(answer)
except urllib.error.HTTPError as error:
    sys.exit(f"{repo}: Hugging Face answered HTTP {error.code} (no such repo, or a private one)")
except (OSError, ValueError) as error:
    sys.exit(f"{repo}: cannot read {url}: {error}")
gated = info.get("gated") if isinstance(info, dict) else None
if gated is not False:
    sys.exit(f"{repo} is gated ({gated!r}) on Hugging Face; schu-colab downloads only ungated files and never uses a token")
"""

HEAD = r"""T0=$(date +%s)
M={markers}
H={hf_dir}
FORCE={force}
FAILS=$(mktemp)
mkdir -p "$M" "$H" || exit 4
stamp() {{ echo "### $(date -u +%H:%M:%S) +$(( $(date +%s) - T0 ))s $*"; }}
took() {{ echo "$(( $(date +%s) - $1 ))s"; }}
have() {{ [ "$FORCE" = 0 ] && [ -e "$M/$1" ] && {{ [ -z "$2" ] || {{ [ -e "$2" ] && {{ [ ! -d "$2" ] || [ -n "$(ls -A "$2")" ]; }}; }}; }}; }}
item() {{  # KEY WHAT CHECK FUNCTION
  if have "$1" "$3"; then stamp "skip $2 (done before)"; return 0; fi
  local s rc; s=$(date +%s)
  stamp "start $2"
  "$4"; rc=$?
  if [ $rc = 0 ]; then printf '%s\n' "$2" > "$M/$1"; stamp "done $2 in $(took $s)"
  else printf '%s\n' "$2" >> "$FAILS"; stamp "FAILED $2 in $(took $s) (exit $rc)"; fi
  return $rc
}}
batch() {{  # WHAT FUNCTION, on the arrays todo (words) and keys (markers)
  [ ${{#todo[@]}} -gt 0 ] || return 0
  local s rc k what="$1 ${{todo[*]}}"; s=$(date +%s)
  stamp "start $what"
  "$2" "${{todo[@]}}"; rc=$?
  if [ $rc = 0 ]; then for k in "${{keys[@]}}"; do printf '%s\n' "$what" > "$M/$k"; done; stamp "done $what in $(took $s)"
  else printf '%s\n' "$what" >> "$FAILS"; stamp "FAILED $what in $(took $s) (exit $rc)"; fi
}}
want() {{  # KEY WHAT WORD [MORE KEYS]: queue WORD for batch unless done before; success writes KEY and MORE KEYS
  if have "$1" ""; then stamp "skip $2 (done before)"; else todo+=("$3"); keys+=("$1" "${{@:4}}"); fi
}}
APT_UPDATED=
apt_update() {{ export DEBIAN_FRONTEND=noninteractive; [ -n "$APT_UPDATED" ] || {{ apt-get update -qq && APT_UPDATED=1; }}; }}
apt_install() {{ apt_update && apt-get install -y -qq --no-install-recommends "$@"; }}
pip_install() {{ pip install -q "$@"; }}
requirements() {{  # DIR: pip install DIR/requirements.txt without the torch lines
  [ -f "$1/requirements.txt" ] || return 0
  local r; r=$(mktemp)
  grep -v -E {torch} "$1/requirements.txt" > "$r"
  pip install -q -r "$r"
}}
"""

#: Run as ``python3 -c RECOMMENDS PACKAGE...`` on the VM: print, one per line, the recommended packages not
#: installed of the PACKAGEs and of the automatically installed packages they depend on (``apt-mark
#: showauto``), each recommendation as its first alternative that apt can install.
RECOMMENDS = r"""import re, subprocess, sys
def query(*args):
    return subprocess.run(args, capture_output=True, text=True, check=True).stdout
def groups(field):
    return [[re.split(r"[\s(:]", alt.strip(), maxsplit=1)[0] for alt in group.split("|")]
            for group in field.split(",") if group.strip()]
info, provided = {}, set()
form = "${db:Status-Status}\t${Package}\t${Pre-Depends}, ${Depends}\t${Recommends}\t${Provides}\n"
for line in query("dpkg-query", "-W", "-f", form).splitlines():
    status, name, depends, recommends, provides = (line.split("\t") + [""] * 5)[:5]
    if status == "installed":
        info[name] = (groups(depends), groups(recommends))
        provided.update(group[0] for group in groups(provides))
roots, auto = set(sys.argv[1:]), set(query("apt-mark", "showauto").split())
todo, seen = list(roots), set()
while todo:
    name = todo.pop()
    if name in seen or name not in info or (name not in roots and name not in auto):
        continue
    seen.add(name)
    todo += [next((alt for alt in group if alt in info), "") for group in info[name][0]]
wanted = [group for name in sorted(seen) for group in info[name][1]
          if not any(alt in info or alt in provided for alt in group)]
names = sorted({alt for group in wanted for alt in group})
policy = query("apt-cache", "policy", *names) if names else ""
real = set(re.findall(r"^(\S+):\n\s+Installed: [^\n]*\n\s+Candidate: (?!\(none\))", policy, re.M))
print("\n".join(sorted({next((alt for alt in group if alt in real), "") for group in wanted} - {""})))
"""

#: The ``apt`` install of packages with their recommends. apt adds no recommends to a package already
#: installed, so for the asked packages that were installed before, :data:`RECOMMENDS` names the
#: missing ones and they are installed too.
APT_RECOMMENDS = r"""apt_install_recommends() {  # PACKAGES
  apt_update || return
  local before more
  before=$(dpkg-query -W -f '${db:Status-Status} ${Package}\n' "$@" 2>/dev/null | sed -n 's/^installed //p')
  apt-get install -y -qq --install-recommends "$@" || return
  [ -n "$before" ] || return 0
  more=$(python3 -c "$RECOMMENDS" $before) || return
  [ -n "$more" ] || return 0
  echo "recommended packages missing beside packages installed before without them:" $more
  apt-get install -y -qq --install-recommends $more
}"""

TAIL = """n=$(wc -l < "$FAILS")
if [ "$n" -gt 0 ]; then stamp "SETUP FAILED in $(took $T0) ($n failed)"; exit 1; fi
stamp "SETUP DONE in $(took $T0)"
"""


@dataclass(frozen=True)
class Item:
    """One item to apply: its ``section``, the entry itself, its marker ``key`` and its ``label``; an ``apt``
    package with ``recommends`` is installed with its recommended packages."""

    section: str
    entry: str | GitItem | HfItem | UrlItem
    key: str
    label: str
    recommends: bool = False


def merged_items(recipes: Sequence[Recipe], only: Sequence[str] = ()) -> list[Item]:
    """Every item of ``recipes``, section by section (each section in recipe order), each one once;
    ``only`` keeps those sections. An ``apt`` package that any recipe with ``apt_recommends`` names is one
    item with recommends, wherever it first appears."""
    recommended = {package for recipe in recipes if recipe.apt_recommends for package in recipe.apt}
    items: list[Item] = []
    seen: set[str] = set()
    for section in SECTIONS:
        if only and section not in only:
            continue
        for recipe in recipes:
            for entry in getattr(recipe, section):
                recommends = section == "apt" and entry in recommended
                key = item_key(section, entry, recommends)
                if key not in seen:
                    seen.add(key)
                    items.append(Item(section, entry, key, describe(section, entry, recommends), recommends))
    return items


def _git_body(item: GitItem) -> list[str]:
    dest = shlex.quote(item.dest)
    url = shlex.quote(item.url)
    lines = [f"local d={dest} t rc",
             # cloned beside and moved in: the background downloads may put files into the folder at any time
             'if [ ! -d "$d/.git" ]; then',
             '  mkdir -p "$d" && t=$(mktemp -d "$(dirname "$d")/.clone.XXXXXX") || return',
             f'  {{ git clone -q --no-checkout {url} "$t/c" && mv "$t/c/.git" "$d/.git"; }} '
             '|| { rc=$?; rm -rf "$t"; rmdir "$d" 2>/dev/null; return $rc; }',
             '  rm -rf "$t"; git -C "$d" reset -q --hard || return',
             "fi"]
    if item.ref:
        ref = shlex.quote(item.ref)
        lines.append(f'if git -C "$d" fetch -q origin {ref}; then git -C "$d" checkout -q FETCH_HEAD; '
                     f'else git -C "$d" checkout -q {ref}; fi || return')
    lines.append('echo "commit $(git -C "$d" rev-parse HEAD)"')
    if item.requirements:
        lines.append('requirements "$d"')
    return lines


def hf_repo_dir(item: HfItem, hf_dir: str = HF_DIR) -> str:
    """The folder the repo of ``item`` is downloaded into: ``HF_DIR/<repo>`` for a model,
    ``HF_DIR/datasets/<repo>`` for a dataset."""
    return f"{hf_dir}/datasets/{item.repo}" if item.type == "dataset" else f"{hf_dir}/{item.repo}"


def hf_path(item: HfItem, hf_dir: str = HF_DIR) -> str:
    """Where ``item`` is downloaded on the VM: its file, or for a whole repo the repo's folder."""
    return hf_repo_dir(item, hf_dir) + ("" if item.file is None else f"/{item.file}")


def hf_check(item: HfItem, hf_dir: str = HF_DIR) -> str:
    """The path that proves ``item`` is still there: its link in ``dest`` (named like the file, or for a
    whole repo like the repo), or the download itself. The script's ``have`` also needs a folder not empty."""
    if not item.dest:
        return hf_path(item, hf_dir)
    return f"{item.dest.rstrip('/')}/{(item.file or item.repo).rsplit('/', 1)[-1]}"


def check_hf_links(items: Sequence[Item], hf_dir: str = HF_DIR) -> None:
    """Raise :class:`SchuColabError` when two ``hf`` items among ``items`` would make the same link in their
    ``dest`` point at different downloads (the later one would replace the earlier, and both keep markers).
    Links and targets are compared as :func:`schu_colab.files.remote_path` with ``one_spelling`` spells them, so ``/content/m``, ``/content//m``,
    ``/content/./m`` and the relative ``m`` are one folder, and ``a/f.bin`` and ``./a/f.bin`` one file."""
    links: dict[str, Item] = {}
    for item in items:
        if not isinstance(item.entry, HfItem) or not item.entry.dest:
            continue
        link = remote_path(hf_check(item.entry, hf_dir), one_spelling=True)
        other = links.setdefault(link, item)
        assert isinstance(other.entry, HfItem)
        if remote_path(hf_path(other.entry, hf_dir), one_spelling=True) != remote_path(hf_path(item.entry, hf_dir),
                                                                                   one_spelling=True):
            raise SchuColabError(f"the hf items {other.label!r} and {item.label!r} would both be linked as {link}; "
                                 "give one of them another dest", "schu-colab setup --help")


def _hf_body(item: HfItem, hf_dir: str, hf_api: str) -> list[str]:
    repo, path, folder = shlex.quote(item.repo), shlex.quote(hf_path(item, hf_dir)), hf_repo_dir(item, hf_dir)
    what = "" if item.file is None else f" {shlex.quote(item.file)}"
    kind = "" if item.type == "model" else f" --repo-type {shlex.quote(item.type)}"
    wrote = (f"[ -f {path} ] || {{ echo {shlex.quote(f'hf download wrote no {hf_path(item, hf_dir)}')}; return 1; }}"
             if item.file is not None else
             f"ls -A {path} 2>/dev/null | grep -qvx .cache || "
             f"{{ echo {shlex.quote(f'hf download wrote nothing into {folder}')}; return 1; }}")
    lines = [
        f'python3 -c "$GATE" {shlex.quote(f"{hf_api}/{item.type}s/{item.repo}")} {repo} || return',
        "local out",
        "out=$(env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_XET_HIGH_PERFORMANCE=1 "
        f"hf download {repo}{what} --local-dir {shlex.quote(folder)}{kind} 2>&1) "
        "|| { printf '%s\\n' \"$out\" | tail -n 5; return 1; }",
        wrote,
    ]
    if item.dest:
        link = shlex.quote(hf_check(item, hf_dir))
        lines.append(f"mkdir -p {shlex.quote(item.dest)} || return")
        lines.append(f"if [ -e {link} ] && [ ! -L {link} ]; then echo "
                     + shlex.quote(f"cannot link {hf_check(item, hf_dir)}: a real file or folder of that name is in "
                                   "the way; move or delete it, or give the item another dest")
                     + "; return 1; fi")
        # -T: never a link inside a folder that appeared after the check
        lines.append(f"ln -sfnT {path} {link} || return")
    return lines


def url_check(item: UrlItem) -> str:
    """The path a skip of ``item`` needs: ``dest`` for ``tar`` and ``zip`` (the script's ``have`` also
    needs that folder not empty), else the file in ``dest`` (``<name>``, or ``<name without .gz>``)."""
    name = url_name(item.url)
    if item.extract == "none":
        return f"{item.dest.rstrip('/')}/{name}"
    if item.extract == "gz":
        return f"{item.dest.rstrip('/')}/{name[:-3] if name.lower().endswith('.gz') else name}"
    return item.dest


def _url_body(item: UrlItem, key: str) -> list[str]:
    dest = item.dest.rstrip("/") or "/"
    name = url_name(item.url)
    part = shlex.quote(f"{dest}/.schu-colab-{key}.download")
    zstd = shlex.quote(f"{name} is zstd-compressed and this VM has no zstd: add apt: [zstd] to a recipe and run "
                       "setup again (apt runs beside the downloads, so the run that installs zstd can still fail "
                       "here; the checked download is kept for the next run)")
    unpack = {"tar": [f'if [ "$(head -c 4 "$f" | od -An -tx1 | tr -d " \\n")" = {ZSTD_MAGIC} ] '
                      f'&& ! command -v zstd >/dev/null; then echo {zstd}; return 1; fi',
                      'tar -xf "$f" -C "$d" && rm -f "$f"'],
              "zip": ['if command -v unzip >/dev/null; then unzip -q -o "$f" -d "$d"; '
                      'else python3 -m zipfile -e "$f" "$d"; fi && rm -f "$f"'],
              "gz": [f'{{ gunzip -c "$f" > {shlex.quote(url_check(item))} && rm -f "$f"; }} '
                     f'|| {{ rm -f {shlex.quote(url_check(item))}; return 1; }}'],
              "none": [f'mv -f "$f" {shlex.quote(url_check(item))}']}[item.extract]
    url = shlex.quote(item.url)
    return [
        f"local d={shlex.quote(dest)} f={part} want={shlex.quote(item.sha256)} got= rc",
        'mkdir -p "$d" || return',
        '[ "$FORCE" = 0 ] || rm -f "$f"',
        # a verified download left by a failed unpack is used again; a partial one is resumed
        '[ -f "$f" ] && got=$(sha256sum "$f" | cut -d " " -f 1)',
        'if [ "$got" != "$want" ] && [ -f "$f" ]; then',
        f'  fetch -C - -o "$f" {url}; rc=$?',
        # 33 and 36: the server cannot resume; any other failure keeps the partial file for the next run
        '  if [ $rc = 33 ] || [ $rc = 36 ]; then echo "the server cannot resume the partial download (curl exit $rc); '
        'downloading from the start"; rm -f "$f"',
        '  elif [ $rc != 0 ]; then echo "the download stopped (curl exit $rc); the partial file $f is kept and the '
        'next run resumes it; delete it or run setup with --force to start over"; return $rc',
        '  else got=$(sha256sum "$f" | cut -d " " -f 1)',
        '    [ "$got" = "$want" ] || { echo "the partial download did not resume to the right file; '
        'downloading from the start"; rm -f "$f"; }',
        "  fi",
        "fi",
        'if [ "$got" != "$want" ]; then',
        f'  fetch -o "$f" {url} || return',
        '  got=$(sha256sum "$f" | cut -d " " -f 1) || return',
        "fi",
        f'if [ "$got" != "$want" ]; then echo {shlex.quote(f"sha256 mismatch for {name}:")} "expected $want, got $got '
        '(download removed)"; rm -f "$f"; return 1; fi',
        *unpack,
    ]


def _function(name: str, body: Sequence[str]) -> str:
    return "\n".join([f"{name}() {{", *(f"  {line}" for line in body), "}"])


def _item_line(item: Item, function: str, check: str = "") -> str:
    return f"item {item.key} {shlex.quote(item.label)} {shlex.quote(check)} {function}"


def _batch(what: str, items: Sequence[Item], function: str) -> list[str]:
    if not items:
        return []
    lines = ["todo=(); keys=()"]
    for item in items:
        # a package installed with recommends also counts as installed without them
        plain = f" {item_key(item.section, item.entry)}" if item.recommends else ""
        lines.append(f"want {item.key} {shlex.quote(item.label)} {shlex.quote(str(item.entry))}{plain}")
    return [*lines, f"batch {shlex.quote(what)} {function}"]


def setup_script(recipes: Sequence[Recipe], only: Sequence[str] = (), force: bool = False,
                 markers: str = MARKERS, hf_dir: str = HF_DIR, hf_api: str = HF_API) -> str:
    """The bash script that applies ``recipes`` (the sections in ``only``, or all) on the VM."""
    items = merged_items(recipes, only)
    check_hf_links(items, hf_dir)
    by_section = {section: [item for item in items if item.section == section] for section in SECTIONS}
    head = HEAD.format(markers=shlex.quote(markers), hf_dir=shlex.quote(hf_dir), force=int(force),
                       torch=shlex.quote(TORCH_LINES))
    lines = [head]
    downloads = []
    if by_section["hf"]:
        lines += [f"GATE={shlex.quote(GATE)}",
                  _function("hf_tool", [f"command -v hf >/dev/null && python3 -c 'import hf_xet' 2>/dev/null && return 0",
                                        f"pip install -q -U {shlex.quote(HF_TOOL)} || command -v hf >/dev/null"]),
                  's=$(date +%s); stamp "start hf tool"; hf_tool; stamp "done hf tool in $(took $s)"']
        # whole repos first: a file item of the same repo would refill an emptied repo folder before its check
        for index, item in enumerate(sorted(by_section["hf"], key=lambda item: getattr(item.entry, "file", None) is not None)):
            assert isinstance(item.entry, HfItem)
            lines.append(_function(f"hf_{index}", _hf_body(item.entry, hf_dir, hf_api)))
            downloads.append(_item_line(item, f"hf_{index}", hf_check(item.entry, hf_dir)))
    if by_section["url"]:
        lines.append(f'fetch() {{ {CURL} "$@"; }}')
    for index, item in enumerate(by_section["url"]):
        assert isinstance(item.entry, UrlItem)
        lines.append(_function(f"url_{index}", _url_body(item.entry, item.key)))
        downloads.append(_item_line(item, f"url_{index}", url_check(item.entry)))
    if downloads:
        lines.append("( " + "\n  ".join(downloads) + "\n) &\nDOWNLOADS=$!")
    lines += _batch("apt", [item for item in by_section["apt"] if not item.recommends], "apt_install")
    recommended = [item for item in by_section["apt"] if item.recommends]
    if recommended:
        lines += [f"RECOMMENDS={shlex.quote(RECOMMENDS)}", APT_RECOMMENDS,
                  *_batch("apt with recommends", recommended, "apt_install_recommends")]
    lines += _batch("pip", by_section["pip"], "pip_install")
    for index, item in enumerate(by_section["git"]):
        assert isinstance(item.entry, GitItem)
        lines.append(_function(f"git_{index}", _git_body(item.entry)))
        lines.append(_item_line(item, f"git_{index}", f"{item.entry.dest}/.git"))
    if downloads:
        lines.append('stamp "waiting for the downloads"; wait "$DOWNLOADS"')
    for index, item in enumerate(by_section["run"]):
        lines.append(_function(f"run_{index}", [f"bash -c {shlex.quote(str(item.entry))}"]))
        lines.append(f'if [ -s "$FAILS" ]; then stamp {shlex.quote(f"blocked {item.label} (an earlier item failed)")}; '
                     f"else {_item_line(item, f'run_{index}')}; fi")
    lines.append(TAIL)
    return "\n".join(lines)


# -- the timing lines ---------------------------------------------------------------------------------

STAMP = re.compile(r"^### (?P<clock>\d\d:\d\d:\d\d) \+(?P<at>\d+)s (?P<verb>start|done|FAILED|skip|blocked|SETUP) "
                   r"(?P<rest>.*)$")
DONE = re.compile(r"^(?P<what>.*) in (?P<seconds>\d+)s$")
FAILED = re.compile(r"^(?P<what>.*) in (?P<seconds>\d+)s \(exit (?P<exit>\d+)\)$")
SETUP_END = re.compile(r"^(?P<state>DONE|FAILED) in (?P<seconds>\d+)s")


@dataclass
class ItemTime:
    """One item in the log: ``what``, its ``state`` (running, done, failed, skipped, blocked), when it
    started (``at``, seconds after the script began) and how long it took."""

    what: str
    state: str
    at: int
    seconds: int | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def stamp_lines(text: str) -> list[str]:
    """The ``###`` lines of a setup log."""
    return [line for line in text.splitlines() if line.startswith("### ")]


def parse_timings(text: str) -> tuple[list[ItemTime], int | None]:
    """The items in a setup log, in the order they started or were skipped, and the script's total
    seconds (None until its ``SETUP`` line)."""
    items: list[ItemTime] = []
    total: int | None = None
    for line in stamp_lines(text):
        match = STAMP.match(line)
        if not match:
            continue
        verb, rest, at = match["verb"], match["rest"], int(match["at"])
        if verb == "start":
            items.append(ItemTime(rest, "running", at))
        elif verb in ("done", "FAILED"):
            end = (DONE if verb == "done" else FAILED).match(rest)
            if end:
                for item in reversed(items):
                    if item.what == end["what"] and item.state == "running":
                        item.state, item.seconds = ("done" if verb == "done" else "failed"), int(end["seconds"])
                        break
        elif verb in ("skip", "blocked"):
            items.append(ItemTime(rest.rsplit(" (", 1)[0], "skipped" if verb == "skip" else "blocked", at))
        else:
            end = SETUP_END.match(rest)
            if end:
                total = int(end["seconds"])
    return items, total
