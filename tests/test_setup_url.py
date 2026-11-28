"""The ``url`` recipe section: parsing and checks, and the generated script run by a local ``bash`` against
archives in ``tmp_path``, fetched by the real ``curl`` from ``file://`` URLs behind a wrapper that refuses any other URL."""

from __future__ import annotations

import gzip
import hashlib
import io
import os
import shutil
import subprocess
import tarfile
import zipfile
from pathlib import Path
from typing import Any

import pytest

from schu_colab import setupscript
from schu_colab.errors import SchuColabError
from schu_colab.recipes import Recipe, UrlItem, default_extract, describe, item_key, parse_recipe

HASH = "ab" * 32


# -- the format -------------------------------------------------------------------------------------

def _one(**fields: Any) -> dict[str, Any]:
    return {"url": [{"url": "https://e.org/d/data.tar.gz", "dest": "/content/data", "sha256": HASH, **fields}]}


@pytest.mark.parametrize(("data", "message"), [
    ({"url": [{"url": "https://e.org/a.zip", "dest": "/content/a"}]}, "url[0] needs 'sha256'"),
    ({"url": [{"url": "https://e.org/a.zip", "sha256": HASH}]}, "url[0] needs 'dest'"),
    (_one(size=3), "url[0] has unknown key 'size'"),
    ({"url": {"url": "x"}}, "url must be a list"),
    (_one(url="http://e.org/a.zip"), "must be an https:// URL"),
    (_one(url="file:///tmp/a.zip"), "must be an https:// URL"),
    (_one(url="https://e.org/a b.zip"), "without spaces"),
    (_one(url="https://e.org/files/"), "must end in a file name"),
    (_one(url="https://e.org"), "must end in a file name"),
    (_one(dest="content/data"), "must be an absolute folder path"),
    (_one(dest="/content/../etc"), "must be an absolute folder path"),
    (_one(sha256="ab" * 31), "sha256 must be the file's SHA-256 as 64 hex characters"),
    (_one(sha256="zz" * 32), "sha256 must be the file's SHA-256"),
    (_one(sha256=1234), "sha256 must be the file's SHA-256"),
    (_one(extract="7z"), "extract '7z' is not one of tar, zip, gz, none"),
])
def test_url_mistakes_are_errors(data: Any, message: str) -> None:
    with pytest.raises(SchuColabError, match="my.yaml: .*" + message.replace("[", r"\[").replace("]", r"\]")) as error:
        parse_recipe(data, "my", "my.yaml")
    assert error.value.next_command == "schu-colab setup --help"


@pytest.mark.parametrize(("name", "extract"), [
    ("a.tar", "tar"), ("a.tar.gz", "tar"), ("a.tgz", "tar"), ("a.tar.bz2", "tar"), ("a.tar.xz", "tar"),
    ("a.tar.zst", "tar"), ("A.TAR.GZ", "tar"), ("a.zip", "zip"), ("a.csv.gz", "gz"), ("a.bin", "none"),
    ("a.tar.7z", "none"),
])
def test_default_extract(name: str, extract: str) -> None:
    assert default_extract(name) == extract


def test_a_url_item_parses() -> None:
    recipe = parse_recipe(_one(url="https://e.org/d/data%20set.tgz?download=1", sha256=HASH.upper()), "t")
    assert recipe.url == (UrlItem("https://e.org/d/data%20set.tgz?download=1", "/content/data", HASH, "tar"),)
    assert parse_recipe(_one(extract="none"), "t").url[0].extract == "none"
    assert describe("url", recipe.url[0]) == "url data set.tgz"
    assert item_key("url", recipe.url[0]).startswith("url-")
    assert recipe.as_dict()["url"] == [{"url": recipe.url[0].url, "dest": "/content/data", "sha256": HASH,
                                        "extract": "tar"}]
    assert [item.section for item in setupscript.merged_items([recipe, Recipe("r", apt=("x",))], ["url"])] == ["url"]


def test_url_and_hf_items_download_in_one_background_subshell() -> None:
    recipe = parse_recipe({"hf": [{"repo": "o/m", "file": "f.bin"}], **_one()}, "t")
    script = setupscript.setup_script([recipe])
    assert script.count(") &\nDOWNLOADS=$!") == 1
    shell = script.split("( item ", 1)[1].split(") &", 1)[0]
    assert "hf_0" in shell and "url_0" in shell
    assert script.index('wait "$DOWNLOADS"') > script.index(") &")
    assert "hf_tool" not in setupscript.setup_script([parse_recipe(_one(), "t")])


# -- the script, run here with the real curl on file:// URLs ----------------------------------------

CURL = """#!/bin/bash
for a in "$@"; do case "$a" in http://*|https://*|ftp://*) echo "a test reached the network: $a"; exit 99;; esac; done
exec {curl} "$@"
"""


@pytest.fixture
def vm(tmp_path: Path) -> dict[str, Any]:
    """A bin folder whose ``curl`` passes only non-network URLs to the real one, and archives to serve."""
    real = shutil.which("curl")
    assert real is not None
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "curl").write_text(CURL.format(curl=real), encoding="utf-8")
    (bin_dir / "curl").chmod(0o755)
    served = tmp_path / "served"
    served.mkdir()
    with tarfile.open(served / "tool.tar.gz", "w:gz") as archive:
        data = b"#!/bin/sh\necho tool\n"
        info = tarfile.TarInfo("tool/bin/run.sh")
        info.size, info.mode = len(data), 0o755
        archive.addfile(info, io.BytesIO(data))
    with zipfile.ZipFile(served / "data.zip", "w") as archive:
        archive.writestr("rows/a.csv", "x,y\n1,2\n")
    (served / "notes.txt.gz").write_bytes(gzip.compress(b"hello\n"))
    (served / "model.bin").write_bytes(b"weights")
    return {"root": tmp_path, "bin": bin_dir, "served": served}


def _item(vm: dict[str, Any], name: str, extract: str, sha256: str = "") -> UrlItem:
    """Built directly (not parsed): the parser accepts only https://, and these come from file://."""
    path = vm["served"] / name
    return UrlItem(path.as_uri(), str(vm["root"] / "out" / extract), sha256 or hashlib.sha256(path.read_bytes()).hexdigest(),
                   extract)


def _apply(vm: dict[str, Any], recipe: Recipe) -> subprocess.CompletedProcess[str]:
    script = setupscript.setup_script([recipe], (), False, str(vm["root"] / "markers"), str(vm["root"] / "hf"))
    env = {**os.environ, "PATH": f"{vm['bin']}:{os.environ['PATH']}"}
    return subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=60, env=env, cwd=vm["root"])


def _states(result: subprocess.CompletedProcess[str]) -> dict[str, str]:
    return {item.what: item.state for item in setupscript.parse_timings(result.stdout)[0]}


def test_url_items_unpack_then_skip_then_run_again_when_dest_is_gone(vm: dict[str, Any]) -> None:
    items = (_item(vm, "tool.tar.gz", "tar"), _item(vm, "data.zip", "zip"), _item(vm, "notes.txt.gz", "gz"),
             _item(vm, "model.bin", "none"))
    recipe = Recipe("t", url=items, run=("echo ran >> ran.txt",))
    first = _apply(vm, recipe)
    assert first.returncode == 0, first.stdout + first.stderr
    assert _states(first) == {"url tool.tar.gz": "done", "url data.zip": "done", "url notes.txt.gz": "done",
                              "url model.bin": "done", "run echo ran >> ran.txt": "done"}
    out = vm["root"] / "out"
    assert (out / "tar" / "tool" / "bin" / "run.sh").stat().st_mode & 0o111
    assert (out / "zip" / "rows" / "a.csv").read_text(encoding="utf-8") == "x,y\n1,2\n"
    assert (out / "gz" / "notes.txt").read_text(encoding="utf-8") == "hello\n"
    assert (out / "none" / "model.bin").read_bytes() == b"weights"
    assert not list(out.glob("*/.schu-colab-*"))  # no second copy of an archive is kept
    assert len(list((vm["root"] / "markers").iterdir())) == 5

    again = _apply(vm, recipe)
    assert again.returncode == 0 and set(_states(again).values()) == {"skipped"}

    shutil.rmtree(out / "zip")
    third = _apply(vm, recipe)
    assert _states(third)["url data.zip"] == "done" and _states(third)["url tool.tar.gz"] == "skipped"
    assert (out / "zip" / "rows" / "a.csv").exists()


def test_a_wrong_checksum_fails_the_item_and_removes_the_download(vm: dict[str, Any]) -> None:
    bad = _item(vm, "data.zip", "zip", HASH)
    good = _item(vm, "model.bin", "none")
    result = _apply(vm, Recipe("t", url=(bad, good), run=("echo ran >> ran.txt",)))
    assert result.returncode == 1
    assert _states(result) == {"url data.zip": "failed", "url model.bin": "done", "run echo ran >> ran.txt": "blocked"}
    actual = hashlib.sha256((vm["served"] / "data.zip").read_bytes()).hexdigest()
    assert f"sha256 mismatch for data.zip: expected {HASH}, got {actual} (download removed)" in result.stdout
    assert "SETUP FAILED" in result.stdout
    assert list((vm["root"] / "out" / "zip").iterdir()) == []
    assert not (vm["root"] / "markers" / item_key("url", bad)).exists()
    assert (vm["root"] / "markers" / item_key("url", good)).exists()
    assert not (vm["root"] / "ran.txt").exists()
