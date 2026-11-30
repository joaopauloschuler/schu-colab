"""The ``url`` recipe section: parsing and checks, and the generated script run by a local ``bash`` against
archives in ``tmp_path``, fetched by the real ``curl`` from ``file://`` URLs behind a wrapper that refuses any other
scheme; also the cleanup of a failed ``git`` clone."""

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
from schu_colab.recipes import GitItem, Recipe, UrlItem, default_extract, describe, item_key, parse_recipe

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
    (_one(url="https://e.org/a%0Ab.zip"), "must not hold control characters"),
    (_one(url="https://e.org/a%00.zip"), "must not hold control characters"),
    (_one(url="https://e.org/a\x01.zip"), "must not hold control characters"),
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
shopt -s nocasematch
echo "curl $*" >> {log}
for a in "$@"; do case "$a" in file://*) ;; *://*) echo "a test tried a URL other than file://: $a"; exit 99;; esac; done
if [ -n "${{CURL_RESUME_EXIT:-}}" ]; then
  for a in "$@"; do [ "$a" = -C ] && {{ echo "curl: ($CURL_RESUME_EXIT) the resume failed"; exit "$CURL_RESUME_EXIT"; }}; done
fi
exec {curl} -q "$@"
"""
#: The programs the script needs besides bash builtins, for a PATH without unzip and zstd.
BARE_TOOLS = ("cat", "cut", "date", "dirname", "gunzip", "gzip", "head", "ls", "mkdir", "mktemp", "mv", "od", "python3",
              "rm", "rmdir", "sha256sum", "tail", "tar", "tr", "wc")
ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"


def _tar_bytes(members: dict[str, tuple[bytes, int]]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        for name, (data, mode) in members.items():
            info = tarfile.TarInfo(name)
            info.size, info.mode = len(data), mode
            archive.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


@pytest.fixture
def vm(tmp_path: Path) -> dict[str, Any]:
    """A bin folder whose ``curl`` logs its calls and passes only ``file://`` URLs to the real one (``-q``: no
    ``~/.curlrc``), a ``bare`` folder of the tools without ``unzip`` and ``zstd``, and archives to serve."""
    real = shutil.which("curl")
    assert real is not None
    bin_dir, bare, log = tmp_path / "bin", tmp_path / "bare", tmp_path / "curl.log"
    bin_dir.mkdir()
    bare.mkdir()
    (bin_dir / "curl").write_text(CURL.format(curl=real, log=log), encoding="utf-8")
    (bin_dir / "curl").chmod(0o755)
    for tool in BARE_TOOLS:
        found = shutil.which(tool)
        assert found is not None, tool
        (bare / tool).symlink_to(found)
    served = tmp_path / "served"
    served.mkdir()
    (served / "tool.tar.gz").write_bytes(gzip.compress(_tar_bytes({"tool/bin/run.sh": (b"#!/bin/sh\necho tool\n", 0o755)})))
    (served / "pack.tar.zst").write_bytes(ZSTD_MAGIC + _tar_bytes({"a.txt": (b"zst\n", 0o644)}))
    with zipfile.ZipFile(served / "data.zip", "w") as archive:
        archive.writestr("rows/a.csv", "x,y\n1,2\n")
        script = zipfile.ZipInfo("bin/run.sh")
        script.create_system, script.external_attr = 3, 0o100755 << 16
        archive.writestr(script, "#!/bin/sh\n")
    (served / "notes.txt.gz").write_bytes(gzip.compress(b"hello\n"))
    (served / "model.bin").write_bytes(b"weights " * 1000)
    return {"root": tmp_path, "bin": bin_dir, "bare": bare, "log": log, "served": served}


def _item(vm: dict[str, Any], name: str, extract: str, sha256: str = "") -> UrlItem:
    """Built directly (not parsed): the parser accepts only https://, and these come from file://."""
    path = vm["served"] / name
    return UrlItem(path.as_uri(), str(vm["root"] / "out" / extract), sha256 or hashlib.sha256(path.read_bytes()).hexdigest(),
                   extract)


def _partial(item: UrlItem) -> Path:
    return Path(item.dest) / f".schu-colab-{item_key('url', item)}.download"


def _apply(vm: dict[str, Any], recipe: Recipe, force: bool = False, path: str = "",
           **env: str) -> subprocess.CompletedProcess[str]:
    script = setupscript.setup_script([recipe], (), force, str(vm["root"] / "markers"), str(vm["root"] / "hf"))
    env = {**os.environ, **env, "PATH": f"{vm['bin']}:{path or os.environ['PATH']}"}
    return subprocess.run([shutil.which("bash") or "/bin/bash", "-c", script], capture_output=True, text=True, timeout=60,
                          env=env, cwd=vm["root"])


def _states(result: subprocess.CompletedProcess[str]) -> dict[str, str]:
    return {item.what: item.state for item in setupscript.parse_timings(result.stdout)[0]}


def _curl_calls(vm: dict[str, Any]) -> list[str]:
    return vm["log"].read_text(encoding="utf-8").splitlines() if vm["log"].exists() else []


def test_url_items_unpack_then_skip_then_run_again_when_their_files_are_gone(vm: dict[str, Any]) -> None:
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
    if shutil.which("unzip"):  # unzip keeps the modes stored in the zip
        assert (out / "zip" / "bin" / "run.sh").stat().st_mode & 0o111
    assert (out / "gz" / "notes.txt").read_text(encoding="utf-8") == "hello\n"
    assert (out / "none" / "model.bin").read_bytes() == b"weights " * 1000
    assert not list(out.glob("*/.schu-colab-*"))  # no second copy of an archive is kept
    assert len(list((vm["root"] / "markers").iterdir())) == 5
    assert all(call.startswith("curl -fsSL --connect-timeout 30 --speed-limit 1024 --speed-time 120")
               for call in _curl_calls(vm))

    again = _apply(vm, recipe)
    assert again.returncode == 0 and set(_states(again).values()) == {"skipped"}

    shutil.rmtree(out / "zip")
    for child in (out / "tar").iterdir():  # an empty dest does not count
        shutil.rmtree(child)
    (out / "gz" / "notes.txt").unlink()
    (out / "none" / "model.bin").unlink()
    third = _apply(vm, recipe)
    assert third.returncode == 0, third.stdout + third.stderr
    assert {what: state for what, state in _states(third).items() if what.startswith("url")} == {
        "url tool.tar.gz": "done", "url data.zip": "done", "url notes.txt.gz": "done", "url model.bin": "done"}
    assert (out / "tar" / "tool" / "bin" / "run.sh").exists() and (out / "gz" / "notes.txt").exists()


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


def test_zip_without_unzip_uses_python(vm: dict[str, Any]) -> None:
    result = _apply(vm, Recipe("t", url=(_item(vm, "data.zip", "zip"),)), path=str(vm["bare"]))
    assert result.returncode == 0, result.stdout + result.stderr
    assert (vm["root"] / "out" / "zip" / "rows" / "a.csv").exists()


def test_zstd_tar_without_zstd_fails_and_the_next_run_reuses_the_download(vm: dict[str, Any]) -> None:
    item = _item(vm, "pack.tar.zst", "tar")
    recipe = Recipe("t", url=(item,))
    first = _apply(vm, recipe, path=str(vm["bare"]))
    assert first.returncode == 1 and _states(first) == {"url pack.tar.zst": "failed"}
    assert "pack.tar.zst is zstd-compressed and this VM has no zstd: add apt: [zstd]" in first.stdout
    assert _partial(item).exists() and not (vm["root"] / "markers" / item_key("url", item)).exists()
    zstd = vm["root"] / "zbin" / "zstd"  # a stand-in that drops the 4 magic bytes
    zstd.parent.mkdir()
    zstd.write_text("#!/bin/bash\nexec tail -c +5\n", encoding="utf-8")
    zstd.chmod(0o755)
    calls = len(_curl_calls(vm))
    second = _apply(vm, recipe, path=f"{zstd.parent}:{vm['bare']}")
    assert second.returncode == 0, second.stdout + second.stderr
    assert len(_curl_calls(vm)) == calls  # the checked download was used, not fetched again
    assert (Path(item.dest) / "a.txt").read_text(encoding="utf-8") == "zst\n" and not _partial(item).exists()


def test_a_partial_download_is_resumed_or_downloaded_again(vm: dict[str, Any]) -> None:
    item = _item(vm, "model.bin", "none")
    recipe = Recipe("t", url=(item,))
    _partial(item).parent.mkdir(parents=True)
    _partial(item).write_bytes(b"garbage")  # a wrong prefix: the resumed file does not match
    wrong = _apply(vm, recipe)
    assert wrong.returncode == 0, wrong.stdout + wrong.stderr
    assert "did not resume to the right file; downloading from the start" in wrong.stdout
    assert (Path(item.dest) / "model.bin").read_bytes() == b"weights " * 1000

    (Path(item.dest) / "model.bin").unlink()
    _partial(item).write_bytes(b"weights ")  # a right prefix, but a server without byte ranges
    refused = _apply(vm, recipe, CURL_RESUME_EXIT="33")
    assert refused.returncode == 0, refused.stdout + refused.stderr
    assert "cannot resume the partial download (curl exit 33); downloading from the start" in refused.stdout

    _partial(item).write_bytes(b"weights ")
    calls = len(_curl_calls(vm))
    forced = _apply(vm, recipe, force=True, CURL_RESUME_EXIT="33")
    assert forced.returncode == 0 and _states(forced) == {"url model.bin": "done"}
    assert "downloading from the start" not in forced.stdout
    assert [call for call in _curl_calls(vm)[calls:] if " -C " in call] == []


def test_a_resume_that_fails_for_another_reason_keeps_the_partial_file(vm: dict[str, Any]) -> None:
    item = _item(vm, "model.bin", "none")
    _partial(item).parent.mkdir(parents=True)
    _partial(item).write_bytes(b"weights ")
    result = _apply(vm, Recipe("t", url=(item,)), CURL_RESUME_EXIT="7")  # 7: could not connect
    assert result.returncode == 1 and _states(result) == {"url model.bin": "failed"}
    assert (f"the download stopped (curl exit 7); the partial file {_partial(item)} is kept and the next run resumes "
            "it; delete it or run setup with --force to start over") in result.stdout
    assert "did not resume to the right file" not in result.stdout and "from the start" not in result.stdout
    assert _partial(item).read_bytes() == b"weights " and not (Path(item.dest) / "model.bin").exists()
    assert [call for call in _curl_calls(vm) if " -C " not in call] == []  # no download from the start
    again = _apply(vm, Recipe("t", url=(item,)))
    assert again.returncode == 0 and (Path(item.dest) / "model.bin").read_bytes() == b"weights " * 1000


def test_a_failed_clone_leaves_no_folders_behind(vm: dict[str, Any]) -> None:
    parent = vm["root"] / "custom_nodes"
    parent.mkdir()
    recipe = Recipe("t", git=(GitItem(str(vm["root"] / "no-such-repo"), str(parent / "node")),))
    result = _apply(vm, recipe)
    assert result.returncode == 1 and _states(result) == {"git no-such-repo": "failed"}
    assert list(parent.iterdir()) == []
