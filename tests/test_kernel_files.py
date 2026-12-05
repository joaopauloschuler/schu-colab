"""push / pull / sync over the kernel route (schu_colab.kernel_files, schu_colab.packing). The fake ``colab exec``,
``colab upload`` and ``colab download`` of ``tests/conftest.py`` (fixture ``local``) run each cell with this
computer's Python and copy files locally, so the VM-side verbs run for real against ``tmp_path``."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from schu_colab import cli, kernel, kernel_files, packing, ssh
from schu_colab.errors import GONE, SchuColabError
from schu_colab.process import CommandResult
from schu_colab.sessions import SessionInfo

if TYPE_CHECKING:
    from conftest import LocalKernel


@pytest.fixture
def here_tmp(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """The local temporary folder of the transfers (checked empty afterwards)."""
    folder = tmp_path / "local-tmp"
    folder.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(folder))
    return folder


def _session() -> kernel.KernelSession:
    return kernel.KernelSession("sc4", say=lambda line: None, sleep=lambda seconds: time.sleep(min(seconds, 0.05)))


def _tree(root: Path) -> dict[str, Any]:
    return {path.relative_to(root).as_posix(): (os.readlink(path) if path.is_symlink() else path.read_bytes())
            for path in sorted(root.rglob("*")) if path.is_symlink() or path.is_file()}


def _write(root: Path, files: dict[str, str]) -> None:
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text, encoding="utf-8")


def _left(tmp_path: Path, here_tmp: Path, outputs: int = 0) -> list[str]:
    """What a transfer left in the VM's transfer folder and the local temporary folder, but for the ``outputs``
    manifests of the transfers that copied nothing (checked to be that many; the next survey after 1 h deletes
    them)."""
    vm = tmp_path / "vm-xfer"
    names = sorted(path.name for path in [*(vm.iterdir() if vm.exists() else []), *here_tmp.iterdir()])
    assert len([name for name in names if name.endswith(".manifest.json.gz")]) == outputs
    return [name for name in names if not name.endswith(".manifest.json.gz")]


def _uploads(local: LocalKernel) -> list[str]:
    return [Path(args[4]).name for args in local.copies if args[1] == "upload"]


def test_push_a_folder_then_only_the_changed_file_and_pull_it_back(local: LocalKernel, tmp_path: Path,
                                                                     here_tmp: Path) -> None:
    source = tmp_path / "here" / "my proj"
    _write(source, {"a.txt": "a", "sub dir/b c.txt": "bc", "deep/er/x.py": "print(1)\n"})
    (source / "data.bin").write_bytes(os.urandom(50_000))
    (source / "empty").mkdir()
    (source / "link").symlink_to("a.txt")
    (source / "run.sh").write_text("#!/bin/sh\n", encoding="utf-8")
    (source / "run.sh").chmod(0o755)
    vm = tmp_path / "vm" / "proj"
    first = kernel_files.push(_session(), source, str(vm), sha256=True)
    assert first.route == "kernel" and first.kind == "folder" and first.target == str(vm)
    assert sorted(first.files) == ["a.txt", "data.bin", "deep/er/x.py", "link", "run.sh", "sub dir/b c.txt"]
    assert first.checksum is not None and first.checksum.ok and first.checksum.checked == 5
    assert _tree(vm) == _tree(source) and (vm / "empty").is_dir() and os.access(vm / "run.sh", os.X_OK)
    assert _left(tmp_path, here_tmp) == [] and local.overlaps == 0
    assert max(local.code_sizes) > 8000 and (tmp_path / "vm-bin").is_dir()  # the install cell, once
    (source / "sub dir" / "b c.txt").write_text("changed", encoding="utf-8")
    local.copies.clear()
    local.code_sizes.clear()
    second = kernel_files.push(_session(), source, str(vm))
    assert max(local.code_sizes) < 4000  # no cell carries packing.py again (the colab CLI copies it into its history)
    assert second.files == {"sub dir/b c.txt": 7} and second.checksum is None
    assert (vm / "sub dir" / "b c.txt").read_text(encoding="utf-8") == "changed"
    assert [name.split(".", 1)[1] for name in _uploads(local)] == ["part-0000", "plan.json.gz"]
    assert kernel_files.push(_session(), source, str(vm)).files == {}  # unchanged: nothing travels
    back = tmp_path / "back"
    pulled = kernel_files.pull(_session(), str(vm), back, sha256=True)
    assert pulled.kind == "folder" and pulled.checksum is not None and pulled.checksum.checked == 5
    assert _tree(back) == _tree(source) and pulled.checksum.ok
    assert kernel_files.pull(_session(), str(vm), back).files == {}
    assert _left(tmp_path, here_tmp, outputs=2) == []  # the unchanged push and the unchanged pull


def test_push_and_pull_a_file_keep_the_rsync_paths_and_check_sha256(local: LocalKernel, tmp_path: Path,
                                                                    here_tmp: Path) -> None:
    source = tmp_path / "here" / "big $HOME; file.bin"
    source.parent.mkdir()
    source.write_bytes(os.urandom(70_000))
    vm = tmp_path / "vm" / "dir with 'quote'"
    pushed = kernel_files.push(_session(), source, f"{vm}/")
    assert pushed.target == f"{vm}/big $HOME; file.bin" and pushed.files == {".": 70_000}
    assert pushed.checksum is not None and pushed.checksum.ok and pushed.checksum.checked == 1
    assert Path(pushed.target).read_bytes() == source.read_bytes()
    again = kernel_files.push(_session(), source, str(vm))  # an existing folder: into it; unchanged: not sent
    assert again.target == pushed.target and again.files == {} and again.checksum is not None and again.checksum.ok
    pulled = kernel_files.pull(_session(), pushed.target, tmp_path / "back" / "copy.bin")
    assert pulled.checksum is not None and pulled.checksum.ok and pulled.files == {".": 70_000}
    assert (tmp_path / "back" / "copy.bin").read_bytes() == source.read_bytes()
    with pytest.raises(SchuColabError, match="does not exist on sc4") as missing:
        kernel_files.pull(_session(), str(vm / "nope"))
    assert missing.value.next_command.startswith("schu-colab run sc4 --route kernel -- ls -la ")
    assert _left(tmp_path, here_tmp, outputs=1) == []  # the unchanged push


def test_sync_deletes_only_when_asked_and_keeps_protected_and_excluded_paths(local: LocalKernel, tmp_path: Path,
                                                                            here_tmp: Path) -> None:
    here, vm = tmp_path / "here", tmp_path / "vm"
    _write(here, {"a.txt": "a", "gone.txt": "g", "keep/k.txt": "local k", "skip.tmp": "s"})
    _write(vm, {"keep/k.txt": "vm k", "keep/deep/only-vm.txt": "v", "old.tmp": "o", "stray.txt": "x",
                "stray dir/s.txt": "s"})
    first = kernel_files.sync(_session(), here, str(vm), protect=["keep/**"], exclude=["*.tmp"])
    assert sorted(first.files) == ["a.txt", "gone.txt"] and first.deleted == []
    assert (vm / "stray.txt").exists()                                   # no --delete: nothing deleted
    (here / "gone.txt").unlink()
    shutil.rmtree(here / "keep")
    second = kernel_files.sync(_session(), here, str(vm), delete=True, protect=["keep/**"], exclude=["*.tmp"],
                               sha256=True)
    assert sorted(second.deleted) == ["gone.txt", "stray dir/", "stray dir/s.txt", "stray.txt"]
    assert second.files == {} and second.checksum is not None and second.checksum.checked == 0
    assert (vm / "keep" / "k.txt").read_text(encoding="utf-8") == "vm k"  # protected: neither deleted ...
    assert (vm / "keep" / "deep" / "only-vm.txt").exists()
    assert (vm / "old.tmp").exists() and not (vm / "skip.tmp").exists()  # excluded: neither sent nor deleted
    _write(here, {"keep/k.txt": "new local k", "b.txt": "b"})
    third = kernel_files.sync(_session(), here, str(vm), delete=True, protect=["keep/**"], exclude=["*.tmp"],
                              sha256=True)
    assert (vm / "keep" / "k.txt").read_text(encoding="utf-8") == "vm k"  # ... nor overwritten
    assert third.files == {"b.txt": 1} and third.checksum is not None and third.checksum.checked == 1
    assert _left(tmp_path, here_tmp) == []


def test_sync_back_keeps_newer_local_files_and_never_deletes_here(local: LocalKernel, tmp_path: Path,
                                                                 here_tmp: Path) -> None:
    here, vm = tmp_path / "here", tmp_path / "vm"
    _write(here, {"edited.txt": "local newer", "only-here.txt": "h"})
    _write(vm, {"out/result.txt": "from vm", "edited.txt": "vm old", "cache.tmp": "c"})
    os.utime(vm / "edited.txt", (1_000_000_000, 1_000_000_000))
    back = kernel_files.sync(_session(), here, str(vm), back=True, exclude=["*.tmp"], sha256=True)
    assert back.direction == "down" and sorted(back.files) == ["out/result.txt"]
    assert back.checksum is not None and back.checksum.ok and back.checksum.checked == 1
    assert (here / "edited.txt").read_text(encoding="utf-8") == "local newer"
    assert (here / "only-here.txt").exists() and not (here / "cache.tmp").exists()
    with pytest.raises(SchuColabError, match="is not a folder on sc4"):
        kernel_files.sync(_session(), here, str(vm / "edited.txt"), back=True)


def test_what_the_kernel_route_cannot_keep_is_an_error_before_anything_moves(local: LocalKernel, tmp_path: Path,
                                                                            here_tmp: Path) -> None:
    here, vm = tmp_path / "here", tmp_path / "vm"
    _write(here, {"a/x.txt": "x"})
    with pytest.raises(SchuColabError, match=r"rsync pattern\(s\) \[\[:digit:\]\]\*") as pattern:
        kernel_files.sync(_session(), here, str(vm), exclude=["[[:digit:]]*"])
    assert pattern.value.next_command == "schu-colab sync --help"
    with pytest.raises(SchuColabError, match="--delete works only towards the VM"):
        kernel_files.sync(_session(), here, str(vm), delete=True, back=True)
    assert local.calls == 0
    _write(vm, {"a": "a file where a folder is pushed"})
    with pytest.raises(SchuColabError, match="1 path.s. are a folder on one side and a file or symlink on the other"):
        kernel_files.push(_session(), here, str(vm))
    assert local.copies[-1][1] == "download" and _uploads(local) == []  # only the manifest moved
    (vm / "out").mkdir()
    (vm / "out" / "escape").symlink_to("../../here")
    (vm / "out" / "ok.txt").write_text("ok", encoding="utf-8")
    with pytest.raises(SchuColabError, match="a symlink to ../../here, outside") as link:
        kernel_files.pull(_session(), str(vm / "out"), tmp_path / "pulled")
    assert link.value.next_command.endswith("-type l -ls") and not (tmp_path / "pulled" / "ok.txt").exists()
    assert _left(tmp_path, here_tmp) == []


def test_a_damaged_part_unpacks_nothing_and_leaves_nothing(local: LocalKernel, tmp_path: Path, here_tmp: Path,
                                                            monkeypatch: pytest.MonkeyPatch) -> None:
    copy = local._copy

    def damaging(args: list[str]) -> CommandResult:
        result = copy(args)
        if ".part-" in args[5]:
            Path(args[5]).write_bytes(b"x" + Path(args[5]).read_bytes()[1:])
        return result

    monkeypatch.setattr(local, "_copy", damaging)
    source = tmp_path / "f.txt"
    source.write_text("text", encoding="utf-8")
    with pytest.raises(SchuColabError, match=r"reached sc4 damaged \(part \w+\.part-0000 has \d+ bytes and SHA-256 .*nothing was unpacked"):
        kernel_files.push(_session(), source, str(tmp_path / "vm" / "f.txt"))
    assert not (tmp_path / "vm" / "f.txt").exists() and _left(tmp_path, here_tmp) == []


def test_a_failed_upload_deletes_the_parts_already_on_the_vm(local: LocalKernel, tmp_path: Path, here_tmp: Path,
                                                             monkeypatch: pytest.MonkeyPatch) -> None:
    real = kernel.copy_file

    def failing(name: str, verb: str, source: str, target: str, **kwargs: Any) -> None:
        if target.endswith(".plan.json.gz"):
            raise SchuColabError("colab upload failed 4 times", "schu-colab status sc4")
        real(name, verb, source, target, **kwargs)

    monkeypatch.setattr(kernel, "copy_file", failing)
    source = tmp_path / "f.txt"
    source.write_text("text", encoding="utf-8")
    with pytest.raises(SchuColabError, match="failed 4 times"):
        kernel_files.push(_session(), source, str(tmp_path / "vm" / "f.txt"))
    assert _uploads(local) == [next(name for name in _uploads(local) if ".part-0000" in name)]
    assert _left(tmp_path, here_tmp) == []


def test_a_full_local_disk_or_vm_disk_is_refused(local: LocalKernel, tmp_path: Path, here_tmp: Path,
                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "f.txt"
    source.write_text("text", encoding="utf-8")
    real = shutil.disk_usage
    monkeypatch.setattr(kernel_files.shutil, "disk_usage", lambda path: real(path)._replace(free=1_000_000))
    with pytest.raises(SchuColabError, match="needs 33.6 MB on the local disk .* 1.0 MB are free") as full:
        kernel_files.push(_session(), source, str(tmp_path / "vm" / "f.txt"))
    assert full.value.next_command.startswith("df -h ") and local.calls == 0
    side = kernel_files.Side("folder", "/content/x", 10_000_000, {}, xfer_free=10_000_000, free_at="/content")
    with pytest.raises(SchuColabError, match="needs 100.0 MB on the disk of sc4 at /content/x") as vm_full:
        kernel_files._vm_room(_session(), side, 60_000_000, 40_000_000, "push")
    assert vm_full.value.next_command == "schu-colab run sc4 --route kernel -- df -h /content"


def test_copy_file_holds_the_lock_repeats_a_failed_copy_and_knows_a_gone_session(
        monkeypatch: pytest.MonkeyPatch) -> None:
    answers = [CommandResult(1, "[colab] Upload failed: Connection reset"), CommandResult(124, ""),
               CommandResult(0, "[colab] Uploaded 'a' to '/content/a'")]
    seen: list[tuple[list[str], float]] = []

    def run_command(args: list[str], timeout: float) -> CommandResult:
        with pytest.raises(SchuColabError):  # the lock is held during the call
            with kernel.session_lock("sc4", wait=0):
                pass
        seen.append((args, timeout))
        return answers.pop(0)

    monkeypatch.setattr(kernel, "run_command", run_command)
    monkeypatch.setattr(kernel.sessions, "colab_program", lambda: "/usr/bin/colab")
    listed = [SessionInfo("sc4", "ep")]
    monkeypatch.setattr(kernel.sessions, "list_sessions", lambda note_missing=True: listed)
    pauses: list[float] = []
    kernel.copy_file("sc4", "upload", "a", "/content/a", 30.0, say=lambda line: None, sleep=pauses.append)
    assert [args for args, _ in seen] == [["/usr/bin/colab", "upload", "-s", "sc4", "a", "/content/a"]] * 3
    assert {timeout for _, timeout in seen} == {30.0} and pauses == list(kernel.RETRY_PAUSES[:2])
    monkeypatch.setattr(kernel, "run_command", lambda args, timeout: CommandResult(1, "[colab] Session 'sc4' not found."))
    listed.clear()
    with pytest.raises(SchuColabError) as gone:
        kernel.copy_file("sc4", "download", "/content/a", "a", say=lambda line: None, sleep=pauses.append)
    assert gone.value.kind == GONE


def test_packing_refuses_paths_that_escape_and_folders_in_the_way(tmp_path: Path) -> None:
    import tarfile
    dest = tmp_path / "dest"
    (dest / "real").mkdir(parents=True)
    (dest / "via").symlink_to(tmp_path)
    (dest / "file").write_text("f", encoding="utf-8")

    def member(name: str, kind: bytes = tarfile.REGTYPE, link: str = "") -> tarfile.TarInfo:
        info = tarfile.TarInfo(name)
        info.type, info.linkname = kind, link
        return info

    assert packing.refusal(str(dest), member("../x"), True) == "../x: not a plain relative path"
    assert packing.refusal(str(dest), member("/etc/x"), True) == "/etc/x: not a plain relative path"
    assert "is a symlink, not a folder" in str(packing.refusal(str(dest), member("via/x"), True))
    assert "a folder on one side" in str(packing.refusal(str(dest), member("real"), True))
    assert "a folder on one side" in str(packing.refusal(str(dest), member("file", tarfile.DIRTYPE), True))
    assert "not a file, folder or symlink" in str(packing.refusal(str(dest), member("d", tarfile.CHRTYPE), True))
    assert packing.refusal(str(dest), member("l", tarfile.SYMTYPE, "/etc/passwd"), True) is None
    assert "outside" in str(packing.refusal(str(dest), member("l", tarfile.SYMTYPE, "/etc/passwd"), False))
    assert packing.refusal(str(dest), member("real/l", tarfile.SYMTYPE, "../file"), False) is None


def test_cli_push_reports_the_route_and_auto_takes_the_kernel_route_after_a_403(
        local: LocalKernel, tmp_path: Path, here_tmp: Path, monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(kernel, "FOLLOW_PAUSE", 0.05)  # the CLI's session pauses for real
    source = tmp_path / "f.txt"
    source.write_text("text", encoding="utf-8")
    target = str(tmp_path / "vm" / "f.txt")
    assert cli.main(["push", "sc4", str(source), target, "--route", "kernel", "--json"]) == 0
    captured = capsys.readouterr()
    result = json.loads(captured.out)
    assert result["route"] == "kernel" and result["files"] == 1 and result["sha256"]["ok"]
    assert "route: kernel (colab exec) to sc4" in captured.err

    def refused(self: ssh.Session) -> None:
        raise ssh.open_error("sc4", 255, "", "[colab] Forbidden (HTTP 403)")

    monkeypatch.setattr(ssh.Session, "connect", refused)
    assert cli.main(["pull", "sc4", target, str(tmp_path / "back.txt")]) == 0
    captured = capsys.readouterr()
    assert "(kernel route)" in captured.out and "Colab refuses SSH with HTTP 403" in captured.err
    assert (tmp_path / "back.txt").read_text(encoding="utf-8") == "text"


def _archive(folder: Path, members: list[tuple[Any, ...]], part_bytes: int = 1 << 20) -> list[str]:
    """Pack ``members`` (``(NAME, TYPE, DATA or LINK TARGET[, MODE])``) into parts in ``folder``; their paths."""
    import io
    import tarfile
    folder.mkdir(parents=True, exist_ok=True)
    writer = packing.PartWriter(str(folder), "t.part-", part_bytes)
    with tarfile.open(fileobj=writer, mode="w:gz", format=tarfile.PAX_FORMAT) as tar:
        for name, kind, value, *mode in members:
            info = tarfile.TarInfo(name)
            info.type, info.mode = kind, mode[0] if mode else 0o755 if kind == tarfile.DIRTYPE else 0o644
            if kind == tarfile.SYMTYPE:
                info.linkname = value
                tar.addfile(info)
            elif kind == tarfile.DIRTYPE:
                tar.addfile(info)
            else:
                info.size = len(value)
                tar.addfile(info, io.BytesIO(value))
    writer.close()
    return [str(folder / name) for name, _, _ in writer.parts]


def test_unpack_follows_the_links_the_same_archive_makes(tmp_path: Path) -> None:
    import tarfile
    dest = tmp_path / "box" / "dest"
    dest.mkdir(parents=True)
    escape = _archive(tmp_path / "a1", [("q", tarfile.SYMTYPE, "."), ("esc", tarfile.SYMTYPE, "q/.."),
                                         ("esc/victim", tarfile.REGTYPE, b"x")])
    refused = packing.unpack(str(dest), escape, outside_links=False)["refused"]
    assert any(reason.startswith("esc: a symlink to q/.., outside") for reason in refused)
    assert any(reason.startswith("esc/victim: esc is a symlink in the same archive") for reason in refused)
    assert sorted(os.listdir(tmp_path / "box")) == ["dest"] and os.listdir(dest) == []
    assert any("esc/victim" in reason for reason in packing.unpack(str(dest), escape, outside_links=True)["refused"])
    later = _archive(tmp_path / "a0", [("esc", tarfile.SYMTYPE, "q/.."), ("ok.txt", tarfile.REGTYPE, b"ok"),
                                        ("q", tarfile.SYMTYPE, ".")])  # sorted, as a pack of the VM sends them
    assert packing.unpack(str(dest), later, outside_links=False)["refused"] == [
        f"esc: a symlink to q/.., outside {dest}"]
    swapped = _archive(tmp_path / "a2", [("link", tarfile.SYMTYPE, "real"), ("link/child", tarfile.REGTYPE, b"c")])
    assert packing.unpack(str(dest), swapped, outside_links=True)["refused"] == [
        "link/child: link is a symlink in the same archive, not a folder"]
    loop = _archive(tmp_path / "a3", [("a", tarfile.SYMTYPE, "b"), ("b", tarfile.SYMTYPE, "a"),
                                       ("c", tarfile.SYMTYPE, "a/..")])
    assert packing.unpack(str(dest), loop, False)["refused"] == [
        f"{name}: a symlink to {target} that goes through more than 40 symlinks"
        for name, target in (("c", "a/.."), ("a", "b"), ("b", "a"))]
    late = _archive(tmp_path / "a4", [("d/f", tarfile.REGTYPE, b"f"), ("d", tarfile.SYMTYPE, "e")])
    assert packing.unpack(str(dest), late, outside_links=True)["refused"] == [
        "d: a folder on one side and not on the other"]
    fine = _archive(tmp_path / "a5", [("sub", tarfile.DIRTYPE, None), ("sub/up", tarfile.SYMTYPE, ".."),
                                       ("top", tarfile.SYMTYPE, "sub/up/sub")])
    assert packing.unpack(str(dest), fine, outside_links=False) == {"extracted": ["sub", "sub/up", "top"]}
    assert os.readlink(dest / "top") == "sub/up/sub"


def test_pull_of_a_read_only_folder_with_files_and_a_destination_an_earlier_failure_left(
        local: LocalKernel, tmp_path: Path, here_tmp: Path) -> None:
    vm = tmp_path / "vm"
    _write(vm, {"a.txt": "a", "ro/x.txt": "x", "ro/deep/y.txt": "y"})
    (vm / "ro" / "deep").chmod(0o555)
    (vm / "ro").chmod(0o555)
    back, left = tmp_path / "back", tmp_path / "left"
    (left / "ro").mkdir(parents=True)  # what a pull of 5b2a1da left: a.txt, and ro/ read-only and empty
    (left / "a.txt").write_text("a", encoding="utf-8")
    (left / "ro").chmod(0o555)
    try:
        pulled = kernel_files.pull(_session(), str(vm), back)
        assert sorted(pulled.files) == ["a.txt", "ro/deep/y.txt", "ro/x.txt"]
        assert _tree(back) == _tree(vm) and (back / "ro").stat().st_mode & 0o777 == 0o555
        assert (back / "ro" / "deep").stat().st_mode & 0o777 == 0o555
        again = kernel_files.pull(_session(), str(vm), left)
        assert sorted(again.files) == ["ro/deep/y.txt", "ro/x.txt"] and _tree(left) == _tree(vm)
        assert (left / "ro").stat().st_mode & 0o777 == 0o555
    finally:
        for root in (vm, back, left):
            for folder in [root, *root.rglob("*")]:
                if folder.is_dir() and not folder.is_symlink():
                    folder.chmod(0o755)
    assert _left(tmp_path, here_tmp) == []


def test_a_write_cut_part_way_keeps_the_old_file_and_leaves_no_temporary(tmp_path: Path,
                                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    import tarfile
    dest = tmp_path / "dest"
    dest.mkdir()
    (dest / "a.bin").write_bytes(b"old")
    (dest / "l").symlink_to("a.bin")
    parts = _archive(tmp_path / "parts", [("l", tarfile.SYMTYPE, "b"), ("a.bin", tarfile.REGTYPE, os.urandom(60_000))],
                     part_bytes=4096)
    opened = []
    real_open = packing.PartReader.read

    def read(self: packing.PartReader, size: int = -1) -> bytes:
        if len(opened) > 1 and len(self.paths) < len(parts) // 2:
            raise OSError(28, "No space left on device")
        return real_open(self, size)

    real_init = packing.PartReader.__init__

    def init(self: packing.PartReader, paths: Any) -> None:
        opened.append(self)
        real_init(self, paths)

    monkeypatch.setattr(packing.PartReader, "read", read)
    monkeypatch.setattr(packing.PartReader, "__init__", init)
    with pytest.raises(OSError, match="No space left"):
        packing.unpack(str(dest), parts, outside_links=True)
    assert (dest / "a.bin").read_bytes() == b"old" and sorted(os.listdir(dest)) == ["a.bin", "l"]
    assert os.readlink(dest / "l") == "b"  # replaced whole, by a rename
    stale = dest / f"{packing.TEMP_PREFIX}1-0000dead"
    stale.write_bytes(b"left by a kill -9")
    os.utime(stale, (time.time() - 7200,) * 2)
    fresh = dest / f"{packing.TEMP_PREFIX}2-0000beef"
    fresh.write_bytes(b"another unpack writing now")
    assert set(packing.manifest(str(dest))) == {"a.bin", "l"}  # never listed, so never copied or deleted
    monkeypatch.undo()
    assert packing.unpack(str(dest), parts, outside_links=True)["extracted"] == ["l", "a.bin"]
    assert sorted(os.listdir(dest)) == [fresh.name, "a.bin", "l"]  # the stale one went, the fresh one stays


def test_the_vm_free_space_is_measured_where_the_parts_go_and_where_the_files_go(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    measured: list[str] = []
    real = shutil.disk_usage

    def usage(path: str) -> Any:
        measured.append(path)
        return real(path)._replace(free=5_000_000 if "xfer" in path else 9_000_000)

    monkeypatch.setattr(packing.shutil, "disk_usage", usage)
    xfer = tmp_path / "xfer"
    answer = packing.survey({"path": str(tmp_path / "new" / "dir"), "inside": None, "patterns": [], "fresh": None,
                             "out": str(xfer / "t.manifest.json.gz"), "cache": str(tmp_path / "m" / "c.json.gz"),
                             "xfer": str(xfer), "keep": 60})
    assert measured == [str(tmp_path), str(xfer)] and answer["free"] == 9_000_000
    assert answer["xfer_free"] == 5_000_000 and answer["same_disk"] is True and answer["free_at"] == str(tmp_path)
    apart = kernel_files.Side("folder", "/content/x", 500_000_000, {}, xfer_free=100_000_000, same_disk=False,
                              free_at="/content")
    with pytest.raises(SchuColabError, match=f"needs 50.0 MB on the disk of sc4 at {kernel_files.XFER_DIR}") as parts:
        kernel_files._vm_room(_session(), apart, 50_000_000, 100_000_000, "push")
    assert parts.value.next_command == f"schu-colab run sc4 --route kernel -- df -h {kernel_files.XFER_DIR}"
    kernel_files._vm_room(_session(), apart, 30_000_000, 400_000_000, "push")  # each disk has room for its part
    with pytest.raises(SchuColabError, match="needs 500.0 MB on the disk of sc4 at /content/x"):
        kernel_files._vm_room(_session(), apart, 30_000_000, 500_000_000, "push")
    shared = kernel_files.Side("folder", "/content/x", 500_000_000, {}, xfer_free=500_000_000, same_disk=True,
                               free_at="/content")
    with pytest.raises(SchuColabError, match="needs 450.0 MB on the disk of sc4 at /content/x"):
        kernel_files._vm_room(_session(), shared, 200_000_000, 250_000_000, "push")


def test_a_path_that_vanishes_is_skipped_and_reported_and_an_unreadable_one_is_an_error(
        local: LocalKernel, tmp_path: Path, here_tmp: Path, monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str]) -> None:
    source, vm = tmp_path / "here", tmp_path / "vm"
    _write(source, {"a.txt": "a", "b.txt": "b", "c.txt": "c", "sub/d.txt": "d"})
    real_digest, real_manifest = packing.digest, packing.manifest

    def digest(path: str) -> str:
        if path.endswith("b.txt"):
            os.remove(path)
        return real_digest(path)

    def manifest(root: str, *args: Any, **kwargs: Any) -> Any:
        found = real_manifest(root, *args, **kwargs)
        if root == str(source):
            os.remove(source / "c.txt")
            shutil.rmtree(source / "sub")
        return found

    monkeypatch.setattr(packing, "digest", digest)
    monkeypatch.setattr(packing, "manifest", manifest)
    pushed = kernel_files.push(_session(), source, str(vm), sha256=True)
    assert pushed.vanished == ["b.txt", "c.txt", "sub", "sub/d.txt"] and sorted(pushed.files) == ["a.txt"]
    assert pushed.checksum is not None and pushed.checksum.ok and pushed.checksum.checked == 1
    assert sorted(os.listdir(vm)) == ["a.txt"] and pushed.as_dict()["vanished"] == pushed.vanished
    assert "vanished during the copy (skipped) 4: b.txt, c.txt, sub, sub/d.txt" in \
        kernel_files.files.render(pushed.as_dict())
    monkeypatch.setattr(packing, "digest", real_digest)
    monkeypatch.setattr(packing, "manifest", real_manifest)
    _write(source, {"secret.txt": "s"})
    (source / "secret.txt").chmod(0)
    try:
        with pytest.raises(SchuColabError, match="cannot read .*secret.txt") as unreadable:
            kernel_files.push(_session(), source, str(vm))
        assert unreadable.value.next_command == f"ls -la {source / 'secret.txt'}"
        assert cli.main(["push", "sc4", str(source), str(vm), "--route", "kernel", "--json"]) == 2
        answer = json.loads(capsys.readouterr().out)
        assert answer["ok"] is False and "secret.txt" in answer["error"] and answer["next"].startswith("ls -la ")
    finally:
        (source / "secret.txt").chmod(0o644)
    assert _left(tmp_path, here_tmp) == []


def test_cli_main_turns_a_stray_oserror_into_one_json_document(monkeypatch: pytest.MonkeyPatch,
                                                              capsys: pytest.CaptureFixture[str]) -> None:
    def broken(args: Any, argv: Any, parser: Any = None) -> Any:
        raise PermissionError(13, "Permission denied", "/some/place")

    monkeypatch.setattr(cli, "execute", broken)
    assert cli.main(["list", "--json"]) == 2
    assert json.loads(capsys.readouterr().out) == {
        "ok": False, "error": "/some/place: Permission denied", "next": "ls -la /some/place"}
    assert cli.main(["list"]) == 2
    assert capsys.readouterr().err == "error: /some/place: Permission denied\nnext: ls -la /some/place\n"


def test_each_survey_has_its_own_output_and_a_failed_pull_leaves_nothing_on_the_vm(
        local: LocalKernel, tmp_path: Path, here_tmp: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    vm = tmp_path / "vm"
    _write(vm, {"a.txt": "a"})
    kernel_files.pull(_session(), str(vm), tmp_path / "one")
    kernel_files.pull(_session(), str(vm), tmp_path / "two")
    outputs = [args[4] for args in local.copies if args[1] == "download" and "manifest" in args[4]]
    assert len(outputs) == 2 and outputs[0] != outputs[1]
    assert _left(tmp_path, here_tmp) == []  # each output went with its pack's parts
    real = kernel.copy_file

    def failing(name: str, verb: str, source: str, target: str, **kwargs: Any) -> None:
        real(name, verb, source, target, **kwargs)
        if target.endswith(".plan.json.gz"):
            raise SchuColabError("colab upload failed 4 times", "schu-colab status sc4")

    monkeypatch.setattr(kernel, "copy_file", failing)
    with pytest.raises(SchuColabError, match="failed 4 times"):
        kernel_files.pull(_session(), str(vm), tmp_path / "three")
    assert _left(tmp_path, here_tmp) == []


def test_unpack_refuses_a_dotdot_after_what_is_not_a_folder_and_checks_the_links_on_disk_again(tmp_path: Path) -> None:
    import tarfile
    dest = tmp_path / "box" / "dest"
    dest.mkdir(parents=True)
    first = _archive(tmp_path / "a1", [("sub", tarfile.DIRTYPE, None), ("sub/l", tarfile.SYMTYPE, "x/../..")])
    assert packing.unpack(str(dest), first, outside_links=False)["refused"] == [
        f"sub/l: a symlink to x/../.. with .. after sub/x, which is not a folder"]
    assert os.listdir(dest) == []
    (dest / "sub").mkdir()
    (dest / "sub" / "l").symlink_to("x/../..")  # as an older unpack or the user left it
    second = _archive(tmp_path / "a2", [("sub/x", tarfile.SYMTYPE, "..")])
    assert packing.unpack(str(dest), second, outside_links=False)["refused"] == [
        f"sub/l: a symlink on the disk to x/../.., outside {dest} through sub/x of the archive"]
    (dest / "sub" / "x").write_text("a file", encoding="utf-8")
    assert packing.unpack(str(dest), second, outside_links=False)["refused"] == [
        f"sub/l: a symlink on the disk to x/../.., outside {dest} through sub/x of the archive"]
    assert sorted(os.listdir(dest / "sub")) == ["l", "x"] and (dest / "sub" / "x").is_file()
    (dest / "abs").symlink_to("/usr")  # outside already, but not through the archive: not this unpack's business
    later = _archive(tmp_path / "a3", [("sub/m", tarfile.SYMTYPE, "../y/.."), ("sub/n", tarfile.SYMTYPE, "gone"),
                                        ("y", tarfile.DIRTYPE, None)])
    assert packing.unpack(str(dest), later, outside_links=False) == {"extracted": ["sub/m", "sub/n", "y"]}


def test_an_empty_link_target_is_refused_and_a_failed_write_names_the_member(tmp_path: Path,
                                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    import shutil as shutil_module
    import tarfile
    dest = tmp_path / "dest"
    dest.mkdir()
    empty = _archive(tmp_path / "a1", [("a.txt", tarfile.REGTYPE, b"a"), ("e", tarfile.SYMTYPE, "")])
    for outside in (False, True):
        assert packing.unpack(str(dest), empty, outside_links=outside)["refused"] == ["e: a symlink with an empty target"]
    assert os.listdir(dest) == []
    long = _archive(tmp_path / "a2", [("a.txt", tarfile.REGTYPE, b"a"), ("long", tarfile.SYMTYPE, "t" * 5000)])
    with pytest.raises(OSError) as failed:
        packing.unpack(str(dest), long, outside_links=True)
    assert (failed.value.filename, failed.value.filename2) == (str(dest / "long"), None)

    def full(source: Any, target: Any, length: int = 0) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(shutil_module, "copyfileobj", full)
    with pytest.raises(OSError) as failed:
        packing.unpack(str(dest), long, outside_links=True)
    assert (failed.value.filename, failed.value.filename2) == (str(dest / "a.txt"), None)
    assert os.listdir(dest) == ["a.txt"]


def test_only_the_exact_temporary_shape_is_a_temporary(tmp_path: Path) -> None:
    import tarfile
    dest = tmp_path / "dest"
    dest.mkdir()
    own = dest / f"{packing.TEMP_PREFIX}notes.txt"
    own.write_text("the user's", encoding="utf-8")
    folder = dest / f"{packing.TEMP_PREFIX}1-0000beef"
    folder.mkdir()
    (folder / "f").write_text("f", encoding="utf-8")
    for path in (own, folder):
        os.utime(path, (time.time() - 7200,) * 2)
    assert set(packing.manifest(str(dest))) == {own.name, folder.name, f"{folder.name}/f"}
    assert packing.unpack(str(dest), _archive(tmp_path / "a1", [("a.txt", tarfile.REGTYPE, b"a")]),
                          outside_links=True)["extracted"] == ["a.txt"]
    assert sorted(os.listdir(dest)) == sorted([own.name, folder.name, "a.txt"])
    shaped = _archive(tmp_path / "a2", [(f"d/{packing.TEMP_PREFIX}12-deadbeef", tarfile.REGTYPE, b"x"),
                                         (f"{packing.TEMP_PREFIX}13-deadbeef", tarfile.DIRTYPE, None)])
    assert packing.unpack(str(dest), shaped, outside_links=True)["refused"] == [
        f"d/{packing.TEMP_PREFIX}12-deadbeef: a name of the shape of an unpack's temporary"]


def test_a_folder_or_file_the_owner_cannot_read_is_refused_with_the_chmod_to_run(
        local: LocalKernel, tmp_path: Path, here_tmp: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import tarfile
    dest = tmp_path / "dest"
    dest.mkdir()
    for mode in (0o000, 0o600, 0o300):
        closed = _archive(tmp_path / f"a{mode:o}", [("a.txt", tarfile.REGTYPE, b"a"), ("z", tarfile.DIRTYPE, None, mode),
                                                   ("z/f", tarfile.REGTYPE, b"f")])
        assert packing.unpack(str(dest), closed, outside_links=False) == {
            "refused": [f"z: a folder of mode {mode:03o}, without the owner's read and search bits"],
            "unreadable": ["z"]}
    locked = _archive(tmp_path / "f", [("w", tarfile.REGTYPE, b"w", 0o200)])
    assert packing.unpack(str(dest), locked, outside_links=False)["unreadable"] == ["w"]
    assert os.listdir(dest) == []
    vm = tmp_path / "vm"
    _write(vm, {"z/f": "f"})

    def unreadable(folder: str, paths: Any, outside_links: bool) -> Any:  # the VM here cannot hold a mode-000 folder
        return {"refused": ["z: a folder of mode 000, without the owner's read and search bits"], "unreadable": ["z"]}

    monkeypatch.setattr(packing, "unpack", unreadable)
    with pytest.raises(SchuColabError) as refused:
        kernel_files.pull(_session(), str(vm), tmp_path / "back")
    assert refused.value.next_command == f"schu-colab run sc4 --route kernel -- chmod u+rX {vm / 'z'}"
