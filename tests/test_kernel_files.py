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
from schu_colab.errors import SchuColabError
from schu_colab.process import CommandResult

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


def _left(tmp_path: Path, here_tmp: Path) -> list[str]:
    """What a transfer left in the VM's transfer folder and the local temporary folder."""
    vm = tmp_path / "vm-xfer"
    return sorted(path.name for path in [*(vm.iterdir() if vm.exists() else []), *here_tmp.iterdir()])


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
    assert _left(tmp_path, here_tmp) == []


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
    assert _left(tmp_path, here_tmp) == []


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
    side = kernel_files.Side("folder", "/content/x", 10_000_000, {})
    with pytest.raises(SchuColabError, match="needs 100.0 MB on the disk of sc4 at /content/x") as vm_full:
        kernel_files._vm_room(_session(), side, 100_000_000, "push")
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
    pauses: list[float] = []
    kernel.copy_file("sc4", "upload", "a", "/content/a", 30.0, say=lambda line: None, sleep=pauses.append)
    assert [args for args, _ in seen] == [["/usr/bin/colab", "upload", "-s", "sc4", "a", "/content/a"]] * 3
    assert {timeout for _, timeout in seen} == {30.0} and pauses == list(kernel.RETRY_PAUSES[:2])
    monkeypatch.setattr(kernel, "run_command", lambda args, timeout: CommandResult(1, "[colab] Session 'sc4' not found."))
    with pytest.raises(SchuColabError) as gone:
        kernel.copy_file("sc4", "download", "/content/a", "a", say=lambda line: None, sleep=pauses.append)
    assert gone.value.kind == kernel.GONE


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
