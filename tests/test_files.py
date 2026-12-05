"""push / pull / sync (schu_colab.files): command lines with everything faked, then the local ``rsync``
between two temp folders with a fake ``ssh`` first on PATH (it runs the far side on this computer)."""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from schu_colab import Result, Session, cli, files, ssh
from schu_colab.errors import SchuColabError
from schu_colab.process import CommandResult

needs_rsync = pytest.mark.skipif(shutil.which("rsync") is None, reason="no local rsync")

# A stand-in for ssh: records its arguments, drops ssh's options and the host, runs the rest here.
FAKE_SSH = '''import json, os, sys
args = sys.argv[1:]
with open(os.environ["FAKE_SSH_LOG"], "a", encoding="utf-8") as log:
    log.write(json.dumps(args) + "\\n")
i = 0
while args[i].startswith("-"):
    i += 2 if args[i] in ("-F", "-i", "-o", "-l") else 1
os.execvp("sh", ["sh", "-c", " ".join(args[i + 1:])])
'''


def _session() -> Session:
    return Session("sc4", say=lambda line: None)


@pytest.fixture
def no_programs(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """``rsync``/``ssh`` at fixed paths, a master that answers, and rsync calls recorded (exit 0)."""
    calls: list[list[str]] = []
    monkeypatch.setattr(files, "find_program", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(ssh, "find_program", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(Session, "connect", lambda self: None)
    monkeypatch.setattr(Session, "master_up", lambda self: True)
    monkeypatch.setattr(files, "run_command", lambda args, timeout: calls.append(args) or CommandResult(0, ""))
    return calls


# -- command lines ----------------------------------------------------------------------------------

def test_rsh_is_the_sessions_ssh_through_the_master(no_programs: list[list[str]]) -> None:
    session = _session()
    args = files.base_args(session)
    assert args[:3] == ["/usr/bin/rsync", "-rlptz", "-s"] and f"--timeout={files.IO_TIMEOUT}" in args
    assert shlex.split(args[args.index("-e") + 1]) == session.ssh_args("-o", "ControlMaster=no")
    assert files.rsh_word("ProxyCommand=a 'b'") == "'ProxyCommand=a ''b'''"


def test_remote_paths_are_under_content() -> None:
    assert files.remote_path("x.bin") == "/content/x.bin"
    assert files.remote_path("/tmp/a b/") == "/tmp/a b/"
    assert files.remote_path("../etc") == "/etc"


def test_sync_deletes_only_when_asked_and_protects_with_p_and_exclude(no_programs: list[list[str]]) -> None:
    session = _session()
    plain = files.sync_args(session, "/l/d", "/content/my dir")
    assert "--delete" not in plain and plain[-2:] == ["/l/d/", "root@colab:/content/my dir/"]
    assert "--rsync-path=mkdir -p '/content/my dir' && rsync" in plain
    args = files.sync_args(session, "/l/d/", "/content/r", delete=True, protect=["keep/**"], exclude=["*.tmp"])
    assert "--delete" in args and "--delete-excluded" not in args
    assert args.index("--filter=P keep/**") < args.index("--exclude=keep/**") < args.index("--exclude=*.tmp")
    back = files.sync_args(session, "/l/d", "/content/r", exclude=["*.tmp"], back=True)
    assert "--update" in back and "--delete" not in back and back[-2:] == ["root@colab:/content/r/", "/l/d/"]
    assert not any(word.startswith("--rsync-path") for word in back)


def test_back_refuses_delete_and_protect(no_programs: list[list[str]], tmp_path: Path) -> None:
    with pytest.raises(SchuColabError, match="--delete works only towards the VM"):
        files.sync(_session(), tmp_path, "/content/r", delete=True, back=True)
    with pytest.raises(SchuColabError, match="--protect guards files on the VM"):
        files.sync(_session(), tmp_path, "/content/r", protect=["k/**"], back=True)
    with pytest.raises(SchuColabError, match="is not a folder"):
        files.sync(_session(), tmp_path / "nope", "/content/r")
    assert no_programs == []


def test_push_folder_defaults_to_content_basename_and_skips_sha256(
        no_programs: list[list[str]], tmp_path: Path) -> None:
    folder = tmp_path / "my data"
    folder.mkdir()
    transfer = files.push(_session(), folder)
    assert transfer.target == "/content/my data" and transfer.checksum is None and transfer.kind == "folder"
    assert no_programs[-1][-2:] == [f"{folder}/", "root@colab:/content/my data/"]


def test_push_a_missing_file_is_an_error(no_programs: list[list[str]], tmp_path: Path) -> None:
    with pytest.raises(SchuColabError, match="does not exist"):
        files.push(_session(), tmp_path / "nope.bin")


def test_a_dropped_rsync_reconnects_once(monkeypatch: pytest.MonkeyPatch, no_programs: list[list[str]]) -> None:
    codes = [255, 23]
    connects: list[int] = []
    monkeypatch.setattr(Session, "connect", lambda self: connects.append(1))
    monkeypatch.setattr(Session, "master_up", lambda self: False)
    monkeypatch.setattr(files, "run_command", lambda args, timeout: CommandResult(codes.pop(0), "boom"))
    with pytest.raises(SchuColabError, match=r"rsync could not send \(exit code 23\): boom"):
        files.run_rsync(_session(), ["rsync"], "send")
    assert len(connects) == 2 and codes == []


def test_parse_moved_counts_files_not_folders() -> None:
    moved = files.parse_moved(">> 3 a b.txt\n>> 0 dir/\ndeleting old.txt\nnoise")
    assert moved.files == {"a b.txt": 3} and moved.deleted == ["old.txt"]


def test_cli_json_output(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    seen: dict[str, Any] = {}

    def fake_sync(session: Session, *args: Any) -> files.Transfer:
        seen["args"] = args
        return files.Transfer("sync", "up", session.name, "/l", "/content/r", "folder", {"a": 5}, ["b"], 2.0,
                              files.Checksum(1, [], 0.1))

    monkeypatch.setattr(files, "sync", fake_sync)
    monkeypatch.setattr(Session, "connect", lambda self: None)  # SSH opens: the route stays ssh
    code = cli.main(["sync", "sc4", "/l", "r", "--delete", "--protect", "keep/**", "--protect", "x",
                     "--exclude", "*.tmp", "--sha256", "--json"])
    document = json.loads(capsys.readouterr().out)
    assert code == 0 and seen["args"] == ("/l", "r", True, ["keep/**", "x"], ["*.tmp"], False, True)
    assert document == {"command": "sync", "ok": True, "direction": "up", "session": "sc4", "source": "/l",
                        "target": "/content/r", "kind": "folder", "files": 1, "bytes": 5, "seconds": 2.0,
                        "mb_per_s": 0.0, "moved": ["a"], "deleted": ["b"],
                        "sha256": {"ok": True, "checked": 1, "mismatched": [], "seconds": 0.1}, "route": "ssh",
                        "vanished": []}


def test_a_checksum_mismatch_fails_the_command(monkeypatch: pytest.MonkeyPatch,
                                                capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(files, "push", lambda session, *args: files.Transfer(
        "push", "up", "sc4", "/l/x", "/content/x", "file", {".": 1}, [], 1.0, files.Checksum(1, ["."], 0.0)))
    monkeypatch.setattr(Session, "connect", lambda self: None)
    assert cli.main(["push", "sc4", "/l/x"]) == 1
    assert "sha256 MISMATCH in 1 of 1" in capsys.readouterr().out


def test_sha256_flag_parses_three_ways() -> None:
    parser = cli.build_parser()
    assert parser.parse_args(["push", "s", "a"]).sha256 is None
    assert parser.parse_args(["push", "s", "a", "--sha256"]).sha256 is True
    assert parser.parse_args(["pull", "s", "a", "--no-sha256"]).sha256 is False


# -- the real local rsync ---------------------------------------------------------------------------

@pytest.fixture
def local_vm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A fake ``ssh`` first on PATH (rsync's far side runs here) and ``Session.run`` run locally by ``sh``.
    Returns the ssh argument log."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake = bin_dir / "ssh"
    fake.write_text(f"#!{sys.executable}\n{FAKE_SSH}", encoding="utf-8")
    fake.chmod(0o755)
    log = tmp_path / "ssh.log"
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_SSH_LOG", str(log))
    monkeypatch.setattr(Session, "connect", lambda self: None)
    monkeypatch.setattr(Session, "master_up", lambda self: True)

    def run_here(self: Session, command: Any, cwd: str | None = None, timeout: float | None = None,
                 echo: bool = False) -> Result:
        done = subprocess.run(["sh", "-c", ssh.remote_command(command, str(tmp_path))], capture_output=True,
                              text=True, timeout=60, check=False)
        return Result(done.returncode, done.stdout, done.stderr, 0.0)

    monkeypatch.setattr(Session, "run", run_here)
    return log


def _tree(root: Path) -> dict[str, bytes]:
    return {path.relative_to(root).as_posix(): path.read_bytes() for path in root.rglob("*") if path.is_file()}


@needs_rsync
def test_push_and_pull_a_file_with_spaces_and_shell_characters(tmp_path: Path, local_vm: Path) -> None:
    source = tmp_path / "here" / "big $HOME; file.bin"
    source.parent.mkdir()
    source.write_bytes(os.urandom(70_000))
    vm = tmp_path / "vm" / "dir with 'quote'"
    pushed = files.push(_session(), source, f"{vm}/")
    assert pushed.target == f"{vm}/big $HOME; file.bin" and pushed.files == {".": 70_000}
    assert pushed.checksum is not None and pushed.checksum.ok and pushed.checksum.checked == 1
    assert Path(pushed.target).read_bytes() == source.read_bytes()
    log = local_vm.read_text(encoding="utf-8")                           # -s: paths go inside rsync's protocol,
    assert "$HOME" not in log and "-s" in json.loads(log.splitlines()[0])[-1]  # not on the remote shell line
    pulled = files.pull(_session(), pushed.target, tmp_path / "back" / "copy.bin")
    assert pulled.checksum is not None and pulled.checksum.ok
    assert (tmp_path / "back" / "copy.bin").read_bytes() == source.read_bytes()


@needs_rsync
def test_push_and_pull_a_folder_with_sha256(tmp_path: Path, local_vm: Path) -> None:
    source = tmp_path / "here" / "my folder"
    (source / "sub dir").mkdir(parents=True)
    (source / "a.txt").write_text("a", encoding="utf-8")
    (source / "sub dir" / "b c.txt").write_text("bc", encoding="utf-8")
    remote = tmp_path / "vm" / "data"
    pushed = files.push(_session(), source, str(remote), sha256=True)
    assert sorted(pushed.files) == ["a.txt", "sub dir/b c.txt"] and pushed.bytes == 3
    assert pushed.checksum is not None and pushed.checksum.ok and pushed.checksum.checked == 2
    assert files.push(_session(), source, str(remote)).files == {}  # unchanged: nothing sent again
    pulled = files.pull(_session(), str(remote), tmp_path / "back", sha256=True)
    assert pulled.kind == "folder" and pulled.checksum is not None and pulled.checksum.checked == 2
    assert _tree(tmp_path / "back") == _tree(source)


@needs_rsync
def test_sync_delete_protect_and_exclude(tmp_path: Path, local_vm: Path) -> None:
    here, vm = tmp_path / "here", tmp_path / "vm"
    for rel, text in {"a.txt": "a", "gone.txt": "g", "keep/k.txt": "local k", "skip.tmp": "s"}.items():
        (here / rel).parent.mkdir(parents=True, exist_ok=True)
        (here / rel).write_text(text, encoding="utf-8")
    for rel, text in {"keep/k.txt": "vm k", "keep/deep/only-vm.txt": "v", "old.tmp": "o", "stray.txt": "x"}.items():
        (vm / rel).parent.mkdir(parents=True, exist_ok=True)
        (vm / rel).write_text(text, encoding="utf-8")
    first = files.sync(_session(), here, str(vm), protect=["keep/**"], exclude=["*.tmp"])
    assert sorted(first.files) == ["a.txt", "gone.txt"] and first.deleted == []
    assert (vm / "stray.txt").exists()                                   # no --delete: nothing deleted
    (here / "gone.txt").unlink()
    shutil.rmtree(here / "keep")
    second = files.sync(_session(), here, str(vm), delete=True, protect=["keep/**"], exclude=["*.tmp"], sha256=True)
    assert sorted(second.deleted) == ["gone.txt", "stray.txt"]
    assert not (vm / "gone.txt").exists() and not (vm / "stray.txt").exists()
    assert (vm / "keep" / "k.txt").read_text(encoding="utf-8") == "vm k"  # protected: neither deleted ...
    assert (vm / "keep" / "deep" / "only-vm.txt").exists()
    assert (vm / "old.tmp").exists() and not (vm / "skip.tmp").exists()  # excluded: neither sent nor deleted
    (here / "keep").mkdir()
    (here / "keep" / "k.txt").write_text("new local k", encoding="utf-8")
    files.sync(_session(), here, str(vm), delete=True, protect=["keep/**"])
    assert (vm / "keep" / "k.txt").read_text(encoding="utf-8") == "vm k"  # ... nor overwritten


@needs_rsync
def test_sync_back_keeps_newer_local_files(tmp_path: Path, local_vm: Path) -> None:
    here, vm = tmp_path / "here", tmp_path / "vm"
    here.mkdir()
    (vm / "out").mkdir(parents=True)
    (vm / "out" / "result.txt").write_text("from vm", encoding="utf-8")
    (vm / "edited.txt").write_text("vm old", encoding="utf-8")
    (vm / "cache.tmp").write_text("c", encoding="utf-8")
    os.utime(vm / "edited.txt", (1_000_000_000, 1_000_000_000))
    (here / "edited.txt").write_text("local newer", encoding="utf-8")
    (here / "only-here.txt").write_text("h", encoding="utf-8")
    back = files.sync(_session(), here, str(vm), back=True, exclude=["*.tmp"], sha256=True)
    assert back.direction == "down" and sorted(back.files) == ["out/result.txt"]
    assert back.checksum is not None and back.checksum.ok and back.checksum.checked == 1
    assert (here / "edited.txt").read_text(encoding="utf-8") == "local newer"
    assert (here / "only-here.txt").exists() and not (here / "cache.tmp").exists()


def test_a_changed_remote_file_is_a_mismatch(tmp_path: Path, local_vm: Path) -> None:
    here, vm = tmp_path / "here", tmp_path / "vm"
    for root, text in ((here, "same"), (vm, "same")):
        (root / "s").mkdir(parents=True)
        (root / "s" / "x y.txt").write_text(text, encoding="utf-8")
        (root / "z.txt").write_text(text, encoding="utf-8")
    assert files.check_push(_session(), here, str(vm), None).ok
    (vm / "z.txt").write_text("changed", encoding="utf-8")
    (vm / "s" / "x y.txt").unlink()
    result = files.check_push(_session(), here, str(vm), None)
    assert result.mismatched == ["s/x y.txt", "z.txt"] and result.checked == 2


def test_the_guard_allows_rsync_only_with_an_ssh_inside_tmp_path(tmp_path: Path) -> None:
    with pytest.raises(AssertionError, match="real `rsync`"):
        subprocess.run(["rsync", "-e", "'/usr/bin/ssh' '-F'", "a", "b"], check=False)
    with pytest.raises(AssertionError, match="real `rsync`"):
        subprocess.run(["rsync", "a", "b"], check=False)
