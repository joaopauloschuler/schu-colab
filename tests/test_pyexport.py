"""``schu-colab log NAME --save FILE.py`` (:mod:`schu_colab.pyexport`): the scripts are built from faked log lines and
run with the local Python under ``--content tmp_path/...`` (the one place these tests start real processes)."""

from __future__ import annotations

import base64
import json
import os
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from schu_colab import cli, pyexport, snapshots, steplog
from schu_colab.errors import SchuColabError
from schu_colab.ssh import Result

MACHINE = {"hardware": "L4", "shape": "Standard"}


def _keep(data: bytes) -> str:
    return snapshots.keep(data, steplog.blobs_dir())


def _line(argv: list[str], command: str, **more: Any) -> dict[str, Any]:
    return {"kind": "step", "argv": argv, "name_at": argv.index("s1"), "ok": True, "ended": "t", "command": command,
            "cwd": "/home/me/proj", "version": "0.1.0", "commit": "abc", "dirty": False, **more}


def _run(lines: list[dict[str, Any]]) -> steplog.LogRun:
    return steplog.LogRun(1, "2026-11-30T00:00:00+00:00", "2026-11-30T00:00:00+00:00", None, MACHINE, lines)


def _save(tmp_path: Path, lines: list[dict[str, Any]], **options: Any) -> Path:
    text = pyexport.build("s1", _run(lines), **options)[0]
    path = tmp_path / "experiment.py"
    path.write_text(text, encoding="utf-8")
    return path


def _execute(script: Path, root: Path, *options: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, str(script), "--content", str(root), *options], capture_output=True,
                          text=True, timeout=60, check=False)


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def _order(name: str) -> str:
    return f"echo {name} >> /content/order"


def test_a_script_runs_every_kind_of_step_in_order_under_another_root(tmp_path: Path) -> None:
    port = _free_port()
    server = (f"python3 -c \"import socket; s = socket.socket(); s.bind(('127.0.0.1', {port})); s.listen(); "
              f"s.accept()\"")
    train = b"import sys\nprint('train', sys.argv[1:])\nopen('order', 'a').write('train\\n')\n"
    shipped = {"distill/train.py": _keep(train), "hub/hub_lib.py": _keep(b"# hub\n")}
    lines = [
        _line(["run", "s1", "--", f"echo hi; {_order('run')}"], "run",
              vm_line=f"cd /content || exit 3; echo hi; {_order('run')}"),
        _line(["push", "s1", "t.txt", "x"], "push", contents={"t.txt": {".": _keep(b"tiny\n")}}),
        _line(["sync", "s1", "d", "/content/d", "--delete", "--exclude", "*.env"], "sync", target="/content/d",
              contents={"d": {"a.sh": _keep(b"#!/bin/sh\necho a\n"), "sub/b.bin": _keep(bytes(range(256)))}},
              contents_exec={"d": ["a.sh"]}),
        _line(["setup", "s1", "r.yaml"], "setup", vm={"setup_script": _keep(f"echo setting up\n{_order('setup')}\n"
                                                                             .encode())}),
        _line(["job", "start", "s1", "--cwd", "/content/x", "--", "cat t.txt; echo job >> ../order"], "job start",
              job="j1", vm_line="cat t.txt; echo job >> ../order"),
        _line(["distill", "s1", "train", "--", "--out", "o", "--minutes", "1"], "distill train", job="train-1",
              train_steps=52, vm={"scripts": shipped},
              vm_line="python3 -u /content/.schu-colab/distill/train.py --out o --minutes 1"),
        _line(["serve", "s1", "--port", str(port), "--", server], "serve", vm_line=server),
        _line(["job", "kill", "s1", "j1"], "job kill"),
    ]
    script = _save(tmp_path, lines)
    text = script.read_text(encoding="utf-8")
    assert "# recorded with --minutes 1; --steps 52 is what that run took" in text and "secrets" in text
    assert "job kill" not in text.split("# -- the runner")[0]
    root = tmp_path / "vm"
    (root / "x").mkdir(parents=True)  # the push goes into a folder that exists, as `push` puts it
    done = _execute(script, root)
    assert done.returncode == 0, done.stderr
    assert (root / "order").read_text(encoding="utf-8").split() == ["run", "setup", "job", "train"]
    assert (root / "x" / "t.txt").read_text(encoding="utf-8") == "tiny\n"
    assert (root / "d" / "sub" / "b.bin").read_bytes() == bytes(range(256))
    assert os.access(root / "d" / "a.sh", os.X_OK) and not os.access(root / "d" / "sub" / "b.bin", os.X_OK)
    assert (root / ".schu-colab" / "distill" / "train.py").read_bytes() == train
    assert "train ['--out', 'o', '--steps', '52']" in done.stdout and "nothing in /content/d" in done.stdout
    assert f"port {port} answers" in done.stdout and "warning: the run was recorded on L4" in done.stdout
    [run_dir] = (root / ".schu-colab" / "runs" / "s1-run1").iterdir()
    logs = sorted(path.name for path in run_dir.glob("*.log"))
    assert logs == ["01-run.log", "04-setup.log", "05-j1.log", "06-train-1.log", f"07-svc-{port}.log"]
    assert "setting up" in (run_dir / "04-setup.log").read_text(encoding="utf-8")


def test_the_first_failing_step_stops_the_run_and_from_and_a_pasted_copy_go_on(tmp_path: Path) -> None:
    lines = [_line(["run", "s1", "--", "true"], "run", vm_line=f"cd /content || exit 3; {_order(n)}")
             for n in ("one", "two", "three")]
    lines[1]["vm_line"] = "cd /content || exit 3; echo broken; exit 7"
    script = _save(tmp_path, lines)
    root = tmp_path / "vm"
    root.mkdir()
    failed = _execute(script, root)
    assert failed.returncode == 1 and "error: step 2 failed (exit 7); its output: " in failed.stderr
    log = Path(failed.stderr.split("its output: ")[1].strip())
    assert log.name == "02-run.log" and log.read_text(encoding="utf-8") == "broken\n"
    assert (root / "order").read_text(encoding="utf-8").split() == ["one"]
    assert _execute(script, root, "--from", "3").returncode == 0
    assert (root / "order").read_text(encoding="utf-8").split() == ["one", "three"]
    assert len(list((root / ".schu-colab" / "runs" / "s1-run1").iterdir())) == 2  # a folder per run, none refused
    assert "FROM must be 1 to 3" in _execute(script, root, "--from", "4").stderr
    pasted = script.read_text(encoding="utf-8").replace('\nCONTENT = "/content"', f"\nCONTENT = {str(root)!r}")
    pasted = pasted.replace("\nFROM = 1 ", "\nFROM = 3 ")
    cell = subprocess.run([sys.executable, "-c", pasted], capture_output=True, text=True, timeout=60, check=False)
    assert cell.returncode == 0, cell.stderr
    assert (root / "order").read_text(encoding="utf-8").split() == ["one", "three", "three"]


def test_files_the_log_did_not_keep_are_refused_or_checked_on_the_vm(tmp_path: Path) -> None:
    lines = [_line(["push", "s1", "big", "/content/big"], "push", target="/content/big",
                   contents={"big": {"small.txt": _keep(b"s")}}, contents_skipped={"big": 1},
                   contents_missing={"big": ["w.bin"]}),
             _line(["run", "s1", "--", "true"], "run", vm_line=f"cd /content || exit 3; {_order('after')}")]
    with pytest.raises(SchuColabError) as refused:
        pyexport.build("s1", _run(lines), retry="schu-colab log s1 --run 1 --save x.py")
    assert "log step 1 (push): 1 file(s) of big (larger than the log keeps) not in the log: w.bin" in refused.value.message
    assert refused.value.next_command.startswith("schu-colab log s1 --run 1 --save x.py --skip-missing-files")
    script = _save(tmp_path, lines, skip_missing=True)
    root = tmp_path / "vm"
    root.mkdir()
    stopped = _execute(script, root)
    assert stopped.returncode == 1 and f"put them in {root}/big (missing there: w.bin)" in stopped.stderr
    assert not (root / "big").exists() and not (root / "order").exists()
    (root / "big").mkdir()
    (root / "big" / "w.bin").write_bytes(b"provided")
    went_on = _execute(script, root)
    assert went_on.returncode == 0 and "WARNING: 1 file(s) of big" in went_on.stdout
    assert (root / "big" / "small.txt").read_text(encoding="utf-8") == "s"
    assert (root / "order").read_text(encoding="utf-8").split() == ["after"]
    note = _line(["sync", "s1", "d", "/content/d", "--exclude", "[[:digit:]]*"], "sync", contents={"d": {}},
                 contents_note="no contents kept")
    with pytest.raises(SchuColabError, match="exclude patterns are not followed exactly"):
        pyexport.build("s1", _run([note]))
    unknown = _execute(_save(tmp_path, [note], skip_missing=True), root)
    assert unknown.returncode == 1 and "(missing there: .)" in unknown.stderr and not (root / "d").exists()


@pytest.mark.parametrize("data", [b"plain\n", b"a'''b", b"ends with '", b"back\\slash \\n", b"crlf\r\n", b"\x00nul",
                                  "nel\x85   é 日本".encode(), b"tab\there", b'"""q"""', b"\\\n", b"\xff\xfe", b""])
def test_files_are_embedded_readably_and_exactly(data: bytes) -> None:
    literal = pyexport.file_literal(data)
    found = eval(literal, {"_text": lambda text: text.encode("utf-8"), "_binary": base64.b64decode})  # noqa: S307
    assert found == data
    assert literal.startswith("_binary(") == (b"\0" in data or data.startswith(b"\xff"))


def test_old_lines_are_rebuilt_and_steps_without_what_they_need_are_refused(tmp_path: Path) -> None:
    old = _line(["run", "s1", "--cwd", "/content/w", "--", "echo", "a b"], "run")
    text = pyexport.build("s1", _run([old]))[0]
    assert "# rebuilt from the argument list" in text and "'line': \"cd /content/w || exit 3; echo 'a b'\"" in text
    for line in (_line(["distill", "s1", "prune", "--", "--out", "o"], "distill prune", job="p1"),
                 _line(["setup", "s1", "r.yaml"], "setup")):
        with pytest.raises(SchuColabError, match="a .py file cannot carry it"):
            pyexport.build("s1", _run([line]))
    gone = _line(["push", "s1", "t.txt"], "push", contents={"t.txt": {".": "0" * 64}})
    with pytest.raises(SchuColabError, match="gone from"):
        pyexport.build("s1", _run([gone]))


def test_log_save_writes_a_private_python_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                               capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr("schu_colab.ssh.Session.run", lambda self, command, **kwargs: Result(0, "", "", 0.1))
    assert cli.main(["run", "s1", "--", "echo", "hi"]) == 0
    target = tmp_path / "experiment.py"
    capsys.readouterr()
    assert cli.main(["log", "s1", "--save", str(target), "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["format"] == "py" and result["bytes"] == target.stat().st_size and "secrets" in result["notice"]
    assert target.stat().st_mode & 0o777 == 0o600
    assert "'line': 'cd /content || exit 3; echo hi'" in target.read_text(encoding="utf-8")
    assert cli.main(["log", "s1", "--save", str(tmp_path / "x.yaml"), "--skip-missing-files"]) == 2
    assert "--skip-missing-files is for a .py file" in capsys.readouterr().err
    assert cli.main(["log", "s1", "--save", str(tmp_path / "x.txt")]) == 2
    assert ".yaml, .yml, .sh, .py" in capsys.readouterr().err
