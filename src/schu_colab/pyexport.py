"""``schu-colab log NAME --save FILE.py``: a logged run as one Python script that runs its steps inside a Colab VM,
with no schu-colab, no SSH and no local computer.

The script uses the standard library only. At the top: ``FROM`` and ``CONTENT`` (the settings for a notebook cell),
the recorded machine and ``STEPS``, one entry per step with the command it was; then the runner
(``data/export/runner.py``); at the bottom the embedded files (UTF-8 text as triple-quoted strings, anything else as
base64) by SHA-256. Each step becomes the VM-side form it took:

- ``run``: its remote line (``cd DIR || exit 3; COMMAND``, :func:`schu_colab.ssh.remote_command`) under ``bash -c``
  from the home folder (as over SSH), stopped after its ``--timeout`` (default :data:`schu_colab.ssh.RUN_SECONDS`);
- ``job start``, ``distill``, ``benchmark``: the job's command line, run to its end in the job's folder (``--cwd`` or
  ``/content``) as the job runner runs it (``bash CMDFILE``); ``distill``/``benchmark`` first write the shipped
  scripts they used under ``/content/.schu-colab/``; a ``train --minutes M`` with a known step count runs
  ``--steps N``;
- ``setup``: the compiled setup script (it skips what its markers say is done);
- ``serve``: the server started in the background; the step ends when its port answers (it goes on running); a
  ``job kill`` of that server's name stops the process group the script started;
- ``push``/``sync``: the kept contents written to the path they went to (``sync --delete`` deletes nothing).

Lines logged before the VM command line was recorded get it rebuilt from their argument list by the same functions
the commands use (noted in the script). A step whose files were not all kept (too large, or a ``sync`` whose exclude
patterns are not followed exactly) is refused, or with ``skip_missing`` becomes a check that stops the run unless the
files are already on the VM.
"""

from __future__ import annotations

import ast
import base64
import posixpath
import pprint
import shlex
import textwrap
from pathlib import Path
from typing import Any

from schu_colab import benchmark, cli, distill, files, jobs, replayfile, scripts, services, steplog
from schu_colab.errors import SchuColabError
from schu_colab.ssh import DEFAULT_CWD, RUN_SECONDS, remote_command

#: The runner put into every script, split at its entry point.
RUNNER = scripts.data_folder("export") / "runner.py"
ENTRY = "# -- the entry point\n"
#: What a script cannot carry (its header says so).
CANNOT_CARRY = ("files too large for the log", "port forwards and anything reached from the local computer",
                "parallel jobs (they run one after another)", "the machine choice",
                "the Colab image and its packages")
#: The length of a base64 line.
BASE64_LINE = 100
#: Above this size, ``--save`` notes that the file is better copied to the VM than pasted into a cell.
LARGE_SCRIPT = 4 * 1024 * 1024


def text_literal(text: str) -> str | None:
    """A triple-quoted Python literal that reads back as ``text``, or None when there is none here."""
    body = text.replace("\\", "\\\\")
    body = "".join(f"\\x{ord(char):02x}" if (ord(char) < 32 and char not in "\n\t") or ord(char) == 127
                   else f"\\u{ord(char):04x}" if char in "\x85\u2028\u2029" else char for char in body)
    body = body.replace("'''", "\\'\\'\\'")
    if body.endswith("'"):
        body = body[:-1] + "\\'"
    literal = "'''\\\n" + body + "'''"
    try:
        return literal if ast.literal_eval(literal) == text else None
    except (SyntaxError, ValueError):
        return None


def file_literal(data: bytes) -> str:
    """``_text('''...''')`` for UTF-8 text without NUL bytes, else ``_binary('''BASE64''')``."""
    if b"\0" not in data:
        try:
            literal = text_literal(data.decode("utf-8"))
        except UnicodeDecodeError:
            literal = None
        if literal is not None:
            return f"_text({literal})"
    encoded = base64.b64encode(data).decode("ascii")
    lines = [encoded[index:index + BASE64_LINE] for index in range(0, len(encoded), BASE64_LINE)]
    return "_binary('''\n" + "\n".join(lines) + "\n''')"


def _words(passed: list[str]) -> str | list[str]:
    """The command words after ``--`` as the commands take them: one word is a shell line."""
    return passed[0] if len(passed) == 1 else passed


class _Export:
    """The steps of one script being built, the files they embed and what was found on the way."""

    def __init__(self, name: str, skip_missing: bool) -> None:
        self.name = name
        self.skip_missing = skip_missing
        self.shas: list[str] = []
        self.script_sets: list[dict[str, str]] = []
        self.notes: list[str] = []
        self.refused: list[str] = []
        self.servers: set[str] = set()
        self.parser = cli.build_parser()

    def embed(self, sha: str) -> str:
        if sha not in self.shas:
            self.shas.append(sha)
        return sha

    def scripts_of(self, line: dict[str, Any], what: str) -> int:
        kept = (line.get("vm") or {}).get("scripts")
        if not kept:
            raise SchuColabError(f"{what} has no shipped scripts in the log (it was logged before they were kept), "
                                 "so a .py file cannot carry it", f"schu-colab log {self.name} --save FILE.yaml")
        found = dict(sorted(kept.items()))
        if found not in self.script_sets:
            self.script_sets.append(found)
        for sha in found.values():
            self.embed(sha)
        return self.script_sets.index(found)

    def vm_line(self, line: dict[str, Any], rebuilt: str, comments: list[str]) -> str:
        if line.get("vm_line"):
            return str(line["vm_line"])
        comments.append("rebuilt from the argument list (this log line has no VM command line)")
        return rebuilt

    def files_step(self, line: dict[str, Any], args: Any, what: str, comments: list[str]) -> dict[str, Any]:
        word = args.local if args.command == "push" else args.local_dir
        kept = (line.get("contents") or {}).get(word)
        skipped = (line.get("contents_skipped") or {}).get(word, 0)
        missing_names = (line.get("contents_missing") or {}).get(word)
        executable = set((line.get("contents_exec") or {}).get(word, []))
        digest = str((line.get("files") or {}).get(word) or "")
        single = digest.startswith("sha256:") or "." in (kept or {}) or (missing_names or []) == ["."]
        step: dict[str, Any] = {"kind": "files"}
        if line.get("target"):
            step["dest"] = line["target"]
        elif args.command == "sync":
            step["dest"] = files.remote_path(args.remote_dir).rstrip("/") or "/"
        else:
            source_name = (Path(line.get("cwd") or "/") / Path(word).expanduser()).name
            dest = files.remote_path(args.remote or source_name)
            if not single:
                dest = dest.rstrip("/") or "/"
            elif dest.endswith("/"):
                dest = posixpath.join(dest, source_name)
            else:
                step["into_folder"] = source_name
            step["dest"] = dest
        if not single:
            step["folder"] = True
        step["files"] = [[rel, self.embed(sha), rel in executable] for rel, sha in sorted((kept or {}).items())]
        if args.command == "sync" and args.delete:
            step["note"] = f"--delete: this script deletes nothing in {step['dest']}"
        if line.get("contents_note") or kept is None or skipped:
            if line.get("contents_note"):
                reason, paths = f"the files of {word} (its exclude patterns are not followed exactly) are", None
            elif kept is None:
                reason, paths = f"the files of {word} (the log kept none) are", None
            else:
                reason = f"{skipped} file(s) of {word} (larger than the log keeps) are"
                paths = missing_names if missing_names is not None and len(missing_names) == skipped else None
            if single:
                paths = ["."]  # the destination is the file itself
            if not self.skip_missing:
                shown = f": {', '.join(missing_names[:3])}" if missing_names and missing_names != ["."] else ""
                self.refused.append(f"{what}: {reason.removesuffix(' are')} not in the log{shown}")
            step["missing"] = {"what": reason, "paths": paths}
            comments.append(f"{reason} not in this script: the step stops the run unless they are on the VM")
            self.notes.append(f"{what}: {reason} not in the file; the script stops there unless they are on the VM")
        return step

    def step(self, line: dict[str, Any]) -> tuple[dict[str, Any], list[str]] | None:
        """The script's entry for the merged log ``line`` and its comment lines; None for a ``job kill`` of anything
        but a server an earlier step of the script starts."""
        number = line["log_step"]
        what = f"log step {number} ({line['command']})"
        saved = replayfile.step_of(line)
        args = cli.parse(replayfile.apply(saved, self.name, number), self.parser)[1]
        comments: list[str] = []
        command = line["command"]
        if command == "job kill":
            if args.id not in self.servers:
                return None
            step = {"kind": "kill", "label": args.id}
        elif command == "run":
            step = {"kind": "run", "line": self.vm_line(line, remote_command(_words(args.passed), args.cwd), comments),
                    "timeout": args.timeout or RUN_SECONDS}
        elif command == "job start":
            step = {"kind": "job", "label": line.get("job") or args.id or "job", "cwd": args.cwd or DEFAULT_CWD,
                    "line": self.vm_line(line, jobs.command_line(_words(args.passed)), comments)}
        elif command == "serve":
            step = {"kind": "serve", "label": services.service_name(args.port, args.svc), "cwd": args.cwd or DEFAULT_CWD,
                    "line": self.vm_line(line, jobs.command_line(_words(args.passed)), comments), "port": args.port,
                    "wait": args.wait if args.wait is not None else services.WAIT_SECONDS}
            self.servers.add(step["label"])
            if args.forward or args.bind:
                comments.append("its forward to the local computer is not carried")
        elif command == "setup":
            script = (line.get("vm") or {}).get("setup_script")
            if not script:
                raise SchuColabError(f"{what} has no compiled setup script in the log, so a .py file cannot carry it",
                                     f"schu-colab log {self.name} --save FILE.yaml")
            step = {"kind": "setup", "label": "setup", "cwd": DEFAULT_CWD, "script": self.embed(script)}
        elif command in ("push", "sync"):
            step = self.files_step(line, args, what, comments)
        else:  # distill SCRIPT, benchmark
            folder = benchmark.FOLDER if args.command == "benchmark" else distill.folder_of(args.script)
            script = benchmark.SCRIPT if args.command == "benchmark" else args.script
            rebuilt = shlex.join(scripts.command(folder, script, args.passed))
            for item in saved.replay_with:
                comments.append(f"recorded with {shlex.join(item['replace'])}; {shlex.join(item['with'])} is what "
                                "that run took")
            step = {"kind": "job", "label": line.get("job") or script, "cwd": DEFAULT_CWD,
                    "line": rebuilt if saved.replay_with else self.vm_line(line, rebuilt, comments),
                    "scripts": self.scripts_of(line, what)}
        return {"was": "schu-colab " + shlex.join(line["argv"]), **step}, comments


def _literal(value: Any, indent: int) -> str:
    text = pprint.pformat(value, width=120 - indent, sort_dicts=False)
    return text.replace("\n", "\n" + " " * indent)


def _comment(text: str) -> str:
    return text.replace("\r", "\\r").replace("\n", "\\n")


def build(name: str, run: steplog.LogRun, retry: str, failed: bool = False, skip_missing: bool = False,
          numbers: set[int] | None = None) -> tuple[str, list[str], list[str], int, int]:
    """The script of ``run`` of session ``name`` (only the log steps ``numbers`` when given), what was left out,
    notes, the number of steps and of ``--minutes`` substitutions; ``retry``: the ``log`` command that wrote it,
    suggested with ``--skip-missing-files`` when a step's files are not all in the log. A ``job kill`` is kept only
    when it stops a server the script starts."""
    lines, left_out, notes = replayfile.select(run, failed, kills=True, numbers=numbers)
    export = _Export(name, skip_missing)
    entries, chosen = [], []
    for line in lines:
        entry = export.step(line)
        if entry is None:
            left_out.append(f"log step {line['log_step']} (job kill): it does not stop a server this file starts")
        else:
            entries.append(entry)
            chosen.append(line)
    if not chosen:
        raise SchuColabError(f"run {run.number} of {name} has no step to save", f"schu-colab log {name} --run {run.number}")
    if export.refused:
        raise SchuColabError("a .py file cannot carry files the log did not keep (copy them to the VM yourself, or "
                             "write the file with a check in their place): " + "; ".join(export.refused),
                             f"{retry} --skip-missing-files")
    blobs = steplog.blobs_dir()
    gone = [sha for sha in export.shas if not (blobs / sha).is_file()]
    if gone:
        raise SchuColabError(f"{len(gone)} kept file(s) are gone from {blobs} (first: {gone[0]})",
                             f"schu-colab log {name} --run {run.number} --save FILE.yaml")
    source = replayfile.source_of(chosen[-1])
    built_with = f"{source.get('version')} {source.get('commit') or ''}".strip() + (" (dirty)" if source.get("dirty") else "")
    title = f"{name}-run{run.number}"
    recorded = {"session": name, "run": run.key, "machine": replayfile.machine_text(run.machine) if run.machine else None,
                "schu_colab": built_with}
    runner = RUNNER.read_text(encoding="utf-8")
    body, entry = runner.split(ENTRY)
    head = (f"Experiment recorded by schu-colab on session {name}, run {run.number} ({run.key}), "
            f"{replayfile.machine_text(run.machine)}, schu-colab {built_with}"
            + ("" if numbers is None else f"; only log steps {', '.join(str(line['log_step']) for line in chosen)}")
            + ". Run it inside a Colab VM, without "
            "schu-colab: `python FILE [--from N] [--content DIR]`, or paste it into a notebook cell (set FROM and "
            "CONTENT below). It runs the steps below in order: push/sync steps write the embedded files, every job "
            "except a serve server runs to its end before the next step, and the first failing step stops the run, "
            f"naming its output file. Each step's output is shown and kept in /content/.schu-colab/runs/{title}/TIME/. "
            "CONTENT moves paths under /content only; embedded file contents are not changed. Of a file's mode only "
            f"the execute bit is carried. It does not carry: {', '.join(CANNOT_CARRY)}.")
    out = [*(f"# {text}" for text in textwrap.wrap(head, 114, break_on_hyphens=False, break_long_words=False)),
           f"# {replayfile.SECRETS_NOTICE[0].upper()}{replayfile.SECRETS_NOTICE[1:]}.",
           "# This file is code: it runs every command in it. Run only files you trust.",
           "",
           "FROM = 1  # the step to start at (1 = the first); `--from N` when run as a file",
           'CONTENT = "/content"  # another folder moves every /content path of the steps there; `--content DIR`',
           f"TITLE = {title!r}",
           f"RECORDED = {_literal(recorded, 11)}",
           "",
           "STEPS = ["]
    for number, (entry_step, comments) in enumerate(entries, 1):
        out.append(f"    # step {number} (log step {chosen[number - 1]['log_step']})")
        out += [f"    # {_comment(text)}" for text in comments]
        out.append(f"    {_literal(entry_step, 4)},")
    out += ["]", "", body.rstrip("\n"), "", "", "# -- the files the steps write, by SHA-256",
            f"SCRIPT_SETS = {_literal(export.script_sets, 14)}", "FILES = {}"]
    for sha in export.shas:
        out.append(f"FILES[{sha!r}] = {file_literal((blobs / sha).read_bytes())}")
    out += ["", "", ENTRY + entry.lstrip("\n")]
    substituted = sum(1 for line in chosen if replayfile.step_of(line).replay_with)
    return "\n".join(out), left_out, notes + export.notes, len(entries), substituted
