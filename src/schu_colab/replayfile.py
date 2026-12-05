"""Saved runs: the replay file (YAML, the one form ``schu-colab replay`` reads) and the shell file.

The YAML file::

    schu_colab_replay: 1                      # the format number
    session: NAME                             # where it was recorded (information only)
    run: TIME                                 # the run's key in the command log
    machine: {hardware: L4, shape: Standard}  # null when unknown
    schu_colab: {version: ..., commit: ..., dirty: false}
    steps:
    - command: [run, '{name}', --, echo, hi]  # the argument list; the word {name} is the session
      files: {recipe.yaml: 'sha256:...'}      # local files the step reads, by the word given (optional)
      replay_with:                            # substitutions in the words after `--` (optional)
      - {replace: [--minutes, '1'], with: [--steps, '342']}

A saved command leaves out ``--json`` and ``--route`` (how a step reached the VM, not what it did): a replay
chooses the route of its own (``replay --route``), and the shell file's steps take ``$SCHU_COLAB_ROUTE``, else
``auto``. A word of the recorded command that is literally ``{name}`` (or ``{{name}}`` ...) is saved with one more pair of
braces, and a replay takes one pair off, so only the session name's slot becomes the session. The shell file runs
the same commands with ``bash FILE NAME``, without the checks of ``replay``.
"""

from __future__ import annotations

import argparse
import re
import shlex
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from schu_colab.errors import SchuColabError
from schu_colab.steplog import PLACEHOLDER, LogRun, minutes_words, out_of, state

#: The format number of the YAML file and its key.
FORMAT = 1
FORMAT_KEY = "schu_colab_replay"
#: The accepted file endings and their formats (``.py``: :mod:`schu_colab.pyexport`).
SUFFIXES = {".yaml": "yaml", ".yml": "yaml", ".sh": "sh", ".py": "py"}
#: The keys a step may have.
STEP_KEYS = ("command", "files", "replay_with", "schu_colab")
#: Said whenever a file is saved.
SECRETS_NOTICE = "command lines may contain secrets (tokens, passwords, private paths): check the file before sharing it"
#: A replay file is code.
TRUST_NOTICE = ("a replay runs every command in the file and push/sync read local files: replay only files you trust; "
                "--dry-run lists what would run")
_BRACED = re.compile(r"(\{+)name(\}+)")
#: The session name while the shell file is written (it becomes "$name").
_SHELL_NAME = "\0session\0"


def machine_text(machine: dict[str, str] | None) -> str:
    """``L4 Standard``, or ``machine unknown``."""
    if not machine or not machine.get("hardware"):
        return "machine unknown"
    return f"{machine['hardware']} {machine.get('shape') or ''}".strip()


def new_command(name: str, machine: dict[str, str] | None) -> str:
    """The ``schu-colab new`` line for the recorded machine."""
    if not machine or not machine.get("hardware"):
        return f"schu-colab new {name} --gpu L4|G4|T4|A100|H100|CPU   (the file records no machine)"
    line = f"schu-colab new {name} --gpu {machine['hardware'].upper()}"
    return line + " --high-mem" if machine.get("shape") == "High-RAM" else line


@dataclass
class Step:
    """One saved step: its argument list (with :data:`PLACEHOLDER`), the local files it reads (word to digest), its
    substitutions (``{replace: [...], with: [...]}`` in the words after ``--``) and the schu-colab source that ran it
    when it differs from the file's."""

    command: list[str]
    files: dict[str, str | None] = field(default_factory=dict)
    replay_with: list[dict[str, list[str]]] = field(default_factory=list)
    schu_colab: dict[str, Any] | None = None

    def as_dict(self) -> dict[str, Any]:
        document: dict[str, Any] = {"command": self.command}
        if self.files:
            document["files"] = self.files
        if self.replay_with:
            document["replay_with"] = self.replay_with
        if self.schu_colab:
            document["schu_colab"] = self.schu_colab
        return document


@dataclass
class ReplayFile:
    """A saved run: the recorded session name, run key, machine, schu-colab source and steps."""

    session: str
    run: str
    machine: dict[str, str] | None
    schu_colab: dict[str, Any]
    steps: list[Step]

    def as_dict(self) -> dict[str, Any]:
        return {FORMAT_KEY: FORMAT, "session": self.session, "run": self.run, "machine": self.machine,
                "schu_colab": self.schu_colab, "steps": [step.as_dict() for step in self.steps]}


def format_of(path: str | Path) -> str:
    """``yaml``, ``sh`` or ``py`` from the file ending; any other ending raises :class:`SchuColabError`."""
    suffix = Path(path).suffix.lower()
    if suffix not in SUFFIXES:
        raise SchuColabError(f"cannot save as {suffix or 'a file without an ending'!r}: use "
                             f"{', '.join(SUFFIXES)}", f"schu-colab log NAME --save {Path(path).stem or 'run'}.yaml")
    return SUFFIXES[suffix]


def source_of(line: dict[str, Any]) -> dict[str, Any]:
    """The schu-colab ``version``, ``commit`` and ``dirty`` flag a log line records."""
    return {key: line.get(key) for key in ("version", "commit", "dirty")}


def _braced(word: str) -> bool:
    match = _BRACED.fullmatch(word)
    return match is not None and len(match.group(1)) == len(match.group(2))


def without_route(argv: list[str]) -> list[str]:
    """``argv`` without its ``--route ROUTE`` (or ``--route=ROUTE``) before ``--``."""
    end = argv.index("--") if "--" in argv else len(argv)
    kept, index = [], 0
    while index < end:
        if argv[index] == "--route":
            index += 2
            continue
        if not argv[index].startswith("--route="):
            kept.append(argv[index])
        index += 1
    return kept + argv[end:]


def saved_command(line: dict[str, Any]) -> list[str]:
    """A logged argument list with the session name as :data:`PLACEHOLDER` (other ``{name}`` words get one more pair
    of braces), and ``--json`` (output only) and ``--route`` (:func:`without_route`) left out."""
    argv = ["{" + word + "}" if _braced(word) else word for word in line["argv"]]
    if isinstance(line.get("name_at"), int) and 0 <= line["name_at"] < len(argv):
        argv[line["name_at"]] = PLACEHOLDER
    end = argv.index("--") if "--" in argv else len(argv)
    return without_route([word for word in argv[:end] if word != "--json"] + argv[end:])


def select(run: LogRun, failed: bool = False, kills: bool = False, numbers: set[int] | None = None
           ) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    """The merged lines of ``run`` a saved file keeps, what was left out and notes, numbered as ``log NAME`` numbers
    the steps: only the step ``numbers`` when given (the others are not listed as left out); failed steps (a detached
    job that ended with another exit code too) and steps interrupted before they started a job are left out unless
    ``failed``; ``job kill`` unless ``kills`` (a replay waits for every job). A step interrupted after it started its
    job is kept, and so is a ``train --resume`` whose earlier run was left out or not chosen (noted)."""
    left_out, notes, chosen = [], [], []
    dropped_outs: dict[str, int] = {}
    for number, line in enumerate(run.steps, 1):
        what = f"log step {number} ({line.get('command')})"
        found = state(line)
        if numbers is not None and number not in numbers:
            pass  # not listed as left out, but a chosen `train --resume` of its --out names it
        elif line.get("command") == "job kill" and not kills:
            left_out.append(f"{what}: a replay waits for every job to end")
        elif found == "failed" and not failed:
            exit_text = f", job exit {line['job_exit']}" if line.get("job_exit") is not None else ""
            left_out.append(f"{what}: it failed{exit_text}")
        elif found == "interrupted" and not line.get("job") and not failed:
            left_out.append(f"{what}: interrupted before it started a job")
        else:
            if found == "interrupted":
                notes.append(f"{what} was interrupted after it started job {line['job']}; it is kept")
            if line.get("command") == "distill train" and "--resume" in line["argv"]:
                earlier = dropped_outs.get(out_of(line["argv"]) or "")
                if earlier:
                    notes.append(f"{what} resumes the checkpoints of log step {earlier}, which is left out")
            chosen.append({**line, "log_step": number})
            continue
        if line.get("command") == "distill train":
            dropped_outs[out_of(line["argv"]) or ""] = number
    return chosen, left_out, notes


def nothing_to_save(name: str, run: LogRun, left_out: list[str], numbers: set[int] | None, command: str,
                    failed: bool) -> SchuColabError:
    """The error for a save that kept no step; under a selection it gives the reasons, and ``command`` (the ``log``
    command that tried) with ``--failed`` as next when that keeps a step."""
    shown = f"schu-colab log {name} --run {run.number}"
    if numbers is None:
        return SchuColabError(f"run {run.number} of {name} has no step to save", shown)
    helps = not failed and any(": it failed" in item or ": interrupted before" in item for item in left_out)
    return SchuColabError(f"the chosen log steps of run {run.number} of {name} were all left out: "
                          + "; ".join(left_out), f"{command} --failed" if helps else shown)


def step_of(line: dict[str, Any]) -> Step:
    """The saved step of a merged log line: its argument list, files and the ``--minutes`` to ``--steps``
    substitution of a time-budgeted ``distill train`` whose step count is known."""
    step = Step(saved_command(line), dict(line.get("files") or {}))
    words = minutes_words(line["argv"])
    if line.get("train_steps") is not None and words:
        step.replay_with.append({"replace": words, "with": ["--steps", str(line["train_steps"])]})
    return step


def from_run(name: str, run: LogRun, failed: bool = False, numbers: set[int] | None = None
             ) -> tuple[ReplayFile, list[str], list[str]]:
    """The replay file of ``run`` (only the log steps ``numbers`` when given), what was left out and notes
    (:func:`select`)."""
    chosen, left_out, notes = select(run, failed, numbers=numbers)
    top = source_of(chosen[-1]) if chosen else source_of(run.lines[-1]) if run.lines else {}
    steps = []
    for line in chosen:
        step = step_of(line)
        if source_of(line) != top:
            step.schu_colab = source_of(line)
        steps.append(step)
    return ReplayFile(name, run.key, run.machine, top, steps), left_out, notes


def dump_yaml(document: ReplayFile) -> str:
    """The YAML text of ``document``, with a comment header; written with non-ASCII characters escaped when the
    plain form would not read back the same (such as U+0085)."""
    head = (f"# schu-colab replay file: `schu-colab replay FILE NAME` runs these steps on the session NAME.\n"
            f"# The word {PLACEHOLDER} is NAME; a literal {{{PLACEHOLDER}}} stands for {PLACEHOLDER}.\n"
            f"# {SECRETS_NOTICE[0].upper()}{SECRETS_NOTICE[1:]}.\n# {TRUST_NOTICE[0].upper()}{TRUST_NOTICE[1:]}.\n")
    data = document.as_dict()
    text = yaml.safe_dump(data, sort_keys=False, allow_unicode=True, default_flow_style=None, width=1 << 20)
    if yaml.safe_load(text) != data:
        text = yaml.safe_dump(data, sort_keys=False, allow_unicode=False, default_flow_style=None, width=1 << 20)
    return head + text


def _bad(path: Path, message: str) -> SchuColabError:
    return SchuColabError(f"{path}: {message}", "schu-colab replay --help")


def _strings(path: Path, value: Any, what: str) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(word, str) for word in value):
        raise _bad(path, f"{what} must be a list of strings")
    return value


def _machine(path: Path, value: Any) -> dict[str, str] | None:
    if value is None:
        return None
    if not isinstance(value, dict) or not all(isinstance(item, str) for item in value.values()):
        raise _bad(path, "machine must be {hardware: ..., shape: ...} or null")
    return value


def load(path: str | Path) -> ReplayFile:
    """Read a replay file; a missing, unreadable or malformed one raises :class:`SchuColabError`."""
    path = Path(path)
    try:
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as error:
        raise SchuColabError(f"cannot read {path}: {error.strerror or error}", "schu-colab log") from None
    except yaml.YAMLError as error:
        raise SchuColabError(f"{path} is not valid YAML: {error}", "schu-colab replay --help") from None
    if not isinstance(document, dict) or document.get(FORMAT_KEY) != FORMAT:
        raise SchuColabError(f"{path} is not a schu-colab replay file ({FORMAT_KEY}: {FORMAT} missing)",
                             "schu-colab log NAME --save FILE.yaml")
    raw_steps = document.get("steps")
    if not isinstance(raw_steps, list) or not raw_steps:
        raise _bad(path, "it has no steps")
    source = document.get("schu_colab") or {}
    if not isinstance(source, dict):
        raise _bad(path, "schu_colab must be a mapping")
    steps = []
    for number, raw in enumerate(raw_steps, 1):
        if not isinstance(raw, dict) or "command" not in raw:
            raise _bad(path, f"step {number} has no command")
        unknown = sorted(set(map(str, raw)) - set(STEP_KEYS))
        if unknown:
            raise _bad(path, f"step {number} has unknown keys {', '.join(unknown)} (known: {', '.join(STEP_KEYS)})")
        files = raw.get("files") or {}
        if not isinstance(files, dict) or not all(isinstance(value, str) or value is None for value in files.values()):
            raise _bad(path, f"step {number}: files must map paths to digests")
        replay_with = raw.get("replay_with") or []
        if not isinstance(replay_with, list) or not all(isinstance(item, dict) for item in replay_with):
            raise _bad(path, f"step {number}: replay_with must be a list of {{replace, with}}")
        substitutions = [{"replace": _strings(path, item.get("replace"), f"step {number}: replay_with replace"),
                          "with": _strings(path, item.get("with"), f"step {number}: replay_with with")}
                         for item in replay_with]
        steps.append(Step(_strings(path, raw["command"], f"step {number}: command"),
                          {str(key): value for key, value in files.items()}, substitutions))
    return ReplayFile(str(document.get("session") or ""), str(document.get("run") or ""),
                      _machine(path, document.get("machine")), source, steps)


def apply(step: Step, name: str, number: int) -> list[str]:
    """The step's argument list for the session ``name``, its substitutions made; one that does not match its
    command raises :class:`SchuColabError`."""
    argv = [name if word == PLACEHOLDER else word[1:-1] if _braced(word) else word for word in step.command]
    end = argv.index("--") + 1 if "--" in argv else len(argv)
    for item in step.replay_with:
        old, new = item["replace"], item["with"]
        at = next((index for index in range(end, len(argv) - len(old) + 1) if argv[index:index + len(old)] == old),
                  None)
        if at is None or not old:
            raise SchuColabError(f"step {number}: replay_with {shlex.join(old)!r} is not in its command",
                                 "schu-colab replay --help")
        argv[at:at + len(old)] = new
    return argv


def with_wait(args: argparse.Namespace, argv: list[str]) -> list[str]:
    """``argv`` with ``--wait`` added to a ``distill`` or ``benchmark`` that starts a job without it."""
    if args.command not in ("distill", "benchmark") or args.wait:
        return argv
    end = argv.index("--") if "--" in argv else len(argv)
    return [*argv[:end], "--wait", *argv[end:]]


def dump_shell(document: ReplayFile) -> str:
    """The shell file of ``document``: ``bash FILE NAME`` runs its steps in order, waiting for each job."""
    from schu_colab import cli
    parser = cli.build_parser()
    source = f"{document.schu_colab.get('version')} {document.schu_colab.get('commit') or ''}".strip()
    lines = ["#!/usr/bin/env bash",
             f"# schu-colab steps recorded on {document.session} (run {document.run}, "
             f"{machine_text(document.machine)}), schu-colab {source}",
             f"# Usage: bash FILE NAME   (the session NAME must exist: {new_command('NAME', document.machine)})",
             f"# {SECRETS_NOTICE[0].upper()}{SECRETS_NOTICE[1:]}. No checks: `schu-colab replay` checks files and hardware.",
             "# Each step reaches NAME as schu-colab does by default (SCHU_COLAB_ROUTE, else auto: SSH, and colab exec "
             "when Colab refuses SSH with HTTP 403); serve, distill and benchmark need SSH.",
             "set -euo pipefail",
             'name=${1:?usage: bash FILE NAME}', ""]
    for number, step in enumerate(document.steps, 1):
        argv = apply(step, _SHELL_NAME, number)
        args = cli.parse(argv, parser)[1]
        argv = with_wait(args, argv)
        for item in step.replay_with:
            lines.append(f"# recorded with {shlex.join(item['replace'])}; {shlex.join(item['with'])} is what that run took")
        words = " ".join('"$name"' if word == _SHELL_NAME else shlex.quote(word) for word in argv)
        if args.command == "job" and args.job_command == "start":
            lines.append(f"id=$(schu-colab {words})")
            lines.append('schu-colab job wait "$name" "$id"')
        else:
            lines.append(f"schu-colab {words}")
    return "\n".join(lines) + "\n"
