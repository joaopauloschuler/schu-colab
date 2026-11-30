"""Saved runs: the replay file (YAML, the one form ``schu-colab replay`` reads) and the shell file.

The YAML file::

    schu_colab_replay: 1                      # the format number
    session: NAME                             # where it was recorded (information only)
    run: TIME                                 # the run's key in the command log
    machine: {hardware: L4, shape: Standard}  # null when unknown
    schu_colab: {version: ..., commit: ..., dirty: false}
    steps:
    - command: [run, '{name}', --, echo, hi]  # the argument list; every word that is exactly {name} is the session
      files: {recipe.yaml: 'sha256:...'}      # local files the step reads, by the word given (optional)
      replay_with:                            # substitutions in the words after `--` (optional)
      - {replace: [--minutes, '1'], with: [--steps, '342']}

The shell file runs the same commands with ``bash FILE NAME``, without the checks of ``replay``.
"""

from __future__ import annotations

import argparse
import shlex
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from schu_colab.errors import SchuColabError
from schu_colab.steplog import PLACEHOLDER, LogRun, minutes_words

#: The format number of the YAML file and its key.
FORMAT = 1
FORMAT_KEY = "schu_colab_replay"
#: The accepted file endings and their formats (``.py`` is reserved for a later format).
SUFFIXES = {".yaml": "yaml", ".yml": "yaml", ".sh": "sh"}
#: Said whenever a file is saved.
SECRETS_NOTICE = "command lines may contain secrets (tokens, passwords, private paths): check the file before sharing it"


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
    """``yaml`` or ``sh`` from the file ending; any other ending raises :class:`SchuColabError`."""
    suffix = Path(path).suffix.lower()
    if suffix not in SUFFIXES:
        raise SchuColabError(f"cannot save as {suffix or 'a file without an ending'!r}: use "
                             f"{', '.join(SUFFIXES)}", f"schu-colab log NAME --save {Path(path).stem or 'run'}.yaml")
    return SUFFIXES[suffix]


def _source(line: dict[str, Any]) -> dict[str, Any]:
    return {key: line.get(key) for key in ("version", "commit", "dirty")}


def saved_command(line: dict[str, Any]) -> list[str]:
    """A logged argument list with the session name as :data:`PLACEHOLDER` and ``--json`` (output only) left out."""
    argv = list(line["argv"])
    if isinstance(line.get("name_at"), int) and 0 <= line["name_at"] < len(argv):
        argv[line["name_at"]] = PLACEHOLDER
    end = argv.index("--") if "--" in argv else len(argv)
    return [word for word in argv[:end] if word != "--json"] + argv[end:]


def from_run(name: str, run: LogRun, failed: bool = False) -> tuple[ReplayFile, list[str]]:
    """The replay file of ``run`` and what was left out (failed steps unless ``failed``; ``job kill``, since a
    replay waits for every job)."""
    left_out, steps = [], []
    chosen = []
    for number, line in enumerate(run.steps, 1):
        if line.get("command") == "job kill":
            left_out.append(f"step {number} ({line['command']}): a replay waits for every job to end")
        elif not line.get("ok") and not failed:
            left_out.append(f"step {number} ({line.get('command')}): it failed")
        else:
            chosen.append(line)
    top = _source(chosen[-1]) if chosen else _source(run.lines[-1]) if run.lines else {}
    for line in chosen:
        step = Step(saved_command(line), dict(line.get("files") or {}))
        words = minutes_words(line["argv"])
        if line.get("train_steps") is not None and words:
            step.replay_with.append({"replace": words, "with": ["--steps", str(line["train_steps"])]})
        if _source(line) != top:
            step.schu_colab = _source(line)
        steps.append(step)
    return ReplayFile(name, run.key, run.machine, top, steps), left_out


def dump_yaml(document: ReplayFile) -> str:
    """The YAML text of ``document``, with a comment header."""
    head = (f"# schu-colab replay file: `schu-colab replay FILE NAME` runs these steps on the session NAME.\n"
            f"# Every word that is exactly {PLACEHOLDER} becomes NAME. {SECRETS_NOTICE[0].upper()}{SECRETS_NOTICE[1:]}.\n")
    return head + yaml.safe_dump(document.as_dict(), sort_keys=False, allow_unicode=True, default_flow_style=None,
                                 width=1 << 20)


def _strings(value: Any, what: str) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(word, str) for word in value):
        raise SchuColabError(f"{what} must be a list of strings", "schu-colab replay --help")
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
        raise SchuColabError(f"{path} has no steps", "schu-colab replay --help")
    steps = []
    for number, raw in enumerate(raw_steps, 1):
        if not isinstance(raw, dict) or "command" not in raw:
            raise SchuColabError(f"step {number} of {path} has no command", "schu-colab replay --help")
        files = raw.get("files") or {}
        if not isinstance(files, dict):
            raise SchuColabError(f"step {number}: files must map paths to digests", "schu-colab replay --help")
        replay_with = raw.get("replay_with") or []
        if not isinstance(replay_with, list) or not all(isinstance(item, dict) for item in replay_with):
            raise SchuColabError(f"step {number}: replay_with must be a list of {{replace, with}}",
                                 "schu-colab replay --help")
        substitutions = [{"replace": _strings(item.get("replace"), f"step {number}: replay_with replace"),
                          "with": _strings(item.get("with"), f"step {number}: replay_with with")} for item in replay_with]
        steps.append(Step(_strings(raw["command"], f"step {number}: command"),
                          {str(key): value for key, value in files.items()}, substitutions))
    machine = document.get("machine")
    return ReplayFile(str(document.get("session") or ""), str(document.get("run") or ""),
                      machine if isinstance(machine, dict) else None, document.get("schu_colab") or {}, steps)


def apply(step: Step, name: str, number: int) -> list[str]:
    """The step's argument list for the session ``name``, its substitutions made; one that does not match its
    command raises :class:`SchuColabError`."""
    argv = [name if word == PLACEHOLDER else word for word in step.command]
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
    machine = document.machine or {}
    new = f"schu-colab new NAME --gpu {machine.get('hardware') or 'GPU'}"
    if machine.get("shape") == "High-RAM":
        new += " --high-mem"
    shape = f"{machine['hardware']} {machine.get('shape', '')}".strip() if machine.get("hardware") else "machine unknown"
    source = f"{document.schu_colab.get('version')} {document.schu_colab.get('commit') or ''}".strip()
    lines = ["#!/usr/bin/env bash",
             f"# schu-colab steps recorded on {document.session} (run {document.run}, {shape}), schu-colab {source}",
             f"# Usage: bash FILE NAME   (the session NAME must exist: {new})",
             f"# {SECRETS_NOTICE[0].upper()}{SECRETS_NOTICE[1:]}. No checks: `schu-colab replay` checks files and hardware.",
             "set -euo pipefail",
             'name=${1:?usage: bash FILE NAME}', ""]
    for number, step in enumerate(document.steps, 1):
        argv = apply(step, PLACEHOLDER, number)
        args = cli.parse(argv)[1]
        argv = with_wait(args, argv)
        for item in step.replay_with:
            lines.append(f"# recorded with {shlex.join(item['replace'])}; {shlex.join(item['with'])} is what that run took")
        words = " ".join('"$name"' if word == PLACEHOLDER else shlex.quote(word) for word in argv)
        if args.command == "job" and args.job_command == "start":
            lines.append(f"id=$(schu-colab {words})")
            lines.append('schu-colab job wait "$name" "$id"')
        else:
            lines.append(f"schu-colab {words}")
    return "\n".join(lines) + "\n"
