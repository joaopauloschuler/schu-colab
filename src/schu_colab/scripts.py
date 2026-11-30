"""Shipped VM scripts: sync a script folder to the session and start one of its scripts as a detached job.

A :class:`ScriptFolder` is a folder of ``schu_colab/data/`` whose scripts need torch, transformers and the like, so
they run only on the VM, with a library module that imports only the standard library at the top and maps each
script name to its argument parser (``PARSERS``). :func:`launch` checks the arguments with that parser here, syncs
the folder to :attr:`ScriptFolder.remote` (rsync over the master; files gone here are deleted there; SHA-256 of
what moved checked) and starts ``python3 -u REMOTE/SCRIPT.py ARGS`` as a job, so ``job logs|wait|kill`` work on it.
A folder's :attr:`ScriptFolder.shared` folders (such as ``hub``, the Hugging Face Hub access both script folders use)
are synced beside it first; its library puts them on ``sys.path`` from its own location, which is the same layout
here and on the VM.
``schu-colab distill`` and ``schu-colab benchmark`` start their scripts through :func:`run_command`.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import shlex
import sys
from importlib import resources
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any, NamedTuple

from schu_colab import files, jobs
from schu_colab.errors import SchuColabError

if TYPE_CHECKING:
    from schu_colab.jobs import JobStatus
    from schu_colab.ssh import Session

#: Where the script folders go on the VM.
REMOTE_ROOT = "/content/.schu-colab"
#: Not sent to the VM.
EXCLUDE = ("__pycache__/",)


class ScriptFolder(NamedTuple):
    """A shipped script folder: ``name`` under ``schu_colab/data/``, its standard-library module ``library``, and the
    ``shared`` folders of ``schu_colab/data/`` its modules import, synced beside it."""
    name: str
    library: str
    shared: tuple[str, ...] = ()

    @property
    def remote(self) -> str:
        """Where the folder is synced to on the VM."""
        return remote_folder(self.name)

    def local(self) -> Path:
        """The shipped folder."""
        return data_folder(self.name)


def remote_folder(name: str) -> str:
    """Where the shipped folder ``name`` is synced to on the VM."""
    return f"{REMOTE_ROOT}/{name}"


def data_folder(name: str) -> Path:
    """The shipped folder ``name`` of ``schu_colab/data/``."""
    return Path(str(resources.files("schu_colab").joinpath("data", name)))


def library(folder: ScriptFolder) -> ModuleType:
    """``folder``'s library module, loaded from its file (only its standard-library part runs)."""
    path = folder.local() / f"{folder.library}.py"
    spec = importlib.util.spec_from_file_location(f"schu_colab_{folder.library}", path)
    if spec is None or spec.loader is None:
        raise SchuColabError(f"cannot load {path}", "pip install -e .")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up there
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules[spec.name]
        raise
    return module


def script_help(folder: ScriptFolder, script: str) -> str:
    """The ``--help`` text of ``script``."""
    return library(folder).PARSERS[script]().format_help()


def check_args(folder: ScriptFolder, script: str, args: list[str], help_command: str) -> argparse.Namespace:
    """``args`` parsed by ``script``'s own parser; a mistake raises :class:`SchuColabError` with argparse's message
    and ``help_command`` as the next command."""
    parser = library(folder).PARSERS[script]()
    errors = io.StringIO()
    try:
        with contextlib.redirect_stderr(errors):
            return parser.parse_args(args)
    except SystemExit:
        message = errors.getvalue().strip().splitlines()[-1] if errors.getvalue().strip() else "bad arguments"
        raise SchuColabError(message, help_command) from None


def upload(folder: ScriptFolder, session: Session, help_command: str) -> files.Transfer:
    """Make :attr:`ScriptFolder.remote` and each shared folder beside it on the VM match the shipped folders (SHA-256
    of what moved checked); the script folder's transfer."""
    for name in (*folder.shared, folder.name):
        transfer = files.sync(session, data_folder(name), remote_folder(name), delete=True, exclude=EXCLUDE,
                              sha256=True)
        if not transfer.ok:
            raise SchuColabError(f"the {name} scripts did not arrive intact on {session.name}", help_command)
    return transfer


def command(folder: ScriptFolder, script: str, args: list[str]) -> list[str]:
    """The job's command words."""
    return ["python3", "-u", f"{folder.remote}/{script}.py", *args]


def launch(folder: ScriptFolder, session: Session, script: str, args: list[str], job_id: str | None,
           help_command: str) -> tuple[JobStatus, argparse.Namespace]:
    """Check ``args``, sync ``folder`` and start ``script`` with them as a detached job (id ``SCRIPT-HHMMSS-xxxx``
    unless ``job_id``); return its status and the parsed ``args``."""
    parsed = check_args(folder, script, args, help_command)
    upload(folder, session, help_command)
    return jobs.start(session, command(folder, script, args), None, job_id or f"{script}-{jobs.new_id()}"), parsed


def _write(text: str) -> None:
    sys.stdout.write(text)
    sys.stdout.flush()


def run_command(folder: ScriptFolder, script: str, args: argparse.Namespace, help_command: str) -> dict[str, Any]:
    """The result of a command that starts ``script`` on the session ``args.name`` with the words after ``--``
    (``args.passed``): the script's help when they ask for it (nothing starts), else the started job; with
    ``args.wait`` it waits until the job ends (printing its log, except under ``--json``) and records its exit code."""
    passed = args.passed
    if "-h" in passed or "--help" in passed:
        return {"command": args.command, "ok": True, "script": script, "help": script_help(folder, script)}
    from schu_colab.ssh import Session
    session = Session(args.name)
    job, parsed = launch(folder, session, script, passed, args.id, help_command)
    result: dict[str, Any] = {"command": args.command, "ok": True, "session": args.name, "script": script,
                              "out": str(parsed.out), "line": shlex.join(command(folder, script, passed)),
                              **job.as_dict()}
    if args.wait:
        if not args.json:
            jobs.follow(session, job.id, 0, _write)
        job = jobs.wait(session, job.id)
        result.update(job.as_dict(), ok=job.exit_code == 0, exit=int(job.exit_code or 0))
    return result


def render(result: dict[str, Any]) -> str:
    """The script help, or the job line and the commands that follow it."""
    if "help" in result:
        return result["help"].rstrip("\n")
    name, job_id = result["session"], result["id"]
    if "exit" in result:
        return (f"{jobs.format_job(jobs.JobStatus(**{key: result[key] for key in jobs.JobStatus.__dataclass_fields__}))}"
                f"\noutput: {name}:{result['out']}")
    return (f"started {result['script']} as job {job_id} on {name}; output: {name}:{result['out']}\n"
            f"next: schu-colab job logs {name} {job_id} --follow")
