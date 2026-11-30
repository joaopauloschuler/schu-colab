"""``schu-colab distill NAME SCRIPT -- ARGS...``: run a shipped distillation script on a session as a detached job.

The scripts (``schu_colab/data/distill/``: ``prune.py``, ``train.py``, ``evaluate.py``, ``benchmark.py`` and their
``distill_lib.py``) need torch, transformers and datasets (``benchmark`` also lm-eval), so they run only on the VM. ``distill`` syncs that folder to
:data:`REMOTE_DIR` (rsync over the master; files gone here are deleted there), checks ARGS with the
script's own argument parser here (``distill_lib`` imports only the standard library at the top),
and starts ``python3 -u REMOTE_DIR/SCRIPT.py ARGS`` as a job, so ``job logs|wait|kill`` work on it.
``-- --help`` prints the script's help here and starts nothing. ``--wait`` waits until the job ends
(printing its log, except under ``--json``) and exits with its exit code.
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
from typing import TYPE_CHECKING, Any

from schu_colab import files, jobs
from schu_colab.errors import SchuColabError

if TYPE_CHECKING:
    from schu_colab.jobs import JobStatus
    from schu_colab.ssh import Session

#: Where the scripts live on the VM.
REMOTE_DIR = "/content/.schu-colab/distill"
#: The scripts ``distill`` can start, by name (``NAME.py`` in the scripts folder).
SCRIPTS = ("prune", "train", "evaluate", "benchmark")
#: Not sent to the VM.
EXCLUDE = ("__pycache__/",)


def scripts_folder() -> Path:
    """The shipped scripts folder (``schu_colab/data/distill``)."""
    return Path(str(resources.files("schu_colab").joinpath("data", "distill")))


def script_library() -> ModuleType:
    """The shipped ``distill_lib`` module, loaded from its file (only its standard-library part runs)."""
    path = scripts_folder() / "distill_lib.py"
    spec = importlib.util.spec_from_file_location("schu_colab_distill_lib", path)
    if spec is None or spec.loader is None:
        raise SchuColabError(f"cannot load {path}", "pip install -e .")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _known(script: str) -> str:
    if script not in SCRIPTS:
        raise SchuColabError(f"no distill script {script!r} (known: {', '.join(SCRIPTS)})", "schu-colab distill --help")
    return script


def script_help(script: str) -> str:
    """The ``--help`` text of ``script``."""
    return script_library().PARSERS[_known(script)]().format_help()


def check_args(name: str, script: str, args: list[str]) -> argparse.Namespace:
    """``args`` parsed by ``script``'s own parser; a mistake raises :class:`SchuColabError` with argparse's message."""
    parser = script_library().PARSERS[_known(script)]()
    errors = io.StringIO()
    try:
        with contextlib.redirect_stderr(errors):
            return parser.parse_args(args)
    except SystemExit:
        message = errors.getvalue().strip().splitlines()[-1] if errors.getvalue().strip() else "bad arguments"
        raise SchuColabError(message, f"schu-colab distill {name} {script} -- --help") from None


def upload(session: Session) -> files.Transfer:
    """Make :data:`REMOTE_DIR` on the VM match the shipped scripts folder (SHA-256 of what moved checked)."""
    transfer = files.sync(session, scripts_folder(), REMOTE_DIR, delete=True, exclude=EXCLUDE, sha256=True)
    if not transfer.ok:
        raise SchuColabError(f"the distill scripts did not arrive intact on {session.name}",
                             f"schu-colab distill {session.name} prune -- --help")
    return transfer


def command(script: str, args: list[str]) -> list[str]:
    """The job's command words."""
    return ["python3", "-u", f"{REMOTE_DIR}/{_known(script)}.py", *args]


def launch(session: Session, script: str, args: list[str], job_id: str | None = None) -> tuple[JobStatus, argparse.Namespace]:
    """Check ``args``, sync the scripts and start ``script`` with them as a detached job (id ``SCRIPT-HHMMSS-xxxx``
    unless ``job_id``); return its status and the parsed ``args``."""
    parsed = check_args(session.name, script, args)
    upload(session)
    return jobs.start(session, command(script, args), None, job_id or f"{script}-{jobs.new_id()}"), parsed


def start(session: Session, script: str, args: list[str], job_id: str | None = None) -> JobStatus:
    """:func:`launch`, returning only the job's status."""
    return launch(session, script, args, job_id)[0]


# -- the command ------------------------------------------------------------------------------------

def _write(text: str) -> None:
    sys.stdout.write(text)
    sys.stdout.flush()


def _run_distill(args: argparse.Namespace) -> dict[str, Any]:
    script, passed = _known(args.script), args.passed
    if "-h" in passed or "--help" in passed:
        return {"command": "distill", "ok": True, "script": script, "help": script_help(script)}
    from schu_colab.ssh import Session
    session = Session(args.name)
    job, parsed = launch(session, script, passed, args.id)
    result: dict[str, Any] = {"command": "distill", "ok": True, "session": args.name, "script": script,
                              "out": str(parsed.out), "line": shlex.join(command(script, passed)), **job.as_dict()}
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


def add_parser(subparsers: argparse._SubParsersAction, parent: argparse.ArgumentParser) -> None:
    """Register ``schu-colab distill``."""
    parser = subparsers.add_parser(
        "distill", parents=[parent], help="prune, train, evaluate and benchmark small language models on a session (shipped scripts)",
        usage="schu-colab distill NAME {" + ",".join(SCRIPTS) + "} [--id ID] [--wait] [--json] -- SCRIPT-ARGS...",
        description=f"Sync the shipped distillation scripts to {REMOTE_DIR} on the session NAME and start one as a "
                    "detached job (plain PyTorch and transformers from the Colab image, models read from local "
                    "folders; prune, train and evaluate run with HF_HUB_OFFLINE=1, benchmark downloads only "
                    "lm-eval's task datasets, without a token). prune: remove the block of transformer layers whose removal "
                    "costs the least loss (or the least angular distance, or --layers A-B) and save the shorter model. train: "
                    "train every weight of the student to reproduce the teacher (KL, hidden states), with "
                    "checkpoints and --resume. evaluate: "
                    "loss, perplexity and greedy answers of models on the held-out rows of a dataset (sharegpt, messages "
                    "or plain text rows). benchmark: lm-evaluation-harness tasks (--tasks quick, long or any lm-eval "
                    "task; gated datasets refused) for every model, each later model compared with the first with "
                    "paired stderrs; needs `schu-colab setup NAME --preset lm-eval`. "
                    "Everything after `--` goes to the script; `-- --help` prints its arguments here and starts "
                    "nothing. The job's log, wait and kill are `schu-colab job logs|wait|kill NAME ID`.")
    parser.add_argument("name", metavar="NAME")
    parser.add_argument("script", choices=SCRIPTS, metavar="SCRIPT", help=f"one of {', '.join(SCRIPTS)}")
    parser.add_argument("--id", metavar="ID", help="the job id (default SCRIPT-HHMMSS-xxxx)")
    parser.add_argument("--wait", action="store_true", help="wait until the job ends (printing its log, except under --json); exit with its exit code")
    parser.set_defaults(handler=_run_distill, render=render, takes_command=True)
