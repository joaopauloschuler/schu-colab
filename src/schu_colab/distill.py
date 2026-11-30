"""``schu-colab distill NAME SCRIPT -- ARGS...``: run a shipped distillation script on a session as a detached job.

The scripts (``schu_colab/data/distill/``: ``prune.py``, ``train.py``, ``evaluate.py`` and their ``distill_lib.py``)
need torch, transformers and datasets, so they run only on the VM; :mod:`schu_colab.scripts` checks ARGS with the
script's own argument parser here, syncs the folder to :data:`REMOTE_DIR` and starts the script as a job, so
``job logs|wait|kill`` work on it. ``distill NAME benchmark`` is ``schu-colab benchmark NAME``
(:mod:`schu_colab.benchmark`). ``-- --help`` prints the script's help here and starts nothing. ``--wait`` waits
until the job ends (printing its log, except under ``--json``) and exits with its exit code.
"""

from __future__ import annotations

import argparse
from typing import TYPE_CHECKING, Any

from schu_colab import benchmark, scripts
from schu_colab.errors import SchuColabError

if TYPE_CHECKING:
    from schu_colab.jobs import JobStatus
    from schu_colab.ssh import Session

#: The distillation scripts.
FOLDER = scripts.ScriptFolder("distill", "distill_lib", shared=("hub",))
#: Where they live on the VM.
REMOTE_DIR = FOLDER.remote
#: The scripts ``distill`` can start, by name (``benchmark`` is :data:`schu_colab.benchmark.FOLDER`'s).
SCRIPTS = ("prune", "train", "evaluate", "benchmark")


def folder_of(script: str) -> scripts.ScriptFolder:
    """The script folder that holds ``script``; an unknown name raises :class:`SchuColabError`."""
    if script not in SCRIPTS:
        raise SchuColabError(f"no distill script {script!r} (known: {', '.join(SCRIPTS)})", "schu-colab distill --help")
    return benchmark.FOLDER if script == "benchmark" else FOLDER


def help_command(name: str, script: str) -> str:
    """The command that prints ``script``'s arguments."""
    return f"schu-colab distill {name} {script} -- --help"


def start(session: Session, script: str, args: list[str], job_id: str | None = None) -> JobStatus:
    """Check ``args``, sync the scripts and start ``script`` with them as a detached job (id ``SCRIPT-HHMMSS-xxxx``
    unless ``job_id``); return its status."""
    return scripts.launch(folder_of(script), session, script, args, job_id, help_command(session.name, script))[0]


def _run_distill(args: argparse.Namespace) -> dict[str, Any]:
    return scripts.run_command(folder_of(args.script), args.script, args, help_command(args.name, args.script))


def add_parser(subparsers: argparse._SubParsersAction, parent: argparse.ArgumentParser) -> None:
    """Register ``schu-colab distill``."""
    parser = subparsers.add_parser(
        "distill", parents=[parent], help="prune, train and evaluate small language models on a session (shipped scripts)",
        usage="schu-colab distill NAME {" + ",".join(SCRIPTS) + "} [--id ID] [--wait] [--json] -- SCRIPT-ARGS...",
        description=f"Sync the shipped distillation scripts to {REMOTE_DIR} on the session NAME and start one as a "
                    "detached job (plain PyTorch and transformers from the Colab image; prune, train and evaluate "
                    "read models from local folders only, and data from a folder or, with --data "
                    "hf:OWNER/REPO[/SUBFOLDER], from the Hugging Face Hub without a token). prune: remove the block of "
                    "transformer layers whose removal "
                    "costs the least loss (or the least angular distance, or --layers A-B) and save the shorter model. train: "
                    "train every weight of the student to reproduce the teacher (KL, hidden states), with "
                    "checkpoints and --resume. evaluate: "
                    "loss, perplexity and greedy answers of models on the held-out rows of a dataset (sharegpt, messages "
                    "or plain text rows). benchmark: the same as `schu-colab benchmark NAME` (lm-evaluation-harness "
                    "tasks for the teacher and its students). "
                    "Everything after `--` goes to the script; `-- --help` prints its arguments here and starts "
                    "nothing. The job's log, wait and kill are `schu-colab job logs|wait|kill NAME ID`.")
    parser.add_argument("name", metavar="NAME")
    parser.add_argument("script", choices=SCRIPTS, metavar="SCRIPT", help=f"one of {', '.join(SCRIPTS)}")
    parser.add_argument("--id", metavar="ID", help="the job id (default SCRIPT-HHMMSS-xxxx)")
    parser.add_argument("--wait", action="store_true", help="wait until the job ends (printing its log, except under --json); exit with its exit code")
    parser.set_defaults(handler=_run_distill, render=scripts.render, takes_command=True)
