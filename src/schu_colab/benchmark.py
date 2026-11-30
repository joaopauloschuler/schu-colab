"""``schu-colab benchmark NAME -- --model ... --tasks ... --out FILE.json``: lm-evaluation-harness tasks on a session.

The script (``schu_colab/data/benchmark/benchmark.py`` and its standard-library ``benchmark_lib.py``) needs
lm-eval and torch, so it runs only on the VM (``schu-colab setup NAME --preset lm-eval`` installs lm-eval);
:mod:`schu_colab.scripts` checks the arguments with the script's own parser here, syncs the folder to
:data:`REMOTE_DIR` and starts the script as a job, so ``job logs|wait|kill`` work on it. ``-- --help`` prints the
script's help here and starts nothing. ``--wait`` waits until the job ends (printing its log, except under
``--json``) and exits with its exit code.
"""

from __future__ import annotations

import argparse
from typing import TYPE_CHECKING, Any

from schu_colab import scripts

if TYPE_CHECKING:
    from schu_colab.jobs import JobStatus
    from schu_colab.ssh import Session

#: The benchmark script's folder.
FOLDER = scripts.ScriptFolder("benchmark", "benchmark_lib", shared=("hub",))
#: Where it lives on the VM.
REMOTE_DIR = FOLDER.remote
#: The script's name (``benchmark.py``).
SCRIPT = "benchmark"


def help_command(name: str) -> str:
    """The command that prints the script's arguments."""
    return f"schu-colab benchmark {name} -- --help"


def start(session: Session, args: list[str], job_id: str | None = None) -> JobStatus:
    """Check ``args``, sync the script and start it with them as a detached job (id ``benchmark-HHMMSS-xxxx`` unless
    ``job_id``); return its status."""
    return scripts.launch(FOLDER, session, SCRIPT, args, job_id, help_command(session.name))[0]


def _run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    return scripts.run_command(FOLDER, SCRIPT, args, help_command(args.name))


def add_parser(subparsers: argparse._SubParsersAction, parent: argparse.ArgumentParser) -> None:
    """Register ``schu-colab benchmark``."""
    parser = subparsers.add_parser(
        "benchmark", parents=[parent], help="score language models on lm-evaluation-harness tasks on a session",
        usage="schu-colab benchmark NAME [--id ID] [--wait] [--json] -- --model DIR|REPO [--model ...] --tasks NAMES "
              "--out FILE.json [SCRIPT-ARGS...]",
        description=f"Sync the shipped benchmark script to {REMOTE_DIR} on the session NAME and start it as a detached "
                    "job: every --model (a folder on the VM or a public ungated Hugging Face model repo id) is scored "
                    "on lm-evaluation-harness tasks (--tasks quick, long or any lm-eval task; tasks on gated datasets "
                    "refused, no token used), with each score's stderr; with several models, every later model is "
                    "compared with the first, with paired stderrs. Needs `schu-colab setup NAME --preset lm-eval`. "
                    "Everything after `--` goes to the script; `-- --help` prints its arguments here and starts "
                    "nothing. The job's log, wait and kill are `schu-colab job logs|wait|kill NAME ID`.")
    parser.add_argument("name", metavar="NAME")
    parser.add_argument("--id", metavar="ID", help="the job id (default benchmark-HHMMSS-xxxx)")
    parser.add_argument("--wait", action="store_true", help="wait until the job ends (printing its log, except under --json); exit with its exit code")
    parser.set_defaults(handler=_run_benchmark, render=scripts.render, takes_command=True)
