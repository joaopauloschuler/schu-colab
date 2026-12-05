"""``schu-colab setup``: apply recipes and presets to a session as one detached job, and time each item.

The script (:mod:`schu_colab.setupscript`) runs as the job ``setup-<recipe names>``; an ended job
of that id is removed first, and a running one with the same script is followed instead of started
again. The local side follows the job's log (``job logs --from``), prints its ``###`` lines as they
come, and ends with a timing summary. The VM keeps a marker per finished item, so running the same
setup again skips what is done (``force`` runs everything).

Both routes (:mod:`schu_colab.routes`) run the same script as the same job, with the same markers, so a setup cut
over one route goes on over the other. Over SSH the start lines, script included, are one argument of ``ssh``; over
the kernel route the script goes to the VM as a file (``colab upload`` of a temporary file here, to
:data:`schu_colab.jobs.COMMANDS_DIR`), one repeatable cell starts the job from it (and deletes it), and its log is
read by :func:`schu_colab.kernel.follow` (short cells, the pause between them growing to 10 s while the log does not
grow); no cell holds the script, and no cell lasts as long as an item. The colab CLI copies every cell into its
history file on this computer; ``colab upload`` writes only the two paths there. One size limit holds on both routes
(:func:`ssh_argument_bytes`), so a recipe never works over one route only.
"""

from __future__ import annotations

import argparse
import hashlib
import secrets
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from schu_colab import jobs, kernel, presets, runlimit, setupscript
from schu_colab.errors import SchuColabError
from schu_colab.recipes import SECTIONS, Recipe, load_recipe
from schu_colab.setupscript import ItemTime

if TYPE_CHECKING:
    from schu_colab.jobs import VmSession

#: Log lines shown when the setup fails.
TAIL_LINES = 15


@dataclass
class SetupReport:
    """The result of :func:`setup`: the ``job`` id, the recipe names, each item's timing, the VM's total
    ``seconds``, the ``wall_seconds`` here, the job's ``exit_code``, on failure the last log lines, and the
    ``route`` that reached the VM (``ssh`` or ``kernel``)."""

    session: str
    job: str
    recipes: list[str]
    items: list[ItemTime]
    seconds: int | None
    wall_seconds: float
    exit_code: int | None
    tail: list[str] = field(default_factory=list)
    route: str = "ssh"

    @property
    def ok(self) -> bool:
        return self.exit_code == 0

    def as_dict(self) -> dict[str, Any]:
        counts = {state: sum(item.state == state for item in self.items)
                  for state in ("done", "skipped", "failed", "blocked")}
        return {"session": self.session, "job": self.job, "recipes": self.recipes, "exit_code": self.exit_code,
                "seconds": self.seconds, "wall_seconds": self.wall_seconds, "counts": counts,
                "items": [item.as_dict() for item in self.items], "tail": self.tail, "route": self.route}


def job_id(recipes: Sequence[Recipe]) -> str:
    """``setup-<names joined by ->``, or ``setup-<hash>`` when that is longer than a job id may be."""
    name = "setup-" + "-".join(recipe.name for recipe in recipes)
    if jobs.ID_PATTERN.fullmatch(name):
        return name
    return "setup-" + hashlib.sha256(name.encode("utf-8")).hexdigest()[:12]


class _Lines:
    """Collects log text and hands each complete ``###`` line to ``out``."""

    def __init__(self, out: Callable[[str], None] | None) -> None:
        self.out = out
        self.text = ""
        self._partial = ""

    def __call__(self, text: str) -> None:
        self.text += text
        lines = (self._partial + text).split("\n")
        self._partial = lines.pop()
        if self.out is not None:
            for line in setupscript.stamp_lines("\n".join(lines)):
                self.out(line)


def setup(session: VmSession, recipes: Sequence[Recipe], only: Sequence[str] = (), force: bool = False,
          out: Callable[[str], None] | None = None, clock: Callable[[], float] = time.monotonic) -> SetupReport:
    """Apply ``recipes`` (the sections in ``only``, or all) on ``session`` as one detached job, give each
    ``###`` log line to ``out`` as it comes, and return the :class:`SetupReport` when the job has ended."""
    return run_setup_script(session, recipes, compile_script(recipes, only, force, session.name), out, clock)


def compile_script(recipes: Sequence[Recipe], only: Sequence[str] = (), force: bool = False,
                   name: str = "NAME") -> str:
    """The setup script for ``recipes`` (the sections in ``only``, or all); nothing to set up, an unknown section
    or a script too long to start over SSH (:func:`ssh_argument_bytes`) raises :class:`SchuColabError` (``name``:
    the session, for the fix)."""
    if not recipes:
        raise SchuColabError("nothing to set up: give a recipe file or --preset",
                             f"schu-colab setup {name} recipes/example.yaml")
    unknown = sorted(set(only) - set(SECTIONS))
    if unknown:
        raise SchuColabError(f"--only {unknown[0]!r} is not a section ({', '.join(SECTIONS)})",
                             f"schu-colab setup {name} RECIPE --only hf")
    script = setupscript.setup_script(recipes, only, force)
    size = ssh_argument_bytes(script, job_id(recipes))
    if size > jobs.ARG_MAX:
        raise SchuColabError(f"the setup script is {len(script.encode('utf-8')):,} bytes: started over SSH it is one "
                             f"argument of {size:,} bytes, over the {jobs.ARG_MAX:,} bytes Linux passes in one "
                             "argument (the kernel route keeps the same limit). Split the recipe into smaller recipe "
                             "files and set them up one after another, or one section at a time with --only",
                             f"schu-colab setup {name} RECIPE --only apt")
    return script


def ssh_argument_bytes(script: str, job: str) -> int:
    """The bytes of the one argument (its closing NUL included) that starts the setup ``script`` as the job ``job``
    over SSH (the start lines hold the script twice, quoted); at most :data:`schu_colab.jobs.ARG_MAX`."""
    from schu_colab.ssh import remote_command  # ssh imports this module
    lines = jobs.start_script(job, script, jobs.JOBS_DIR, once="0" * 16)  # the length of secrets.token_hex(8)
    return len(remote_command(lines).encode("utf-8")) + 1


def compile_args(args: argparse.Namespace) -> tuple[list[Recipe], str]:
    """The recipes and the compiled setup script of a parsed ``schu-colab setup`` command (the command, the command
    log and ``replay``'s checks all use this)."""
    nodes = [word for group in args.nodes or [] for word in group.split(",") if word]
    recipes = gather(args.recipes, args.preset or [], nodes)
    return recipes, compile_script(recipes, args.only or (), args.force, args.name)


def run_setup_script(session: VmSession, recipes: Sequence[Recipe], script: str,
                     out: Callable[[str], None] | None = None,
                     clock: Callable[[], float] = time.monotonic) -> SetupReport:
    """Run the compiled setup ``script`` of ``recipes`` as the job :func:`job_id` (an ended job of that id is removed
    first) on either route and return the :class:`SetupReport` when it has ended."""
    began = clock()
    name = job_id(recipes)
    lines = _Lines(out)
    if session.route == "kernel":
        jobs.remove(session, name, jobs.commands_folder_script())
        path = f"{jobs.COMMANDS_DIR}/{name}-{secrets.token_hex(4)}.sh"
        kernel.upload_text(session.name, f"{script}\n", path, session.say, session.sleep)
        jobs.start(session, script, None, name, command_file=path)
        kernel.follow(session.name, name, jobs.root_of(name), lines, None, session.say, session.sleep, session.clock)
    else:
        jobs.remove(session, name)
        jobs.start(session, script, None, name)
        jobs.follow(session, name, 0, lines)
    job = jobs.status(session, name)
    items, total = setupscript.parse_timings(lines.text)
    tail: list[str] = []
    if job.exit_code != 0:
        tail = [line for line in lines.text.splitlines() if line.strip()][-TAIL_LINES:]
    return SetupReport(session.name, name, [recipe.name for recipe in recipes], items, total,
                       round(clock() - began, 1), job.exit_code, tail, session.route)


def gather(paths: Sequence[str | Path], preset_names: Sequence[str], nodes: Sequence[str] = ()) -> list[Recipe]:
    """The presets (in the order given) and then the recipe files; ``nodes`` go to the presets that take
    ``--nodes`` (:func:`schu_colab.presets.taking`). An unknown preset name is an error before anything else
    is read."""
    for name in preset_names:
        presets.registered(name)
    takers = presets.taking(presets.NODES)
    if nodes and not set(preset_names) & set(takers):
        raise presets.nodes_error()
    found = [presets.preset(name, nodes if name in takers else ()) for name in preset_names]
    return found + [load_recipe(path) for path in paths]


# -- the command ------------------------------------------------------------------------------------

def format_report(result: dict[str, Any]) -> str:
    """The timing summary: one row per item (start offset, seconds, state, what), then the totals."""
    rows = []
    for item in result["items"]:
        took = "" if item["seconds"] is None else f"{item['seconds']}s"
        rows.append(f"  +{item['at']:<5} {took:>6}  {item['state']:<8} {item['what']}")
    counts = result["counts"]
    state = "done" if result["ok"] else f"FAILED (exit {result['exit_code']})"
    route = "the kernel route (colab exec)" if result.get("route") == "kernel" else "SSH"
    head = (f"{result['job']} on {result['session']} over {route}: {state}; {counts['done']} done, {counts['skipped']} skipped, "
            f"{counts['failed']} failed, {counts['blocked']} blocked; VM {result['seconds']} s, "
            f"{result['wall_seconds']:g} s here")
    text = "\n".join(["  start    took  state    item", *rows, head])
    if not result["ok"]:
        text += "\nlast log lines:\n" + "\n".join(f"  {line}" for line in result["tail"])
        text += f"\nnext: schu-colab job logs {result['session']} {result['job']}"
    return text


def _print_now(line: str) -> None:
    print(line, flush=True)


def _run_setup(args: argparse.Namespace) -> dict[str, Any]:
    from schu_colab.routes import open_session  # routes imports ssh, which imports this module
    recipes, script = compile_args(args)
    session = open_session(args.name, args.route)
    runlimit.warn_near_limit(args.name, session.say)
    report = run_setup_script(session, recipes, script, session.say if args.json else _print_now)
    return {"command": "setup", "ok": report.ok, **report.as_dict()}


def add_parser(subparsers: argparse._SubParsersAction, parent: argparse.ArgumentParser) -> None:
    """Register ``schu-colab setup``."""
    from schu_colab.routes import add_route_option  # routes imports ssh, which imports this module
    parser = subparsers.add_parser(
        "setup", parents=[parent], help="install from recipe files and presets (apt/pip/git/hf/url/run), idempotent",
        usage=f"schu-colab setup NAME [RECIPE.yaml ...] [--preset P]... [{presets.NODES.flag} {presets.NODES.value}] "
              "[--only SECTION]... [--force] [--route auto|ssh|kernel] [--json]",
        description="Apply the presets and then the RECIPE files to the session NAME as one detached job "
                    "(setup-<names>): apt, pip and git while the Hugging Face and url downloads run beside them, then the "
                    "run lines. Prints the job's ### timing lines as they come and a summary at the end. Items done "
                    "before are skipped (markers in /content/.schu-colab/setup); --force runs them again. A recipe "
                    "is YAML with the keys apt, pip, git ({url, dest, ref, requirements}), hf ({repo, file, dest, type}; "
                    "type model or dataset, default model; no file: the whole repo; dest is a folder that gets a "
                    "link named like the file or repo; ungated only, no token), url ({url, dest, sha256, extract}; https only, sha256 required, extract "
                    "tar, zip, gz or none, default from the file name) and run, an optional description and apt_recommends "
                    "(true: install the recipe's apt packages with --install-recommends; default false, "
                    "--no-install-recommends); see "
                    "recipes/example.yaml. `schu-colab presets` lists the presets, what each installs and its options. When "
                    "Colab refuses SSH with HTTP 403 (or with --route kernel), the same job runs through `colab exec` "
                    "(the kernel route, said on stderr and in the summary; --json: route): one short cell starts it "
                    "and short cells read its log, so an item may take hours; the markers are the same on both "
                    "routes, so a setup cut over one route goes on over the other. The job runs with the kernel's "
                    "environment there, not an SSH login's. There the script goes to the VM by colab upload of a "
                    "temporary file (mode 0600, deleted afterwards) to /content/.schu-colab/commands/, deleted by the "
                    "cell that starts the job: the colab CLI's history file "
                    "(~/.config/colab-cli/history/NAME.jsonl) gets the upload's two paths and the cells (job id, start "
                    "lines, the script's fixed first 200 bytes, the job's log gzip-compressed and base64-encoded, "
                    "whose ### lines name each item, a run line by its first 60 characters), not the script. A script "
                    "whose start over SSH is one argument over 131,072 bytes (about 64 KB of script) is refused "
                    "before anything runs, on both routes: split the recipe. The job's log is also kept on this "
                    "computer as it is read (see `schu-colab job logs --help`). Warns on stderr, without refusing, "
                    f"when less than {runlimit.WARN_HOURS:g} h is left before {runlimit.LIMIT_SOURCE} "
                    f"({runlimit.NOT_GUARANTEED}).")
    parser.add_argument("name", metavar="NAME")
    add_route_option(parser)
    parser.add_argument("recipes", nargs="*", metavar="RECIPE", help="recipe files (YAML)")
    parser.add_argument("--preset", action="append", metavar="P",
                        help=f"a recipe shipped with schu-colab: {', '.join(presets.PRESETS)} (repeatable; "
                             "`schu-colab presets` lists them)")
    parser.add_argument(presets.NODES.flag, action="append", metavar=presets.NODES.value,
                        help=f"{presets.NODES.description} (with --preset {' or '.join(presets.taking(presets.NODES))})")
    parser.add_argument("--only", action="append", choices=SECTIONS, metavar="SECTION",
                        help=f"apply only this section ({', '.join(SECTIONS)}; repeatable)")
    parser.add_argument("--force", action="store_true", help="run every item again, markers or not")
    parser.set_defaults(handler=_run_setup, render=format_report, positional_tail="recipes")

