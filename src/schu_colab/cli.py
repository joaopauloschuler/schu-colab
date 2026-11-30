"""The ``schu-colab`` command: argparse subcommands, ``--json`` output and error printing."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, NoReturn

from schu_colab import (__version__, benchmark, costs, distill, doctor, files, forwards, guide, jobs, keepalive, logcommand,
                        machine_setup, presets_command, replay, services, sessions, ssh, steplog)
from schu_colab.errors import SchuColabError

#: The modules that register a subcommand (each has ``add_parser(subparsers, parent)``).
COMMAND_MODULES = (doctor, guide, sessions, keepalive, costs, ssh, files, jobs, services, forwards, machine_setup,
                   presets_command, distill, benchmark, logcommand, replay)


class _Parser(argparse.ArgumentParser):
    """An argparse parser whose usage errors become :class:`SchuColabError` (so ``--json`` covers them)."""

    def error(self, message: str) -> NoReturn:
        raise SchuColabError(message, f"{self.prog} --help")


def build_parser() -> argparse.ArgumentParser:
    """The ``schu-colab`` parser with every subcommand."""
    # The parent parser lets ``--json`` follow the subcommand too; SUPPRESS keeps the global value.
    parent = _Parser(add_help=False)
    parent.add_argument("--json", action="store_true", default=argparse.SUPPRESS,
                        help="print one JSON document instead of text")
    parser = _Parser(prog="schu-colab", description=(
        "An agent-first interface to Google Colab, on top of Google's colab CLI. "
        "Every command can print one JSON document (--json); every error ends with the next command to run."))
    parser.add_argument("--json", action="store_true", help="print one JSON document instead of text")
    parser.add_argument("--version", action="store_true", help="print the version and exit")
    subparsers = parser.add_subparsers(dest="command", metavar="COMMAND", parser_class=_Parser)
    for module in COMMAND_MODULES:
        module.add_parser(subparsers, parent)
    parser.set_defaults(command_names=sorted(subparsers.choices))
    return parser


def _print_json(document: dict[str, Any]) -> None:
    print(json.dumps(document, indent=2, ensure_ascii=False))


def split_command(argv: list[str]) -> tuple[list[str], list[str]]:
    """``argv`` before the first ``--`` (schu-colab's own words) and after it (a command to pass on)."""
    if "--" not in argv:
        return argv, []
    index = argv.index("--")
    return argv[:index], argv[index + 1:]


def parse(argv: list[str]) -> tuple[argparse.ArgumentParser, argparse.Namespace]:
    """The parser and ``argv`` parsed (``passed``: the words after ``--``); a usage error raises
    :class:`SchuColabError`."""
    parser = build_parser()
    own, passed = split_command(argv)
    args, extra = parser.parse_known_args(own)
    tail = getattr(args, "positional_tail", None)  # a list positional that may also follow the options
    if extra and tail and not any(word.startswith("-") for word in extra):
        getattr(args, tail).extend(extra)
    elif extra:
        parser.error(f"unrecognized arguments: {' '.join(extra)}")
    if passed and not getattr(args, "takes_command", False):
        raise SchuColabError(f"unexpected words after `--`: {' '.join(passed)}", "schu-colab --help")
    args.passed = passed
    return parser, args


def execute(args: argparse.Namespace, argv: list[str]) -> dict[str, Any]:
    """Run the parsed command ``args`` (from ``argv``) and return its result, logging it in the command log
    (:mod:`schu_colab.steplog`) when it changed a session."""
    pending = steplog.begin(args, argv)
    try:
        result = args.handler(args)
    except BaseException as error:
        steplog.finish(pending, None, error)
        raise
    steplog.finish(pending, result, None)
    return result


def _run(argv: list[str]) -> int:
    parser, args = parse(argv)
    if args.version:
        if args.json:
            _print_json({"ok": True, "version": __version__})
        else:
            print(f"schu-colab {__version__}")
        return 0
    if args.command is None:
        if args.json:
            _print_json({"ok": True, "commands": args.command_names})
        else:
            parser.print_help()
        return 0
    result = execute(args, argv)
    if args.json:
        _print_json(result)
    else:
        text = args.render(result)
        if text:
            print(text)
    if "exit" in result:  # `run` and `job wait` exit with the remote command's exit code
        return int(result["exit"])
    return 0 if result["ok"] else 1


def main(argv: list[str] | None = None) -> int:
    """Run ``schu-colab``; return the exit code (0 ok, 1 a failed check, 2 an error; ``run``: the remote exit code)."""
    argv = sys.argv[1:] if argv is None else argv
    try:
        return _run(argv)
    except SchuColabError as error:
        if "--json" in split_command(argv)[0]:
            _print_json({"ok": False, "error": error.message, "next": error.next_command})
        else:
            print(f"error: {error.message}\nnext: {error.next_command}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130
