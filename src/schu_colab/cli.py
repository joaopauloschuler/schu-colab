"""The ``schu-colab`` command: argparse subcommands, ``--json`` output and error printing."""

from __future__ import annotations

import argparse
import contextlib
import json
import signal
import sys
import threading
from collections.abc import Iterator
from typing import Any, NoReturn

from schu_colab import (__version__, benchmark, costs, distill, doctor, files, forwards, guide, jobs, keepalive, logcommand,
                        machine_setup, presets_command, replay, services, sessions, ssh, steplog, watch)
from schu_colab.errors import GONE, GONE_EXIT, SchuColabError, from_os_error

#: The modules that register a subcommand (each has ``add_parser(subparsers, parent)``).
COMMAND_MODULES = (doctor, guide, sessions, watch, keepalive, costs, ssh, files, jobs, services, forwards,
                   machine_setup, presets_command, distill, benchmark, logcommand, replay)


class _Parser(argparse.ArgumentParser):
    """An argparse parser whose usage errors become :class:`SchuColabError` (so ``--json`` covers them) and that
    takes options only in full: the command log, ``log --save`` and ``replay`` find options by their words."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs.setdefault("allow_abbrev", False)
        super().__init__(*args, **kwargs)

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


def parse(argv: list[str], parser: argparse.ArgumentParser | None = None
          ) -> tuple[argparse.ArgumentParser, argparse.Namespace]:
    """The parser (``parser``, or a new one) and ``argv`` parsed (``passed``: the words after ``--``); a usage error
    raises :class:`SchuColabError`."""
    parser = parser or build_parser()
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


def execute(args: argparse.Namespace, argv: list[str], parser: argparse.ArgumentParser | None = None
            ) -> dict[str, Any]:
    """Run the parsed command ``args`` (from ``argv``, by ``parser``) and return its result, logging it in the command
    log (:mod:`schu_colab.steplog`) when it changed a session: a line when it begins, one when it ends (also on
    Ctrl-C, SIGTERM and SIGHUP)."""
    pending = steplog.begin(args, argv, parser)
    try:
        with _signals_raise(pending is not None):
            result = args.handler(args)
    except BaseException as error:
        steplog.finish(pending, None, error)
        raise
    steplog.finish(pending, result, None)
    return result


class Terminated(BaseException):
    """SIGTERM or SIGHUP arrived while a logged command ran (so its log line can be completed)."""

    def __init__(self, signum: int) -> None:
        super().__init__(f"ended by {signal.Signals(signum).name}")
        self.signum = signum


def _raise_terminated(signum: int, frame: Any) -> None:
    raise Terminated(signum)


@contextlib.contextmanager
def _signals_raise(active: bool) -> Iterator[None]:
    """While ``active`` (and in the main thread), SIGTERM and SIGHUP raise :class:`Terminated`."""
    if not active or threading.current_thread() is not threading.main_thread():
        yield
        return
    previous = {signum: signal.signal(signum, _raise_terminated) for signum in (signal.SIGTERM, signal.SIGHUP)}
    try:
        yield
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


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
    result = execute(args, argv, parser)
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
    """Run ``schu-colab``; return the exit code (0 ok, 1 a failed check, 2 an error, :data:`GONE_EXIT` when the Colab
    session has ended; ``run``: the remote exit code)."""
    argv = sys.argv[1:] if argv is None else argv
    try:
        try:
            return _run(argv)
        except OSError as stray:  # a read or write here that the command did not turn into an error of its own
            raise from_os_error(stray) from stray
    except SchuColabError as error:
        if "--json" in split_command(argv)[0]:
            kind = {"kind": error.kind} if error.kind else {}
            _print_json({"ok": False, "error": error.message, "next": error.next_command, **kind, **error.details})
        else:
            print(f"error: {error.message}\nnext: {error.next_command}", file=sys.stderr)
        return GONE_EXIT if error.kind == GONE else 2
    except KeyboardInterrupt:
        return 130
    except Terminated as ended:
        return 128 + ended.signum
