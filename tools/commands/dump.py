# ===- commands/dump.py ----------------------------------------------------===
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause.
# For more license information:
#   https://github.com/qualcomm/hexagon-mlir/LICENSE.txt
#
# ===------------------------------------------------------------------------===

import logging
from argparse import Namespace, _SubParsersAction
from pathlib import Path

from ..lib import Err, LogFileDump, Ok, Result
from . import command_callback

log = logging.getLogger(__name__)

# ===------------------------------------------------------------------------===
# IMPLEMENTATION
# ===------------------------------------------------------------------------===


def register(subcommands: _SubParsersAction) -> None:
    parser = subcommands.add_parser(
        "dump",
        help="Dump information about a specific pass from a log file.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="count",
        default=0,
        help="Increase verbosity level.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Write result to file instead of stdout.",
    )
    parser.add_argument(
        "-e",
        "--exact",
        action="store_true",
        help="Match pass name exactly instead of as a substring.",
    )
    parser.add_argument(
        "pass_name",
        type=str,
        help="Name of the pass to dump.",
    )
    parser.add_argument(
        "path",
        type=Path,
        help="Path to the log file.",
    )
    command_callback(parser)(command_dump)


def dump_find_pass(pass_name: str, path: Path, *, exact: bool) -> Result[str, str]:
    return LogFileDump(path).find(pass_name, exact=exact)


def command_dump(args: Namespace) -> None:
    """Dump information about a specific pass from a log file."""
    log.info("Started `dump` command.")

    if not args.path.is_file():
        log.error("Path '%s' is not a file.", args.path)
        return

    match dump_find_pass(args.pass_name, args.path, exact=args.exact):
        case Err(message):
            print(message + f" in '{args.path}'.")
            return
        case Ok(ir):
            if args.output:
                args.output.write_text(ir)
            else:
                print(ir)

    log.info("Finished `dump` command.")
