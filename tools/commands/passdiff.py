# ===- commands/passdiff.py ------------------------------------------------===
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause.
# For more license information:
#   https://github.com/qualcomm/hexagon-mlir/LICENSE.txt
#
# ===------------------------------------------------------------------------===

import difflib
import logging
import sys
from argparse import Namespace, _SubParsersAction
from pathlib import Path

from ..lib import Err, Ok
from . import command_callback
from .dump import dump_find_pass

log = logging.getLogger(__name__)

# ===------------------------------------------------------------------------===
# GLOBALS
# ===------------------------------------------------------------------------===

RED = "\033[31m"
GREEN = "\033[32m"
CYAN = "\033[36m"
RESET = "\033[0m"

# ===------------------------------------------------------------------------===
# IMPLEMENTATION
# ===------------------------------------------------------------------------===


def register(subcommands: _SubParsersAction) -> None:
    parser = subcommands.add_parser(
        "passdiff",
        help="Diff a specific pass between two log files.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="count",
        default=0,
        help="Increase verbosity level.",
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
        help="Name of the pass to diff.",
    )
    parser.add_argument(
        "lhs",
        type=Path,
        help="Path to the first log file.",
    )
    parser.add_argument(
        "rhs",
        type=Path,
        help="Path to the second log file.",
    )
    command_callback(parser)(command_passdiff)


def command_passdiff(args: Namespace) -> None:
    """Diff a specific pass between two log files."""
    log.info("Started `passdiff` command.")

    for path in (args.lhs, args.rhs):
        if not path.is_file():
            log.error("Path '%s' is not a file.", path)
            return

    match dump_find_pass(args.pass_name, args.lhs, exact=args.exact):
        case Err(message):
            print(message + f" in '{args.lhs}'.")
            return
        case Ok(lhs_ir):
            pass

    match dump_find_pass(args.pass_name, args.rhs, exact=args.exact):
        case Err(message):
            print(message + f" in '{args.rhs}'.")
            return
        case Ok(rhs_ir):
            pass

    diff = difflib.unified_diff(
        lhs_ir.splitlines(keepends=True),
        rhs_ir.splitlines(keepends=True),
        fromfile=str(args.lhs),
        tofile=str(args.rhs),
    )
    for line in diff:
        if not sys.stdout.isatty():
            print(line, end="")
        elif line.startswith("+"):
            print(f"{GREEN}{line}{RESET}", end="")
        elif line.startswith("-"):
            print(f"{RED}{line}{RESET}", end="")
        elif line.startswith("@@"):
            print(f"{CYAN}{line}{RESET}", end="")
        else:
            print(line, end="")

    log.info("Finished `passdiff` command.")
