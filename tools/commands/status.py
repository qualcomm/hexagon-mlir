# ===- commands/status.py --------------------------------------------------===
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause.
# For more license information:
#   https://github.com/qualcomm/hexagon-mlir/LICENSE.txt
#
# ===------------------------------------------------------------------------===

import logging
import os
import re
import subprocess
import sys
from argparse import Namespace, _SubParsersAction
from pathlib import Path

from ..lib import LogFile, Ok
from . import DEFAULT_FORMAT, command_callback, plain_table

log = logging.getLogger(__name__)

# ===------------------------------------------------------------------------===
# GLOBALS
# ===------------------------------------------------------------------------===

COLUMN_NAMES = {
    "outcome",
    "nodeid",
    "elapsed",
    "error",
    "testfile",
    "logfile",
    "message",
    "location",
    "context",
    "passes",
}

# ===------------------------------------------------------------------------===
# IMPLEMENTATION
# ===------------------------------------------------------------------------===


def register(subcommands: _SubParsersAction) -> None:
    parser = subcommands.add_parser(
        "status",
        help="Get information about test execution status.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="count",
        default=0,
        help="Increase verbosity level.",
    )
    parser.add_argument(
        "-r",
        "--recursive",
        action="store_true",
        help="Recursively search for log files in subdirectories.",
    )
    parser.add_argument(
        "-F",
        "--filter",
        type=str,
        action="append",
        default=None,
        metavar="REGEX",
        help="Filter tests by name regex (can be specified multiple times; all must match).",
    )
    parser.add_argument(
        "-f",
        "--format",
        type=str,
        default=DEFAULT_FORMAT,
        choices={"rich", "table", "csv", "short"},
        help="Output format.",
    )
    parser.add_argument(
        "-c",
        "--columns",
        type=str,
        default="outcome,nodeid,error",
        metavar="LIST",
        help="Comma-separated list of columns to show: outcome, nodeid, error, testfile, logfile, message, location, context, passes (default: outcome,nodeid,error).",
    )
    parser.add_argument(
        "-s",
        "--sort",
        action="store_true",
        help="Sort tests alphabetically before displaying.",
    )
    parser.add_argument(
        "-O",
        "--outcome",
        type=str.upper,
        choices={"PASSED", "FAILED", "SKIPPED"},
        default=None,
        help="Filter tests by outcome.",
    )
    parser.add_argument(
        "--edit",
        action="store_true",
        help="Open collected log files in $EDITOR (read-only if supported).",
    )
    parser.add_argument(
        "paths",
        nargs="+",
        type=Path,
        help="Paths to log files or directories to check.",
    )
    command_callback(parser)(command_status)


def status_collect_dir(path: Path, *, args: Namespace) -> list[LogFile]:
    log.debug("status_collect_dir: %s.", path)
    glob = path.rglob if args.recursive else path.glob
    files = list(glob("*.log"))

    if not files:
        log.warning("No log files found under '%s'.", path)
        return []

    rows = []
    for file in files:
        match LogFile.load(file):
            case Ok(row):
                rows.append(row)
    return rows


def _status_row(row: LogFile, columns: list[str]) -> list[str]:
    def get(col):
        if col == "outcome":
            return row.outcome
        if col == "nodeid":
            return row.test_id
        if col == "elapsed":
            return f"{row.elapsed:.2f}s" if row.elapsed is not None else "-"
        if col == "error":
            return row.exception or "-"
        if col == "testfile":
            return row.test_file or "-"
        if col == "logfile":
            return str(row.path)
        if col == "message":
            return row.message or "-"
        if col == "location":
            if row.location is None:
                return "-"
            path, _, lineno = row.location.rpartition(":")
            return f"{Path(path).name}:{lineno}"
        if col == "context":
            return row.context or "-"
        if col == "passes":
            return str(len(row.dump.passes))
        return "-"

    return [get(c) for c in columns]


def status_display_table(rows: list[LogFile], *, columns: list[str]) -> None:
    plain_table([c.upper() for c in columns], [_status_row(r, columns) for r in rows])


def status_display_csv(rows: list[LogFile], *, columns: list[str]) -> None:
    print(",".join(columns))
    for row in rows:
        print(",".join(_status_row(row, columns)))


def status_display_rich(rows: list[LogFile], *, columns: list[str]) -> None:
    from rich import box, print
    from rich.markup import escape
    from rich.table import Table

    n_failed = sum(r.outcome == "FAILED" for r in rows)
    n_passed = sum(r.outcome == "PASSED" for r in rows)
    n_skipped = sum(r.outcome == "SKIPPED" for r in rows)
    table = Table(
        box=box.SIMPLE,
        caption=f"Total: {len(rows)} / Passed: {n_passed} / Skipped: {n_skipped} / Failed: {n_failed}",
    )
    for col in columns:
        table.add_column(col.upper())

    for row in rows:
        cells = []
        for col, val in zip(columns, _status_row(row, columns)):
            if col == "outcome":
                val = f"[red]{val}[/]" if val == "FAILED" else f"[green]{val}[/]"
            else:
                val = escape(val)
            cells.append(val)
        table.add_row(*cells)

    print(table)


def status_display_short(rows: list[LogFile], *, columns: list[str]) -> None:
    total = len(rows)
    n_passed = sum(r.outcome == "PASSED" for r in rows)
    n_skipped = sum(r.outcome == "SKIPPED" for r in rows)
    n_failed = sum(r.outcome == "FAILED" for r in rows)

    def pct(n: int) -> float:
        return (100 * n / total) if total else 0.0

    print(f"Total   : {total  :5}")
    print(f"Passed  : {n_passed:5} ({pct(n_passed) :6.2f}%)")
    print(f"Skipped : {n_skipped:5} ({pct(n_skipped):6.2f}%)")
    print(f"Failed  : {n_failed:5} ({pct(n_failed) :6.2f}%)")


def edit_files(paths: list[Path], readonly: bool = False) -> None:
    if not (editor := os.environ.get("EDITOR")):
        log.error("Failed to edit, $EDITOR is not set.")
        sys.exit(1)

    name = Path(editor).name
    cmd = [editor]
    if readonly and name in {"vim", "nvim", "vi", "view"}:
        cmd.append("-R")
    cmd.extend(str(p) for p in paths)

    subprocess.run(cmd, check=False)


def command_status(args: Namespace) -> None:
    """Get information about test execution status."""
    log.info("Started `status` command.")

    rows = []
    for path in args.paths:
        if path.is_file():
            match LogFile.load(path):
                case Ok(row):
                    rows.append(row)
        elif path.is_dir():
            rows.extend(status_collect_dir(path, args=args))
        else:
            log.warning("Path '%s' is neither file nor directory, skipping.", path)

    if args.filter is not None:
        patterns = [re.compile(f) for f in args.filter]
        rows = [r for r in rows if all(p.search(r.test_id) for p in patterns)]

    if args.outcome is not None:
        rows = [r for r in rows if r.outcome == args.outcome]

    if args.sort:
        rows = sorted(rows, key=lambda r: r.test_id)

    columns = [c.strip() for c in args.columns.split(",")]
    invalid = [c for c in columns if c not in COLUMN_NAMES]
    if invalid:
        log.error("Unknown columns: %s. Valid: %s", invalid, sorted(COLUMN_NAMES))
        sys.exit(1)

    if len(rows) == 0:
        log.error("No files to display.")
        sys.exit(1)

    if args.edit:
        edit_files([r.path for r in rows], readonly=True)
        return

    display = {
        "table": status_display_table,
        "rich": status_display_rich,
        "csv": status_display_csv,
        "short": status_display_short,
    }.get(args.format)

    if display is None:
        log.error("Unexpected format: %s", args.format)
        sys.exit(1)

    display(rows, columns=columns)

    log.info("Finished `status` command.")
