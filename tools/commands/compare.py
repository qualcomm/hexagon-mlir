# ===- commands/compare.py -------------------------------------------------===
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause.
# For more license information:
#   https://github.com/qualcomm/hexagon-mlir/LICENSE.txt
#
# ===------------------------------------------------------------------------===

import logging
import re
import sys
from argparse import Namespace, _SubParsersAction
from pathlib import Path

from ..lib import Ok, TraceComparison, TraceFile
from . import DEFAULT_FORMAT, RE_FILENAME, command_callback, plain_table

log = logging.getLogger(__name__)

# ===------------------------------------------------------------------------===
# GLOBALS
# ===------------------------------------------------------------------------===

RE_TRITON = re.compile(r"^(?P<base>.+)_triton$")

RE_EAGER = re.compile(r"^(?P<base>.+)_eager$")

# ===------------------------------------------------------------------------===
# IMPLEMENTATION
# ===------------------------------------------------------------------------===


def register(subcommands: _SubParsersAction) -> None:
    parser = subcommands.add_parser(
        "compare",
        help="Compare profile traces across two directories.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="count",
        default=0,
        help="Increase verbosity level.",
    )
    parser.add_argument(
        "-f",
        "--format",
        type=str,
        default=DEFAULT_FORMAT,
        choices={"rich", "table", "csv"},
        help="Output format.",
    )
    parser.add_argument(
        "-F",
        "--filter",
        type=str,
        action="append",
        default=None,
        metavar="REGEX",
        help="Filter files by regex applied to the file name (can be specified multiple times; all must match).",
    )
    parser.add_argument(
        "-m",
        "--margin",
        type=float,
        default=0.02,
        metavar="FLOAT",
        help="Margin around 1.0 within which speedup is shown without color (default: 0.02).",
    )
    parser.add_argument(
        "-b",
        "--both",
        action="store_true",
        help="Only show files present in both lhs and rhs.",
    )
    parser.add_argument(
        "--fail-on-slowdown",
        action="store_true",
        help="Exit tool with an error code if there is slowdowns.",
    )
    parser.add_argument(
        "lhs",
        type=Path,
        help="Path to the first trace directory.",
    )
    parser.add_argument(
        "rhs",
        nargs="?",
        type=Path,
        default=None,
        help="Path to the second trace directory (optional).",
    )
    command_callback(parser)(command_compare)


def compare_collect(path: Path) -> dict[str, Path]:
    result = {}
    for f in path.glob("*.json"):
        m = RE_FILENAME.match(f.name)
        key = m.group("prefix") if m else f.stem
        result[key] = f
    return result


def compare_collect_single(path: Path) -> tuple[dict[str, Path], dict[str, Path]]:
    lhs_files, rhs_files = {}, {}
    for key, f in compare_collect(path).items():
        if m := RE_EAGER.match(key):
            lhs_files[m.group("base")] = f
        elif m := RE_TRITON.match(key):
            rhs_files[m.group("base")] = f
    return lhs_files, rhs_files


def compare_build_rows(
    all_names: list[str],
    lhs_files: dict[str, Path],
    rhs_files: dict[str, Path],
) -> list[TraceComparison]:
    rows = []
    for name in all_names:
        lhs_result = TraceFile.load(lhs_files[name]) if name in lhs_files else None
        rhs_result = TraceFile.load(rhs_files[name]) if name in rhs_files else None
        match lhs_result:
            case Ok(value):
                lhs = value
            case _:
                lhs = None
        match rhs_result:
            case Ok(value):
                rhs = value
            case _:
                rhs = None
        rows.append(TraceComparison(name, lhs, rhs))
    return rows


def compare_speedup_cell(speedup: float, margin: float) -> str:
    if speedup > 1 + margin:
        return f"[green]{speedup:.2f}x[/]"
    if speedup < 1 - margin:
        return f"[red]{speedup:.2f}x[/]"
    return f"{speedup:.2f}x"


def compare_display_table(
    rows: list[TraceComparison],
    lhs_label: str,
    rhs_label: str,
    margin: float,
) -> None:
    cells = []
    for row in rows:
        lhs_cell = f"{row.lhs.elapsed/1000:.3f}" if row.lhs is not None else "-"
        rhs_cell = f"{row.rhs.elapsed/1000:.3f}" if row.rhs is not None else "-"
        speedup_cell = f"{row.speedup:.2f}x" if row.speedup is not None else "-"
        cells.append([row.name, lhs_cell, rhs_cell, speedup_cell])
    plain_table(["File", f"{lhs_label}[ms]", f"{rhs_label}[us]", "Speedup"], cells)


def compare_display_csv(
    rows: list[TraceComparison],
    lhs_label: str,
    rhs_label: str,
    margin: float,
) -> None:
    print(f"file,{lhs_label},{rhs_label},speedup")

    for row in rows:
        lhs_cell = f"{row.lhs.elapsed:.2f}" if row.lhs is not None else ""
        rhs_cell = f"{row.rhs.elapsed:.2f}" if row.rhs is not None else ""
        speedup_cell = f"{row.speedup:.4f}" if row.speedup is not None else ""
        print(f"{row.name},{lhs_cell},{rhs_cell},{speedup_cell}")


def compare_display_rich(
    rows: list[TraceComparison],
    lhs_label: str,
    rhs_label: str,
    margin: float,
) -> None:
    from rich import box, print
    from rich.table import Table

    table = Table(box=box.SIMPLE)
    table.add_column("File")
    table.add_column(f"{lhs_label}\[ms]", justify="right")
    table.add_column(f"{rhs_label}\[ms]", justify="right")
    table.add_column("Speedup", justify="right")

    for row in rows:
        lhs_cell = f"{row.lhs.elapsed/1000:.3f}" if row.lhs is not None else "-"
        rhs_cell = f"{row.rhs.elapsed/1000:.3f}" if row.rhs is not None else "-"
        speedup_cell = (
            compare_speedup_cell(row.speedup, margin)
            if row.speedup is not None
            else "-"
        )
        table.add_row(row.name, lhs_cell, rhs_cell, speedup_cell)

    print(table)


def compare_resolve_sides(
    args: Namespace,
) -> tuple[dict[str, Path], dict[str, Path], str, str]:
    if not args.lhs.is_dir():
        log.error("Path '%s' is not a directory.", args.lhs)
        sys.exit(1)

    if args.rhs is None:
        lhs_files, rhs_files = compare_collect_single(args.lhs)
        return lhs_files, rhs_files, "Eager", "Triton"

    if not args.rhs.is_dir():
        log.error("Path '%s' is not a directory.", args.rhs)
        sys.exit(1)

    return (
        compare_collect(args.lhs),
        compare_collect(args.rhs),
        args.lhs.name,
        args.rhs.name,
    )


def command_compare(args: Namespace) -> None:
    """Compare two profile traces."""
    log.info("Started `compare` command.")

    lhs_files, rhs_files, lhs_label, rhs_label = compare_resolve_sides(args)

    all_names = sorted(
        lhs_files.keys() & rhs_files.keys()
        if args.both
        else lhs_files.keys() | rhs_files.keys()
    )

    if args.filter is not None:
        patterns = [re.compile(f) for f in args.filter]
        all_names = [n for n in all_names if all(p.search(n) for p in patterns)]

    if not all_names:
        log.error("No files to compare.")
        log.info(
            "Files before filtering: %s", sorted(lhs_files.keys() | rhs_files.keys())
        )
        sys.exit(1)

    rows = compare_build_rows(all_names, lhs_files, rhs_files)

    display = {
        "table": compare_display_table,
        "rich": compare_display_rich,
        "csv": compare_display_csv,
    }.get(args.format)

    if display is None:
        log.error("Unexpected format: %s", args.format)
        sys.exit(1)

    display(rows, lhs_label, rhs_label, args.margin)

    log.info("Finished `compare` command.")

    if args.fail_on_slowdown:
        code = -1 if any(r.is_slowdown(args.margin) for r in rows) else 0
        sys.exit(code)
