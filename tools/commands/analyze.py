# ===- commands/analyze.py -------------------------------------------------===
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
import warnings
from argparse import Namespace, _SubParsersAction
from pathlib import Path
from typing import Callable

import pandas as pd

from ..lib import Ok, TraceFile
from . import DEFAULT_FORMAT, command_callback, plain_table

log = logging.getLogger(__name__)

# ===------------------------------------------------------------------------===
# GLOBALS
# ===------------------------------------------------------------------------===

RE_KERNEL_PREFIX = re.compile(r"^.*Op\d+_")

# ===------------------------------------------------------------------------===
# IMPLEMENTATION
# ===------------------------------------------------------------------------===


def register(subcommands: _SubParsersAction) -> None:
    parser = subcommands.add_parser(
        "analyze",
        help="Get information about a profile trace.",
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
        help="Recursively search for trace files in subdirectories.",
    )
    parser.add_argument(
        "-s",
        "--sort",
        action="store_true",
        help="Sort files alphabetically before processing.",
    )
    parser.add_argument(
        "-F",
        "--filter",
        type=str,
        action="append",
        default=None,
        metavar="REGEX",
        help="Filter files by name regex (can be specified multiple times; all must match).",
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
        "--kernels",
        action="store_true",
        help="Show per-kernel timings.",
    )
    parser.add_argument(
        "-Q",
        "--query",
        type=str,
        help="Query the kernel timings DataFrame before display.",
    )
    parser.add_argument(
        "--export", action="store_true", help="Export DataFrame to a Pickle file."
    )
    parser.add_argument(
        "paths",
        nargs="+",
        type=Path,
        help="Paths to trace files or directories to analyze.",
    )
    command_callback(parser)(command_analyze)


def analyze_collect_dir(path: Path, *, args: Namespace) -> list[TraceFile]:
    log.debug("analyze_collect_dir: %s.", path)
    glob = path.rglob if args.recursive else path.glob
    files = list(glob("*.json"))

    if args.sort:
        files = sorted(files)

    if not files:
        log.warning("No trace files found under '%s'.", path)
        return []

    rows = []
    for file in files:
        match TraceFile.load(file):
            case Ok(row):
                row.path = file.relative_to(path)
                rows.append(row)
    return rows


# ===------------------------------------------------------------------------===
# DISPLAY FUNCTIONS
# ===------------------------------------------------------------------------===


def analyze_display_files_table(
    files: list[TraceFile],
    verbose: int = 0,
) -> None:
    columns = ["File", "Wall[ms]", "Kernels[ms]", "Grid", "Kind"]
    if verbose >= 1:
        columns.append("Overhead[%]")

    table = []
    for row in files:
        cells = [
            str(row.path),
            f"{row.elapsed / 1000:.3f}",
            f"{row.computation / 1000:.3f}",
            f"{row.cores:2}C/{row.threads:1}T",
            row.kind,
        ]
        if verbose >= 1:
            cells.append(f"{row.overhead * 100:.1f}")
        table.append(cells)

    plain_table(columns, table)


def analyze_display_files_csv(
    rows: list[TraceFile],
    verbose: int = 0,
) -> None:
    columns = ["file", "wall", "kernels", "cores", "threads", "kind"]
    if verbose >= 1:
        columns.append("overhead")
    print(",".join(columns))

    for row in rows:
        cells = [
            str(row.path),
            f"{row.elapsed:.2f}",
            f"{row.computation:.2f}",
            str(row.cores),
            str(row.threads),
            str(row.kind),
        ]
        if verbose >= 1:
            cells.append(f"{row.overhead:.4f}")
        print(",".join(cells))


def analyze_display_files_rich(
    files: list[TraceFile],
    verbose: int = 0,
) -> None:
    from rich import box, print
    from rich.table import Table

    table = Table(box=box.SIMPLE)
    table.add_column("File")
    table.add_column("Wall\[ms]", justify="right")
    table.add_column("Kernels\[ms]", justify="right")
    table.add_column("Grid", justify="right")
    table.add_column("Kind", justify="right")
    if verbose >= 1:
        table.add_column("Control\[ms]", justify="right")
        table.add_column("Overhead\[%]", justify="right")

    for row in files:
        cells = [
            str(row.path),
            f"{row.elapsed / 1000:.3f}",
            f"{row.computation / 1000:.3f}",
            f"{row.cores:2}C/{row.threads:1}T",
            row.kind,
        ]
        if verbose >= 1:
            cells.append(f"{row.control / 1000:.3f}")
            cells.append(f"{row.overhead * 100.0:.1f}")
        table.add_row(*cells)

    print(table)


def analyze_display_kernels_table(
    files: list[TraceFile],
    filter_fn: Callable | None = None,
    verbose: int = 0,
) -> None:
    if filter_fn is None:
        filter_fn = lambda x: x  # noqa: E731

    columns = ["Name", "NSP", "Wall[us]", "Kernel[us]"]
    if verbose >= 1:
        columns.append("Overhead[%]")

    for file in files:
        print(f"# File: {file.path}")

        if len(df := filter_fn(file.kernels)) == 0:
            log.warning("No rows do display for: %s", file.path)
            continue

        cells = []
        for row in df.itertuples():
            cells.append(
                [
                    row.name,
                    f"{row.nsp}",
                    f"{row.elapsed_wall:.2f}",
                    f"{row.elapsed_kernel:.2f}",
                ]
            )
            if verbose >= 1:
                cells[-1].append(f"{row.overhead * 100:.2f}")

        plain_table(columns, cells)


def analyze_display_kernels_csv(
    files: list[TraceFile],
    filter_fn: Callable | None = None,
    verbose: int = 0,
) -> None:
    if filter_fn is None:
        filter_fn = lambda x: x  # noqa: E731

    columns = ["file", "name", "nsp", "elapsed_wall", "elapsed_kernel"]
    if verbose >= 1:
        columns.append("overhead")
    print(",".join(columns))

    for file in files:
        df = filter_fn(file.kernels)
        if len(df) == 0:
            log.warning("No rows do display for: %s", file.path)
            continue
        df["file"] = file.path
        print(f"# {file.path!s}")
        print(df[columns].to_csv(index=False, header=False).strip())


def analyze_display_kernels_rich(
    files: list[TraceFile],
    filter_fn: Callable | None = None,
    verbose: int = 0,
) -> None:
    from rich import box, print
    from rich.rule import Rule
    from rich.table import Table

    if filter_fn is None:
        filter_fn = lambda x: x  # noqa: E731

    for file in files:
        df = filter_fn(file.kernels)

        if len(df) == 0:
            log.warning("No rows do display for: %s", file.path)
            continue

        table = Table(box=box.SIMPLE)
        table.add_column("Kernel")
        table.add_column("NSP")
        table.add_column("Wall\[us]", justify="right")
        table.add_column("Kernel\[us]", justify="right")
        if verbose >= 1:
            table.add_column("Overhead\[%]", justify="right")

        for row in df.itertuples():
            cells = [
                row.name,
                f"{row.nsp}",
                f"{row.elapsed_wall:.2f}",
                f"{row.elapsed_kernel:.2f}",
            ]
            if verbose >= 1:
                cells.append(f"{row.overhead * 100.0:.1f}")
            table.add_row(*cells)

        print(Rule(f"File: {file.path}"))
        print(table)


def analyze_display_files(
    rows: list[TraceFile],
    args: Namespace,
    patterns: list[re.Pattern],
) -> None:
    # Filter rows according to file name
    rows = [r for r in rows if all(p.search(str(r.path)) for p in patterns)]

    display = {
        "csv": analyze_display_files_csv,
        "table": analyze_display_files_table,
        "rich": analyze_display_files_rich,
    }.get(args.format)

    if display is None:
        log.error("Unexpected format: %s", args.format)
        sys.exit(1)

    display(rows, args.verbose)


def analyze_display_kernels(
    rows: list[TraceFile],
    args: Namespace,
    patterns: list[re.Pattern],
) -> None:
    display = {
        "csv": analyze_display_kernels_csv,
        "table": analyze_display_kernels_table,
        "rich": analyze_display_kernels_rich,
    }.get(args.format)

    if display is None:
        log.error("Unexpected format: %s", args.format)
        sys.exit(1)

    def filter_fn(df: pd.DataFrame) -> pd.DataFrame:
        if isinstance(query := args.query, str):
            df = df.query(query)

        if len(patterns) > 0:
            # Ignore a warning raised by Pandas when the user provides a pattern with
            # capture groups.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                mask = pd.concat(
                    [df["kernel"].str.contains(p) for p in patterns],
                    axis=1,
                ).all(axis=1)
            return df[mask]

        return df

    display(rows, filter_fn, args.verbose)


def analyze_export_files(files: list[TraceFile], kernels: bool = False):
    for file in files:
        df = file.kernels if kernels else file.df
        suffix = "kernels" if kernels else "events"
        path = Path.cwd() / f"{file.path.stem}-{suffix}.pkl"
        df.to_pickle(path)
        print(f"[*] Exported file: {path}")


def command_analyze(args: Namespace) -> None:
    """Get information about a profile trace."""
    log.info("Started `analyze` command.")

    if not args.kernels and args.query:
        log.warning("The --query option only works with --kernels.")

    rows = []
    for path in args.paths:
        if path.is_file():
            match TraceFile.load(path):
                case Ok(row):
                    rows.append(row)
        elif path.is_dir():
            rows.extend(analyze_collect_dir(path, args=args))
        else:
            log.warning("Path '%s' is neither file nor directory, skipping.", path)

    patterns = []
    if args.filter is not None:
        patterns.extend(re.compile(f) for f in args.filter)

    if args.export:
        analyze_export_files(rows, args.kernels)
    else:
        if args.kernels:
            analyze_display_kernels(rows, args, patterns)
        else:
            analyze_display_files(rows, args, patterns)

    log.info("Finished `analyze` command.")
