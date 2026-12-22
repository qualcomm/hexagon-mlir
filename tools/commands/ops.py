# ===- commands/ops.py -----------------------------------------------------===
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause.
# For more license information:
#   https://github.com/qualcomm/hexagon-mlir/LICENSE.txt
#
# ===------------------------------------------------------------------------===

import logging
import shutil
import sys
import textwrap
from argparse import Namespace, _SubParsersAction
from pathlib import Path

from ..lib import InductorKernelAnalysis
from . import DEFAULT_FORMAT, command_callback

log = logging.getLogger(__name__)

# ===------------------------------------------------------------------------===
# IMPLEMENTATION
# ===------------------------------------------------------------------------===


def register(subcommands: _SubParsersAction) -> None:
    parser = subcommands.add_parser(
        "ops",
        help="Analyze Triton kernels that did not fall back to eager mode in inductor output_code.py files.",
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
        choices={"rich", "table", "short"},
        help="Output format.",
    )
    parser.add_argument(
        "paths",
        nargs="+",
        type=Path,
        help="Paths to output_code.py files or directories to search recursively.",
    )
    command_callback(parser)(command_ops)


def _indented(text: str, indent: str = "    ") -> str:
    width = shutil.get_terminal_size((80, 24)).columns
    return textwrap.fill(
        text, width=width, initial_indent=indent, subsequent_indent=indent
    )


def _ops_line(ops: list[str]) -> str:
    if not ops:
        return "(none)"
    return ", ".join(ops)


def _ops_counts_line(ops: list[tuple[str, int]]) -> str:
    if not ops:
        return "(none)"
    return ", ".join(op for op, _ in ops)


def _ops_line_rich(ops: list[str]) -> str:
    if not ops:
        return "(none)"
    return ", ".join(f"[dim]{op}[/]" for op in ops)


def _ops_counts_line_rich(ops: list[tuple[str, int]]) -> str:
    if not ops:
        return "(none)"
    return ", ".join(f"[dim]{op}[/]" for op, _ in ops)


def ops_display_table(
    groups: list[tuple[Path, list[InductorKernelAnalysis]]],
    *,
    verbose: int,
) -> None:
    for i, (arg, results) in enumerate(groups):
        print(f"{arg}")
        for j, result in enumerate(results):
            rel = result.path.relative_to(arg) if arg.is_dir() else result.path
            last_file = j == len(results) - 1
            file_prefix = "└── " if last_file else "├── "
            child_prefix = "    " if last_file else "│   "
            print(f"{file_prefix}{rel}")

            sections: list[tuple[str, str]] = []
            if verbose >= 1:
                if not result.kernels:
                    sections.append(("Triton kernels", "(none)"))
                else:
                    for kernel in result.kernels:
                        sections.append(
                            (
                                "Triton kernels",
                                f"{kernel.name} ({kernel.launches} launches): {_ops_line(kernel.ops)}",
                            )
                        )
            else:
                sections.append(("Triton kernels", _ops_line(result.all_ops)))
            sections.append(
                ("Extern (ATen) kernels", _ops_counts_line(result.extern_ops))
            )
            sections.append(
                ("Eager fallback ops", _ops_counts_line(result.fallback_ops))
            )

            for k, (label, value) in enumerate(sections):
                last_section = k == len(sections) - 1
                section_prefix = child_prefix + ("└── " if last_section else "├── ")
                value_prefix = child_prefix + ("    " if last_section else "│   ")
                print(f"{section_prefix}{label}")
                print(f"{value_prefix}{value}")

        if i < len(groups) - 1:
            print()


def ops_display_short(
    groups: list[tuple[Path, list[InductorKernelAnalysis]]],
    *,
    verbose: int,
) -> None:
    all_triton: set[str] = set()
    all_extern: set[str] = set()
    all_fallback: set[str] = set()
    for _, results in groups:
        for result in results:
            all_triton.update(result.all_ops)
            all_extern.update(op for op, _ in result.extern_ops)
            all_fallback.update(op for op, _ in result.fallback_ops)
    print("Triton kernels:")
    print(_indented(_ops_line(sorted(all_triton))))
    print("Extern (ATen) kernels:")
    print(_indented(_ops_line(sorted(all_extern))))
    print("Eager fallback ops:")
    print(_indented(_ops_line(sorted(all_fallback))))


def ops_display_rich(
    groups: list[tuple[Path, list[InductorKernelAnalysis]]],
    *,
    verbose: int,
) -> None:
    from rich import print
    from rich.tree import Tree

    for i, (arg, results) in enumerate(groups):
        tree = Tree(f"[bold cyan]{arg}[/]")

        for result in results:
            rel = result.path.relative_to(arg) if arg.is_dir() else result.path
            file_node = tree.add(f"[bold cyan]{rel}[/]")

            if verbose >= 1:
                triton_node = file_node.add("Triton kernels")
                if not result.kernels:
                    triton_node.add("(none)")
                else:
                    for kernel in result.kernels:
                        kernel_node = triton_node.add(
                            f":zap: [italic yellow]{kernel.name}[/] ({kernel.launches} launches)"
                        )
                        kernel_node.add(_ops_line_rich(kernel.ops))
            else:
                triton_node = file_node.add("Triton kernels")
                triton_node.add(_ops_line_rich(result.all_ops))

            extern_node = file_node.add("Extern (ATen) kernels")
            extern_node.add(_ops_counts_line_rich(result.extern_ops))
            fallback_node = file_node.add("Eager fallback ops")
            fallback_node.add(_ops_counts_line_rich(result.fallback_ops))

        print(tree)
        if i < len(groups) - 1:
            print()


def command_ops(args: Namespace) -> None:
    """Analyze Triton kernels that did not fall back to eager mode in inductor output_code.py files."""
    log.info("Started `ops` command.")

    groups: list[tuple[Path, list[InductorKernelAnalysis]]] = []
    for path in args.paths:
        if path.is_file():
            files = [path]
        elif path.is_dir():
            files = sorted(path.rglob("torch_compile_debug/**/output_code.py"))
        else:
            log.warning("Path '%s' is neither file nor directory, skipping.", path)
            continue

        groups.append((path, [InductorKernelAnalysis(f) for f in files]))

    if len(groups) == 0:
        log.warning("No output_code.py files found.")
        sys.exit(1)

    display = {
        "table": ops_display_table,
        "rich": ops_display_rich,
        "short": ops_display_short,
    }.get(args.format)

    if display is None:
        log.error("Unexpected format: %s", args.format)
        sys.exit(1)

    display(groups, verbose=args.verbose)

    log.info("Finished `ops` command.")
