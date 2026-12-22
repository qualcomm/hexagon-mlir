# ===- commands/__init__.py ------------------------------------------------===
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause.
# For more license information:
#   https://github.com/qualcomm/hexagon-mlir/LICENSE.txt
#
# ===------------------------------------------------------------------------===

"""Shared helpers used by the `tracetool` subcommand modules."""

import re
from argparse import ArgumentParser
from collections.abc import Callable

# ===------------------------------------------------------------------------===
# GLOBALS
# ===------------------------------------------------------------------------===

try:
    import rich as _rich  # noqa: F401

    RICH_AVAILABLE = True
except ImportError:
    RICH_AVAILABLE = False

DEFAULT_FORMAT = "rich" if RICH_AVAILABLE else "table"

RE_FILENAME = re.compile(r"(?P<prefix>.+)_eager:\d_\d+\_0\.json")

# ===------------------------------------------------------------------------===
# IMPLEMENTATION
# ===------------------------------------------------------------------------===


def command_callback(parser: ArgumentParser) -> Callable[[Callable], Callable]:
    def decorator(fn: Callable) -> Callable:
        parser.set_defaults(callback=fn)
        parser.description = fn.__doc__
        return fn

    return decorator


def plain_table(headers: list[str], rows: list[list[str]]) -> None:
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))
    sep = "  ".join("-" * w for w in widths)
    print("  ".join(f"{h:<{widths[i]}}" for i, h in enumerate(headers)))
    print(sep)
    for row in rows:
        print("  ".join(f"{cell:<{widths[i]}}" for i, cell in enumerate(row)))
