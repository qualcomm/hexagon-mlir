# ===- tracetool.py ---------------------------------------------------------===
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause.
# For more license information:
#   https://github.com/qualcomm/hexagon-mlir/LICENSE.txt
#
# ===------------------------------------------------------------------------===

import logging
from argparse import ArgumentParser

from .commands import analyze, compare, dump, ops, passdiff, rename, status

# ===------------------------------------------------------------------------===
# LOGGING
# ===------------------------------------------------------------------------===

logging.basicConfig(
    level="WARNING",
    format="[%(asctime)s.%(msecs)03d] %(levelname)-8s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

log = logging.getLogger(__name__)

# ===------------------------------------------------------------------------===
# COMMAND-LINE INTERFACE
# ===------------------------------------------------------------------------===

cli = ArgumentParser(
    prog="Trace Utilities",
    description="Collection of tools to analyze and manipulate benchmark files.",
)
subcommands = cli.add_subparsers(required=True)

analyze.register(subcommands)
status.register(subcommands)
rename.register(subcommands)
dump.register(subcommands)
passdiff.register(subcommands)
ops.register(subcommands)
compare.register(subcommands)

# ===------------------------------------------------------------------------===
# MAIN
# ===------------------------------------------------------------------------===


def main() -> None:
    args = cli.parse_args()

    if args.verbose >= 2:
        logging.getLogger().setLevel("INFO")
    if args.verbose >= 3:
        logging.getLogger().setLevel("DEBUG")

    log.info("Script started at %s", __file__)
    args.callback(args)


if __name__ == "__main__":
    main()
