# ===- run.py ---------------------------------------------------------------===
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause.
# For more license information:
#   https://github.com/qualcomm/hexagon-mlir/LICENSE.txt
#
# ===------------------------------------------------------------------------===

import logging
import os
import shlex
import sys
import time
from argparse import ArgumentParser, Namespace
from datetime import timedelta
from pathlib import Path

try:
    from rich import print as rprint
    from rich.markup import escape
    from rich.panel import Panel

    _RICH = True
except ImportError:
    _RICH = False

from .lib import (
    Err,
    Ok,
    Runner,
    float_range,
    int_range,
    key_value,
    mount_spec,
    parse_args,
)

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
# GLOBALS
# ===------------------------------------------------------------------------===

CWD = Path.cwd()

DEFAULT_PYTEST_ARGS = os.environ.get("PYTEST_ARGS", "--no-header -v -rfsE")

LOG_LEVELS = {
    "debug",
    "info",
    "warning",
    "error",
}

# ===------------------------------------------------------------------------===
# COMMAND-LINE INTERFACE
# ===------------------------------------------------------------------------===

cli = ArgumentParser(prog="Runner", description="Run Pytest with Docker or locally.")

cli.add_argument(
    "--no-docker",
    action="store_true",
    help="Run pytest directly on the host instead of in Docker.",
)
cli.add_argument(
    "-n",
    "--dry-run",
    action="store_true",
    help="Print the command without executing it.",
)
cli.add_argument(
    "-d",
    "--dump-mlir",
    action="store_true",
    help="Dump MLIR after each pass via MLIR_ENABLE_DUMP=1.",
)
cli.add_argument(
    "-v",
    "--verbose",
    action="count",
    default=0,
    help="Increase verbosity. Use -vv for INFO, -vvv for DEBUG.",
)
cli.add_argument(
    "-l",
    "--log-level",
    choices=LOG_LEVELS,
    default=None,
    metavar="LEVEL",
    help=f"Set loglevel inside the container, choose from: {', '.join(LOG_LEVELS)}",
)
cli.add_argument(
    "-D",
    "--debug-only",
    type=str,
    default=None,
    metavar="LIST",
    help="Enables LLVM/MLIR debug prints via TRITON_LLVM_DEBUG_ONLY. Accepts comma-separated list.",
)
cli.add_argument(
    "--pytorch",
    type=Path,
    default=None,
    metavar="PATH",
    help="Path to PyTorch.",
)
cli.add_argument(
    "--pytorch-build-tools",
    type=Path,
    default=None,
    metavar="PATH",
    help="Path to pytorch_build_tools directory.",
)
cli.add_argument(
    "--skip-checks",
    action="store_true",
    help="Skip path existence checks (downgrade errors to warnings).",
)

# ===-- Pytest-related Options ----------------------------------------------===

pytest_opts = cli.add_argument_group("PYTEST OPTIONS")

pytest_opts.add_argument(
    "-f",
    "--last-failed",
    action="store_true",
    help="Pass --last-failed to pytest to rerun only previously failed tests.",
)
pytest_opts.add_argument(
    "--exception-summary",
    action="store_true",
    help="Show exception summary at the end of test run.",
)
pytest_opts.add_argument(
    "--skip-passed",
    action="store_true",
    help="Deselect all tests that previously passed.",
)
pytest_opts.add_argument(
    "--skip-failed",
    action="store_true",
    help="Skip tests that previously failed.",
)
pytest_opts.add_argument(
    "--skip-failed-with",
    type=str,
    default=None,
    metavar="EXCEPTIONS",
    help="Skip tests that previously failed with one of the errors in comma-separated list.",
)
pytest_opts.add_argument(
    "--skip-failed-except",
    type=str,
    default=None,
    metavar="EXCEPTIONS",
    help="Skip all previously failed tests except those with one of the errors in comma-separated list.",
)
pytest_opts.add_argument(
    "--skip-first",
    type=int_range(1),
    default=None,
    metavar="N",
    help="Skip the first N tests.",
)
pytest_opts.add_argument(
    "--stop-after",
    type=int_range(1),
    default=None,
    metavar="N",
    help="Stop the session after N tests have finished.",
)
pytest_opts.add_argument(
    "-o",
    "--output",
    type=Path,
    default=None,
    help="Output path passed to the container via PYTEST_OUTPUT.",
)
pytest_opts.add_argument(
    "-P",
    "--pytest-args",
    type=str,
    default=DEFAULT_PYTEST_ARGS,
    metavar="ARGS",
    help=f"Extra arguments forwarded to pytest (default: '{DEFAULT_PYTEST_ARGS}').",
)
pytest_opts.add_argument(
    "-m",
    "--pytest-marker",
    type=str,
    default=None,
    metavar="EXPR",
    help="Pytest marker expression passed via -m (e.g. 'block and f32').",
)
pytest_opts.add_argument(
    "-k",
    "--pytest-expr",
    type=str,
    default=None,
    metavar="EXPR",
    help="Pytest expression passed via -k (e.g. 'layer_norm').",
)
pytest_opts.add_argument(
    "--maxfail",
    type=int_range(1),
    default=None,
    metavar="N",
    help="Stop after N failures (forwarded to pytest as --maxfail).",
)
pytest_opts.add_argument(
    "--reset-delay",
    type=float_range(0.0),
    default=None,
    metavar="N",
    help="Sleep N seconds after a test fails with error 500.",
)

# ===-- Docker-related Options ----------------------------------------------===

docker_opts = cli.add_argument_group("DOCKER OPTIONS")

docker_opts.add_argument(
    "-e",
    "--env",
    type=key_value,
    action="append",
    default=[],
    metavar="KEY=VAL",
    help="Extra environment variable to pass into the container as KEY=VALUE. "
    "Can be repeated.",
)
docker_opts.add_argument(
    "--mount",
    type=mount_spec,
    action="append",
    default=[],
    metavar="SRC[:DST]",
    help="Extra path to mount into the container as SRC or SRC:DST. Can be repeated.",
)
docker_opts.add_argument(
    "-q",
    "--device",
    type=int_range(0),
    default=0,
    metavar="N",
    help="Accelerator device index to map into the container (default: 0).",
)
docker_opts.add_argument(
    "-i",
    "--image",
    type=str,
    default=None,
    metavar="NAME",
    help="Docker image to use (default: PyTorch-pinned SDK and Docker versions)",
)
docker_opts.add_argument(
    "-E",
    "--env-file",
    type=Path,
    action="append",
    default=None,
    metavar="PATH",
    help="Path to a .env file with PYTORCH, PYTORCH_BUILD_TOOLS, and other variables "
    "(default: .env in the current directory).",
)
docker_opts.add_argument(
    "--pyver",
    choices={"3.12"},
    default="3.12",
    help="Python version used to select the Docker image (default: 3.12).",
)

# ===-- Positional arguments ------------------------------------------------===

cli.add_argument(
    "testspec",
    nargs="*",
    type=str,
    default=[],
    help="Pytest test specifications to run (e.g. tests/test_foo.py::test_bar).",
)


# ===------------------------------------------------------------------------===
# UTILITY
# ===------------------------------------------------------------------------===


def print_runner(runner: Runner, args: Namespace):
    command = shlex.join(runner.command)
    title = runner.display_name

    if args.verbose >= 1 or args.dry_run:
        print(command)
        return

    if _RICH:
        panel = Panel(escape(command), title=title, title_align="left", expand=True)
        rprint(panel)
    else:
        print(f"::: Running: {command}")
    print()


def print_elapsed(elapsed: float):
    delta = timedelta(seconds=int(elapsed))
    print()
    if _RICH:
        rprint(
            f"[bold]Elapsed time:[/bold] [cyan]{elapsed:.3f}s[/cyan] [dim]({delta})[/dim]"
        )
    else:
        print(f"::: Elapsed time: {elapsed:.3f}s ({delta})")


# ===------------------------------------------------------------------------===
# MAIN
# ===------------------------------------------------------------------------===


def command_run(args: Namespace) -> int:
    setup = prepare_run(args)
    if setup.is_err():
        log.error("%s", setup.unwrap_err())
        return 1

    config, runner = setup.unwrap()
    configure_runner(runner, args, config)

    runner.args(*build_command(args))
    print_runner(runner, args)

    elapsed = time.perf_counter()
    result = runner.execute(dry_run=args.dry_run)
    print_elapsed(time.perf_counter() - elapsed)

    match result:
        case Err(code):
            log.error("Runner command failed with code=%s", code)
            return code
        case Ok(_):
            return 0


def main():
    args = parse_args(cli, sys.argv[1:])

    if args.verbose >= 2:
        logging.getLogger().setLevel("INFO")
    if args.verbose >= 3:
        logging.getLogger().setLevel("DEBUG")

    log.info("Script started at %s", __file__)

    if args.dry_run:
        log.info("Running in dry-run mode.")

    if args.skip_checks:
        log.info("Skipping check for path existence.")

    if isinstance(args.pytest_args, str):
        args.pytest_args = shlex.split(args.pytest_args)

    if args.env_file is None:
        args.env_file = [CWD / ".env"]

    for env_file in args.env_file:
        if not env_file.is_file():
            log.warning("Environment file does not exist: %s", env_file)

    args.env_file = [f for f in args.env_file if f.exists()]

    log.info("Using env-files: %s", args.env_file)

    if len(args.testspec) == 0:
        if args.output is not None:
            log.warning("Specified --output (%s) but no testspec.", args.output)
        if args.last_failed:
            log.warning("Specified --last-failed but no testspec.")
        if args.exception_summary:
            log.warning("Specified --exception-summary but no testspec.")
        if args.pytest_marker is not None:
            log.warning(
                "Specified Pytest marker expression (%r) but no testspec.",
                args.pytest_marker,
            )
        if args.pytest_expr is not None:
            log.warning(
                "Specified Pytest expression (%r) but no testspec.",
                args.pytest_expr,
            )
        if args.skip_passed:
            log.warning("Specified --skip-passed but no testspec.")
        if args.skip_failed:
            log.warning("Specified --skip-failed but no testspec.")
        if args.skip_failed_with is not None:
            log.warning(
                "Specified --skip-failed-with (%r) but no testspec.",
                args.skip_failed_with,
            )
        if args.skip_failed_except is not None:
            log.warning(
                "Specified --skip-failed-except (%r) but no testspec.",
                args.skip_failed_except,
            )
        if args.skip_first:
            log.warning("Specified --skip-first (%d) but no testspec.", args.skip_first)
        if args.stop_after is not None:
            log.warning("Specified --stop-after (%d) but no testspec.", args.stop_after)
        if args.maxfail is not None:
            log.warning("Specified --maxfail (%d) but no testspec.", args.maxfail)
        if args.reset_delay is not None and args.reset_delay > 0:
            log.warning(
                "Specified --reset-delay (%.1f) but no testspec.",
                args.reset_delay,
            )

    if args.skip_passed and args.skip_failed:
        log.warning(
            "--skip-passed and --skip-failed are both set: all tests will be deselected."
        )

    if len(args.testspec) > 0 and len(args.extra) > 0:
        log.warning(
            "Specified both testspecs and extra arguments, ignoring extra arguments."
        )

    code = command_run(args=args)
    log.info("Script ended with code=%s.", code)
    return code


if __name__ == "__main__":
    sys.exit(main())
