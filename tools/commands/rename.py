# ===- commands/rename.py --------------------------------------------------===
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause.
# For more license information:
#   https://github.com/qualcomm/hexagon-mlir/LICENSE.txt
#
# ===------------------------------------------------------------------------===

import json
import logging
import re
from argparse import Namespace, _SubParsersAction
from pathlib import Path

from ..lib import LogFile, Ok, TraceFile
from . import RE_FILENAME, command_callback

log = logging.getLogger(__name__)

RE_KERNEL_EVENT = re.compile(r"^(?P<prefix>.*)_kernel_(?P<hash>[0-9a-fA-F]+)$")
RE_EXECUTING_KERNEL = re.compile(r"Executing kernel:\s*(?P<name>[^\s\[]+)")

# ===------------------------------------------------------------------------===
# IMPLEMENTATION
# ===------------------------------------------------------------------------===


def register(subcommands: _SubParsersAction) -> None:
    parser = subcommands.add_parser(
        "rename",
        help="Remove profiling suffix from trace file names.",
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
        help="Recursively search for files in subdirectories.",
    )
    parser.add_argument(
        "-n",
        "--dry-run",
        action="store_true",
        help="Print actions without executing them.",
    )
    parser.add_argument(
        "-l",
        "--logs",
        action="store_true",
        help="Also move .log files into a `logs/` subdirectory.",
    )
    parser.add_argument(
        "paths",
        nargs="+",
        type=Path,
        help="Paths to files or directories to rename.",
    )
    command_callback(parser)(command_rename)


def rename_collect_files(path: Path, args: Namespace) -> list[Path]:
    glob = path.glob
    if args.recursive:
        glob = path.rglob

    filenames = []
    filenames.extend(glob("*.json"))
    if args.logs:
        filenames.extend(glob("*.log"))

    return filenames


def _trace_prefix(path: Path) -> str:
    if match := RE_FILENAME.match(path.name):
        return match.group("prefix")
    return path.stem


def _trace_log_path(path: Path) -> Path:
    trace_name = _trace_prefix(path)
    log_name = trace_name.removesuffix("_triton")
    return path.parent / f"test_{log_name}.log"


def _kernel_names(path: Path) -> list[str]:
    log_path = _trace_log_path(path)
    if not log_path.is_file():
        log.warning("No corresponding log file found for '%s': %s", path, log_path)
        return []

    match LogFile.load(log_path):
        case Ok(log_file):
            pass
        case _:
            log.warning("Could not parse corresponding log file '%s'", log_path)
            return []

    names = []
    try:
        for line in log_file.path.read_text(errors="replace").splitlines():
            if match := RE_EXECUTING_KERNEL.search(line):
                name = match.group("name")
                if name not in names:
                    names.append(name)
    except OSError as error:
        log.warning("Could not read log file '%s': %s", log_path, error)
        return []

    if not names:
        log.warning("No 'Executing kernel' messages found in '%s'", log_path)
    return names


def _rename_trace_events(path: Path, *, args: Namespace) -> bool:
    if not _trace_prefix(path).endswith("_triton"):
        return False

    match TraceFile.load(path):
        case Ok(trace):
            data = trace.data
        case _:
            return False

    if not isinstance(data, dict):
        log.warning("Trace file does not contain a JSON object: %s", path)
        return False

    events = data.get("traceEvents")
    if not isinstance(events, list):
        log.warning("Trace file has no traceEvents list: %s", path)
        return False

    hashed_names = []
    hashes = set()
    for event in events:
        if not isinstance(event, dict):
            continue
        name = event.get("name")
        if not isinstance(name, str) or not name.startswith("C-Exec"):
            continue
        match = RE_KERNEL_EVENT.match(name)
        if match and match.group("hash") not in hashes:
            hashes.add(match.group("hash"))
            hashed_names.append((name, match.group("hash")))

    if not hashed_names:
        log.debug("Renamed 0 events in trace file '%s'", path)
        return False

    kernel_names = _kernel_names(path)
    if not kernel_names:
        log.debug("Renamed 0 events in trace file '%s'", path)
        return False
    if len(kernel_names) < len(hashed_names):
        log.warning(
            "Found %d trace kernel ids but only %d kernel names in '%s'",
            len(hashed_names),
            len(kernel_names),
            _trace_log_path(path),
        )

    replacements = {
        old: f"C-Exec_{kernel_names[index]}"
        for index, (old, _) in enumerate(hashed_names)
        if index < len(kernel_names)
    }
    renamed = 0
    for event in events:
        if not isinstance(event, dict):
            continue
        name = event.get("name")
        if name in replacements:
            event["name"] = replacements[name]
            renamed += 1

    if renamed:
        for old, new in replacements.items():
            if old != new:
                log.debug("Rename event %s -> %s in %s", old, new, path)
        if not args.dry_run:
            path.write_text(json.dumps(data, separators=(",", ":")) + "\n")

    log.debug("Renamed %d events in trace file '%s'", renamed, path)
    return renamed > 0


def rename_json(path: Path, *, args: Namespace) -> int:
    changed = _rename_trace_events(path, args=args)

    if match := RE_FILENAME.match(path.name):
        prefix = match.group("prefix")
        new = path.with_stem(prefix)
        if args.dry_run or args.verbose >= 1:
            print(f"mv {path} {new}")
        if not args.dry_run:
            path.rename(new)
        changed = True

    return int(changed)


def rename_log(path: Path, *, args: Namespace) -> int:
    if path.parent.name == "logs":
        return 0

    logs = path.parent / "logs"
    new = logs / path.name

    if args.dry_run or args.verbose >= 1:
        print(f"mv {path} {new}")

    if not args.dry_run:
        logs.mkdir(exist_ok=True)
        path.rename(new)

    return 1


def rename_file(path: Path, *, args: Namespace) -> int:
    if path.suffix == ".json":
        return rename_json(path, args=args)

    if path.suffix == ".log":
        return rename_log(path, args=args)

    return 0


def rename_dir(path: Path, *, args: Namespace) -> int:
    files = rename_collect_files(path, args)
    count = 0

    if len(files) == 0:
        log.warning("No relevant files found under '%s'.", path)
        return 0

    for file in files:
        count += rename_file(file, args=args)

    return count


def command_rename(args: Namespace) -> None:
    """Remove suffix from profiling trace names."""
    log.info("Started `rename` command.")

    count = 0

    if args.dry_run:
        print("# dry-run")

    for path in args.paths:
        if path.is_file():
            count += rename_file(path, args=args)
        elif path.is_dir():
            count += rename_dir(path, args=args)
        else:
            log.warning("Path '%s' is neither file nor directory, skipping.", path)

    if args.verbose >= 1:
        if args.dry_run:
            print(f"# Would rename {count} files.")
        else:
            print(f"# Renamed {count} files.")

    log.info("Finished `rename` command.")
