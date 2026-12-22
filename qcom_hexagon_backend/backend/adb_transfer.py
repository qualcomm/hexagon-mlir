# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause.

"""Bounded, disjoint ADB file transfers for standalone device launches."""

import os
import shlex
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

_PARALLEL_MIN_BYTES = 64 << 20
_MAX_COMMAND_BYTES = 3072
_MAX_BATCH_FILES = 48


def use_rsync(paths, enabled):
    return enabled and sum(path.stat().st_size for path in paths) >= _PARALLEL_MIN_BYTES


def _run_transfers(transfer, groups):
    if len(groups) == 1:
        transfer(groups[0])
    else:
        with ThreadPoolExecutor(max_workers=len(groups)) as pool:
            list(pool.map(transfer, groups))  # Join every worker, including on failure.


def _batches(prefix, files, destination):
    prefix = [*prefix, "push"]
    base_size = sum(len(os.fsencode(arg)) + 1 for arg in [*prefix, destination])
    batch = []
    size = base_size
    for path in files:
        path_size = len(os.fsencode(path)) + 1
        if base_size + path_size > _MAX_COMMAND_BYTES:
            raise ValueError(f"ADB push path exceeds command budget: {path}")
        if batch and (
            len(batch) == _MAX_BATCH_FILES or size + path_size > _MAX_COMMAND_BYTES
        ):
            yield [*prefix, *batch, destination]
            batch, size = [], base_size
        batch.append(str(path))
        size += path_size
    if batch:
        yield [*prefix, *batch, destination]


def _prepare_transfer(local_paths, destination, host, serial):
    remote = PurePosixPath(destination)  # The caller owns the destination directory.
    if not remote.is_absolute() or ".." in remote.parts:
        raise ValueError("ADB push destination must be an absolute directory path")
    destination = str(remote).rstrip("/") + "/"
    prefix = ["adb"]
    if host:
        args = shlex.split(host)  # The executor stores '-H hostname', not just a host.
        if len(args) != 2 or args[0] != "-H" or not args[1]:
            raise ValueError("ADB host must have the form '-H hostname'")
        prefix.extend(args)
    if serial is not None:
        if not isinstance(serial, str) or not serial or serial.startswith("-"):
            raise ValueError("ADB serial must be a nonempty device identifier")
        prefix.extend(["-s", serial])

    files = {}
    for source in local_paths:
        path = Path(source).absolute()
        if not path.is_file():
            raise ValueError(f"ADB push source is not a regular file: {path}")
        if path.name in files and files[path.name][0] != path:
            raise ValueError(f"ADB push destination name collision: {path.name}")
        files[path.name] = (path, path.stat().st_size)
    return prefix, destination, list(files.values())


def _group_files(files, workers):
    workers = min(workers, len(files))
    groups = [[] for _ in range(workers)]
    totals = [0] * workers
    for path, size in sorted(
        files, key=lambda item: item[1], reverse=True
    ):  # Largest first.
        index = min(range(workers), key=totals.__getitem__)
        groups[index].append(path)
        totals[index] += size

    return groups


def push_files(local_paths, destination, *, host="", serial=None, workers=4):
    """Push regular files and join every worker before returning."""
    if (
        not isinstance(workers, int)
        or isinstance(workers, bool)
        or not 1 <= workers <= 16
    ):
        raise ValueError("ADB push workers must be an integer from 1 to 16")
    prefix, destination, files = _prepare_transfer(
        local_paths, destination, host, serial
    )
    if not files:
        return
    if sum(size for _, size in files) < _PARALLEL_MIN_BYTES:
        workers = 1
    groups = _group_files(files, workers)
    commands = [
        list(_batches(prefix, group, destination)) for group in groups
    ]  # Validate before writes.

    def transfer(group):
        for command in group:
            print(shlex.join(command), flush=True)
            subprocess.run(
                command,
                check=True,
                timeout=1800,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.STDOUT,
            )

    _run_transfers(transfer, commands)
