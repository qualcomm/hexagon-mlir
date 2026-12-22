# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause.
"""Opt-in rsync transfers. Both rsync executables are external prerequisites."""
import argparse
import os
import shlex
import signal
import subprocess
import sys
import tempfile
from pathlib import Path, PurePosixPath

if __package__:
    from . import adb_transfer
else:
    import adb_transfer


def push_files(paths, destination, *, host="", serial):
    destination = PurePosixPath(destination)
    if not str(destination).startswith("/data/local/tmp/"):
        raise ValueError("Fast transfer needs an owned /data/local/tmp directory")
    if serial is None:
        raise ValueError("Fast transfer requires an explicit Android serial")
    adb, destination, files = adb_transfer._prepare_transfer(
        paths, destination, host, serial
    )
    if not files:
        return
    rsync = os.environ.get("HEXAGON_RSYNC", "/usr/bin/rsync")
    remote = os.environ.get("HEXAGON_ANDROID_RSYNC", "/data/local/tmp/rsync")
    if not PurePosixPath(remote).is_absolute():
        raise ValueError("HEXAGON_ANDROID_RSYNC must be an absolute path")
    library_path = f"LD_LIBRARY_PATH={PurePosixPath(remote).parent}"
    for command in (
        [rsync, "--version"],
        [*adb, "exec-out", shlex.join(["env", library_path, remote, "--version"])],
    ):
        if "zstd" not in subprocess.check_output(command, text=True, timeout=30):
            raise RuntimeError(
                "Fast transfer requires host and Android rsync with zstd"
            )
    groups = adb_transfer._group_files(files, 4)
    transport = shlex.join(
        [sys.executable, str(Path(__file__).resolve()), "--adb-transport", *adb, "--"]
    )
    with tempfile.TemporaryDirectory(prefix="hexagon-rsync-") as directory:
        root = Path(directory)
        staging = root / "inputs"
        staging.mkdir()
        for path, _ in files:
            (staging / path.name).symlink_to(path)

        def transfer(index):
            manifest = root / f"files{index}"
            manifest.write_bytes(
                b"".join(os.fsencode(path.name) + b"\0" for path in groups[index])
            )
            command = [
                rsync,
                "--checksum",
                "--copy-links",
                "--times",
                "--compress",
                "--compress-choice=zstd",
                "--compress-level=1",
                "--protect-args",
                "--timeout=1200",
                "--from0",
                "--files-from=" + str(manifest),
                "--rsh=" + transport,
                "--rsync-path=" + remote,
                str(staging) + "/",
                "device:" + str(destination) + "/",
            ]
            with subprocess.Popen(command, start_new_session=True) as process:
                try:
                    result = process.wait(timeout=1860)
                except BaseException:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait()
                    raise
                if result:
                    raise subprocess.CalledProcessError(result, command)

        adb_transfer._run_transfers(
            transfer, list(range(len(groups)))
        )  # Keep staging until all streams finish.


if __name__ == "__main__" and sys.argv[1:2] == ["--adb-transport"]:
    separator = sys.argv.index("--")
    adb = sys.argv[2:separator]
    command = sys.argv[separator + 2 :]  # rsync supplies an unused hostname first.
    library_path = f"LD_LIBRARY_PATH={PurePosixPath(command[0]).parent}"
    remote = shlex.join(["timeout", "1800", "env", library_path, *command])
    os.execvp(adb[0], [*adb, "shell", "-T", "-e", "none", remote])
elif __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Push model input files to Android")
    parser.add_argument("--fast-transfer", action="store_true")
    parser.add_argument("--host", default=os.environ.get("ANDROID_HOST", ""))
    parser.add_argument("--serial", default=os.environ.get("ANDROID_SERIAL"))
    parser.add_argument("--destination", required=True)
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args()
    if not args.serial:
        parser.error("--serial or ANDROID_SERIAL is required")
    host = "-H " + shlex.quote(args.host) if args.host else ""
    if adb_transfer.use_rsync(args.files, args.fast_transfer):
        push_files(args.files, args.destination, host=host, serial=args.serial)
    else:
        adb_transfer.push_files(
            args.files, args.destination, host=host, serial=args.serial
        )
