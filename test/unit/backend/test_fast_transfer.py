# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause.
from contextlib import nullcontext
import importlib.util
from pathlib import Path
import subprocess
import signal
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
modules = []
for name in ("adb_transfer", "fast_transfer"):
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "qcom_hexagon_backend/backend" / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    modules.append(module)
adb_transfer, transfer = modules


def inputs(directory, size, names):
    paths = [Path(directory) / name for name in names]
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as stream:
            stream.truncate(size)
    return paths


class FastTransferTests(unittest.TestCase):
    def check_selection_and_collision(self):
        with tempfile.TemporaryDirectory() as directory:
            for size in (1, 64 << 20):
                source = inputs(directory, size, ["weight.bin"])[0]
                for enabled in (False, True):
                    actual = adb_transfer.use_rsync([source], enabled)
                    self.assertEqual(actual, enabled and size >= 64 << 20)
            source = inputs(directory, 8, ["weight ' with space.bin"])[0]
            with patch.object(adb_transfer.subprocess, "run") as run:
                adb_transfer.push_files([source], "/data/local/tmp/test")
                self.assertEqual(run.call_count, 1)
                self.assertIn(str(source), run.call_args.args[0])
                other = inputs(directory, 8, ["other/" + source.name])[0]
                run.reset_mock()
                with self.assertRaises(ValueError):
                    adb_transfer.push_files([source, other], "/data/local/tmp/test")
                run.assert_not_called()

    def test_adb_transfer(self):
        self.check_selection_and_collision()
        with tempfile.TemporaryDirectory() as directory:
            paths = inputs(directory, 16 << 20, [f"weight-{i}.bin" for i in range(4)])
            for failure in (None, "status", "timeout"):
                barrier = threading.Barrier(4)
                completed = []

                def run(command, **kwargs):
                    self.assertTrue(kwargs["check"])
                    self.assertFalse(kwargs.get("shell", False))
                    barrier.wait(timeout=5)  # All four workers must start.
                    if failure and str(paths[0]) in command:
                        if failure == "timeout":
                            raise subprocess.TimeoutExpired(command, 1800)
                        raise subprocess.CalledProcessError(1, command)
                    completed.append(command)

                with (
                    self.subTest(failure=failure),
                    patch.object(adb_transfer.subprocess, "run", side_effect=run),
                ):
                    expected = (
                        self.assertRaises(
                            (subprocess.CalledProcessError, subprocess.TimeoutExpired)
                        )
                        if failure
                        else nullcontext()
                    )
                    with expected:
                        adb_transfer.push_files(paths, "/data/local/tmp/test")
                    self.assertEqual(len(completed), 3 if failure else 4)

    def test_rsync_transfer(self):
        with tempfile.TemporaryDirectory() as directory:
            source = inputs(directory, 8, ["weight with space.bin"])[0]
            for result in (0, 1, "timeout"):
                with (
                    self.subTest(result=result),
                    patch.dict(
                        transfer.os.environ,
                        {"HEXAGON_RSYNC": "/opt/rsync"} if result else {},
                        clear=True,
                    ),
                    patch.object(
                        transfer.subprocess, "check_output", return_value="rsync zstd"
                    ),
                    patch.object(transfer.subprocess, "Popen") as popen,
                    patch.object(transfer.os, "killpg") as kill,
                ):
                    process = popen.return_value.__enter__.return_value
                    process.pid = 1234
                    if result == "timeout":
                        process.wait.side_effect = [
                            subprocess.TimeoutExpired("rsync", 1860),
                            0,
                        ]
                    else:
                        process.wait.return_value = result
                    expected = (
                        self.assertRaises(
                            subprocess.TimeoutExpired
                            if result == "timeout"
                            else subprocess.CalledProcessError
                        )
                        if result
                        else nullcontext()
                    )
                    with expected:
                        transfer.push_files(
                            [source], "/data/local/tmp/test", serial="serial"
                        )
                    args = popen.call_args.args[0]
                    self.assertEqual(
                        args[0], "/opt/rsync" if result else "/usr/bin/rsync"
                    )
                    self.assertTrue(
                        {"--checksum", "--copy-links", "--from0"} <= set(args)
                    )
                    if result == "timeout":
                        kill.assert_called_once_with(1234, signal.SIGKILL)
                        self.assertEqual(
                            process.wait.call_count, 2
                        )  # Reap after killing the group.
            for destination in ("/", "/data/local/tmp/test/../other"):
                with self.assertRaises(ValueError):
                    transfer.push_files([source], destination, serial="serial")
