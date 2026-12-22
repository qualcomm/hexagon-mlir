# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause.
from __future__ import annotations
import ast
from math import prod
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
import warnings

ROOT = Path(__file__).resolve().parents[3]


def load_wrappers():
    scope = {"prod": prod, "warnings": warnings}
    for filename, names in (
        (
            "hexagon_launcher_base.py",
            (
                "WrapperGeneratorStrings",
                "HexagonWrapperGenerator",
                "HexagonLauncherBase",
            ),
        ),
        (
            "triton_hexagon_launcher.py",
            (
                "TritonWrapperGeneratorStrings",
                "TritonHexagonWrapperGenerator",
            ),
        ),
    ):
        source = ROOT / "qcom_hexagon_backend/backend" / filename
        tree = ast.parse(source.read_text())
        tree.body = [
            n for n in tree.body if isinstance(n, ast.ClassDef) and n.name in names
        ]
        exec(compile(tree, filename, "exec"), scope)
    return scope


class FileIOTests(unittest.TestCase):
    def test_read_write_failure_matrix(self):
        with tempfile.TemporaryDirectory() as directory:
            stubs = Path(directory)
            (stubs / "HAP_farf.h").write_text(
                "#pragma once\n#define FARF(...) ((void)0)\n"
            )
            (stubs / "HAP_compute_res.h").write_text(
                """#pragma once
#include <cstdint>
struct compute_res_attr_t {};
inline void HAP_compute_res_attr_init(compute_res_attr_t *) {}
inline void HAP_compute_res_attr_set_vtcm_param(compute_res_attr_t *, unsigned, int) {}
inline uint32_t HAP_compute_res_acquire(compute_res_attr_t *, unsigned) { return 0; }
inline void *HAP_compute_res_attr_get_vtcm_ptr(compute_res_attr_t *) { return nullptr; }
inline int HAP_compute_res_release(uint32_t) { return 0; }
"""
            )
            executable = str(stubs / "io")
            source = ROOT / "test/unit/dsp/tensor_file_io_test.cpp"
            command = ["c++", "-std=c++17", "-Wall", "-Wextra", "-Werror"]
            command += ["-fsanitize=address,undefined", "-fno-omit-frame-pointer"]
            command += ["-I" + str(ROOT / "test/utils/dsp/include"), "-I" + directory]
            command += ["-I" + str(ROOT / "qcom_hexagon_backend/backend/include")]
            subprocess.run(command + [str(source), "-o", executable], check=True)
            subprocess.run([executable], check=True)
        self.check_wrapper_generation()

    def check_wrapper_generation(self):
        # Load actual generators without importing the native compiler extension.
        scope = load_wrappers()

        def profile(index, rank):
            value = SimpleNamespace(numpy=lambda: memoryview(b"input"))
            return SimpleNamespace(
                idx=index, rank=rank, input_type="tensor", value=value
            )

        cases = (
            ([], [profile(0, 0)], []),
            ([], [profile(0, 0), profile(1, 1)], [1]),
            ([profile(0, 0), profile(3, 1)], [], [3]),
        )
        cls = scope["HexagonWrapperGenerator"]
        wrapper = cls.__new__(cls)
        wrapper.common_strings = scope["WrapperGeneratorStrings"]()
        cls = scope["HexagonLauncherBase"]
        launcher = cls.__new__(cls)
        for inputs, outputs, expected in cases:
            with (
                self.subTest(expected=expected),
                tempfile.TemporaryDirectory() as directory,
            ):
                wrapper.input_profs, wrapper.output_profs = inputs, outputs
                writer = wrapper.generate_tensor_write_to_file_calls("case", directory)
                _, paths = launcher.generate_input_output_paths(
                    Path(directory), "case", wrapper
                )
                self.assertEqual(
                    [p.name for p in paths], [f"case_o{i}.raw" for i in expected]
                )
                self.assertEqual(writer.count("dump_to_file("), len(expected))
                for path in paths:
                    self.assertIn(str(path), writer)

        cls = scope["TritonHexagonWrapperGenerator"]
        wrapper = cls.__new__(cls)
        wrapper.input_profs, wrapper.output_profs = [profile(0, 1)], []
        wrapper.common_strings = scope["TritonWrapperGeneratorStrings"]()
        for scratch, daemon in ((0, False), (2048, False), (2048, True)):
            wrapper.scratch, wrapper.micro_daemon = scratch, daemon
            wrapper.chunked_file_loads = daemon
            read = wrapper.generate_tensor_read_from_file_calls(
                "case", "/data/local/tmp/test"
            )
            write = wrapper.generate_tensor_write_to_file_calls(
                "case", "/data/local/tmp/test"
            )
            for code in (read, write):
                self.assertEqual(
                    code.count("HAP_compute_res_release"), int(bool(scratch))
                )
            self.assertNotIn("tm.exec", read)
            if daemon:
                self.assertLess(
                    write.index("micro_daemon_teardown_helper"),
                    write.index("HAP_compute_res_release"),
                )
            if scratch:
                self.assertLess(
                    write.index("HAP_compute_res_release"), write.index("return -1;")
                )
