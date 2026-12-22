# ===- runtime_fixture.py --------------------------------------------------===
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause.
# For more license information:
# https://github.com/qualcomm/hexagon-mlir/LICENSE.txt
#
# ===------------------------------------------------------------------------===

import json
import os
from pathlib import Path

from triton.backends.qcom_hexagon_backend.compiler import HexagonOptions
from triton.backends.qcom_hexagon_backend.mlir_launcher import MLIRHexagonLauncher


def run_lwp_fixture(fixture_directory, tmp_path, kernel_name, option_overrides=None):
    """Compile, execute, and return the LWP JSON emitted by a fixture kernel."""
    fixture_directory = Path(fixture_directory)
    options = HexagonOptions().__dict__.copy()
    options["enableLWP"] = True
    if option_overrides:
        options.update(option_overrides)
    options = {key: str(value) for key, value in options.items()}

    previous_dump_dir = os.environ.get("HEXAGON_MLIR_DUMP_DIR")
    os.environ["HEXAGON_MLIR_DUMP_DIR"] = str(tmp_path)
    try:
        MLIRHexagonLauncher.run_mlir_with_custom_cpp_wrapper(
            str(fixture_directory / "input.mlir"),
            str(fixture_directory / "wrapper.cpp"),
            validate_result=False,
            options=options,
            func_name=kernel_name,
        )
    finally:
        if previous_dump_dir is None:
            del os.environ["HEXAGON_MLIR_DUMP_DIR"]
        else:
            os.environ["HEXAGON_MLIR_DUMP_DIR"] = previous_dump_dir

    captures = list(tmp_path.glob(f"{kernel_name}-*/lwp.json"))
    assert len(captures) == 1, f"Expected one LWP capture, found {captures}"
    return captures[0], json.loads(captures[0].read_text())
