# Opt in with: HEXAGON_MLIR_STABLEHLO_TESTS=1 pytest -sv test/python/mlir/stablehlo/softmax/test_softmax.py
# The fixture computes row-wise softmax on a 8x16 tensor using StableHLO
# reduce, broadcast, exponential, and divide operations.

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("HEXAGON_MLIR_STABLEHLO_TESTS") != "1",
    reason="set HEXAGON_MLIR_STABLEHLO_TESTS=1 to run on-device examples",
)

from triton.backends.qcom_hexagon_backend.compiler import HexagonOptions
from triton.backends.qcom_hexagon_backend.mlir_launcher import MLIRHexagonLauncher

REPO_ROOT = Path(__file__).resolve().parents[5]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.gemma_specific_scripts.gemma_torch_xla_export.stablehlo_to_linalg import (  # noqa: E402
    lower_stablehlo_to_linalg,
)

STABLEHLO_FIXTURE = Path(__file__).with_name("softmax.mlir")
CPP_WRAPPER = Path(__file__).with_name("wrapper.cpp")


def test_stablehlo_softmax(tmp_path: Path) -> None:
    linalg_path = lower_stablehlo_to_linalg(STABLEHLO_FIXTURE, tmp_path / "linalg.mlir")
    compiler_options = {
        key: str(value) for key, value in HexagonOptions().__dict__.items()
    }
    MLIRHexagonLauncher.run_mlir_with_custom_cpp_wrapper(
        str(linalg_path),
        str(CPP_WRAPPER),
        True,
        compiler_options,
        func_name="softmax",
    )
