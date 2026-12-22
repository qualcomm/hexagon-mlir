# ===- test_fast_inverse_sign_perf.py ---------------------------------------===
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause.
# For more license information:
#   https://github.com/qualcomm/hexagon-mlir/LICENSE.txt
#
# ===------------------------------------------------------------------------===
#
# Measures the cycle overhead introduced by buildRuntimeSignTransfer in
# FastInversePass when the divisor sign cannot be proven at compile time.
#
# Two kernels are compiled into one .so:
#   known_sign:   math.absf wraps the divisor → inferSign returns Positive →
#                 FastInversePass emits  num * Quake_rsqrt(q*q)
#   unknown_sign: raw divisor tensor       → inferSign returns Unknown   →
#                 FastInversePass emits  num * signTransfer(Quake_rsqrt(q*q),q)
#                 (3 extra vector bitwise ops: vand, vand, vor)
#
# Both kernels receive identical positive-only divisors at runtime, so their
# outputs must match — the wrapper checks correctness and prints the overhead.
# ===------------------------------------------------------------------------===

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mlir_test_utils import run_mlir_kernel_test

KERNEL_NAME = "fast_inverse_sign_perf"
_DIR = os.path.dirname(os.path.abspath(__file__))


_OPTS_VECTOR = {"enableVTCMTiling": False, "outlineLinalgGeneric": False}
_OPTS_SCALAR = {"enableVTCMTiling": False, "enableFastInverse": False,
                "outlineLinalgGeneric": False}


def test_fast_inverse_sign_perf():
    """Measure overhead of buildRuntimeSignTransfer vs proven-positive divisor."""
    run_mlir_kernel_test(
        kernel_name=KERNEL_NAME,
        current_file_dir=_DIR,
        options_overrides=_OPTS_VECTOR,
        validate_result=True,
    )


def test_fast_inverse_sign_perf_scalar():
    """Same kernels compiled without FastInversePass — scalar sfrecipa baseline."""
    run_mlir_kernel_test(
        kernel_name=KERNEL_NAME,
        current_file_dir=_DIR,
        options_overrides=_OPTS_SCALAR,
        validate_result=True,
    )
