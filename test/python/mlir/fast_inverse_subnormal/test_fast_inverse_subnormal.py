# ===- test_fast_inverse_subnormal.py ---------------------------------------===
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause.
# For more license information:
#   https://github.com/qualcomm/hexagon-mlir/LICENSE.txt
#
# ===------------------------------------------------------------------------===
#
# Verifies that FastInversePass correctly handles subnormal and tiny-normal
# f32 dividends when the divisor sign cannot be proven at compile time.
#
# Before buildRuntimeSignTransfer, FastInversePass would fall back to the
# scalar sfrecipa path for unknown-sign divisors, which gave garbage results
# under fast-math for tiny dividends.  With buildRuntimeSignTransfer the pass
# always emits the vectorized Quake_rsqrt path, copying the sign bit of the
# divisor into the reciprocal result at runtime.
#
# The test uses runtime divisors that are both positive and negative (sign
# unknown to the compiler) and checks that every result has:
#   1. The correct sign  (sign(result) == sign(divisor), since all dividends
#      are positive)
#   2. No NaN or Inf
#   3. A magnitude that is not wildly wrong (loose 10× bound)
# ===------------------------------------------------------------------------===

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mlir_test_utils import run_mlir_kernel_test

KERNEL_NAME = "fast_inverse_subnormal_mlir"
_DIR = os.path.dirname(os.path.abspath(__file__))


def test_fast_inverse_subnormal():
    """FastInversePass handles subnormal/tiny-normal dividends with
    unknown-sign divisors via buildRuntimeSignTransfer."""
    run_mlir_kernel_test(
        kernel_name=KERNEL_NAME,
        current_file_dir=_DIR,
        validate_result=True,
    )
