# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

"""Add eight-column FP32 tensors; flattening combines four rows per HVX vector.

RUN_ON_SIM=0 pytest -s test/python/triton/test_flatten_inner_loops.py
"""

import pytest
import torch
import triton
import triton.language as tl
from triton.backends.qcom_hexagon_backend.driver import HexagonDriver

pytestmark = pytest.mark.dsp


@triton.jit
def add_short_rows(X, Y, Out, ROWS: tl.constexpr, COLS: tl.constexpr):
    rows = tl.arange(0, ROWS)
    cols = tl.arange(0, COLS)
    offsets = rows[:, None] * COLS + cols[None, :]
    x = tl.load(X + offsets)
    y = tl.load(Y + offsets)
    tl.store(Out + offsets, x + y)


def test_flatten_inner_loops():
    triton.runtime.driver.set_active(HexagonDriver())
    generator = torch.Generator().manual_seed(0)
    x = torch.rand((8192, 8), dtype=torch.float32, generator=generator)
    y = torch.rand(x.shape, dtype=torch.float32, generator=generator)
    output = torch.full_like(x, float("nan"))

    add_short_rows[(1,)](x, y, output, ROWS=x.shape[0], COLS=x.shape[1])

    torch.testing.assert_close(output, x + y)
