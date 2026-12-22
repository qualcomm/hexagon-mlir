# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

"""Single-token FP16 feed-forward down projection on DSP.

RUN_ON_SIM=0 pytest -s test/python/triton/test_decode_projection.py
"""

import pytest
import torch
import triton
import triton.language as tl
from triton.backends.qcom_hexagon_backend.driver import HexagonDriver

pytestmark = pytest.mark.dsp


@triton.jit
def decode_projection(
    X, W, Y, K: tl.constexpr, N: tl.constexpr, BK: tl.constexpr, BN: tl.constexpr
):
    rows = tl.program_id(0) * BN + tl.arange(0, BN)
    cols = tl.arange(0, BK)
    x = tl.load(X + cols, cols < K, other=0.0).to(tl.float32)
    w = tl.load(
        W + rows[:, None] * K + cols[None, :],
        (rows[:, None] < N) & (cols[None, :] < K),
        other=0.0,
    ).to(tl.float32)
    y = tl.sum(w * x[None, :], axis=1)
    tl.store(Y + rows, y, rows < N)


def test_decode_projection():
    triton.runtime.driver.set_active(HexagonDriver())
    generator = torch.Generator().manual_seed(0)
    n, k = 4096, 11008
    x = torch.randn((k,), dtype=torch.float16, generator=generator)
    w = torch.randn((n, k), dtype=torch.float16, generator=generator) * 0.02
    output = torch.full((n,), float("nan"), dtype=torch.float32)

    decode_projection[(triton.cdiv(n, 16),)](
        x, w, output, K=k, N=n, BK=triton.next_power_of_2(k), BN=16
    )

    torch.testing.assert_close(output, w.float() @ x.float(), atol=2e-3, rtol=2e-3)
