# ===- test_vtcm_staging_skip_perf.py ----------------------------------===
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause.
# For more license information:
#   https://github.com/qualcomm/hexagon-mlir/LICENSE.txt
#
# ===------------------------------------------------------------------------===
"""Check pure-elementwise VTCM staging behavior through the DSP runtime.

The default launch leaves tileSizes empty, so VTCMTiling skips staging this
pure elementwise kernel. Supplying an explicit tile size forces the staged
path. Both paths should produce the same result, so this test checks
correctness on DSP.
"""

import pytest
import torch
import triton
import triton.language as tl
from triton.backends.qcom_hexagon_backend.driver import HexagonDriver

triton.runtime.driver.set_active(HexagonDriver())

_BLOCK_SIZE = 256
_NUMELS = [65536, 1048576]


@triton.jit
def load_store_kernel(x_ptr, output_ptr, n_elements, block_size: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * block_size
    offsets = block_start + tl.arange(0, block_size)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    output = x + 1.0
    tl.store(output_ptr + offsets, output, mask=mask)


def _launch(x, output, n_elements, tile_sizes):
    grid = (triton.cdiv(n_elements, _BLOCK_SIZE),)
    load_store_kernel[grid](
        x,
        output,
        n_elements,
        block_size=_BLOCK_SIZE,
        enableVTCMTiling=True,
        tileSizes=tile_sizes,
    )


@pytest.mark.parametrize("numel", _NUMELS, ids=["small", "large"])
@pytest.mark.parametrize(
    "tile_sizes",
    ["", str(_BLOCK_SIZE)],
    ids=["skip-staging", "forced-staging"],
)
def test_vtcm_staging_skip_dsp(numel, tile_sizes):
    torch.manual_seed(0)
    x = torch.rand(numel)
    output = torch.empty_like(x)
    expected = x + 1.0

    _launch(x, output, numel, tile_sizes)
    assert torch.allclose(output, expected, rtol=1e-4, atol=1e-4)
