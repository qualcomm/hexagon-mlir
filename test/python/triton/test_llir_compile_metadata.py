# ===- test_llir_compile_metadata.py ----------------------------------------===
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause.
# For more license information:
#   https://github.com/qualcomm/hexagon-mlir/LICENSE.txt
#
# ===------------------------------------------------------------------------===
"""Regression tests for metadata from the HTP LLIR compilation path."""

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget


@triton.jit
def copy_kernel(input_ptr, output_ptr, block_size: tl.constexpr):
    offsets = tl.arange(0, block_size)
    tl.store(output_ptr + offsets, tl.load(input_ptr + offsets))


def test_llir_compile_preserves_option_metadata():
    iterations = 7
    scratch = 4096
    num_threads = 3
    source = triton.compiler.ASTSource(
        fn=copy_kernel,
        signature={"input_ptr": "*fp32", "output_ptr": "*fp32"},
        constexprs={"block_size": 16},
    )
    compiled = triton.compile(
        source,
        target=GPUTarget("hexagon", 0, 0),
        options={
            "htp_kernel_gen": True,
            "target_artifact": "llir",
            "iterations": iterations,
            "scratch": scratch,
            "num_threads": num_threads,
            "enableConvertToHexagonmem": False,
            "enableHexagonmemCopyToDMA": False,
            "enableVTCMTiling": False,
        },
    )

    assert compiled.asm["llir"]
    assert compiled.metadata.iterations == iterations
    assert compiled.metadata.scratch == scratch
    assert compiled.metadata.num_threads == num_threads
    assert compiled.metadata.nspShardingSemantics is False
    assert compiled.packed_metadata[8] == iterations
    assert compiled.packed_metadata[9] == scratch
    assert compiled.packed_metadata[20] == num_threads
    assert compiled.packed_metadata[21] is False
