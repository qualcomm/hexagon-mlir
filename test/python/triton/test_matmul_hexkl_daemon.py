# ===- test_matmul_hexkl_daemon.py ------------------------------------------===
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause.
# For more license information:
#   https://github.com/qualcomm/hexagon-mlir/LICENSE.txt
#
# ===------------------------------------------------------------------------===
#
# End-to-end static fp16 matmul through the HMX daemon. The cases exercise
# full-output-stripe, N-streamed, and K/N-streamed planning with the same daemon
# and micro-job ABI.

import pytest

import torch
import triton
import triton.language as tl
from triton.backends.qcom_hexagon_backend.driver import HexagonDriver

triton.runtime.driver.set_active(HexagonDriver())

M = 128
# Lower the total reservation for the large cases; the launcher also reserves
# shared VTCM for the daemon config in addition to each worker's slice.
HMX_VTCM_BUDGET_BYTES = 384 * 1024


@triton.jit
def matmul_kernel(
    A,
    B,
    C,
    M: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    stride_am: tl.constexpr,
    stride_ak: tl.constexpr,
    stride_bk: tl.constexpr,
    stride_bn: tl.constexpr,
    stride_cm: tl.constexpr,
    stride_cn: tl.constexpr,
):
    pid = tl.program_id(0)

    for n_tile in range(tl.cdiv(N, BLOCK_N)):
        acc = tl.full((BLOCK_M, BLOCK_N), 0, tl.float32)
        for k_tile in range(tl.cdiv(K, BLOCK_K)):
            A_block_ptr = tl.make_block_ptr(
                base=A,
                shape=(M, K),
                strides=(stride_am, stride_ak),
                offsets=(pid * BLOCK_M, k_tile * BLOCK_K),
                block_shape=(BLOCK_M, BLOCK_K),
                order=(1, 0),
            )
            B_block_ptr = tl.make_block_ptr(
                base=B,
                shape=(K, N),
                strides=(stride_bk, stride_bn),
                offsets=(k_tile * BLOCK_K, n_tile * BLOCK_N),
                block_shape=(BLOCK_K, BLOCK_N),
                order=(1, 0),
            )

            a = tl.load(A_block_ptr, boundary_check=(0, 1), padding_option="zero")
            b = tl.load(B_block_ptr, boundary_check=(0, 1), padding_option="zero")
            acc = tl.dot(a, b, acc)

        C_block_ptr = tl.make_block_ptr(
            base=C,
            shape=(M, N),
            strides=(stride_cm, stride_cn),
            offsets=(pid * BLOCK_M, n_tile * BLOCK_N),
            block_shape=(BLOCK_M, BLOCK_N),
            order=(1, 0),
        )
        tl.store(
            C_block_ptr,
            acc.to(C.type.element_ty),
            boundary_check=(0, 1),
        )


@pytest.mark.parametrize(
    "K,N,hmx_vtcm_budget_bytes,hmx_n32_group_limit,"
    "output_dtype,block_k,block_n,num_threads",
    [
        pytest.param(
            2048,
            1536,
            HMX_VTCM_BUDGET_BYTES,
            0,
            torch.float32,
            512,
            256,
            1,
            id="m128-k2048-n1536",
        ),
        pytest.param(
            2048,
            1536,
            HMX_VTCM_BUDGET_BYTES,
            0,
            torch.float32,
            512,
            256,
            2,
            id="m128-k2048-n1536-2-threads",
        ),
        pytest.param(
            4096,
            1536,
            HMX_VTCM_BUDGET_BYTES,
            0,
            torch.float32,
            512,
            256,
            1,
            id="m128-k4096-n1536",
        ),
        pytest.param(
            1536,
            4096,
            HMX_VTCM_BUDGET_BYTES,
            0,
            torch.float32,
            512,
            256,
            1,
            id="m128-k1536-n4096",
        ),
        pytest.param(
            2048,
            1536,
            HMX_VTCM_BUDGET_BYTES,
            0,
            torch.float16,
            512,
            256,
            1,
            id="m128-k2048-n1536-f16-output",
        ),
        pytest.param(
            512,
            256,
            HMX_VTCM_BUDGET_BYTES,
            0,
            torch.float32,
            512,
            256,
            1,
            id="m128-k512-n256-full-weights-resident",
        ),
        pytest.param(
            512,
            256,
            HMX_VTCM_BUDGET_BYTES,
            0,
            torch.float32,
            512,
            256,
            2,
            id="m128-k512-n256-full-weights-resident-2-threads",
        ),
    ],
)
def test_matmul_hexkl_daemon(
    K,
    N,
    hmx_vtcm_budget_bytes,
    hmx_n32_group_limit,
    output_dtype,
    block_k,
    block_n,
    num_threads,
):
    torch.manual_seed(0)
    A = torch.rand(M, K).to(torch.float16)
    B = torch.rand(K, N).to(torch.float16)
    block_m = M // num_threads
    C = torch.zeros(M, N, dtype=output_dtype)

    matmul_kernel[(triton.cdiv(M, block_m),)](
        A,
        B,
        C,
        M=M,
        K=K,
        N=N,
        BLOCK_M=block_m,
        BLOCK_K=block_k,
        BLOCK_N=block_n,
        stride_am=K,
        stride_ak=1,
        stride_bk=N,
        stride_bn=1,
        stride_cm=N,
        stride_cn=1,
        enableVectorization=True,
        enableSplitReduceGeneric=True,
        enableHVXInlining=True,
        enableSCFLoopUnroll=True,
        enableMultiThreading=False,
        enableThreadedDispatch=True,
        enableHexKL=True,
        enableConvertToHexagonmem=False,
        hexKLMode="micro-daemon",
        enableLWP=False,
        scratch=0,
        num_threads=num_threads,
        hmxVtcmBudgetBytes=hmx_vtcm_budget_bytes,
        hmxN32GroupLimit=hmx_n32_group_limit,
    )

    reference = A.float() @ B.float()
    actual = C.float()
    assert torch.allclose(actual, reference, atol=1e-2, rtol=1e-2), (
        f"num_threads={num_threads}, max diff: "
        f"{(actual - reference).abs().max().item():.6f}"
    )
