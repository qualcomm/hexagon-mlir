# ===- test_matmul_hexkl_daemon_u8i8.py -------------------------------------===
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause.
# For more license information:
#   https://github.com/qualcomm/hexagon-mlir/LICENSE.txt
#
# ===------------------------------------------------------------------------===
#
# End-to-end quantized matmul through the HexKL micro-op HMX daemon path.
# int8 x int8 -> int32, covering single- and multi-threaded launches.
#
# HMX uses unsigned activations and signed weights. The lowering computes the
# signed dot exactly as mm_u8i8(A ^ 0x80, B) - 128 * colsum(B), so this test is
# bit-exact and includes the full int8 range, including -128 and +127.
#
# The VTCM strategy cases use complete 64-row HMX tiles and a fixed one-thread
# launch. Baseline cases cover partial M tiles, multiple daemon lanes, and an
# external HVX scratch budget.

import pytest

import torch
import triton
import triton.language as tl
from triton.backends.qcom_hexagon_backend.driver import HexagonDriver

triton.runtime.driver.set_active(HexagonDriver())
NUM_PROGRAMS = 4

SCRATCH_BYTES = 8 * 2048 + 8 * 1024 + 8192
MULTI_LANE_SCRATCH_BYTES = 2048
DEFAULT_HMX_VTCM_BUDGET_BYTES = 512 * 1024


@triton.jit
def matmul_i8_kernel(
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
        acc = tl.full((BLOCK_M, BLOCK_N), 0, tl.int32)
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
            # Signed int8 x int8 accumulates into int32; the backend derives
            # the mixed unsigned/signed HMX contract from these operand types.
            acc = tl.dot(a, b, acc, out_dtype=tl.int32)

        C_block_ptr = tl.make_block_ptr(
            base=C,
            shape=(M, N),
            strides=(stride_cm, stride_cn),
            offsets=(pid * BLOCK_M, n_tile * BLOCK_N),
            block_shape=(BLOCK_M, BLOCK_N),
            order=(1, 0),
        )
        tl.store(C_block_ptr, acc, boundary_check=(0, 1))


# Cover VTCM output-group strategies plus the multi-thread and scratch
# configurations used by the baseline daemon tests.
@pytest.mark.parametrize(
    "BLOCK_M,K,N,BLOCK_K,BLOCK_N,num_threads,scratch_bytes,"
    "hmx_vtcm_budget_bytes,hmx_n32_group_limit",
    [
        pytest.param(
            64,
            1024,
            256,
            1024,
            256,
            1,
            0,
            DEFAULT_HMX_VTCM_BUDGET_BYTES,
            0,
            id="full-output-stripe",
        ),
        pytest.param(
            64,
            512,
            2048,
            512,
            1024,
            1,
            0,
            DEFAULT_HMX_VTCM_BUDGET_BYTES,
            0,
            id="n-streamed-tail",
        ),
        pytest.param(
            64,
            1024,
            256,
            1024,
            256,
            2,
            0,
            DEFAULT_HMX_VTCM_BUDGET_BYTES,
            0,
            id="full-output-stripe",
        ),
        pytest.param(
            64,
            512,
            2048,
            512,
            1024,
            2,
            0,
            DEFAULT_HMX_VTCM_BUDGET_BYTES,
            0,
            id="n-streamed-tail",
        ),
        pytest.param(
            64,
            8192,
            64,
            8192,
            64,
            1,
            0,
            DEFAULT_HMX_VTCM_BUDGET_BYTES,
            0,
            id="kn-streamed",
        ),
        pytest.param(
            64,
            128,
            64,
            128,
            64,
            1,
            SCRATCH_BYTES,
            DEFAULT_HMX_VTCM_BUDGET_BYTES,
            0,
            id="multi-k",
        ),
        pytest.param(
            64,
            64,
            64,
            64,
            64,
            3,
            MULTI_LANE_SCRATCH_BYTES,
            DEFAULT_HMX_VTCM_BUDGET_BYTES,
            0,
            id="three-daemon-lanes",
        ),
    ],
)
def test_matmul_hexkl_daemon_u8i8(
    BLOCK_M,
    K,
    N,
    BLOCK_K,
    BLOCK_N,
    num_threads,
    scratch_bytes,
    hmx_vtcm_budget_bytes,
    hmx_n32_group_limit,
):
    M = NUM_PROGRAMS * BLOCK_M
    torch.manual_seed(0)

    # Full int8 range, endpoints included: randint's high bound is exclusive, so
    # this yields [-128, 127].  The -128 and +127 values are the ones that break
    # a sloppy bias (0x80 flip) or a missing colsum correction, so they must be
    # present rather than sampled away.
    A = torch.randint(-128, 128, (M, K), dtype=torch.int8)
    B = torch.randint(-128, 128, (K, N), dtype=torch.int8)
    C = torch.zeros(M, N, dtype=torch.int32)

    grid = (NUM_PROGRAMS,)
    matmul_i8_kernel[grid](
        A,
        B,
        C,
        M=M,
        K=K,
        N=N,
        BLOCK_M=BLOCK_M,
        BLOCK_K=BLOCK_K,
        BLOCK_N=BLOCK_N,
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
        enableThreadedDispatch=False,
        enableConvertToHexagonmem=scratch_bytes > 0,
        enableLWP=num_threads == 1,
        enableHexKL=True,
        hexKLMode="micro-daemon",
        scratch=scratch_bytes,
        hmxVtcmBudgetBytes=hmx_vtcm_budget_bytes,
        hmxN32GroupLimit=hmx_n32_group_limit,
        num_threads=num_threads,
    )

    # Integer arithmetic throughout, so the expected result is exact. Widen
    # to int32 before multiplying; even the largest K here stays in range
    # (8192 * 128 * 128 = 134,217,728).
    reference = A.to(torch.int32) @ B.to(torch.int32)

    if not torch.equal(C, reference):
        diff = (C - reference).abs()
        bad = int((diff != 0).sum().item())
        idx = torch.nonzero(diff, as_tuple=False)[0].tolist()
        r, c_ = idx
        pytest.fail(
            f"BLOCK_M={BLOCK_M}, K={K}, N={N}, num_threads={num_threads}, "
            f"HMX budget={hmx_vtcm_budget_bytes}, "
            f"N32 group limit={hmx_n32_group_limit}: "
            f"{bad}/{M * N} elements differ (expected bit-exact). "
            f"First mismatch at [{r},{c_}]: got {int(C[r, c_])}, "
            f"expected {int(reference[r, c_])}, max abs diff "
            f"{int(diff.max().item())}"
        )
