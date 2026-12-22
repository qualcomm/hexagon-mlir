# ===- test_linear_attention.py ---------------------------------------------------------===
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause.
# For more license information:
#   https://github.com/qualcomm/hexagon-mlir/LICENSE.txt
#
# ===------------------------------------------------------------------------===


import pytest
import torch
import triton
import triton.language as tl
from triton.backends.qcom_hexagon_backend.driver import HexagonDriver

triton.runtime.driver.set_active(HexagonDriver())

BATCH_SIZE = 1
SEQ_LEN = 1024
NUM_HEADS = 4
HEAD_DIM = 64
CHUNK_SIZE = 64


# Implemenation based on: https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/common/fused_chunk.py
@triton.jit
def fused_chunk_fwd_kernel(
    q,
    k,
    v,
    o,
    g,
    g_gamma,
    scale,
    B: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    T: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    USE_G_GAMMA: tl.constexpr,
):
    i_v, i_k, i_nh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_n, i_h = i_nh // H, i_nh % H

    all = B * T
    bos, eos = i_n * T, i_n * T + T
    NT = tl.cdiv(T, BT)

    o_i = tl.arange(0, BT)

    if USE_G_GAMMA:
        # decay rate given the head index
        b_gamma = tl.load(g_gamma + i_h).to(tl.float32)
        b_g = b_gamma * (o_i + 1).to(tl.float32)
        b_g_last = b_gamma * BT
        b_gq = tl.exp(b_g)
        b_gk = tl.exp(b_g_last - b_g)
        b_gn = tl.exp(b_g_last)

    # [BT, BT]
    m_s = o_i[:, None] >= o_i[None, :]

    q = q + (bos * H + i_h) * K
    k = k + (bos * H + i_h) * K
    v = v + (bos * H + i_h) * V
    o = o + (i_k * all + bos).to(tl.int64) * H * V + i_h * V

    # [BK, BV]
    b_h = tl.zeros([BK, BV], dtype=tl.float32)

    for i_t in range(0, NT):
        p_q = tl.make_block_ptr(
            q, (T, K), (H * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0)
        )
        p_k = tl.make_block_ptr(
            k, (K, T), (1, H * K), (i_k * BK, i_t * BT), (BK, BT), (0, 1)
        )
        p_v = tl.make_block_ptr(
            v, (T, V), (H * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0)
        )
        p_o = tl.make_block_ptr(
            o, (T, V), (H * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0)
        )

        o_t = i_t * BT + tl.arange(0, BT)
        m_t = o_t < T
        # [BT, BK]
        b_q = tl.load(p_q, boundary_check=(0, 1))
        b_q = (b_q * scale).to(b_q.dtype)
        # [BK, BT]
        b_k = tl.load(p_k, boundary_check=(0, 1))
        # [BT, BV]
        b_v = tl.load(p_v, boundary_check=(0, 1))
        last_idx = tl.minimum(i_t * BT + BT, T) - 1

        # [BT, BT]
        b_s = tl.dot(b_q, b_k)

        # scalar decay
        if USE_G:
            p_g = g + (bos + o_t) * H + i_h
            b_g = tl.load(p_g, mask=(o_t < T), other=0.0).to(tl.float32)
            b_g_last = tl.load(g + (bos + last_idx) * H + i_h).to(tl.float32)

            b_gq = tl.exp(b_g)
            b_gk = tl.exp(b_g_last - b_g)
            b_gn = tl.exp(b_g_last)
        if USE_G_GAMMA:
            b_g_last = b_gamma * tl.minimum(BT, T - i_t * BT).to(tl.float32)
            b_gk = tl.exp(b_g_last - b_g)
            b_gn = tl.exp(b_g_last)
        if USE_G or USE_G_GAMMA:
            b_gs = tl.where(m_s & m_t, tl.exp(b_g[:, None] - b_g[None, :]), 0.0).to(
                tl.float16
            )
            # [BT, BT]
            b_s *= b_gs
            # [BT, BV]
            b_o = (
                tl.dot(b_s.to(b_q.dtype), b_v)
                + tl.dot(b_q, b_h.to(b_q.dtype)) * b_gq[:, None]
            )
            b_v = (b_v * b_gk[:, None]).to(b_v.dtype)
            b_h *= b_gn
        else:
            # [BT, BT]
            b_s *= m_s & m_t
            # [BT, BV]
            b_o = tl.dot(b_s.to(b_q.dtype), b_v) + tl.dot(b_q, b_h.to(b_q.dtype))

        # Write as `dot(...) + b_h` (not `b_h += dot(...)`): MatmulToHexKL
        # discards a matched matmul's own accumulator operand, so the running
        # state must survive as a separate elementwise add outside the dot.
        b_h = tl.dot(b_k, b_v) + b_h

        tl.store(p_o, b_o.to(p_o.dtype.element_ty), boundary_check=(0, 1))


def fused_chunk_fwd(q, k, v, scale, chunk_size, g=None, g_gamma=None):
    B, T, H, K = q.shape
    V = v.shape[-1]
    BT = chunk_size
    BK = min(max(triton.next_power_of_2(K), 16), 64)
    BV = min(max(triton.next_power_of_2(V), 16), 64)
    NK = triton.cdiv(K, BK)
    NV = triton.cdiv(V, BV)

    o = (
        v.new_empty(NK, B, T, H, V, dtype=torch.float32)
        if NK > 1
        else torch.empty_like(v)
    )

    grid = (NV, NK, B * H)

    fused_chunk_fwd_kernel[grid](
        q=q,
        k=k,
        v=v,
        o=o,
        g=g,
        g_gamma=g_gamma,
        scale=scale,
        T=T,
        B=B,
        H=H,
        K=K,
        V=V,
        BT=BT,
        BK=BK,
        BV=BV,
        USE_G=(g is not None),
        USE_G_GAMMA=(g_gamma is not None),
        enableMultiThreading=False,
        enableVTCMTiling=False,
        enableConvertToHexagonmem=False,
        enableHexagonmemCopyToDMA=False,
        enableThreadedDispatch=True,
        enableHexKL=True,
        hexKLMode="micro-daemon",
        # Fixed per-instance VTCM footprint (2*kRing + 3) * 2048 with
        # kRing=8 (DecomposeHexKLMatmulToDaemonPass.cpp), independent of K/BT.
        scratch=1048576,
        num_threads=3,
    )

    if NK > 1:
        o = o.sum(0).to(v.dtype)
    return o


def linear_attention_reference(q, k, v, scale, chunk_size, g=None, g_gamma=None):
    """Reference implementation to match Hexagon backend.

    g: optional [B, T, H] tensor of per-token log decay scalars.
    g_gamma: optional [H] tensor of per-head log decay scalars.
             When provided, applies the same g_gamma decay logic as the kernel.
             Only one of g or g_gamma should be provided.
    """
    B, T, H, K = q.shape
    V = v.shape[-1]
    q = (q * scale).to(torch.float16)
    k = k.to(torch.float16)
    v = v.to(torch.float16)
    o = torch.zeros(B, T, H, V, dtype=torch.float16, device=q.device)
    state = torch.zeros(B, H, K, V, dtype=torch.float32, device=q.device)
    num_chunks = (T + chunk_size - 1) // chunk_size

    if g is not None and g_gamma is not None:
        raise ValueError("Only one of g or g_gamma should be provided")

    if g_gamma is not None:
        pos = torch.arange(1, chunk_size + 1, dtype=torch.float32, device=q.device)
        b_g_full = g_gamma.float().unsqueeze(1) * pos.unsqueeze(0)
        b_gq_full = torch.exp(b_g_full)

    for i in range(num_chunks):
        st = i * chunk_size
        ed = min(st + chunk_size, T)
        len_chunk = ed - st
        qc = q[:, st:ed, :, :]
        kc = k[:, st:ed, :, :]
        vc = v[:, st:ed, :, :]
        qc_f = qc.transpose(1, 2).reshape(B * H, len_chunk, K)
        kc_f = kc.transpose(1, 2).reshape(B * H, len_chunk, K)
        vc_f = vc.transpose(1, 2).reshape(B * H, len_chunk, V)

        if g is not None:
            gc = g[:, st:ed, :].to(torch.float32)
            b_g = gc.transpose(1, 2).reshape(B * H, len_chunk)

            b_gq = torch.exp(b_g)
            b_g_last = b_g[:, -1]
            b_gk = torch.exp(b_g_last.unsqueeze(1) - b_g)
            b_gn = torch.exp(b_g_last)

            causal_mask = torch.tril(torch.ones(len_chunk, len_chunk, device=q.device))
            b_gs = (torch.exp(b_g[:, :, None] - b_g[:, None, :]) * causal_mask).to(
                torch.float16
            )

            scores = torch.bmm(qc_f, kc_f.transpose(1, 2))
            scores = (scores * b_gs).to(torch.float16)

            state_f = state.to(torch.float16).reshape(B * H, K, V)
            o_intra = torch.bmm(scores, vc_f)
            o_inter = torch.bmm(qc_f, state_f) * b_gq.to(torch.float16).unsqueeze(2)
            o_chunk = (o_intra + o_inter).to(torch.float16)

            kc_f_scaled = kc_f.float() * b_gk.unsqueeze(2)
            update = torch.bmm(kc_f_scaled.transpose(1, 2), vc_f.float())
            state = state * b_gn.reshape(B, H, 1, 1) + update.reshape(B, H, K, V)

        elif g_gamma is not None:
            b_g = b_g_full[:, :len_chunk]
            b_gq = b_gq_full[:, :len_chunk]

            b_g_last = g_gamma.float() * len_chunk
            b_gk = torch.exp(b_g_last.unsqueeze(1) - b_g)
            b_gn = torch.exp(b_g_last)

            gi = b_g.unsqueeze(2)
            gj = b_g.unsqueeze(1)
            causal_mask = torch.tril(
                torch.ones(len_chunk, len_chunk, device=q.device)
            ).unsqueeze(0)
            b_gs = (torch.exp(gi - gj) * causal_mask).to(torch.float16)

            b_gs_bh = (
                b_gs.unsqueeze(0)
                .expand(B, -1, -1, -1)
                .reshape(B * H, len_chunk, len_chunk)
            )
            b_gq_bh = b_gq.unsqueeze(0).expand(B, -1, -1).reshape(B * H, len_chunk)
            b_gk_bh = b_gk.unsqueeze(0).expand(B, -1, -1).reshape(B * H, len_chunk)
            b_gn_bh = b_gn.unsqueeze(0).expand(B, -1).reshape(B * H)

            scores = torch.bmm(qc_f, kc_f.transpose(1, 2))
            scores = (scores * b_gs_bh).to(torch.float16)

            state_f = state.to(torch.float16).reshape(B * H, K, V)
            o_intra = torch.bmm(scores, vc_f)
            o_inter = torch.bmm(qc_f, state_f) * b_gq_bh.unsqueeze(2)
            o_chunk = (o_intra + o_inter).to(torch.float16)

            kc_f_scaled = kc_f.float() * b_gk_bh.unsqueeze(2)
            update = torch.bmm(kc_f_scaled.transpose(1, 2), vc_f.float())
            state = state * b_gn_bh.reshape(B, H, 1, 1) + update.reshape(B, H, K, V)
        else:
            scores = torch.bmm(qc_f, kc_f.transpose(1, 2))
            mask = torch.tril(torch.ones(len_chunk, len_chunk, device=q.device))
            scores = (scores * mask).to(torch.float16)
            o_intra = torch.bmm(scores, vc_f)
            state_f = state.to(torch.float16).reshape(B * H, K, V)
            o_inter = torch.bmm(qc_f, state_f)
            o_chunk = (o_intra + o_inter).to(torch.float16)
            update = torch.bmm(kc_f.float().transpose(1, 2), vc_f.float())
            state = state + update.reshape(B, H, K, V)

        o[:, st:ed, :, :] = o_chunk.reshape(B, H, len_chunk, V).transpose(1, 2)
    return o


def test_linear_attention_g():
    torch.manual_seed(42)
    dtype = torch.float16
    q = torch.randn(BATCH_SIZE, SEQ_LEN, NUM_HEADS, HEAD_DIM, dtype=dtype)
    k = torch.randn(BATCH_SIZE, SEQ_LEN, NUM_HEADS, HEAD_DIM, dtype=dtype)
    v = torch.randn(BATCH_SIZE, SEQ_LEN, NUM_HEADS, HEAD_DIM, dtype=dtype)
    scale = HEAD_DIM**-0.5

    g_step = torch.full(
        (BATCH_SIZE, SEQ_LEN, NUM_HEADS), fill_value=-0.1, dtype=torch.float32
    )
    g = (
        g_step.view(BATCH_SIZE, SEQ_LEN // CHUNK_SIZE, CHUNK_SIZE, NUM_HEADS)
        .cumsum(2)
        .view(BATCH_SIZE, SEQ_LEN, NUM_HEADS)
        .to(dtype)
    )

    o_triton = fused_chunk_fwd(q, k, v, scale, chunk_size=CHUNK_SIZE, g=g)
    o_ref = linear_attention_reference(q, k, v, scale, chunk_size=CHUNK_SIZE, g=g)

    assert torch.allclose(o_triton, o_ref, rtol=0.03, atol=0.03)
    print("\n✓ linear attention (g) test passed!")


def test_linear_attention_g_gamma():
    torch.manual_seed(42)
    dtype = torch.float16
    q = torch.randn(BATCH_SIZE, SEQ_LEN, NUM_HEADS, HEAD_DIM, dtype=dtype)
    k = torch.randn(BATCH_SIZE, SEQ_LEN, NUM_HEADS, HEAD_DIM, dtype=dtype)
    v = torch.randn(BATCH_SIZE, SEQ_LEN, NUM_HEADS, HEAD_DIM, dtype=dtype)
    scale = HEAD_DIM**-0.5

    g_gamma = torch.full((NUM_HEADS,), fill_value=-0.1, dtype=torch.float16)

    o_triton = fused_chunk_fwd(q, k, v, scale, chunk_size=CHUNK_SIZE, g_gamma=g_gamma)
    o_ref = linear_attention_reference(
        q, k, v, scale, chunk_size=CHUNK_SIZE, g_gamma=g_gamma
    )

    assert torch.allclose(o_triton, o_ref, rtol=0.03, atol=0.03)
    print("\n✓ linear attention (g_gamma) test passed!")


if __name__ == "__main__":
    test_linear_attention_g()
    test_linear_attention_g_gamma()
