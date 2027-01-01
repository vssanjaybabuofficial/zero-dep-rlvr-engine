"""Triton GPU kernels. Imported only when ``triton`` is installed; every
kernel has a reference twin in ``reference.py`` that tests compare against."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


# --------------------------------------------------------------------- RMSNorm
@triton.jit
def _rms_norm_kernel(X, W, Y, stride_x, stride_y, N, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(X + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = 1.0 / tl.sqrt(tl.sum(x * x, axis=0) / N + eps)
    # Match the reference: normalize in fp32, cast, then scale by weight.
    xn = (x * rstd).to(Y.dtype.element_ty)
    w = tl.load(W + cols, mask=mask, other=0.0)
    tl.store(Y + row * stride_y + cols, xn * w, mask=mask)


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    shape = x.shape
    x2 = x.reshape(-1, shape[-1])
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    y = torch.empty_like(x2)
    n = x2.shape[-1]
    block = triton.next_power_of_2(n)
    num_warps = min(max(block // 256, 1), 16)
    _rms_norm_kernel[(x2.shape[0],)](x2, weight, y, x2.stride(0), y.stride(0), n, eps, BLOCK=block, num_warps=num_warps)
    return y.view(shape)


# ---------------------------------------------------------------------- SwiGLU
@triton.jit
def _swiglu_kernel(G, U, O, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    g = tl.load(G + offs, mask=m, other=0.0).to(tl.float32)
    u = tl.load(U + offs, mask=m, other=0.0).to(tl.float32)
    tl.store(O + offs, (g * tl.sigmoid(g) * u).to(O.dtype.element_ty), mask=m)


def swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    gate, up = gate.contiguous(), up.contiguous()
    out = torch.empty_like(gate)
    n = gate.numel()
    block = 1024
    _swiglu_kernel[(triton.cdiv(n, block),)](gate, up, out, n, BLOCK=block)
    return out


# ------------------------------------------------------ Paged decode attention
@triton.jit
def _paged_decode_kernel(
    Q, K, V, O, BT, CL, scale,
    stride_qt, stride_qh,
    stride_kb, stride_ks, stride_kh,
    stride_ot, stride_oh,
    stride_bt,
    GROUP: tl.constexpr, BLOCK_SIZE: tl.constexpr, HEAD_DIM: tl.constexpr,
):
    """One program per (sequence, query head). Online-softmax over the
    sequence's KV blocks, flash-decoding style (single split)."""
    seq = tl.program_id(0)
    h = tl.program_id(1)
    kvh = h // GROUP
    ctx = tl.load(CL + seq)
    d = tl.arange(0, HEAD_DIM)
    offs = tl.arange(0, BLOCK_SIZE)
    q = tl.load(Q + seq * stride_qt + h * stride_qh + d).to(tl.float32)

    m_i = tl.max(tl.full([BLOCK_SIZE], float("-inf"), tl.float32), axis=0)
    l_i = tl.sum(tl.zeros([BLOCK_SIZE], tl.float32), axis=0)
    acc = tl.zeros([HEAD_DIM], tl.float32)

    for b in range(0, tl.cdiv(ctx, BLOCK_SIZE)):
        blk = tl.load(BT + seq * stride_bt + b).to(tl.int64)
        pos = b * BLOCK_SIZE + offs
        valid = pos < ctx
        kv_off = blk * stride_kb + offs[:, None] * stride_ks + kvh * stride_kh + d[None, :]
        k = tl.load(K + kv_off, mask=valid[:, None], other=0.0).to(tl.float32)
        s = tl.sum(k * q[None, :], axis=1) * scale
        s = tl.where(valid, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=0))
        p = tl.exp(s - m_new)
        alpha = tl.exp(m_i - m_new)
        v = tl.load(V + kv_off, mask=valid[:, None], other=0.0).to(tl.float32)
        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        m_i = m_new

    out = acc / l_i
    tl.store(O + seq * stride_ot + h * stride_oh + d, out.to(O.dtype.element_ty))


def paged_decode_attention(
    q: torch.Tensor,  # [B, H, D], one query per sequence
    k_cache: torch.Tensor,  # [NB, BS, KVH, D]
    v_cache: torch.Tensor,
    block_tables: torch.Tensor,  # [B, max_blocks] int32
    context_lens: torch.Tensor,  # [B] int32
    scale: float,
) -> torch.Tensor:
    b, h, d = q.shape
    _, bs, kvh, _ = k_cache.shape
    assert k_cache.stride() == v_cache.stride()
    q = q.contiguous()
    out = torch.empty_like(q)
    _paged_decode_kernel[(b, h)](
        q, k_cache, v_cache, out, block_tables, context_lens, scale,
        q.stride(0), q.stride(1),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
        out.stride(0), out.stride(1),
        block_tables.stride(0),
        GROUP=h // kvh, BLOCK_SIZE=bs, HEAD_DIM=d,
    )
    return out


# ----------------------------------------------- Paged varlen prefill attention
@triton.jit
def _paged_prefill_kernel(
    Q, K, V, O, BT, CU_Q, CTX, scale,
    stride_qt, stride_qh,
    stride_kb, stride_ks, stride_kh,
    stride_ot, stride_oh,
    stride_bt,
    GROUP: tl.constexpr, PAGE: tl.constexpr, HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, IEEE: tl.constexpr,
):
    """Causal flash attention for a ragged batch over a paged KV cache.

    Grid: (sequence, query head, query block). Sequence ``s`` owns queries
    ``CU_Q[s]:CU_Q[s+1]``, which are the *last* tokens of its ``CTX[s]``
    cached tokens, so prefill, chunked prefill and decode rows share one
    kernel. K/V rows are gathered page by page through the block table.
    """
    seq = tl.program_id(0)
    h = tl.program_id(1)
    mb = tl.program_id(2)
    kvh = h // GROUP
    q_start = tl.load(CU_Q + seq)
    qlen = tl.load(CU_Q + seq + 1) - q_start
    ctx = tl.load(CTX + seq)

    offs_m = mb * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    m_valid = offs_m < qlen
    q = tl.load(Q + (q_start + offs_m)[:, None] * stride_qt + h * stride_qh + offs_d[None, :],
                mask=m_valid[:, None], other=0.0)
    qpos = ctx - qlen + offs_m  # absolute position of each query row

    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)

    # Keys beyond the last query row of this block are never attended.
    kv_end = tl.minimum(ctx, ctx - qlen + (mb + 1) * BLOCK_M)
    kv_end = tl.where(mb * BLOCK_M < qlen, kv_end, 0)  # idle block for short sequences
    for n0 in range(0, kv_end, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        n_valid = offs_n < kv_end
        blk = tl.load(BT + seq * stride_bt + offs_n // PAGE, mask=n_valid, other=0).to(tl.int64)
        kv_off = blk[:, None] * stride_kb + (offs_n % PAGE)[:, None] * stride_ks + kvh * stride_kh + offs_d[None, :]
        k = tl.load(K + kv_off, mask=n_valid[:, None], other=0.0)
        if IEEE:
            s = tl.dot(q, tl.trans(k), input_precision="ieee")
        else:
            s = tl.dot(q, tl.trans(k))
        s = s * scale
        keep = (qpos[:, None] >= offs_n[None, :]) & n_valid[None, :]
        s = tl.where(keep, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        p = tl.exp(s - m_safe[:, None])
        alpha = tl.exp(m_i - m_safe)
        v = tl.load(V + kv_off, mask=n_valid[:, None], other=0.0)
        if IEEE:
            pv = tl.dot(p.to(v.dtype), v, input_precision="ieee")
        else:
            pv = tl.dot(p.to(v.dtype), v)
        acc = acc * alpha[:, None] + pv
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_new

    out = acc / tl.where(l_i == 0.0, 1.0, l_i)[:, None]
    tl.store(O + (q_start + offs_m)[:, None] * stride_ot + h * stride_oh + offs_d[None, :],
             out.to(O.dtype.element_ty), mask=m_valid[:, None])


def paged_prefill_attention(
    q: torch.Tensor,  # [T, H, D], ragged queries of all sequences
    k_cache: torch.Tensor,  # [NB, PAGE, KVH, D]
    v_cache: torch.Tensor,
    block_tables: torch.Tensor,  # [B, max_blocks] int32
    cu_query_lens: torch.Tensor,  # [B + 1] int32
    context_lens: torch.Tensor,  # [B] int32
    max_query_len: int,
    scale: float,
    block_m: int | None = None,
    block_n: int | None = None,
    num_warps: int = 4,
    num_stages: int = 2,
) -> torch.Tensor:
    t, h, d = q.shape
    _, page, kvh, _ = k_cache.shape
    assert k_cache.stride() == v_cache.stride()
    q = q.contiguous()
    out = torch.empty_like(q)
    fp32 = q.dtype == torch.float32
    # Tile defaults come from measurements. On sm75 (no tensor-core codegen
    # in Triton) 32x32 was fastest at every shape tried, and 64x64 spilled
    # and ran 10x slower. On Ampere+ larger tiles feed the tensor cores.
    big = torch.cuda.get_device_capability(q.device)[0] >= 8 and not fp32 and d <= 64
    block_m = block_m or (64 if big else 32)
    block_n = block_n or (64 if big else 32)
    grid = (block_tables.shape[0], h, triton.cdiv(max_query_len, block_m))
    _paged_prefill_kernel[grid](
        q, k_cache, v_cache, out, block_tables, cu_query_lens, context_lens, scale,
        q.stride(0), q.stride(1),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
        out.stride(0), out.stride(1),
        block_tables.stride(0),
        GROUP=h // kvh, PAGE=page, HEAD_DIM=d, BLOCK_M=block_m, BLOCK_N=block_n, IEEE=fp32,
        num_warps=num_warps, num_stages=num_stages,
    )
    return out
