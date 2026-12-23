# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Split-KV paged Flash-Decoding Triton kernel for MTT S4000 (mp_22).

This module is intentionally not imported from :mod:`vllm_musa.kernels`.
``vllm_musa.v1.attention.backends.flash_attn`` imports it lazily only for
pure decode calls on MP22 devices (compute capability ``(2, 2)``).

Why this module is separate from upstream ``triton_decode_attention``:
On MTT S4000 (``mp_22``), both ``torch.musa.get_device_properties(0).warp_size``
and Triton's ``GPUTarget(backend='musa', arch=22, warp_size=128)`` report
``warp_size=128`` (distinct from MTT S5000 / ``mp_31``, which uses 32-lane
warps).  Upstream ``decode_attention_fwd`` launches ``num_warps=4`` and
``BLOCK_H=16``; on MP22 (Qwen3-8B, BF16, ``H_q=32, H_kv=8, D=128, page=32``)
that default is 10.1x-11.2x slower than this ``num_warps=1``, per-Q-head,
``BLOCK_N=32 == page_size`` specialization (e.g. ``B=1,S=4K``: 1.1615 ms vs
0.1138 ms; ``B=32,S=4K``: 26.0277 ms vs 2.3262 ms; ``B=64,S=4K``: 51.2597 ms
vs 4.6735 ms).  Keeping the kernel isolated here avoids patching upstream
``triton_decode_attention.py`` for a single non-S5000 arch.

All MTT S5000 (``mp_31``) / MATE paths and unsupported shapes/dtypes remain
untouched and fall back to ``flash_attn_with_kvcache``.
"""

from __future__ import annotations

import torch
from torch import Tensor
from vllm.triton_utils import tl, triton

from vllm_musa.utils.graph import is_current_stream_capturing

_LOG2E = 1.4426950408889634
_SUPPORTED_HEAD_DIM = 128
_SUPPORTED_PAGE_SIZE = 32
_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16)

_MP22_DEVICE_CACHE: dict[int, bool] = {}
_SCRATCH: dict[tuple[torch.device, int, int, int, int], tuple[Tensor, Tensor]] = {}


def is_mp22_device(device: torch.device) -> bool:
    """Return True iff ``device`` is a MUSA MP22 (MTT S4000) GPU."""
    if device.type != "musa":
        return False
    musa = getattr(torch, "musa", None)
    if musa is None or not musa.is_available():
        return False
    idx = device.index if device.index is not None else musa.current_device()
    cached = _MP22_DEVICE_CACHE.get(idx)
    if cached is None:
        cached = tuple(musa.get_device_capability(idx)) == (2, 2)
        _MP22_DEVICE_CACHE[idx] = cached
    return cached


def pick_num_splits(batch_size: int) -> int:
    """Pick a static split count from ``batch_size`` for CUDA Graph stability."""
    if batch_size <= 4:
        return 16
    if batch_size <= 16:
        return 8
    return 4


def can_use_mp22_split_kv_decode(
    q: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    page_table: Tensor,
    cache_seqlens: Tensor,
    out: Tensor | None = None,
    *,
    layer_eligible: bool,
    max_seqlen_q: int,
) -> bool:
    """Return True when a decode call matches the validated MP22 fast path."""
    if not layer_eligible or max_seqlen_q != 1:
        return False
    if not is_mp22_device(q.device):
        return False
    if q.dtype not in _SUPPORTED_DTYPES:
        return False
    if k_cache.dtype != q.dtype or v_cache.dtype != q.dtype:
        return False
    if q.dim() != 3 or k_cache.dim() != 4 or v_cache.dim() != 4:
        return False
    if page_table.dim() != 2 or cache_seqlens.dim() != 1:
        return False
    batch_size, num_q_heads, head_dim = q.shape
    if batch_size <= 0 or head_dim != _SUPPORTED_HEAD_DIM:
        return False
    if k_cache.shape != v_cache.shape:
        return False
    _, page_size, num_kv_heads, cache_head_dim = k_cache.shape
    if page_size != _SUPPORTED_PAGE_SIZE or cache_head_dim != _SUPPORTED_HEAD_DIM:
        return False
    if num_kv_heads <= 0 or num_q_heads % num_kv_heads != 0:
        return False
    if page_table.shape[0] < batch_size or cache_seqlens.shape[0] < batch_size:
        return False
    if out is not None and (
        out.shape != q.shape
        or out.dtype != q.dtype
        or out.device != q.device
        or out.stride(2) != 1
    ):
        return False
    return q.stride(2) == 1 and k_cache.stride(3) == 1 and v_cache.stride(3) == 1


def _current_stream_id(device: torch.device) -> int:
    if device.type == "musa":
        return int(torch.musa.current_stream(device).musa_stream)
    return 0


def _get_scratch(
    device: torch.device,
    batch_size: int,
    num_q_heads: int,
    num_splits: int,
    head_dim: int,
) -> tuple[Tensor, Tensor] | None:
    # Reuse is ordered on one stream; concurrent streams (e.g. DBO) need
    # separate scratch buffers.
    stream_id = _current_stream_id(device)
    key = (device, stream_id, num_q_heads, num_splits, head_dim)
    entry = _SCRATCH.get(key)
    if entry is None or entry[0].shape[0] < batch_size:
        # Never allocate new scratch tensors inside graph capture.
        if is_current_stream_capturing():
            return None
        cap = max(batch_size, 256 if entry is None else entry[0].shape[0] * 2)
        mid_out = torch.empty(
            (cap, num_q_heads, num_splits, head_dim),
            dtype=torch.float32,
            device=device,
        )
        mid_lse = torch.empty(
            (cap, num_q_heads, num_splits),
            dtype=torch.float32,
            device=device,
        )
        entry = (mid_out, mid_lse)
        _SCRATCH[key] = entry
    return entry[0][:batch_size], entry[1][:batch_size]


@triton.jit
def _mp22_split_kv_stage1(
    Q,
    K_cache,
    V_cache,
    BlockTable,
    SeqLens,
    Mid_Out,
    Mid_LSE,
    stride_qb,
    stride_qh,
    stride_qd,
    stride_kb,
    stride_kp,
    stride_kh,
    stride_kd,
    stride_vb,
    stride_vp,
    stride_vh,
    stride_vd,
    stride_btb,
    stride_btn,
    stride_sb,
    stride_mob,
    stride_moh,
    stride_mos,
    stride_mod,
    stride_mlb,
    stride_mlh,
    stride_mls,
    sm_scale_log2e,
    GQA_GROUP: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    bid = tl.program_id(0)
    qh = tl.program_id(1)
    split_id = tl.program_id(2)
    kv_h = qh // GQA_GROUP

    seq_len = tl.load(SeqLens + bid * stride_sb)
    tokens_per_split = tl.cdiv(seq_len, NUM_SPLITS)
    tokens_per_split = tl.cdiv(tokens_per_split, BLOCK_N) * BLOCK_N
    start_n = split_id * tokens_per_split
    end_n = tl.minimum(start_n + tokens_per_split, seq_len)

    if start_n >= end_n:
        tl.store(
            Mid_LSE + bid * stride_mlb + qh * stride_mlh + split_id * stride_mls,
            float("-inf"),
        )
        return

    offs_d = tl.arange(0, HEAD_DIM)
    offs_n = tl.arange(0, BLOCK_N)
    q = (
        tl.load(Q + bid * stride_qb + qh * stride_qh + offs_d * stride_qd).to(
            tl.float32
        )
        * sm_scale_log2e
    )

    m_i = float("-inf")
    l_i = 0.0
    acc = tl.zeros([HEAD_DIM], dtype=tl.float32)
    base_k = K_cache + kv_h * stride_kh + offs_d[None, :] * stride_kd
    base_v = V_cache + kv_h * stride_vh + offs_d[None, :] * stride_vd
    base_bt = BlockTable + bid * stride_btb

    for cur_n in range(start_n, end_n, BLOCK_N):
        pos = cur_n + offs_n
        mask_n = pos < end_n
        # Cast to int64 so phys_blk * stride_kb does not wrap past 32k blocks.
        phys_blk = tl.load(base_bt + (cur_n // PAGE_SIZE) * stride_btn).to(tl.int64)
        k_ptrs = base_k + phys_blk * stride_kb + offs_n[:, None] * stride_kp
        v_ptrs = base_v + phys_blk * stride_vb + offs_n[:, None] * stride_vp

        k = tl.load(k_ptrs, mask=mask_n[:, None], other=0.0).to(tl.float32)
        qk = tl.where(mask_n, tl.sum(k * q[None, :], axis=1), float("-inf"))
        m_new = tl.maximum(m_i, tl.max(qk, axis=0))
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.math.exp2(qk - m_new)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        v = tl.load(v_ptrs, mask=mask_n[:, None], other=0.0).to(tl.float32)
        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
        m_i = m_new

    tl.store(
        Mid_Out
        + bid * stride_mob
        + qh * stride_moh
        + split_id * stride_mos
        + offs_d * stride_mod,
        acc / l_i,
    )
    tl.store(
        Mid_LSE + bid * stride_mlb + qh * stride_mlh + split_id * stride_mls,
        m_i + tl.math.log2(l_i),
    )


@triton.jit
def _mp22_split_kv_stage2(
    Mid_Out,
    Mid_LSE,
    Out,
    stride_mob,
    stride_moh,
    stride_mos,
    stride_mod,
    stride_mlb,
    stride_mlh,
    stride_mls,
    stride_ob,
    stride_oh,
    stride_od,
    HEAD_DIM: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    bid = tl.program_id(0)
    qh = tl.program_id(1)
    offs_s = tl.arange(0, NUM_SPLITS)
    offs_d = tl.arange(0, HEAD_DIM)
    lse = tl.load(Mid_LSE + bid * stride_mlb + qh * stride_mlh + offs_s * stride_mls)
    valid = lse != float("-inf")
    m = tl.max(lse, axis=0)
    safe_m = tl.where(m == float("-inf"), 0.0, m)
    w = tl.where(valid, tl.math.exp2(lse - safe_m), 0.0)
    denom = tl.sum(w, axis=0)
    # Mask invalid splits so uninitialized Mid_Out entries cannot produce NaN.
    mo = tl.load(
        Mid_Out
        + bid * stride_mob
        + qh * stride_moh
        + offs_s[:, None] * stride_mos
        + offs_d[None, :] * stride_mod,
        mask=valid[:, None],
        other=0.0,
    )
    safe_denom = tl.where(denom > 0.0, denom, 1.0)
    out = tl.where(denom > 0.0, tl.sum(mo * w[:, None], axis=0) / safe_denom, 0.0)
    tl.store(
        Out + bid * stride_ob + qh * stride_oh + offs_d * stride_od,
        out.to(Out.dtype.element_ty),
    )


def mp22_split_kv_decode(
    q: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    page_table: Tensor,
    cache_seqlens: Tensor,
    out: Tensor,
    softmax_scale: float,
) -> Tensor | None:
    """Run two-stage Split-KV paged attention for a pure decode batch on MP22.

    Returns ``None`` if scratch buffers are unavailable inside graph capture so
    the caller can fall back cleanly to ``flash_attn_with_kvcache``.
    """
    batch_size, num_q_heads, head_dim = q.shape
    num_kv_heads = k_cache.shape[2]
    gqa_group = num_q_heads // num_kv_heads
    num_splits = pick_num_splits(batch_size)
    scratch = _get_scratch(q.device, batch_size, num_q_heads, num_splits, head_dim)
    if scratch is None:
        return None
    mid_out, mid_lse = scratch

    _mp22_split_kv_stage1[(batch_size, num_q_heads, num_splits)](
        q,
        k_cache,
        v_cache,
        page_table,
        cache_seqlens,
        mid_out,
        mid_lse,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        k_cache.stride(3),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        v_cache.stride(3),
        page_table.stride(0),
        page_table.stride(1),
        cache_seqlens.stride(0),
        mid_out.stride(0),
        mid_out.stride(1),
        mid_out.stride(2),
        mid_out.stride(3),
        mid_lse.stride(0),
        mid_lse.stride(1),
        mid_lse.stride(2),
        float(softmax_scale) * _LOG2E,
        GQA_GROUP=gqa_group,
        PAGE_SIZE=_SUPPORTED_PAGE_SIZE,
        HEAD_DIM=_SUPPORTED_HEAD_DIM,
        BLOCK_N=_SUPPORTED_PAGE_SIZE,
        NUM_SPLITS=num_splits,
        num_warps=1,
        num_stages=2,
    )
    _mp22_split_kv_stage2[(batch_size, num_q_heads)](
        mid_out,
        mid_lse,
        out,
        mid_out.stride(0),
        mid_out.stride(1),
        mid_out.stride(2),
        mid_out.stride(3),
        mid_lse.stride(0),
        mid_lse.stride(1),
        mid_lse.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        HEAD_DIM=_SUPPORTED_HEAD_DIM,
        NUM_SPLITS=num_splits,
        num_warps=1,
    )
    return out
