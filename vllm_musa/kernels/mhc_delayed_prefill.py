# SPDX-License-Identifier: Apache-2.0
"""Epilogue for split-K DSv4.1 delayed prefill on four residual streams."""

from __future__ import annotations

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _logits(mixes, bases, scale, rms, splits, valid, stride, cols):
    values = tl.load(
        mixes + splits[:, None] * stride + cols[None, :],
        mask=valid[:, None],
        other=0,
    )
    return tl.sum(values, axis=0) * rms * scale + tl.load(bases + cols)


@triton.jit
def _delayed_prefill_kernel(
    residual,
    carried,
    weight,
    mixes,
    squares,
    scales,
    bases,
    post,
    comb,
    next_pre,
    layer,
    aux,
    tokens,
    rms_eps,
    pre_eps,
    sink_eps,
    post_mult,
    norm_eps,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    S: tl.constexpr,
    BLOCK_S: tl.constexpr,
    REPEAT: tl.constexpr,
    WRITE_AUX: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    if tl.program_id(1) == 0:
        splits = tl.arange(0, BLOCK_S)
        valid = splits < S
        sq = tl.load(squares + splits * tokens + t, valid, other=0)
        rms = tl.rsqrt(tl.sum(sq, axis=0) / (4 * H) + rms_eps)
        mix = mixes + t * 24
        h = tl.arange(0, 4)
        pre = _logits(mix, bases, tl.load(scales), rms, splits, valid, tokens * 24, h)
        p = _logits(
            mix, bases, tl.load(scales + 1), rms, splits, valid, tokens * 24, 4 + h
        )
        tl.store(next_pre + t * 4 + h, tl.sigmoid(pre) + pre_eps)
        tl.store(post + t * 4 + h, tl.sigmoid(p) * post_mult)

        ij = tl.arange(0, 16)
        c = _logits(
            mix, bases, tl.load(scales + 2), rms, splits, valid, tokens * 24, 8 + ij
        )
        c = tl.reshape(c, (4, 4))
        c = tl.exp(c - tl.max(c, axis=1)[:, None])
        c = c / tl.sum(c, axis=1)[:, None] + sink_eps
        c = c / (tl.sum(c, axis=0)[None, :] + sink_eps)
        for _ in range(REPEAT - 1):
            c = c / (tl.sum(c, axis=1)[:, None] + sink_eps)
            c = c / (tl.sum(c, axis=0)[None, :] + sink_eps)
        tl.store(comb + t * 16 + ij, tl.reshape(c, (16,)))
    else:
        d = tl.arange(0, BLOCK_H)
        weighted = tl.full((BLOCK_H,), 0, tl.float32)
        if WRITE_AUX:
            total = tl.full((BLOCK_H,), 0, tl.float32)
        for stream in tl.static_range(4):
            r = tl.load(residual + (4 * t + stream) * H + d, d < H, other=0).to(
                tl.float32
            )
            weighted += r * tl.load(carried + t * 4 + stream)
            if WRITE_AUX:
                total += r
        if WRITE_AUX:
            tl.store(aux + t * H + d, total * 0.25, d < H)
        rounded = weighted.to(tl.bfloat16).to(tl.float32)
        inv_rms = tl.rsqrt(tl.sum(rounded * rounded, axis=0) / H + norm_eps)
        w = tl.load(weight + d, d < H, other=0).to(tl.float32)
        tl.store(layer + t * H + d, rounded * inv_rms * w, d < H)


def delayed_prefill_epilogue(
    residual: torch.Tensor,
    carried: torch.Tensor,
    weight: torch.Tensor,
    mixes: torch.Tensor,
    squares: torch.Tensor,
    scales: torch.Tensor,
    bases: torch.Tensor,
    rms_eps: float,
    pre_eps: float,
    sink_eps: float,
    post_mult: float,
    repeat: int,
    norm_eps: float,
    aux: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    splits, tokens, _ = mixes.shape
    hidden = residual.shape[-1]
    next_pre = mixes.new_empty((tokens, 4))
    post = torch.empty_like(next_pre)
    comb = mixes.new_empty((tokens, 4, 4))
    layer = residual.new_empty((tokens, hidden))
    _delayed_prefill_kernel[(tokens, 2)](
        residual,
        carried,
        weight,
        mixes,
        squares,
        scales,
        bases,
        post,
        comb,
        next_pre,
        layer,
        layer if aux is None else aux,
        tokens,
        rms_eps,
        pre_eps,
        sink_eps,
        post_mult,
        norm_eps,
        hidden,
        triton.next_power_of_2(hidden),
        splits,
        triton.next_power_of_2(splits),
        repeat,
        aux is not None,
        num_warps=8,
    )
    return post.unsqueeze(-1), comb, layer, next_pre
