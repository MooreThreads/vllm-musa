# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import math
import os

import torch

from vllm_musa.jit_kernel.csrc.jit import load_musa_jit
from vllm_musa.jit_kernel.utils import cache_once

_SUPPORTED_BF16_PAGE_SIZES = (4, 8, 16, 32, 64, 264, 320)
_SUPPORTED_FP8_PAGE_SIZES = (8, 16, 32, 64, 264, 320)
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float8_e4m3fn)
_NATIVE_ENABLED = os.getenv("VLLM_MUSA_DISABLE_QSA_MQA_NATIVE", "0") == "0"


@cache_once
def _module():
    return load_musa_jit(
        "vllm_musa_qsa_mqa_decode",
        ("qsa/mqa_decode.mu",),
        extra_musa_cflags=(
            "-Wno-error=address-of-temporary",
            "-fmusa-flush-denormals-to-zero",
            "-fno-signed-zeros",
            # Preserve NaN propagation required by the score contract. The
            # JIT helper adds -ffast-math before these per-kernel flags.
            "-fno-fast-math",
            "-mllvm",
            "-mtgpu-opt-level=1",
            "-mllvm",
            "-mtgpu-load-store-opt=1",
            "-mllvm",
            "-mtgpu-fold-global-ldst=1",
        ),
    )


def qsa_mqa_decode_supported(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    visible_blocks: torch.Tensor,
    logits: torch.Tensor,
    decode_query_len: int,
) -> bool:
    """Return whether the native decode kernel owns these tensor contracts."""
    if not _NATIVE_ENABLED:
        return False
    if q.ndim != 3 or k_cache.ndim != 4 or page_table.ndim != 2:
        return False
    if visible_blocks.ndim != 1 or logits.ndim != 2:
        return False

    rows, heads, head_dim = map(int, q.shape)
    dql = int(decode_query_len)
    if rows <= 0 or dql <= 0 or rows % dql or heads != 4 or head_dim != 128:
        return False
    if (
        int(k_cache.shape[2]) != 1
        or int(k_cache.shape[3]) != 128
        or int(k_cache.shape[0]) <= 0
        or int(k_cache.shape[1])
        not in (
            _SUPPORTED_FP8_PAGE_SIZES
            if q.dtype == torch.float8_e4m3fn
            else _SUPPORTED_BF16_PAGE_SIZES
        )
    ):
        return False
    if (
        page_table.shape[0] != rows // dql
        or page_table.shape[1] <= 0
        or visible_blocks.shape[0] != rows
        or logits.shape[1] <= 0
    ):
        return False
    if logits.shape[0] != rows or logits.device != q.device:
        return False
    if q.dtype not in _SUPPORTED_DTYPES or k_cache.dtype != q.dtype:
        return False
    if (
        q.dtype != torch.bfloat16
        and q.dtype == torch.float8_e4m3fn
        and q.device.type == "musa"
        and torch.musa.get_device_capability(q.device) != (3, 1)
    ):
        return False

    # The kernel indexes every input from known strides. Requiring the same
    # row-major contracts as the Triton fallback avoids hidden copies during
    # graph capture while still letting the packed QSA page strides differ.
    return (
        q.is_contiguous()
        and page_table.is_contiguous()
        and visible_blocks.is_contiguous()
        and logits.is_contiguous()
        and k_cache.stride(3) == 1
        and q.dtype == k_cache.dtype
        and page_table.dtype == torch.int32
        and visible_blocks.dtype == torch.int32
        and logits.dtype == torch.float32
        and q.device.type == "musa"
        and k_cache.device == q.device
        and page_table.device == q.device
        and visible_blocks.device == q.device
    )


def qsa_mqa_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    visible_blocks: torch.Tensor,
    logits: torch.Tensor,
    decode_query_len: int,
    score_scale: float | None = None,
) -> bool:
    """Launch native paged MQA decode when supported, otherwise return False.

    ``logits`` is the caller-owned, capture-safe workspace. Positions below a
    row's ``visible_blocks`` value are written; callers must keep top-k masked
    by the same value, matching the existing Triton kernel contract.
    """
    if not qsa_mqa_decode_supported(
        q, k_cache, page_table, visible_blocks, logits, decode_query_len
    ):
        return False

    _, _, head_dim = map(int, q.shape)
    scale = float(score_scale or math.sqrt(head_dim))

    # MP31 launch geometry measured on the served Qwen4 shape. The module is
    # JIT-built from the actual source and device target, so this is not a
    # runtime backend switch.
    _module().vllm_musa_qsa_mqa_decode(
        q,
        k_cache,
        page_table,
        visible_blocks,
        logits,
        scale,
        960,
        128,
        int(decode_query_len),
        int(k_cache.stride(0)),
        int(k_cache.stride(1)),
    )
    return True


def qsa_mqa_decode_warmup() -> None:
    """Build the JIT module without launching a kernel or allocating tensors."""
    _module()


__all__ = [
    "qsa_mqa_decode",
    "qsa_mqa_decode_supported",
    "qsa_mqa_decode_warmup",
]
