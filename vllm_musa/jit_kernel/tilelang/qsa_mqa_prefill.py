# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MUSA TileLang QSA MQA prefill score kernels.

The CUDA path in vLLM scores compressed keys through a paged cache. This port
keeps that contract instead of materializing a dense key tensor: both
specializations gather 16-byte vectors from the physical QSA pages, compute
QK^T with TileLang GEMM, fuse ReLU/head reduction, and write the causal mask
and score scale in one epilogue.

The persistent specialization is deliberately narrow.  On S5000 it loads one
K tile once, then advances over 128 query rows in eight-row groups. Anything
outside its measured shape/layout contract keeps the existing Triton kernel.
"""

import functools
import math
import os

import tilelang
from tilelang import language as T
import torch

from vllm_musa.jit_kernel.tilelang.utils import (
    MUSA_COMMON_PASS_CONFIGS,
    MUSA_COMPILE_FLAGS,
)

_SUPPORTED_BF16_PAGE_SIZES = (4, 8, 16, 32, 64, 264, 320)
_SUPPORTED_FP8_PAGE_SIZES = (8, 16, 32, 64, 264, 320)
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float8_e4m3fn)
_NATIVE_ENABLED = os.getenv("VLLM_MUSA_DISABLE_QSA_MQA_NATIVE", "0") == "0"

_PASS_CONFIGS = dict(MUSA_COMMON_PASS_CONFIGS)
if hasattr(tilelang.PassConfigKey, "TL_DISABLE_THREAD_STORAGE_SYNC"):
    _PASS_CONFIGS[tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC] = False
for _key, _value in (
    ("TL_DISABLE_SAFE_COPY_PREDICATION", True),
    ("TL_DISABLE_SAFE_ROBUST_COPY_PREDICATION", True),
    ("TL_CONFIG_INDEX_BITWIDTH", 64),
):
    if hasattr(tilelang.PassConfigKey, _key):
        _PASS_CONFIGS[getattr(tilelang.PassConfigKey, _key)] = _value

_BF16_GENERAL_BLOCK_Q = 8
_FP8_GENERAL_BLOCK_Q = 16
_GENERAL_BLOCK_N = 64
_GENERAL_THREADS = 256
_GENERAL_K_TILES = 8
_PERSISTENT_Q_ROWS = 128
_PERSISTENT_Q_TILE = 8
_PERSISTENT_BLOCK_N = 64
_PERSISTENT_THREADS = 256
_PERSISTENT_MIN_WORK = 6_000_000
_BF16_VECTOR = 8
_FP8_VECTOR = 16


def _vector_width(dtype: str) -> int:
    return _FP8_VECTOR if dtype == "float8_e4m3fn" else _BF16_VECTOR


@functools.lru_cache(maxsize=64)
@tilelang.jit(
    target="musa",
    pass_configs=_PASS_CONFIGS,
    compile_flags=MUSA_COMPILE_FLAGS,
)
def _paged_prefill_kernel(
    page_size: int,
    dtype: str,
    persistent: bool,
    inv_scale: float,
):
    """Compile one paged-MQA specialization for an exact cache/page contract."""
    heads = 4
    head_dim = 128
    vector = _vector_width(dtype)
    tile_dtype = T.float8_e4m3fn if dtype == "float8_e4m3fn" else T.bfloat16
    block_n = _PERSISTENT_BLOCK_N if persistent else _GENERAL_BLOCK_N
    block_q = (
        _PERSISTENT_Q_TILE
        if persistent
        else (
            _FP8_GENERAL_BLOCK_Q if dtype == "float8_e4m3fn" else _BF16_GENERAL_BLOCK_Q
        )
    )
    q_rows = _PERSISTENT_Q_ROWS if persistent else block_q
    threads = _PERSISTENT_THREADS if persistent else _GENERAL_THREADS
    k_tiles = 1 if (persistent or dtype == "float8_e4m3fn") else _GENERAL_K_TILES

    num_rows = T.dynamic("num_rows")
    num_blocks = T.dynamic("num_blocks")
    num_requests = T.dynamic("num_requests")
    page_table_width = T.dynamic("page_table_width")
    query_start_loc_len = T.dynamic("query_start_loc_len")
    num_queries = T.dynamic("num_queries")
    logits_width = T.dynamic("logits_width")
    cache_block_stride = T.dynamic("cache_block_stride")
    cache_token_stride = T.dynamic("cache_token_stride")

    @T.prim_func
    def qsa_mqa_paged_prefill_musa(
        q: T.Tensor((num_rows, heads, head_dim), tile_dtype),
        k_cache: T.StridedTensor(
            (num_blocks, page_size, head_dim),
            (cache_block_stride, cache_token_stride, 1),
            tile_dtype,
        ),
        page_table: T.Tensor((num_requests, page_table_width), "int32"),
        query_start_loc: T.Tensor((query_start_loc_len,), "int32"),
        visible_blocks: T.Tensor((num_rows,), "int32"),
        logits: T.Tensor((num_queries, logits_width), "float32"),
        max_query_len: T.int32,
        query_offset: T.int32,
    ):
        with T.Kernel(
            num_requests,
            T.ceildiv(max_query_len, q_rows),
            T.ceildiv(logits_width, block_n * k_tiles),
            threads=threads,
        ) as (request, qb, kg):
            request_base = query_start_loc[0]
            request_start = T.max(query_start_loc[request] - request_base, query_offset)
            request_end = T.min(
                query_start_loc[request + 1] - request_base,
                query_offset + num_queries,
            )
            # ``qb`` is request-relative, matching the Triton kernel. Packed
            # requests start at different output rows, so using qb directly as
            # an absolute row would leave the tail of later requests unscored.
            tile_start = request_start + qb * q_rows

            k_shared = T.alloc_shared((block_n, head_dim), tile_dtype)
            q_shared = T.alloc_shared((block_q * heads, head_dim), tile_dtype)
            physical_page = T.alloc_shared((block_n,), "int64")
            page_offset = T.alloc_shared((block_n,), "int32")
            scores = T.alloc_fragment((block_n, block_q * heads), "float32")
            scores_3d = T.reshape(scores, (block_n, block_q, heads))
            reduced = T.alloc_fragment((block_n, block_q), "float32")

            if (tile_start < request_end) and (tile_start + q_rows > request_start):
                if persistent:
                    key_base = kg * block_n
                    for n in T.Parallel(block_n):
                        column = key_base + n
                        logical = T.min(
                            T.max(column // page_size, 0),
                            page_table_width - 1,
                        )
                        raw_page = page_table[request, logical]
                        physical_page[n] = T.cast(
                            T.min(T.max(raw_page, 0), num_blocks - 1),
                            "int64",
                        )
                        page_offset[n] = column % page_size
                    T.sync_threads()

                    for n, c in T.Parallel(block_n, head_dim // vector):
                        for e in T.vectorized(vector):
                            k_shared[n, c * vector + e] = k_cache[
                                physical_page[n],
                                page_offset[n],
                                c * vector + e,
                            ]
                    T.sync_threads()

                    for q_group in T.serial(q_rows // block_q):
                        group_row = tile_start + q_group * block_q
                        if (group_row < request_end) and (
                            group_row + block_q > request_start
                        ):
                            for m, d in T.Parallel(block_q * heads, head_dim):
                                row = group_row + m // heads
                                head = m % heads
                                safe_row = T.min(T.max(row, 0), num_rows - 1)
                                q_shared[m, d] = q[safe_row, head, d]
                            T.sync_threads()

                            T.gemm(
                                k_shared,
                                q_shared,
                                scores,
                                transpose_B=True,
                                clear_accum=True,
                                policy=T.GemmWarpPolicy.FullCol,
                            )
                            for n, qi, head in T.Parallel(block_n, block_q, heads):
                                scores_3d[n, qi, head] = T.if_then_else(
                                    T.isnan(scores_3d[n, qi, head]),
                                    scores_3d[n, qi, head],
                                    T.max(scores_3d[n, qi, head], T.float32(0)),
                                )
                            T.reduce_sum(scores_3d, reduced, dim=-1, clear=True)

                            for qi, n in T.Parallel(block_q, block_n):
                                row = group_row + qi
                                column = key_base + n
                                if (
                                    (row >= request_start)
                                    and (row < request_end)
                                    and (row < num_queries)
                                    and (column < logits_width)
                                ):
                                    logits[group_row + qi, key_base + n] = (
                                        T.if_then_else(
                                            column < visible_blocks[row],
                                            reduced[n, qi] * inv_scale,
                                            -T.infinity(T.float32),
                                        )
                                    )
                            T.sync_threads()
                else:
                    for m, d in T.Parallel(block_q * heads, head_dim):
                        row = tile_start + m // heads
                        head = m % heads
                        safe_row = T.min(T.max(row, 0), num_rows - 1)
                        q_shared[m, d] = q[safe_row, head, d]
                    T.sync_threads()

                    for kt in T.serial(k_tiles):
                        key_base = (kg * k_tiles + kt) * block_n
                        if key_base < logits_width:
                            for n in T.Parallel(block_n):
                                column = key_base + n
                                logical = T.min(
                                    T.max(column // page_size, 0),
                                    page_table_width - 1,
                                )
                                raw_page = page_table[request, logical]
                                physical_page[n] = T.cast(
                                    T.min(T.max(raw_page, 0), num_blocks - 1),
                                    "int64",
                                )
                                page_offset[n] = column % page_size
                            T.sync_threads()

                            for n, c in T.Parallel(block_n, head_dim // vector):
                                for e in T.vectorized(vector):
                                    k_shared[n, c * vector + e] = k_cache[
                                        physical_page[n],
                                        page_offset[n],
                                        c * vector + e,
                                    ]
                            T.sync_threads()

                            T.gemm(
                                k_shared,
                                q_shared,
                                scores,
                                transpose_B=True,
                                clear_accum=True,
                                policy=T.GemmWarpPolicy.FullCol,
                            )
                            for n, qi, head in T.Parallel(block_n, block_q, heads):
                                scores_3d[n, qi, head] = T.if_then_else(
                                    T.isnan(scores_3d[n, qi, head]),
                                    scores_3d[n, qi, head],
                                    T.max(scores_3d[n, qi, head], T.float32(0)),
                                )
                            T.reduce_sum(scores_3d, reduced, dim=-1, clear=True)

                            for qi, n in T.Parallel(block_q, block_n):
                                row = tile_start + qi
                                column = key_base + n
                                if (
                                    (row >= request_start)
                                    and (row < request_end)
                                    and (row < num_queries)
                                    and (column < logits_width)
                                ):
                                    logits[tile_start + qi, key_base + n] = (
                                        T.if_then_else(
                                            column < visible_blocks[row],
                                            reduced[n, qi] * inv_scale,
                                            -T.infinity(T.float32),
                                        )
                                    )
                            T.sync_threads()

    return qsa_mqa_paged_prefill_musa


def qsa_mqa_prefill_supported(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    query_start_loc: torch.Tensor,
    visible_blocks: torch.Tensor,
    logits: torch.Tensor,
    max_query_len: int,
    query_offset: int,
    num_queries: int,
) -> bool:
    """Return whether every shape, dtype and layout guard holds."""
    if not _NATIVE_ENABLED:
        return False
    if (
        q.ndim != 3
        or k_cache.ndim != 4
        or page_table.ndim != 2
        or query_start_loc.ndim != 1
        or visible_blocks.ndim != 1
        or logits.ndim != 2
    ):
        return False
    rows, heads, head_dim = map(int, q.shape)
    if (
        rows <= 0
        or num_queries <= 0
        or query_offset < 0
        or query_offset + num_queries > rows
        or max_query_len <= 0
        or heads != 4
        or head_dim != 128
    ):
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
        or int(page_table.shape[1]) <= 0
    ):
        return False
    if query_start_loc.shape[0] != page_table.shape[0] + 1:
        return False
    if visible_blocks.shape[0] != rows or logits.shape[0] != num_queries:
        return False
    if q.dtype not in _SUPPORTED_DTYPES or k_cache.dtype != q.dtype:
        return False
    if q.device.type != "musa" or not (
        k_cache.device == q.device
        and page_table.device == q.device
        and query_start_loc.device == q.device
        and visible_blocks.device == q.device
        and logits.device == q.device
    ):
        return False
    if q.dtype == torch.float8_e4m3fn and (
        torch.musa.get_device_capability(q.device) != (3, 1)
    ):
        return False
    if q.dtype == torch.float8_e4m3fn and (num_queries < 64 or logits.shape[1] < 1024):
        return False

    return (
        q.is_contiguous()
        and page_table.is_contiguous()
        and query_start_loc.is_contiguous()
        and visible_blocks.is_contiguous()
        and logits.is_contiguous()
        and k_cache.stride(3) == 1
        and page_table.dtype == torch.int32
        and query_start_loc.dtype == torch.int32
        and visible_blocks.dtype == torch.int32
        and logits.dtype == torch.float32
    )


def qsa_mqa_prefill(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    query_start_loc: torch.Tensor,
    visible_blocks: torch.Tensor,
    logits: torch.Tensor,
    max_query_len: int,
    query_offset: int,
    num_queries: int,
    score_scale: float | None = None,
) -> bool:
    """Score a prefill workspace in place, returning False for fallback."""
    if not qsa_mqa_prefill_supported(
        q,
        k_cache,
        page_table,
        query_start_loc,
        visible_blocks,
        logits,
        max_query_len,
        query_offset,
        num_queries,
    ):
        return False

    dtype = "float8_e4m3fn" if q.dtype == torch.float8_e4m3fn else "bfloat16"
    inv_scale = 1.0 / float(score_scale or math.sqrt(q.shape[-1]))

    # Each persistent CTA works within one request, so gate the measured
    # rows*keys crossover on the longest request rather than the aggregate
    # packed batch. Shorter requests remain correct but do not by themselves
    # inflate the host-side dispatch decision.
    persistent = (
        q.dtype == torch.bfloat16
        and max_query_len % _PERSISTENT_Q_ROWS == 0
        and logits.shape[1] % _PERSISTENT_BLOCK_N == 0
        and max_query_len * logits.shape[1] >= _PERSISTENT_MIN_WORK
    )

    _paged_prefill_kernel(
        page_size=int(k_cache.shape[1]),
        dtype=dtype,
        persistent=persistent,
        inv_scale=inv_scale,
    )(
        q,
        k_cache[:, :, 0, :],
        page_table,
        query_start_loc,
        visible_blocks,
        logits,
        int(max_query_len),
        int(query_offset),
    )
    return True


__all__ = ["qsa_mqa_prefill", "qsa_mqa_prefill_supported"]
