# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MUSA sparse attention indexer scoring, materialization, and top-k helpers."""

from __future__ import annotations

import dataclasses
import os

import torch
import vllm.envs as envs
from vllm.config import CUDAGraphMode
from vllm.distributed import get_tp_group
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.indexer_topk import get_indexer_topk
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import LayerNameType, _resolve_layer_name
from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerMetadata

from vllm_musa import _custom_ops as _musa_custom_ops
from vllm_musa.kernels.sparse_mqa_dispatch import can_select_into, use_deep_select
from vllm_musa.optimization_contract import (
    deepseek_v4_long_prefill_logits_budget_mb,
    deepseek_v4_long_prefill_tp_partition_min_seq_len,
)
from vllm_musa.optimization_contract.policy import ExactIndexerMaterializationMode

logger = init_logger(__name__)

PrefillRowShard = None
_reserve_row_shard_exchange_transient = None


def _ensure_sparse_indexer_row_shard_helpers() -> None:
    global PrefillRowShard, _reserve_row_shard_exchange_transient
    if PrefillRowShard is None:
        from vllm.model_executor.layers.sparse_attn_indexer import (
            PrefillRowShard as _PrefillRowShard,
        )

        PrefillRowShard = _PrefillRowShard
    if _reserve_row_shard_exchange_transient is None:
        from vllm.model_executor.layers.sparse_attn_indexer import (
            _reserve_row_shard_exchange_transient as _reserve_transient,
        )

        _reserve_row_shard_exchange_transient = _reserve_transient


def _musa_sparse_indexer_is_current_stream_capturing() -> bool:
    for module_name in ("musa", "cuda"):
        module = getattr(torch, module_name, None)
        if module is None:
            continue
        is_capturing = getattr(module, "is_current_stream_capturing", None)
        if is_capturing is None:
            continue
        try:
            return bool(is_capturing())
        except Exception:
            continue
    return False


def _musa_decode_seq_len_fits_native_contract(
    decode_metadata,
    kv_cache: torch.Tensor,
    limit: int,
) -> bool:
    """Eager uses request length. Capture never host-syncs.

    The native kernel clamps to its compile-time max, so capture always
    selects it once the dtype and shape gates have passed.
    """
    if _musa_sparse_indexer_is_current_stream_capturing():
        return True
    seq_lens = getattr(decode_metadata, "seq_lens", None)
    if seq_lens is None:
        capacity = int(decode_metadata.block_table.shape[1]) * int(kv_cache.shape[1])
        return capacity <= limit
    try:
        return int(seq_lens.reshape(-1).max().item()) <= limit
    except (RuntimeError, ValueError, TypeError):
        capacity = int(decode_metadata.block_table.shape[1]) * int(kv_cache.shape[1])
        return capacity <= limit


def _musa_sparse_indexer_native_decode_enabled() -> bool:
    # The native DeepSeek-V4 indexer implementation is the validated MUSA
    # path. Keep it shape-gated at the call sites, but do not make production
    # dispatch depend on a process-wide environment variable.
    return True


def _musa_sparse_indexer_glm52_native_enabled() -> bool:
    return os.getenv("VLLM_MUSA_GLM52_INDEXER_TOPK_NATIVE", "1") == "1"


def _musa_sparse_indexer_glm52_fused_enabled() -> bool:
    # The single-block fused scorer is useful for correctness experiments but
    # slower than the materialized MQA scorer on S5000 for rows above top-k.
    return os.getenv("VLLM_MUSA_GLM52_INDEXER_TOPK_FUSED", "0") == "1"


def _musa_sparse_indexer_materialized_prefill_chunk_rows(
    rows: int,
    total_seq_lens: int,
    mode: ExactIndexerMaterializationMode,
    *,
    logits_dtype: torch.dtype = torch.bfloat16,
) -> int:
    """Bound each logits tile by the configured indexer budget."""
    chunk_rows = 512
    logits_budget_mb = (
        deepseek_v4_long_prefill_logits_budget_mb()
        if mode is ExactIndexerMaterializationMode.DEEPSEEK_V4
        else int(envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB)
    )
    max_logits_elems = max(1, logits_budget_mb) * 1024 * 1024 // logits_dtype.itemsize
    rows_for_budget = max(1, max_logits_elems // max(1, int(total_seq_lens)))
    chunk_rows = min(chunk_rows, rows_for_budget)
    return max(1, min(chunk_rows, int(rows)))


def _musa_decode_block_table_for_token_rows(
    block_table: torch.Tensor,
    rows: int,
) -> torch.Tensor | None:
    block_rows = block_table.shape[0]
    if rows <= 0:
        return block_table[:0]
    if block_rows == rows:
        return block_table[:rows]
    if block_rows <= 0 or rows % block_rows != 0:
        return None
    return block_table.repeat_interleave(rows // block_rows, dim=0)


@triton.jit
def _musa_paged_mqa_logits_kernel(
    q_ptr,
    q_stride0,
    q_stride1,
    kv_ptr,
    kv_block_stride,
    num_blocks,
    weights_ptr,
    weights_stride0,
    weights_stride1,
    seq_lens_ptr,
    seq_lens_stride,
    block_table_ptr,
    block_table_stride0,
    logits_ptr,
    logits_stride0,
    width,
    BLOCK_SIZE: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # One program scores BLOCK_N cached keys of one decode row. Each cache
    # block holds BLOCK_SIZE x HEAD_DIM fp8 keys followed by BLOCK_SIZE fp32
    # scales. Rows read their length on device, so captured graphs replay it.
    row = tl.program_id(0)
    start = tl.program_id(1) * BLOCK_N
    seq_len = tl.minimum(tl.load(seq_lens_ptr + row * seq_lens_stride), width)
    if start >= seq_len:
        return
    offs_n = start + tl.arange(0, BLOCK_N)
    in_row = offs_n < seq_len
    pos = offs_n % BLOCK_SIZE
    block = tl.load(
        block_table_ptr + row * block_table_stride0 + offs_n // BLOCK_SIZE,
        mask=in_row,
        other=-1,
    )
    valid = in_row & (block >= 0) & (block < num_blocks)
    block_base = kv_ptr + tl.where(valid, block, 0).to(tl.int64) * kv_block_stride
    offs_d = tl.arange(0, HEAD_DIM)
    k = tl.load(
        block_base[:, None] + pos[:, None] * HEAD_DIM + offs_d[None, :],
        mask=valid[:, None],
        other=0,
    )
    k = k.to(tl.float8e4nv, bitcast=True)
    k_scale = tl.load(
        (block_base + BLOCK_SIZE * HEAD_DIM + pos * 4).to(tl.pointer_type(tl.float32)),
        mask=valid,
        other=0.0,
    )
    if NUM_HEADS >= 16:
        offs_h = tl.arange(0, NUM_HEADS)
        q = tl.load(
            q_ptr + row * q_stride0 + offs_h[None, :] * q_stride1 + offs_d[:, None]
        )
        # MUSA: dot on the FP8 operands; converting them to BF16 first scores wrongly.
        scores = tl.dot(k, q)
        w = tl.load(weights_ptr + row * weights_stride0 + offs_h * weights_stride1)
        logits = tl.sum(tl.maximum(scores, 0.0) * w[None, :], axis=1)
    else:
        k = k.to(tl.float32)
        logits = tl.zeros((BLOCK_N,), dtype=tl.float32)
        q_row = q_ptr + row * q_stride0
        for h in tl.static_range(NUM_HEADS):
            q_h = tl.load(q_row + h * q_stride1 + offs_d).to(tl.float32)
            w_h = tl.load(weights_ptr + row * weights_stride0 + h * weights_stride1)
            logits += tl.maximum(tl.sum(k * q_h[None, :], axis=1), 0.0) * w_h
    logits = tl.where(valid, logits * k_scale, float("-inf"))
    tl.store(logits_ptr + row * logits_stride0 + offs_n, logits, mask=in_row)


# MUSA: MATE's MQA scorers and the Triton scorers write BF16 indexer logits, which
# halves the memory traffic of scoring and selection.
_MUSA_INDEXER_LOGITS_DTYPE = torch.bfloat16


def _musa_indexer_logits_width(width: int) -> int:
    """Round a logits row up to DeepSelect's 32-byte row alignment."""
    step = 32 // _MUSA_INDEXER_LOGITS_DTYPE.itemsize
    return (width + step - 1) // step * step


def _musa_select_indexer_topk(
    logits: torch.Tensor,
    row_lens: torch.Tensor,
    topk_indices: torch.Tensor,
    topk: int,
    topk_backend: str = "auto",
) -> None:
    """Fill each row's top-k index set over its first row_lens logits."""
    if use_deep_select(
        topk_backend, logits.shape[1], topk_indices.dtype == torch.int32
    ) and can_select_into(logits, topk_indices, topk):
        # One int32 length per logits row is the dispatcher's ragged form.
        get_indexer_topk(topk_backend)(
            logits, row_lens, 1, topk_indices, topk, logits.shape[1]
        )
        return
    if topk <= 512:
        # MUSA: the staged radix select returns the same set and order.
        _musa_custom_ops.deepseek_v4_sparse_indexer_topk_decode(
            logits, row_lens, topk_indices, topk
        )
        return
    _musa_custom_ops.sparse_indexer_topk_decode(logits, row_lens, topk_indices, topk)


def _musa_indexer_windows_start_at_zero(row_starts: torch.Tensor, topk: int) -> bool:
    """Whether eager windowed top-k rows can use the row-length select."""
    return (
        topk <= 512
        and not _musa_sparse_indexer_is_current_stream_capturing()
        and not bool(row_starts.any())
    )


def _musa_select_indexer_topk_windows(
    logits: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    topk_indices: torch.Tensor,
    topk: int,
    starts_at_zero: bool,
) -> None:
    """Fill window-local top-k index sets over [row_starts, row_ends)."""
    if starts_at_zero:
        _musa_select_indexer_topk(logits, row_ends, topk_indices, topk)
        return
    _musa_custom_ops.sparse_indexer_topk(
        logits, row_starts, row_ends, topk_indices, topk
    )


def _musa_try_fill_decode_topk_from_paged_logits(
    q_quant: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    decode_metadata,
    topk_indices_buffer: torch.Tensor,
    topk_tokens: int,
    head_dim: int,
    topk_backend: str = "auto",
) -> bool:
    """Graph-safe FP8 decode top-k for any indexer cache block size."""
    if (
        q_quant.ndim != 3
        or q_quant.dtype != torch.float8_e4m3fn
        or q_quant.shape[2] != head_dim
        or q_quant.stride(2) != 1
        or head_dim & (head_dim - 1)
        or kv_cache.dtype != torch.uint8
        or kv_cache.ndim != 3
        or kv_cache.shape[2] != head_dim + 4
        or weights.dtype != torch.float32
        or weights.ndim != 2
        or topk_tokens > 2048
    ):
        return False

    seq_lens = decode_metadata.seq_lens.reshape(-1)
    rows = min(q_quant.shape[0], seq_lens.numel(), topk_indices_buffer.shape[0])
    topk = min(int(topk_tokens), topk_indices_buffer.shape[1])
    if rows <= 0 or topk <= 0:
        return True
    if rows == seq_lens.numel() and not decode_metadata.requires_padding:
        from vllm_musa.kernels.sparse_mqa import try_grouped_decode_logits

        raw_table = decode_metadata.block_table
        repeat = (
            decode_metadata.seq_lens.shape[-1]
            if decode_metadata.seq_lens.ndim == 2
            else 1
        )
        logits = try_grouped_decode_logits(
            q_quant[:rows],
            kv_cache,
            weights[:rows],
            raw_table,
            seq_lens,
            raw_table.shape[1] * kv_cache.shape[1],
            repeat,
            decode_metadata.per_req_decode_lens,
        )
        if logits is not None:
            _musa_select_indexer_topk(
                logits, seq_lens, topk_indices_buffer[:rows, :topk], topk, topk_backend
            )
            return True

    block_table = _musa_decode_block_table_for_token_rows(
        decode_metadata.block_table,
        rows,
    )
    if block_table is None:
        return False

    block_size = kv_cache.shape[1]
    width = block_table.shape[1] * block_size
    logits = torch.empty(
        (rows, _musa_indexer_logits_width(width)),
        dtype=_MUSA_INDEXER_LOGITS_DTYPE,
        device=q_quant.device,
    )[:, :width]
    block_n = 64
    _musa_paged_mqa_logits_kernel[(rows, triton.cdiv(width, block_n))](
        q_quant,
        q_quant.stride(0),
        q_quant.stride(1),
        kv_cache,
        kv_cache.stride(0),
        kv_cache.shape[0],
        weights,
        weights.stride(0),
        weights.stride(1),
        seq_lens,
        seq_lens.stride(0),
        block_table,
        block_table.stride(0),
        logits,
        logits.stride(0),
        width,
        BLOCK_SIZE=block_size,
        NUM_HEADS=q_quant.shape[1],
        HEAD_DIM=head_dim,
        BLOCK_N=block_n,
    )
    _musa_select_indexer_topk(
        logits,
        seq_lens[:rows],
        topk_indices_buffer[:rows, :topk],
        topk,
        topk_backend,
    )
    return True


def _musa_try_fill_all_sparse_indexer_indices(
    hidden_states: torch.Tensor,
    k_cache_prefix: LayerNameType,
    topk_tokens: int,
    topk_indices_buffer: torch.Tensor,
) -> bool:
    """Skip indexer scoring when every causal window fits in top-k.

    This is the production form of the GLM-5.2 dashboard SOTA's full-row
    shortcut: if all valid keys are selected, their scores cannot affect the
    selected set.  Fill the contiguous local indices directly and avoid KV
    gather, dequantization, einsum, and top-k entirely.
    """
    attn_metadata = get_forward_context().attn_metadata
    if not isinstance(attn_metadata, dict):
        return False

    metadata = attn_metadata.get(_resolve_layer_name(k_cache_prefix))
    if not isinstance(metadata, DeepseekV32IndexerMetadata):
        return False
    if int(metadata.max_seq_len) > int(topk_tokens):
        return False

    topk = min(int(topk_tokens), topk_indices_buffer.shape[1])
    topk_indices_buffer[: hidden_states.shape[0], :topk] = -1
    if topk <= 0:
        return True

    if metadata.num_decodes > 0 and metadata.decode is not None:
        lengths = metadata.decode.seq_lens.reshape(-1)
        rows = min(
            int(metadata.num_decode_tokens),
            lengths.numel(),
            topk_indices_buffer.shape[0],
        )
        if rows > 0:
            _musa_custom_ops.sparse_indexer_fill_all(
                lengths[:rows],
                topk_indices_buffer[:rows, :topk],
                topk,
            )

    if metadata.num_prefills > 0 and metadata.prefill is not None:
        for chunk in metadata.prefill.chunks:
            token_start = int(chunk.token_start)
            token_end = min(
                int(chunk.token_end),
                topk_indices_buffer.shape[0],
            )
            rows = max(0, token_end - token_start)
            if rows <= 0:
                continue
            lengths = (
                chunk.cu_seqlen_ke[:rows] - chunk.cu_seqlen_ks[:rows]
            ).contiguous()
            _musa_custom_ops.sparse_indexer_fill_all(
                lengths,
                topk_indices_buffer[token_start:token_end, :topk],
                topk,
            )

    return True


def _musa_try_fill_decode_topk_from_materialized_logits(
    q_quant: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    decode_metadata,
    topk_indices: torch.Tensor,
    topk_tokens: int,
    max_model_len: int,
    mode: ExactIndexerMaterializationMode,
    topk_backend: str = "auto",
) -> bool:
    if (
        mode is ExactIndexerMaterializationMode.DISABLED
        or decode_metadata.schedule_metadata is None
        or int(kv_cache.shape[1]) != 64
    ):
        return False

    context_lens = decode_metadata.seq_lens
    if context_lens.ndim == 1:
        context_lens = context_lens.reshape(-1, 1)
    if context_lens.ndim != 2:
        return False
    batch_size, next_n = context_lens.shape
    rows = min(q_quant.shape[0], context_lens.numel(), topk_indices.shape[0])
    topk = min(int(topk_tokens), topk_indices.shape[1])
    page_capacity = int(decode_metadata.block_table.shape[1]) * int(kv_cache.shape[1])
    materialized_width = max(int(topk), min(int(max_model_len), page_capacity))
    if rows <= 0 or topk <= 0:
        return True
    if materialized_width <= topk:
        return False
    # Keep rows on DeepSelect's alignment without scoring past the block table.
    materialized_width = min(
        _musa_indexer_logits_width(materialized_width), page_capacity
    )
    if rows != batch_size * next_n:
        return False

    context_lens = context_lens.contiguous()
    if context_lens.dtype != torch.int32:
        context_lens = context_lens.to(torch.int32)
    seq_lens = context_lens.reshape(-1)
    block_table = decode_metadata.block_table[:batch_size].contiguous()
    q_native = q_quant[:rows].reshape(
        batch_size,
        next_n,
        q_quant.shape[1],
        q_quant.shape[2],
    )
    kv_paged = kv_cache.unsqueeze(-2)

    def _select(logits: torch.Tensor) -> bool:
        if logits.shape[0] < rows or logits.shape[1] < materialized_width:
            return False
        _musa_select_indexer_topk(
            logits[:rows, :materialized_width],
            seq_lens,
            topk_indices[:rows, :topk],
            topk,
            topk_backend,
        )
        return True

    for provider_name in ("mate.deep_gemm", "deep_gemm"):
        try:
            if provider_name == "mate.deep_gemm":
                from mate import deep_gemm as _musa_deep_gemm
            else:
                import deep_gemm as _musa_deep_gemm

            logits = _musa_deep_gemm.fp8_paged_mqa_logits(
                q_native,
                kv_paged,
                weights[:rows].contiguous(),
                context_lens,
                block_table,
                decode_metadata.schedule_metadata,
                materialized_width,
                False,
                logits_dtype=_MUSA_INDEXER_LOGITS_DTYPE,
            )
            if _select(logits):
                return True
        except Exception:
            pass

    try:
        from vllm.utils import deep_gemm as _vllm_deep_gemm

        logits = _vllm_deep_gemm.fp8_fp4_paged_mqa_logits(
            (q_native, None),
            kv_paged,
            weights[:rows].contiguous(),
            context_lens,
            block_table,
            schedule_metadata=decode_metadata.schedule_metadata,
            max_model_len=materialized_width,
            clean_logits=False,
        )
        return _select(logits)
    except Exception:
        return False


def _musa_try_fill_decode_topk_from_indexer_cache_native(
    q_quant: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    decode_metadata,
    topk_indices_buffer: torch.Tensor,
    topk_tokens: int,
    head_dim: int,
    max_model_len: int,
    mode: ExactIndexerMaterializationMode,
    topk_backend: str = "auto",
) -> bool:
    if _musa_try_fill_decode_topk_from_materialized_logits(
        q_quant,
        kv_cache,
        weights,
        decode_metadata,
        topk_indices_buffer,
        topk_tokens,
        max_model_len,
        mode,
        topk_backend,
    ):
        return True

    if use_deep_select(
        topk_backend,
        int(decode_metadata.block_table.shape[1]) * int(kv_cache.shape[1]),
        topk_indices_buffer.dtype == torch.int32,
    ):
        # DeepSelect selects over materialized logits; the fused native kernels
        # below score and select in one launch.
        return _musa_try_fill_decode_topk_from_paged_logits(
            q_quant,
            kv_cache,
            weights,
            decode_metadata,
            topk_indices_buffer,
            topk_tokens,
            head_dim,
            topk_backend,
        )

    if (
        _musa_sparse_indexer_glm52_fused_enabled()
        and head_dim == 128
        and q_quant.ndim == 3
        and q_quant.shape[1] == 32
        and topk_tokens <= 2048
        and q_quant.dtype == torch.float8_e4m3fn
        and kv_cache.dtype == torch.uint8
        and weights.dtype == torch.float32
        and _musa_decode_seq_len_fits_native_contract(decode_metadata, kv_cache, 8192)
    ):
        seq_lens = decode_metadata.seq_lens.reshape(-1)
        rows = min(
            q_quant.shape[0],
            seq_lens.numel(),
            topk_indices_buffer.shape[0],
        )
        topk = min(int(topk_tokens), topk_indices_buffer.shape[1])
        if rows <= 0 or topk <= 0:
            return True
        block_table = _musa_decode_block_table_for_token_rows(
            decode_metadata.block_table,
            rows,
        )
        if block_table is None:
            return False
        _musa_custom_ops.glm52_indexer_topk_decode(
            q_quant[:rows],
            kv_cache,
            weights[:rows],
            seq_lens[:rows],
            block_table,
            topk_indices_buffer[:rows, :topk],
            topk,
        )
        return True

    if (
        not _musa_sparse_indexer_native_decode_enabled()
        or head_dim != 128
        or q_quant.ndim != 3
        or q_quant.shape[1] != 64
        or topk_tokens > 512
        or q_quant.dtype != torch.float8_e4m3fn
        or kv_cache.dtype != torch.uint8
        or weights.dtype != torch.float32
        or not _musa_decode_seq_len_fits_native_contract(
            decode_metadata, kv_cache, 4096
        )
    ):
        return _musa_try_fill_decode_topk_from_paged_logits(
            q_quant,
            kv_cache,
            weights,
            decode_metadata,
            topk_indices_buffer,
            topk_tokens,
            head_dim,
        )

    seq_lens = decode_metadata.seq_lens.reshape(-1)
    rows = min(q_quant.shape[0], seq_lens.numel(), topk_indices_buffer.shape[0])
    topk = min(int(topk_tokens), topk_indices_buffer.shape[1])
    if rows <= 0 or topk <= 0:
        return True

    block_table = _musa_decode_block_table_for_token_rows(
        decode_metadata.block_table,
        rows,
    )
    if block_table is None:
        return False

    _musa_custom_ops.deepseek_v4_indexer_topk_decode(
        q_quant[:rows],
        kv_cache,
        weights[:rows],
        seq_lens[:rows],
        block_table,
        topk_indices_buffer[:rows, :topk],
        topk,
    )
    return True


def _musa_try_fill_prefill_topk_from_materialized_logits(
    q_quant: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    chunk,
    topk_indices: torch.Tensor,
    topk_tokens: int,
    mode: ExactIndexerMaterializationMode,
    *,
    topk_backend: str = "auto",
) -> bool:
    num_reqs = int(chunk.num_reqs)
    local_cu_seq_lens = getattr(chunk, "local_cu_seq_lens", None)
    if (
        mode
        not in (
            ExactIndexerMaterializationMode.STANDARD,
            ExactIndexerMaterializationMode.DEEPSEEK_V4,
        )
        or num_reqs <= 0
    ):
        return False

    rows = min(q_quant.shape[0], chunk.cu_seqlen_ks.numel(), topk_indices.shape[0])
    topk = min(int(topk_tokens), topk_indices.shape[1])
    total_seq_lens = int(chunk.total_seq_lens)
    if rows <= 0 or topk <= 0 or total_seq_lens <= 0:
        return True

    block_size = int(kv_cache.shape[1])
    if block_size != 64:
        return False

    block_table = getattr(chunk, "block_table", None)
    if (
        block_table is None
        or block_table.ndim != 2
        or int(block_table.shape[0]) < num_reqs
        or (
            num_reqs > 1
            and local_cu_seq_lens is not None
            and local_cu_seq_lens is not chunk.cu_seq_lens
        )
    ):
        return False

    is_deepseek_v4_mode = mode is ExactIndexerMaterializationMode.DEEPSEEK_V4
    page_capacity = int(chunk.block_table.shape[1]) * block_size
    if page_capacity <= 0:
        return False
    raw_total_seq_lens = total_seq_lens
    if num_reqs > 1:
        total_seq_lens = min(raw_total_seq_lens, page_capacity)
    # MUSA: paged-MQA must see live compressed pages, not max_model_len.
    needed_src_pages = (total_seq_lens + block_size - 1) // block_size
    if num_reqs == 1:
        paged_block_table = chunk.block_table[
            :1, : max(1, needed_src_pages)
        ].contiguous()
        req_ids = None
        row_starts = (
            chunk.cu_seqlen_ks[:rows].clamp(min=0, max=total_seq_lens).contiguous()
        )
        row_ends = (
            chunk.cu_seqlen_ke[:rows].clamp(min=0, max=total_seq_lens).contiguous()
        )
    else:
        paged_block_table = chunk.block_table[
            :num_reqs, : max(1, needed_src_pages)
        ].contiguous()
        cumulative = chunk.cu_seq_lens[: num_reqs + 1]
        raw_starts = (
            chunk.cu_seqlen_ks[:rows].clamp(min=0, max=raw_total_seq_lens).contiguous()
        )
        raw_ends = (
            chunk.cu_seqlen_ke[:rows].clamp(min=0, max=raw_total_seq_lens).contiguous()
        )
        req_ids = torch.searchsorted(cumulative[1:], raw_starts, right=True).clamp(
            min=0, max=num_reqs - 1
        )
        req_bases = cumulative.index_select(0, req_ids)
        row_starts = (
            (raw_starts - req_bases).clamp(min=0, max=total_seq_lens).contiguous()
        )
        row_ends = (raw_ends - req_bases).clamp(min=0, max=total_seq_lens).contiguous()
    # Paged-MQA logits use absolute prefix coordinates per request; row_starts
    # is applied below via window-local top-k selection over [row_starts, row_ends).
    context_lens = row_ends.reshape(rows, 1).contiguous()
    if context_lens.dtype != torch.int32:
        context_lens = context_lens.to(torch.int32)

    kv_paged = kv_cache.unsqueeze(-2)
    work_q = q_quant[:rows]
    work_weights = weights[:rows]
    work_starts = row_starts
    work_ends = row_ends
    work_context_lens = context_lens
    work_req_ids = req_ids
    work_output = topk_indices[:rows, :topk]
    work_rows = rows
    tp_group = get_tp_group()
    tp_world_size = int(tp_group.world_size)
    # MUSA: Gloo D2H+CPU gather is an eager fallback past ~64k compressed keys
    # only when neither PrefillRowShard nor ShardQ has already split the rows.
    attn_metadata = getattr(get_forward_context(), "attn_metadata", None)
    row_sharded = isinstance(attn_metadata, dict) and any(
        getattr(getattr(meta, "prefill", None), "row_shard_sizes", None) is not None
        or getattr(getattr(meta, "prefill", None), "shardq_gather_indices", None)
        is not None
        for meta in attn_metadata.values()
    )
    tp_partition_rows = (
        is_deepseek_v4_mode
        and not row_sharded
        and tp_world_size > 1
        and raw_total_seq_lens > deepseek_v4_long_prefill_tp_partition_min_seq_len()
    )
    tp_rows_per_rank = 0
    if tp_partition_rows:
        tp_rows_per_rank = (rows + tp_world_size - 1) // tp_world_size
        local_row_start = min(
            int(tp_group.rank_in_group) * tp_rows_per_rank,
            rows,
        )
        local_row_end = min(local_row_start + tp_rows_per_rank, rows)
        local_rows = local_row_end - local_row_start

        def _musa_slice_and_pad_rows(tensor: torch.Tensor) -> torch.Tensor:
            local = tensor[local_row_start:local_row_end]
            if local_rows == tp_rows_per_rank:
                return local
            padded = torch.empty(
                (tp_rows_per_rank, *tensor.shape[1:]),
                device=tensor.device,
                dtype=tensor.dtype,
            )
            if local_rows > 0:
                padded[:local_rows].copy_(local)
            padded[local_rows:].copy_(
                tensor[rows - 1 : rows].expand(
                    tp_rows_per_rank - local_rows,
                    *tensor.shape[1:],
                )
            )
            return padded

        work_q = _musa_slice_and_pad_rows(q_quant)
        work_weights = _musa_slice_and_pad_rows(weights)
        work_starts = _musa_slice_and_pad_rows(row_starts)
        work_ends = _musa_slice_and_pad_rows(row_ends)
        work_context_lens = _musa_slice_and_pad_rows(context_lens)
        if req_ids is not None:
            work_req_ids = _musa_slice_and_pad_rows(req_ids)
        work_output = torch.empty(
            tp_rows_per_rank,
            topk,
            device=topk_indices.device,
            dtype=topk_indices.dtype,
        )
        work_rows = tp_rows_per_rank

    def _musa_finish_materialized_prefill() -> bool:
        if not tp_partition_rows:
            return True
        # MUSA: gather compact top-k indices over Gloo. Device all_gather
        # hangs on this long-prefill path even when every rank participates.
        cpu_work = work_output.detach().to("cpu").contiguous()
        gathered_parts = [torch.empty_like(cpu_work) for _ in range(tp_world_size)]
        torch.distributed.all_gather(gathered_parts, cpu_work, group=tp_group.cpu_group)
        gathered = torch.cat(gathered_parts, dim=0)
        topk_indices[:rows, :topk].copy_(
            gathered[:rows].to(device=topk_indices.device, dtype=topk_indices.dtype)
        )
        return True

    materialized_chunk_rows = _musa_sparse_indexer_materialized_prefill_chunk_rows(
        work_rows,
        total_seq_lens,
        mode=mode,
    )
    if is_deepseek_v4_mode and raw_total_seq_lens > 4096:
        logger.info_once(
            "Using bounded MUSA DeepSeek-V4 materialized indexer prefill "
            "for %d compressed keys (%d query rows per logits tile, "
            "tp_partition=%s, local_rows=%d).",
            total_seq_lens,
            materialized_chunk_rows,
            tp_partition_rows,
            work_rows,
        )
    windows_start_at_zero = _musa_indexer_windows_start_at_zero(work_starts, topk)
    if work_req_ids is not None:
        paged_block_table = paged_block_table.index_select(0, work_req_ids).contiguous()

    def _musa_fill_chunk_from_logits(
        logits: torch.Tensor,
        row_start: int,
        row_end: int,
    ) -> bool:
        chunk_rows = row_end - row_start
        if logits.shape[0] < chunk_rows or logits.shape[1] < total_seq_lens:
            return False

        logits = logits[:chunk_rows, :total_seq_lens]
        starts = work_starts[row_start:row_end]
        ends = work_ends[row_start:row_end]
        if (
            mode is ExactIndexerMaterializationMode.STANDARD
            and topk_backend == "deep_select"
        ):
            _musa_select_indexer_topk(
                logits,
                work_context_lens[row_start:row_end, 0],
                work_output[row_start:row_end, :topk],
                topk,
                topk_backend,
            )
            return True
        _musa_select_indexer_topk_windows(
            logits,
            starts,
            ends,
            work_output[row_start:row_end, :topk],
            topk,
            windows_start_at_zero,
        )
        return True

    def _fill_contiguous(fp8_mqa_logits, tile_rows: int) -> bool:
        from vllm import _custom_ops as ops

        capacity = needed_src_pages * block_size
        keys = work_q.new_empty((capacity, work_q.shape[-1]))
        scales = kv_cache.new_empty((capacity, 4))
        ops.cp_gather_indexer_k_quant_cache(
            kv_cache,
            keys[:total_seq_lens],
            scales[:total_seq_lens],
            paged_block_table,
            chunk.cu_seq_lens,
        )
        key_cache = keys, scales.view(torch.float32).flatten()
        for start in range(0, work_rows, tile_rows):
            end = min(start + tile_rows, work_rows)
            logits = fp8_mqa_logits(
                work_q[start:end].contiguous(),
                key_cache,
                work_weights[start:end].contiguous(),
                work_starts[start:end],
                work_ends[start:end],
                logits_dtype=_MUSA_INDEXER_LOGITS_DTYPE,
            )
            if not _musa_fill_chunk_from_logits(logits, start, end):
                return False
            del logits
        return True

    def _musa_fill_with_deep_gemm_provider(_musa_deep_gemm) -> bool:
        get_num_mps = getattr(
            _musa_deep_gemm,
            "get_num_mps",
            getattr(_musa_deep_gemm, "get_num_sms", None),
        )
        try:
            num_mps = int(get_num_mps()) if get_num_mps is not None else 0
        except Exception:
            num_mps = 0

        schedules = getattr(chunk, "paged_mqa_schedules", None)
        if schedules is not None:
            if (
                _musa_deep_gemm.__name__ != "mate.deep_gemm"
                or get_forward_context().cudagraph_runtime_mode != CUDAGraphMode.NONE
            ):
                schedules = None
            else:
                stream = torch.musa.current_stream(q_quant.device).musa_stream

        for row_start in range(0, work_rows, materialized_chunk_rows):
            row_end = min(row_start + materialized_chunk_rows, work_rows)
            chunk_rows = row_end - row_start
            context_chunk = work_context_lens[row_start:row_end].contiguous()
            schedule_meta = None
            if schedules is not None:
                tile = (
                    chunk.token_start + row_start,
                    chunk.token_start + row_end,
                    total_seq_lens,
                    block_size,
                    num_mps,
                    stream,
                )
                schedule_meta = schedules.get(tile)
            if schedule_meta is None:
                schedule_meta = _musa_deep_gemm.get_paged_mqa_logits_metadata(
                    context_chunk, block_size, num_mps
                )
                if schedules is not None:
                    schedules[tile] = schedule_meta
            tile_table = (
                paged_block_table[row_start:row_end].contiguous()
                if paged_block_table.ndim == 2 and paged_block_table.shape[0] > 1
                else paged_block_table.expand(chunk_rows, -1).contiguous()
            )
            logits = _musa_deep_gemm.fp8_paged_mqa_logits(
                work_q[row_start:row_end].unsqueeze(1).contiguous(),
                kv_paged,
                work_weights[row_start:row_end].contiguous(),
                context_chunk,
                tile_table,
                schedule_meta,
                total_seq_lens,
                False,
                logits_dtype=_MUSA_INDEXER_LOGITS_DTYPE,
            )
            if not _musa_fill_chunk_from_logits(logits, row_start, row_end):
                return False
        return True

    def _musa_fill_with_vllm_deep_gemm(_vllm_deep_gemm) -> bool:
        # The generic provider materializes FP32 logits.
        materialized_chunk_rows = _musa_sparse_indexer_materialized_prefill_chunk_rows(
            work_rows,
            total_seq_lens,
            mode=mode,
            logits_dtype=torch.float32,
        )
        for row_start in range(0, work_rows, materialized_chunk_rows):
            row_end = min(row_start + materialized_chunk_rows, work_rows)
            chunk_rows = row_end - row_start
            context_chunk = work_context_lens[row_start:row_end].contiguous()
            schedule_meta = _vllm_deep_gemm.get_paged_mqa_logits_metadata(
                context_chunk,
                block_size,
                _vllm_deep_gemm.get_num_sms(),
            )
            tile_table = (
                paged_block_table[row_start:row_end].contiguous()
                if paged_block_table.ndim == 2 and paged_block_table.shape[0] > 1
                else paged_block_table.expand(chunk_rows, -1).contiguous()
            )
            logits = _vllm_deep_gemm.fp8_fp4_paged_mqa_logits(
                (work_q[row_start:row_end].unsqueeze(1).contiguous(), None),
                kv_paged,
                work_weights[row_start:row_end].contiguous(),
                context_chunk,
                tile_table,
                schedule_metadata=schedule_meta,
                max_model_len=total_seq_lens,
                clean_logits=False,
            )
            if not _musa_fill_chunk_from_logits(logits, row_start, row_end):
                return False
        return True

    if chunk.contiguous_tile_rows:
        try:
            from mate.deep_gemm import fp8_mqa_logits

            if _fill_contiguous(fp8_mqa_logits, chunk.contiguous_tile_rows):
                return True
        except Exception as exc:
            logger.warning_once(
                "MUSA contiguous MQA failed (%s); retrying with paged MQA.",
                type(exc).__name__,
            )

    provider_errors: list[str] = []
    for provider_name in ("mate.deep_gemm", "deep_gemm"):
        try:
            if provider_name == "mate.deep_gemm":
                from mate import deep_gemm as _musa_deep_gemm
            else:
                import deep_gemm as _musa_deep_gemm

            if _musa_fill_with_deep_gemm_provider(_musa_deep_gemm):
                return _musa_finish_materialized_prefill()
        except Exception as exc:
            provider_errors.append(
                f"{provider_name}: {type(exc).__name__}: {str(exc)[:160]}"
            )

    try:
        from vllm.utils import deep_gemm as _vllm_deep_gemm

        if _musa_fill_with_vllm_deep_gemm(_vllm_deep_gemm):
            return _musa_finish_materialized_prefill()
        provider_errors.append("vllm.utils.deep_gemm: returned no result")
    except Exception as exc:
        provider_errors.append(
            f"vllm.utils.deep_gemm: {type(exc).__name__}: {str(exc)[:160]}"
        )
    if is_deepseek_v4_mode and total_seq_lens > 4096:
        logger.warning_once(
            "MUSA DeepSeek-V4 bounded long-prefill indexer providers "
            "failed; falling back to the Torch exact path: %s",
            "; ".join(provider_errors),
        )
    return False


def _musa_try_fill_prefill_topk_from_indexer_cache_native(
    q_quant: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    chunk,
    topk_indices: torch.Tensor,
    topk_tokens: int,
    head_dim: int,
    mode: ExactIndexerMaterializationMode,
    *,
    topk_backend: str = "auto",
) -> bool:
    if mode in (
        ExactIndexerMaterializationMode.STANDARD,
        ExactIndexerMaterializationMode.DEEPSEEK_V4,
    ) and _musa_try_fill_prefill_topk_from_materialized_logits(
        q_quant,
        kv_cache,
        weights,
        chunk,
        topk_indices,
        topk_tokens,
        mode,
        topk_backend=topk_backend,
    ):
        return True

    if (
        _musa_sparse_indexer_glm52_fused_enabled()
        and head_dim == 128
        and q_quant.ndim == 3
        and q_quant.shape[1] == 32
        and topk_tokens <= 2048
        and q_quant.dtype == torch.float8_e4m3fn
        and kv_cache.dtype == torch.uint8
        and weights.dtype == torch.float32
        and int(chunk.total_seq_lens) <= 8192
    ):
        rows = min(
            q_quant.shape[0],
            chunk.cu_seqlen_ks.numel(),
            topk_indices.shape[0],
        )
        topk = min(int(topk_tokens), topk_indices.shape[1])
        if rows <= 0 or topk <= 0:
            return True
        _musa_custom_ops.glm52_indexer_topk_prefill(
            q_quant[:rows],
            kv_cache,
            weights[:rows],
            chunk.block_table,
            chunk.cu_seq_lens,
            chunk.token_to_seq,
            chunk.cu_seqlen_ks[:rows],
            chunk.cu_seqlen_ke[:rows],
            topk_indices[:rows, :topk],
            topk,
        )
        return True

    if (
        not _musa_sparse_indexer_native_decode_enabled()
        or head_dim != 128
        or q_quant.ndim != 3
        or q_quant.shape[1] != 64
        or topk_tokens > 512
        or q_quant.dtype != torch.float8_e4m3fn
        or kv_cache.dtype != torch.uint8
        or weights.dtype != torch.float32
        or int(chunk.total_seq_lens) > 4096
    ):
        return False

    rows = min(q_quant.shape[0], chunk.cu_seqlen_ks.numel(), topk_indices.shape[0])
    topk = min(int(topk_tokens), topk_indices.shape[1])
    if rows <= 0 or topk <= 0:
        return True

    _musa_custom_ops.deepseek_v4_indexer_topk_prefill(
        q_quant[:rows],
        kv_cache,
        weights[:rows],
        chunk.block_table,
        chunk.cu_seq_lens,
        chunk.token_to_seq,
        chunk.cu_seqlen_ks[:rows],
        chunk.cu_seqlen_ke[:rows],
        topk_indices[:rows, :topk],
        topk,
    )
    return True


def _musa_indexer_cache_block(kv_cache: torch.Tensor, block_id: int) -> torch.Tensor:
    return kv_cache[block_id].view(torch.uint8).flatten()


def _musa_indexer_cache_rows(kv_cache: torch.Tensor) -> torch.Tensor:
    # One row per block over that block's own bytes: the block stride can also
    # span other caches that share the page.
    return kv_cache.as_strided(
        (kv_cache.shape[0], kv_cache[0].numel()),
        (kv_cache.stride(0), 1),
    )


def _musa_dequant_indexer_fp8_cache_row(
    kv_cache: torch.Tensor,
    block_id: int,
    pos_in_block: int,
    head_dim: int,
) -> torch.Tensor:
    block_size = kv_cache.shape[1]
    scale_dim = 4
    cache_block = _musa_indexer_cache_block(kv_cache, block_id)
    token_base = pos_in_block * head_dim
    scale_base = block_size * head_dim + pos_in_block * scale_dim
    values = (
        cache_block[token_base : token_base + head_dim]
        .contiguous()
        .view(torch.float8_e4m3fn)
        .to(torch.float32)
    )
    scale = (
        cache_block[scale_base : scale_base + scale_dim]
        .contiguous()
        .view(torch.float32)
    )
    return values * scale


def _musa_dequant_indexer_fp8_cache_rows(
    kv_cache: torch.Tensor,
    block_ids: torch.Tensor,
    pos_in_block: torch.Tensor,
    head_dim: int,
) -> torch.Tensor:
    if block_ids.numel() == 0:
        return torch.empty((0, head_dim), dtype=torch.float32, device=kv_cache.device)
    block_size = kv_cache.shape[1]
    block_ids = block_ids.to(torch.long)
    pos_in_block = pos_in_block.to(torch.long)
    valid = (
        (block_ids >= 0)
        & (block_ids < kv_cache.shape[0])
        & (pos_in_block >= 0)
        & (pos_in_block < block_size)
    )
    safe_blocks = block_ids.clamp(0, kv_cache.shape[0] - 1)
    safe_pos = pos_in_block.clamp(0, block_size - 1)
    selected_blocks = _musa_indexer_cache_rows(kv_cache).index_select(0, safe_blocks)
    value_offsets = safe_pos.unsqueeze(-1) * head_dim + torch.arange(
        head_dim, device=kv_cache.device, dtype=torch.long
    )
    values = (
        torch.gather(selected_blocks, 1, value_offsets)
        .contiguous()
        .view(torch.float8_e4m3fn)
        .to(torch.float32)
    )
    scale_offsets = (
        block_size * head_dim
        + safe_pos.unsqueeze(-1) * 4
        + torch.arange(4, device=kv_cache.device, dtype=torch.long)
    )
    scales = (
        torch.gather(selected_blocks, 1, scale_offsets)
        .contiguous()
        .view(torch.float32)
        .reshape(-1, 1)
    )
    dequant = values * scales
    return torch.where(valid.unsqueeze(-1), dequant, torch.zeros_like(dequant))


def _musa_gather_indexer_fp8_cache(
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    cu_seq_lens: torch.Tensor,
    head_dim: int,
) -> torch.Tensor:
    total_seq_lens = int(cu_seq_lens[-1].item())
    if total_seq_lens <= 0:
        return torch.empty((0, head_dim), dtype=torch.float32, device=kv_cache.device)
    block_size = kv_cache.shape[1]
    pieces = []
    for req_idx in range(block_table.shape[0]):
        start = int(cu_seq_lens[req_idx].item())
        end = int(cu_seq_lens[req_idx + 1].item())
        length = end - start
        if length <= 0:
            continue
        local_pos = torch.arange(length, device=kv_cache.device, dtype=torch.long)
        physical_blocks = block_table[
            req_idx,
            torch.div(local_pos, block_size, rounding_mode="floor").clamp(
                0, block_table.shape[1] - 1
            ),
        ]
        pieces.append(
            _musa_dequant_indexer_fp8_cache_rows(
                kv_cache,
                physical_blocks,
                local_pos.remainder(block_size),
                head_dim,
            )
        )
    if not pieces:
        return torch.empty((0, head_dim), dtype=torch.float32, device=kv_cache.device)
    return torch.cat(pieces, dim=0)


def _musa_gather_indexer_fp8_cache_quantized(
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    cu_seq_lens: torch.Tensor,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """FP8 keys and FP32 key scales of each request's cached rows, concatenated."""
    device = kv_cache.device
    num_blocks, block_size = kv_cache.shape[0], kv_cache.shape[1]
    value_bytes = block_size * head_dim
    rows = _musa_indexer_cache_rows(kv_cache)
    values, scales = [], []
    for req_idx in range(block_table.shape[0]):
        start = int(cu_seq_lens[req_idx].item())
        length = int(cu_seq_lens[req_idx + 1].item()) - start
        if length <= 0:
            continue
        req_blocks = block_table[req_idx, : (length + block_size - 1) // block_size].to(
            torch.long
        )
        data = rows.index_select(0, req_blocks.clamp(0, num_blocks - 1))
        valid = ((req_blocks >= 0) & (req_blocks < num_blocks)).repeat_interleave(
            block_size
        )[:length]
        values.append(data[:, :value_bytes].reshape(-1, head_dim)[:length])
        req_scales = (
            data[:, value_bytes : value_bytes + block_size * 4]
            .contiguous()
            .view(torch.float32)
            .reshape(-1)[:length]
        )
        scales.append(torch.where(valid, req_scales, torch.zeros_like(req_scales)))
    if not values:
        return (
            torch.empty((0, head_dim), dtype=torch.float8_e4m3fn, device=device),
            torch.empty((0,), dtype=torch.float32, device=device),
        )
    return (
        torch.cat(values).contiguous().view(torch.float8_e4m3fn),
        torch.cat(scales).contiguous(),
    )


# Bounds the [rows, keys] logits of one prefill tile.
_MUSA_INDEXER_MQA_LOGITS_TILE_BYTES = 256 << 20


def _musa_try_fill_prefill_topk_from_fp8_mqa_logits(
    q_quant: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    chunk,
    topk_indices: torch.Tensor,
    topk_tokens: int,
    head_dim: int,
) -> bool:
    """Prefill top-k from FP8 MQA logits over the gathered FP8 keys.

    The logits kernel and the windowed top-k take the FP8 cache values and
    scales directly; indices are window-local with -1 in unused slots.
    """
    if (
        head_dim != 128
        or q_quant.ndim != 3
        or q_quant.dtype != torch.float8_e4m3fn
        or kv_cache.dtype != torch.uint8
        or kv_cache.ndim != 3
        or weights.dtype != torch.float32
        or topk_tokens > 2048
    ):
        return False
    try:
        from mate.deep_gemm import fp8_mqa_logits
    except ImportError:
        return False
    rows = min(q_quant.shape[0], chunk.cu_seqlen_ks.numel(), topk_indices.shape[0])
    topk = min(int(topk_tokens), topk_indices.shape[1])
    if rows <= 0 or topk <= 0:
        return True
    k_fp8, k_scale = _musa_gather_indexer_fp8_cache_quantized(
        kv_cache, chunk.block_table, chunk.cu_seq_lens, head_dim
    )
    num_keys = k_fp8.shape[0]
    if num_keys == 0:
        topk_indices[:rows, :topk] = -1
        return True
    starts = chunk.cu_seqlen_ks[:rows].to(torch.int32).clamp(0, num_keys)
    ends = chunk.cu_seqlen_ke[:rows].to(torch.int32).clamp(0, num_keys)
    tile_rows = max(
        1,
        _MUSA_INDEXER_MQA_LOGITS_TILE_BYTES
        // (num_keys * _MUSA_INDEXER_LOGITS_DTYPE.itemsize),
    )
    starts_at_zero = _musa_indexer_windows_start_at_zero(starts, topk)
    for row_start in range(0, rows, tile_rows):
        row_end = min(rows, row_start + tile_rows)
        tile_starts = starts[row_start:row_end].contiguous()
        tile_ends = ends[row_start:row_end].contiguous()
        logits = fp8_mqa_logits(
            q_quant[row_start:row_end].contiguous(),
            (k_fp8, k_scale),
            weights[row_start:row_end].contiguous(),
            tile_starts,
            tile_ends,
            logits_dtype=_MUSA_INDEXER_LOGITS_DTYPE,
        )
        _musa_select_indexer_topk_windows(
            logits,
            tile_starts,
            tile_ends,
            topk_indices[row_start:row_end, :topk],
            topk,
            starts_at_zero,
        )
    return True


def _musa_sparse_indexer_logits(
    q: torch.Tensor,
    k: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    # q is FP8-dequantized without an explicit q scale; the FP8 q scale is
    # already folded into weights by fused_indexer_q_rope_quant.
    per_head = torch.einsum("h d, n d -> h n", q.to(torch.float32), k)
    per_head = per_head.clamp_min(0.0)
    return (per_head * weights.to(torch.float32).unsqueeze(-1)).sum(dim=0)


# Bounds the [rows, heads, keys] FP32 scores of one batched prefill chunk.
_MUSA_INDEXER_PREFILL_CHUNK_BYTES = 128 << 20


def _musa_fill_topk_rows_from_indexer_logits(
    q_deq: torch.Tensor,
    k_deq: torch.Tensor,
    weights: torch.Tensor,
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_tokens: int,
) -> None:
    """Top-k of each row's key window ``[ks, ke)``, as window-local indices.

    Rows are scored in chunks against all keys with the keys outside each
    window masked; unused top-k slots keep the caller's -1 fill.
    """
    rows = min(q_deq.shape[0], topk_indices.shape[0], cu_seqlen_ks.numel())
    num_keys = k_deq.shape[0]
    width = min(int(topk_tokens), topk_indices.shape[1], num_keys)
    if rows <= 0 or width <= 0:
        return
    heads = q_deq.shape[1]
    starts = cu_seqlen_ks[:rows].to(torch.long).unsqueeze(1)
    ends = cu_seqlen_ke[:rows].to(torch.long).unsqueeze(1)
    positions = torch.arange(num_keys, device=k_deq.device, dtype=torch.long)
    slots = torch.arange(width, device=k_deq.device, dtype=torch.long)
    keys_t = k_deq.t()
    chunk_rows = max(1, _MUSA_INDEXER_PREFILL_CHUNK_BYTES // (heads * num_keys * 4))
    for row_start in range(0, rows, chunk_rows):
        row_end = min(rows, row_start + chunk_rows)
        per_head = torch.matmul(q_deq[row_start:row_end], keys_t).clamp_min_(0.0)
        logits = (per_head * weights[row_start:row_end].unsqueeze(-1)).sum(dim=1)
        lo = starts[row_start:row_end]
        hi = ends[row_start:row_end]
        logits.masked_fill_((positions < lo) | (positions >= hi), float("-inf"))
        top = torch.topk(logits, width, dim=-1).indices
        in_window = slots < (hi - lo).clamp_min(0)
        topk_indices[row_start:row_end, :width] = torch.where(
            in_window, top - lo, torch.full_like(top, -1)
        ).to(topk_indices.dtype)


def _musa_fill_decode_topk_from_indexer_cache(
    q_deq: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    decode_metadata,
    topk_indices_buffer: torch.Tensor,
    topk_tokens: int,
    head_dim: int,
) -> None:
    seq_lens = decode_metadata.seq_lens.reshape(-1)
    rows = min(q_deq.shape[0], seq_lens.numel(), topk_indices_buffer.shape[0])
    block_size = kv_cache.shape[1]
    for row in range(rows):
        seq_len = int(seq_lens[row].item())
        if seq_len <= 0:
            continue
        block_row = min(row, decode_metadata.block_table.shape[0] - 1)
        local_pos = torch.arange(seq_len, device=kv_cache.device, dtype=torch.long)
        physical_blocks = decode_metadata.block_table[
            block_row,
            torch.div(local_pos, block_size, rounding_mode="floor").clamp(
                0, decode_metadata.block_table.shape[1] - 1
            ),
        ]
        gathered = _musa_dequant_indexer_fp8_cache_rows(
            kv_cache,
            physical_blocks,
            local_pos.remainder(block_size),
            head_dim,
        )
        k_i = min(int(topk_tokens), seq_len, topk_indices_buffer.shape[1])
        logits = _musa_sparse_indexer_logits(q_deq[row], gathered, weights[row])
        topk_indices_buffer[row, :k_i] = torch.topk(logits, k_i, dim=-1).indices.to(
            topk_indices_buffer.dtype
        )


def _musa_fill_decode_topk_from_indexer_cache_capture(
    q_deq: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    decode_metadata,
    topk_indices_buffer: torch.Tensor,
    topk_tokens: int,
    head_dim: int,
) -> None:
    seq_lens = decode_metadata.seq_lens.reshape(-1).to(torch.long)
    rows = min(q_deq.shape[0], seq_lens.numel(), topk_indices_buffer.shape[0])
    topk = min(int(topk_tokens), topk_indices_buffer.shape[1])
    if rows <= 0 or topk <= 0:
        return

    block_table = _musa_decode_block_table_for_token_rows(
        decode_metadata.block_table,
        rows,
    )
    if block_table is None:
        return
    block_size = kv_cache.shape[1]
    max_positions = block_table.shape[1] * block_size
    topk = min(topk, max_positions)
    topk_indices_buffer[:rows, :topk] = -1
    if max_positions <= 0:
        return

    local_pos = torch.arange(max_positions, device=kv_cache.device, dtype=torch.long)
    block_cols = torch.div(local_pos, block_size, rounding_mode="floor").clamp(
        0, block_table.shape[1] - 1
    )
    physical_blocks = block_table[:, block_cols]
    pos_in_block = local_pos.remainder(block_size).expand(rows, -1)

    gathered = _musa_dequant_indexer_fp8_cache_rows(
        kv_cache,
        physical_blocks.reshape(-1),
        pos_in_block.reshape(-1),
        head_dim,
    ).view(rows, max_positions, head_dim)

    q_rows = q_deq[:rows].to(torch.float32)
    weight_rows = weights[:rows].to(torch.float32)
    per_head = torch.einsum("r h d, r n d -> r h n", q_rows, gathered)
    per_head = per_head.clamp_min(0.0)
    logits = (per_head * weight_rows.unsqueeze(-1)).sum(dim=1)

    valid = local_pos.unsqueeze(0) < seq_lens[:rows].unsqueeze(-1)
    logits = torch.where(
        valid,
        logits,
        torch.full((), float("-inf"), dtype=logits.dtype, device=logits.device),
    )
    indices = torch.topk(logits, topk, dim=-1).indices.to(topk_indices_buffer.dtype)
    valid_counts = seq_lens[:rows].clamp(min=0, max=topk).unsqueeze(-1)
    rank_offsets = torch.arange(topk, device=kv_cache.device, dtype=torch.long)
    indices = torch.where(
        rank_offsets.unsqueeze(0) < valid_counts,
        indices,
        torch.full_like(indices, -1),
    )
    topk_indices_buffer[:rows, :topk] = indices


def _musa_fill_exact_sparse_indexer_indices_capture(
    hidden_states: torch.Tensor,
    k_cache_prefix: LayerNameType,
    kv_cache: torch.Tensor,
    q_quant: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    weights: torch.Tensor,
    topk_tokens: int,
    head_dim: int,
    max_model_len: int,
    topk_indices_buffer: torch.Tensor,
    use_fp4_cache: bool,
    mode: ExactIndexerMaterializationMode,
    topk_backend: str = "auto",
) -> torch.Tensor:
    # Avoid logger calls in fallback forward paths; these functions may be
    # reached while TorchDynamo/CUDA Graph capture is active.
    if use_fp4_cache or isinstance(q_quant, tuple):
        raise NotImplementedError(
            "MUSA learned-indexer capture supports the FP8 path only"
        )

    attn_metadata = get_forward_context().attn_metadata
    if not isinstance(attn_metadata, dict):
        return topk_indices_buffer

    metadata = attn_metadata.get(_resolve_layer_name(k_cache_prefix))
    if not isinstance(metadata, DeepseekV32IndexerMetadata):
        return topk_indices_buffer

    topk_indices_buffer[: hidden_states.shape[0]] = -1

    if (
        metadata.num_decodes > 0
        and metadata.decode is not None
        and not _musa_try_fill_decode_topk_from_indexer_cache_native(
            q_quant[: metadata.num_decode_tokens],
            kv_cache,
            weights[: metadata.num_decode_tokens],
            metadata.decode,
            topk_indices_buffer[: metadata.num_decode_tokens, :topk_tokens],
            topk_tokens,
            head_dim,
            max_model_len,
            mode,
            topk_backend=topk_backend,
        )
    ):
        raise RuntimeError(
            "No graph-safe MUSA decode indexer top-k path for this indexer "
            "cache; use cudagraph_mode=PIECEWISE."
        )

    if metadata.num_prefills > 0:
        # Prefill is handled by the eager materialized/native path. Graph
        # capture is decode-only for the DSV4 serving contract.
        pass

    return topk_indices_buffer


def _musa_split_prefill_chunk_per_request(chunk) -> list | None:
    """Split a multi-request prefill chunk into one chunk per request.

    The MUSA prefill top-k paths past 4096 compressed keys take a single
    request. Returns None for a single-request chunk, DCP-local bounds, or a
    request without compressed keys.
    """
    num_reqs = int(chunk.num_reqs)
    rows = int(chunk.token_end) - int(chunk.token_start)
    if num_reqs <= 1 or rows <= 0 or chunk.skip_kv_gather:
        return None
    if chunk.local_cu_seq_lens is not None and (
        chunk.local_cu_seq_lens is not chunk.cu_seq_lens
    ):
        return None

    cu_seq_lens = chunk.cu_seq_lens[: num_reqs + 1].to(torch.long)
    row_starts = chunk.cu_seqlen_ks[:rows].to(torch.long)
    # Rows are grouped by request; each row starts at its request's key offset.
    first_rows = (row_starts.unsqueeze(0) < cu_seq_lens[:-1].unsqueeze(1)).sum(dim=1)
    bounds = torch.cat([first_rows, cu_seq_lens]).tolist()
    row_bounds = bounds[:num_reqs] + [rows]
    seq_bounds = bounds[num_reqs:]

    sub_chunks = []
    for req in range(num_reqs):
        row_start, row_end = row_bounds[req], row_bounds[req + 1]
        seq_start, seq_end = seq_bounds[req], seq_bounds[req + 1]
        if row_end <= row_start or seq_end <= seq_start:
            return None
        cu_seq_lens_req = chunk.cu_seq_lens[req : req + 2] - seq_start
        sub_chunks.append(
            dataclasses.replace(
                chunk,
                block_table=chunk.block_table[req : req + 1],
                cu_seqlen_ks=chunk.cu_seqlen_ks[row_start:row_end] - seq_start,
                cu_seqlen_ke=chunk.cu_seqlen_ke[row_start:row_end] - seq_start,
                cu_seq_lens=cu_seq_lens_req,
                token_to_seq=chunk.token_to_seq[seq_start:seq_end] - req,
                total_seq_lens=seq_end - seq_start,
                token_start=int(chunk.token_start) + row_start,
                token_end=int(chunk.token_start) + row_end,
                num_reqs=1,
                local_cu_seq_lens=cu_seq_lens_req,
                local_total_seq_lens=seq_end - seq_start,
                max_local_total_seq_lens=seq_end - seq_start,
            )
        )
    return sub_chunks


def _musa_fill_exact_sparse_indexer_indices(
    hidden_states: torch.Tensor,
    k_cache_prefix: LayerNameType,
    kv_cache: torch.Tensor,
    q_quant: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    weights: torch.Tensor,
    topk_tokens: int,
    head_dim: int,
    max_model_len: int,
    topk_indices_buffer: torch.Tensor,
    use_fp4_cache: bool,
    mode: ExactIndexerMaterializationMode,
    topk_backend: str = "auto",
) -> torch.Tensor:
    if _musa_try_fill_all_sparse_indexer_indices(
        hidden_states,
        k_cache_prefix,
        topk_tokens,
        topk_indices_buffer,
    ):
        return topk_indices_buffer

    if _musa_sparse_indexer_is_current_stream_capturing():
        return _musa_fill_exact_sparse_indexer_indices_capture(
            hidden_states,
            k_cache_prefix,
            kv_cache,
            q_quant,
            weights,
            topk_tokens,
            head_dim,
            max_model_len,
            topk_indices_buffer,
            use_fp4_cache,
            mode,
            topk_backend,
        )

    if use_fp4_cache or isinstance(q_quant, tuple):
        raise NotImplementedError(
            "MUSA exact sparse-attention indexer fallback currently supports "
            "the FP8 indexer-cache path only."
        )

    attn_metadata = get_forward_context().attn_metadata
    if not isinstance(attn_metadata, dict):
        if _reserve_row_shard_exchange_transient is None:
            _ensure_sparse_indexer_row_shard_helpers()
        _reserve_row_shard_exchange_transient(topk_indices_buffer, hidden_states.device)
        return topk_indices_buffer

    metadata = attn_metadata.get(_resolve_layer_name(k_cache_prefix))
    if not isinstance(metadata, DeepseekV32IndexerMetadata):
        return topk_indices_buffer

    topk_indices_buffer[: hidden_states.shape[0]] = -1
    q_deq = None
    weights_fp32 = None

    if metadata.num_prefills > 0 and metadata.prefill is not None:
        if PrefillRowShard is None:
            _ensure_sparse_indexer_row_shard_helpers()
        row_shard = PrefillRowShard.from_metadata(
            metadata.prefill, metadata.num_decode_tokens
        )
        indices = metadata.prefill.shardq_gather_indices
        # Reference: AMD's rocm_aiter_sparse_attn_indexer in
        # vllm/v1/attention/ops/rocm_aiter_mla_sparse.py (vLLM #70007).
        # V4 may already project only local rows; GLM still passes full Q.
        if indices is not None and q_quant.shape[0] != indices.shape[0]:
            q_quant = (
                q_quant.view(torch.uint8).index_select(0, indices).view(q_quant.dtype)
            )
            weights = weights.index_select(0, indices)
        chunks = list(metadata.prefill.chunks)
        while chunks:
            chunk = chunks.pop(0)
            if row_shard is not None:
                narrowed = row_shard.narrow(chunk)
                if narrowed is None:
                    continue
                start, end, row_starts, row_ends = narrowed
                chunk = dataclasses.replace(
                    chunk,
                    token_start=start,
                    token_end=end,
                    cu_seqlen_ks=row_starts,
                    cu_seqlen_ke=row_ends,
                )
            token_start = int(chunk.token_start)
            token_end = int(chunk.token_end)
            if _musa_try_fill_prefill_topk_from_indexer_cache_native(
                q_quant[token_start:token_end],
                kv_cache,
                weights[token_start:token_end],
                chunk,
                topk_indices_buffer[token_start:token_end, :topk_tokens],
                topk_tokens,
                head_dim,
                mode,
                topk_backend=topk_backend,
            ):
                continue
            sub_chunks = _musa_split_prefill_chunk_per_request(chunk)
            if sub_chunks is not None:
                chunks[:0] = sub_chunks
                continue
            if _musa_try_fill_prefill_topk_from_fp8_mqa_logits(
                q_quant[token_start:token_end],
                kv_cache,
                weights[token_start:token_end],
                chunk,
                topk_indices_buffer[token_start:token_end, :topk_tokens],
                topk_tokens,
                head_dim,
            ):
                continue
            if q_deq is None:
                q_deq = q_quant.to(torch.float32)
            if weights_fp32 is None:
                weights_fp32 = weights.to(torch.float32)
            k_deq = _musa_gather_indexer_fp8_cache(
                kv_cache,
                chunk.block_table,
                chunk.cu_seq_lens,
                head_dim,
            )
            _musa_fill_topk_rows_from_indexer_logits(
                q_deq[token_start:token_end],
                k_deq,
                weights_fp32[token_start:token_end],
                chunk.cu_seqlen_ks,
                chunk.cu_seqlen_ke,
                topk_indices_buffer[token_start:token_end, :topk_tokens],
                topk_tokens,
            )

        if row_shard is not None:
            row_shard.exchange_topk(topk_indices_buffer, topk_tokens)
        elif (
            indices is not None
            and getattr(metadata.prefill, "shardq_split", None) is not None
            and mode is ExactIndexerMaterializationMode.DEEPSEEK_V4
        ):
            from vllm_musa.v1.attention.ops.shardq import exchange_shardq_topk

            exchange_shardq_topk(metadata.prefill, topk_indices_buffer, topk_tokens)

    if (
        metadata.num_decodes > 0
        and metadata.decode is not None
        and not _musa_try_fill_decode_topk_from_indexer_cache_native(
            q_quant[: metadata.num_decode_tokens],
            kv_cache,
            weights[: metadata.num_decode_tokens],
            metadata.decode,
            topk_indices_buffer[: metadata.num_decode_tokens, :topk_tokens],
            topk_tokens,
            head_dim,
            max_model_len,
            mode,
            topk_backend=topk_backend,
        )
    ):
        if q_deq is None:
            q_deq = q_quant.to(torch.float32)
        if weights_fp32 is None:
            weights_fp32 = weights.to(torch.float32)
        _musa_fill_decode_topk_from_indexer_cache_capture(
            q_deq[: metadata.num_decode_tokens],
            kv_cache,
            weights_fp32[: metadata.num_decode_tokens],
            metadata.decode,
            topk_indices_buffer[: metadata.num_decode_tokens, :topk_tokens],
            topk_tokens,
            head_dim,
        )

    return topk_indices_buffer
