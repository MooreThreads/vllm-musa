# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MATE QSA kernel dispatch and pre-capture warmup adapters for Qwen4Exp QSA."""

from __future__ import annotations

import os
from typing import Any

import torch
from vllm.logger import init_logger

logger = init_logger(__name__)

try:
    from mate.qsa_interface import qsa_mqa_decode as _mate_qsa_mqa_decode
    from mate.qsa_interface import qsa_sparse_attention as _mate_qsa_sparse_attention
except (ImportError, ModuleNotFoundError):
    _mate_qsa_mqa_decode = None
    _mate_qsa_sparse_attention = None

# Minimum prefill token count to route QSA sparse attention to MATE: cold-cache
# S5000 A/B measures 0.95x at 8 rows (0.557 ms vs 0.529 ms on Triton), 2.20x at
# 64 rows, and 4.37x at 256 rows, so 1..15 row prefills stay on Triton.
_MATE_QSA_PREFILL_MIN_ROWS = 16

__all__ = [
    "mate_qsa_available",
    "mate_qsa_mqa_decode_eligible",
    "mate_qsa_sparse_eligible",
    "try_mate_qsa_mqa_decode",
    "try_mate_qsa_sparse_attention",
    "warmup_mate_qsa",
]


def mate_qsa_available() -> bool:
    """Return True when MATE exports the QSA interface and is not disabled."""
    if os.environ.get("VLLM_MUSA_DISABLE_MATE_QSA") == "1":
        return False
    return _mate_qsa_sparse_attention is not None and _mate_qsa_mqa_decode is not None


def _kv_layout_eligible(tensor: torch.Tensor) -> bool:
    """Check 16-byte alignment and unit D-stride required by MATE QSA gathers."""
    if tensor.ndim != 4 or tensor.stride(-1) != 1:
        return False
    if any(stride < 0 for stride in tensor.stride()):
        return False
    vector_elements = 16 // tensor.element_size()
    return tensor.data_ptr() % 16 == 0 and all(
        size <= 1 or stride % vector_elements == 0
        for size, stride in zip(tensor.shape[:-1], tensor.stride()[:-1])
    )


def mate_qsa_sparse_eligible(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    *,
    k_scale: float | None = None,
    v_scale: float | None = None,
) -> bool:
    """Return True when ``mate.qsa_interface.qsa_sparse_attention`` supports inputs."""
    if not mate_qsa_available():
        return False
    if query.device.type != "musa":
        return False
    if query.dtype not in (torch.bfloat16, torch.float16):
        return False
    if key_cache.dtype != query.dtype or value_cache.dtype != query.dtype:
        return False
    if (k_scale is not None and k_scale != 1.0) or (
        v_scale is not None and v_scale != 1.0
    ):
        return False
    if query.ndim != 3 or key_cache.ndim != 4 or value_cache.shape != key_cache.shape:
        return False
    if query.shape[-1] != 256 or key_cache.shape[-1] != 256:
        return False
    num_heads = int(query.shape[1])
    num_kv_heads = int(key_cache.shape[2])
    if num_heads <= 0 or num_kv_heads <= 0 or num_heads % num_kv_heads != 0:
        return False
    group_size = num_heads // num_kv_heads
    if not (1 <= group_size <= 16):
        return False
    if any(stride < 0 for stride in query.stride()):
        return False
    return _kv_layout_eligible(key_cache) and _kv_layout_eligible(value_cache)


def try_mate_qsa_sparse_attention(
    *,
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    token_to_req: torch.Tensor,
    logical_positions: torch.Tensor | None,
    use_prefill_config: bool,
    out: torch.Tensor,
    output_gate: torch.Tensor,
    scale: float,
    k_scale: float | None = None,
    v_scale: float | None = None,
) -> bool:
    """Dispatch QSA sparse attention to MATE when eligible; return True if handled."""
    # Route QSA sparse attention to MATE on prefill batches of at least
    # _MATE_QSA_PREFILL_MIN_ROWS tokens: kernel-level cold-cache S5000 A/B
    # measures 1.36x at 16 rows, 2.35x at 64 rows, and 4.30x at 256 rows over
    # Triton, while 8-row prefill stays on Triton. Small-batch decode stays on
    # Triton split-k unless VLLM_MUSA_MATE_QSA_DECODE=1 is set explicitly.
    decode_forced = os.environ.get("VLLM_MUSA_MATE_QSA_DECODE") == "1"
    if not use_prefill_config and not decode_forced:
        return False

    num_tokens = int(query.shape[0])
    if use_prefill_config and 0 < num_tokens < _MATE_QSA_PREFILL_MIN_ROWS:
        return False

    if not mate_qsa_sparse_eligible(
        query,
        key_cache,
        value_cache,
        k_scale=k_scale,
        v_scale=v_scale,
    ):
        return False

    if num_tokens == 0:
        return True

    # Qwen4Exp appends each row's valid-entry count in the trailing column;
    # MATE expects pure -1-padded token IDs [rows, selected_tokens].
    token_indices = logical_indices[:, :-1]
    if token_indices.dtype != torch.int32:
        token_indices = token_indices.to(torch.int32)

    num_reqs = min(int(block_table.shape[0]), int(seq_lens.shape[0]))
    if num_reqs <= 0:
        return False
    block_table_i32 = block_table[:num_reqs]
    if block_table_i32.dtype != torch.int32:
        block_table_i32 = block_table_i32.to(torch.int32)
    seq_lens_i32 = seq_lens[:num_reqs]
    if seq_lens_i32.dtype != torch.int32:
        seq_lens_i32 = seq_lens_i32.to(torch.int32)
    token_to_req_i32 = token_to_req[:num_tokens]
    if token_to_req_i32.dtype != torch.int32:
        token_to_req_i32 = token_to_req_i32.to(torch.int32)

    query_positions_i32: torch.Tensor | None = None
    if logical_positions is not None:
        query_positions_i32 = logical_positions[:num_tokens]
        if query_positions_i32.dtype != torch.int32:
            query_positions_i32 = query_positions_i32.to(torch.int32)

    # Enable warp-specialized TME prefill on canonical TP1 24/2/256 K=2051
    # shapes with strided packed-slab K/V caches when rows >= 7.
    use_ws = (
        os.environ.get("VLLM_MUSA_QSA_WARP_SPECIALIZED", "1") != "0"
        and use_prefill_config
        and num_tokens >= 7
        and tuple(query.shape[1:]) == (24, 256)
        and tuple(key_cache.shape[2:]) == (2, 256)
        and int(token_indices.shape[1]) == 2051
    )

    assert _mate_qsa_sparse_attention is not None
    # Pass gate=None because MATE's gate parameter is per-head [rows, Hq],
    # whereas Qwen4Exp's output_gate is elementwise [rows, Hq, D].
    _mate_qsa_sparse_attention(
        query,
        key_cache,
        value_cache,
        token_indices,
        token_to_req=token_to_req_i32,
        num_requests=num_reqs,
        seq_lens_k=seq_lens_i32,
        query_positions=query_positions_i32,
        block_table=block_table_i32,
        scale=scale,
        gate=None,
        warp_specialized=use_ws,
        out=out,
    )
    out.mul_(torch.sigmoid(output_gate.float()))
    return True


def mate_qsa_mqa_decode_eligible(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    visible_blocks: torch.Tensor,
    decode_query_len: int,
) -> bool:
    """Return True when ``mate.qsa_interface.qsa_mqa_decode`` supports inputs."""
    if not mate_qsa_available():
        return False
    if decode_query_len != 1 or q.device.type != "musa":
        return False
    if q.dtype not in (torch.bfloat16, torch.float16) or k_cache.dtype != q.dtype:
        return False
    if q.ndim != 3 or tuple(q.shape[1:]) != (4, 128):
        return False
    if k_cache.ndim != 4 or tuple(k_cache.shape[2:]) != (1, 128):
        return False
    if int(k_cache.shape[1]) not in (8, 16, 32, 64):
        return False
    if k_cache.stride(-1) != 1:
        return False
    batch = int(q.shape[0])
    if batch <= 0:
        return False
    return (
        page_table.ndim == 2
        and int(page_table.shape[0]) == batch
        and int(page_table.shape[1]) > 0
        and visible_blocks.ndim == 1
        and int(visible_blocks.shape[0]) == batch
    )


def try_mate_qsa_mqa_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    visible_blocks: torch.Tensor,
    decode_query_len: int,
) -> torch.Tensor | None:
    """Compute decode MQA logits via MATE when eligible; else return None."""
    if not mate_qsa_mqa_decode_eligible(
        q,
        k_cache,
        page_table,
        visible_blocks,
        decode_query_len,
    ):
        return None

    page_table_i32 = (
        page_table if page_table.dtype == torch.int32 else page_table.to(torch.int32)
    )
    context_lens_i32 = (
        visible_blocks
        if visible_blocks.dtype == torch.int32
        else visible_blocks.to(torch.int32)
    )
    columns = int(page_table.shape[1]) * int(k_cache.shape[1])
    assert _mate_qsa_mqa_decode is not None
    # Upstream Qwen4Exp MQA indexer scores unscaled sum_h(relu(k @ q_h)).
    return _mate_qsa_mqa_decode(
        q,
        k_cache,
        page_table_i32,
        context_lens_i32,
        columns,
        scale=1.0,
    )


def warmup_mate_qsa(
    *,
    indexer: Any,
    owner: Any,
    comp_block_table: torch.Tensor,
    main_block_table: torch.Tensor,
) -> list[str]:
    """Compile reachable MATE QSA TileLang specializations before graph capture."""
    if not mate_qsa_available():
        return []

    warmed: list[str] = []
    comp_cache = indexer.compressed_key_cache.kv_cache
    if (
        isinstance(comp_cache, torch.Tensor)
        and comp_cache.device.type == "musa"
        and comp_cache.dtype in (torch.bfloat16, torch.float16)
        and comp_cache.ndim == 4
        and tuple(comp_cache.shape[2:]) == (1, 128)
        and int(comp_cache.shape[1]) in (8, 16, 32, 64)
        and int(indexer.index_n_heads) == 4
        and int(indexer.index_head_dim) == 128
    ):
        device = comp_cache.device
        dtype = comp_cache.dtype
        max_pages = max(1, min(int(comp_block_table.shape[-1]), 4))
        for batch in (1, 2):
            q_dummy = torch.zeros((batch, 4, 128), device=device, dtype=dtype)
            pt_dummy = torch.zeros((batch, max_pages), device=device, dtype=torch.int32)
            ctx_dummy = torch.ones((batch,), device=device, dtype=torch.int32)
            _ = try_mate_qsa_mqa_decode(
                q_dummy,
                comp_cache,
                pt_dummy,
                ctx_dummy,
                decode_query_len=1,
            )
        warmed.append(f"mqa_decode(page_size={int(comp_cache.shape[1])})")

    kv_cache = getattr(owner, "kv_cache", None)
    raw_head_dim = getattr(owner, "head_dim", None)
    raw_num_heads = getattr(owner, "num_heads", None)
    if (
        isinstance(kv_cache, torch.Tensor)
        and kv_cache.device.type == "musa"
        and kv_cache.ndim == 4
        and raw_head_dim is not None
        and raw_num_heads is not None
        and int(raw_head_dim) == 256
        and getattr(owner, "kv_cache_dtype", "bfloat16") not in ("fp8", "fp8_e4m3")
    ):
        head_dim = int(raw_head_dim)
        num_heads = int(raw_num_heads)
        key_cache, value_cache = kv_cache.transpose(1, 2).split(head_dim, dim=-1)
        device = kv_cache.device
        dtype = key_cache.dtype
        raw_packed_width = getattr(indexer, "packed_output_width", None)
        width = (
            int(raw_packed_width) - 1
            if raw_packed_width is not None
            else int(getattr(indexer, "output_width", 0))
        )
        q_probe = torch.zeros((1, num_heads, head_dim), device=device, dtype=dtype)
        if width > 0 and mate_qsa_sparse_eligible(q_probe, key_cache, value_cache):
            max_pages = max(1, min(int(main_block_table.shape[-1]), 4))
            row_profiles = (16,) if width == 2051 else (16, 64)
            for rows in row_profiles:
                q_dummy = torch.zeros(
                    (rows, num_heads, head_dim), device=device, dtype=dtype
                )
                out_dummy = torch.empty_like(q_dummy)
                gate_dummy = torch.zeros_like(q_dummy)
                idx_dummy = torch.full(
                    (rows, width + 1), -1, device=device, dtype=torch.int32
                )
                idx_dummy[:, 0] = 0
                idx_dummy[:, -1] = 1
                bt_dummy = torch.zeros((1, max_pages), device=device, dtype=torch.int32)
                sl_dummy = torch.full(
                    (1,), max(1, rows), device=device, dtype=torch.int32
                )
                t2r_dummy = torch.zeros((rows,), device=device, dtype=torch.int32)
                pos_dummy = torch.arange(rows, device=device, dtype=torch.int32)
                try_mate_qsa_sparse_attention(
                    query=q_dummy,
                    key_cache=key_cache,
                    value_cache=value_cache,
                    logical_indices=idx_dummy,
                    block_table=bt_dummy,
                    seq_lens=sl_dummy,
                    token_to_req=t2r_dummy,
                    logical_positions=pos_dummy,
                    use_prefill_config=True,
                    out=out_dummy,
                    output_gate=gate_dummy,
                    scale=head_dim**-0.5,
                )
                warmed.append(f"sparse_attn(rows={rows},prefill=True)")

    return warmed
