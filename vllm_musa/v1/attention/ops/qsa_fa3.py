"""Dense FA3 prefill adapter for the QSA attention window."""

from __future__ import annotations

import torch


def qsa_fa3_available() -> bool:
    """Whether the MUSA build exposes paged FlashAttention varlen."""
    from vllm_musa.v1.attention.backends import fa_utils

    return fa_utils.is_flash_attn_varlen_func_available()


def _dense_layout(
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return per-request query/key counts for an all-dense prefill step."""
    num_reqs = min(query_start_loc.shape[0] - 1, seq_lens.shape[0])
    query_start_loc = query_start_loc[: num_reqs + 1]
    seq_lens = seq_lens[:num_reqs].to(torch.int32)
    query_lens = (query_start_loc[1:] - query_start_loc[:-1]).to(torch.int32)
    # query_start_loc may be padded beyond the real batch. Zero padded rows so
    # FlashAttention does not consume stale seq_lens entries.
    used_k = torch.where(query_lens > 0, seq_lens, torch.zeros_like(seq_lens))
    used_q = torch.where(
        query_lens > 0, query_lens, torch.zeros_like(query_lens)
    )
    return query_start_loc, used_q, used_k


def qsa_dense_attention(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_table: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    max_query_len: int,
    max_seq_len: int,
    out: torch.Tensor,
) -> torch.Tensor:
    """Run dense causal FA3 when QSA selects the complete prefix."""
    from vllm_musa.v1.attention.backends import fa_utils

    if not fa_utils.is_flash_attn_varlen_func_available():
        raise RuntimeError("MUSA FlashAttention varlen is unavailable")

    query_start_loc, used_q, used_k = _dense_layout(query_start_loc, seq_lens)
    fa_utils.flash_attn_varlen_func(
        query,
        key_cache,
        value_cache,
        cu_seqlens_q=query_start_loc,
        max_seqlen_q=max_query_len,
        max_seqlen_k=max_seq_len,
        seqused_q=used_q,
        seqused_k=used_k,
        block_table=block_table,
        softmax_scale=query.shape[-1] ** -0.5,
        causal=True,
        out=out,
    )
    return out
