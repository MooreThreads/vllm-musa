"""QSA sparse-attention adapter for the installed MATE kernels.

Maps vllm-musa's packed QSA selection buffer onto ``mate.qsa_sparse_attention``
from the installed MATE package. The model hook decides whether a step uses
MATE or the in-tree kernel; this adapter is only entered for the MATE path.

Three layout facts drive this module:

* The last column of the packed buffer is the per-row valid count, not a token
  index, so it is stripped before the call.
* MATE's gate contract is a per-head scalar while vllm-musa's gate is per-dim,
  so ``gate=None`` is passed and the caller applies the output gate afterwards.
* vLLM keeps QSA K and V interleaved per page, so
  ``kv_cache.transpose(1, 2).split(head_size, -1)`` hands MATE strided 4-D views
  ``(pages, page_size, Hkv, head_size)``. MATE's paged core reads them in
  place: no gather, no dense buffer, and ``page_size`` comes off the key.
"""

from __future__ import annotations

from functools import lru_cache

import torch
from vllm.platforms import current_platform


def _load_qsa():
    from mate import qsa_sparse_attention

    return qsa_sparse_attention


@lru_cache(maxsize=1)
def mate_qsa_available() -> bool:
    """Whether this platform can dispatch QSA to the installed MATE package."""
    if not current_platform.is_musa():
        return False
    try:
        return callable(_load_qsa())
    except ImportError:
        return False


def mate_qsa_attention_with_positions(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    packed_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    seq_lens_k: torch.Tensor,
    query_positions: torch.Tensor,
    num_requests: int,
    out: torch.Tensor,
    block_indices: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run MATE with already-computed query positions.

    v0.36's QSA metadata preserves the positions that selected the compressed
    blocks, including MTP reuse steps, so the caller passes them directly rather
    than reconstructing them from query offsets.
    """
    qsa_sparse_attention = _load_qsa()

    # The packed MUSA layout reserves the final column for a valid-entry count.
    # MATE masks explicitly -1-padded entries, so strip the count before calling.
    token_indices = packed_indices[:, :-1]
    if not token_indices.is_contiguous():
        token_indices = token_indices.contiguous()
    # MATE's structured path decodes four-token blocks plus the current tail.
    # Keep arbitrary token-list layouts on the generic path.
    if (
        block_indices is not None
        and token_indices.shape[-1] != block_indices.shape[-1] * 4 + 3
    ):
        block_indices = None
    return qsa_sparse_attention(
        query,
        key_cache,
        value_cache,
        token_indices,
        block_indices=block_indices,
        token_to_req=token_to_req,
        num_requests=num_requests,
        seq_lens_k=seq_lens_k.to(torch.int32),
        query_positions=query_positions.to(torch.int32),
        block_table=block_table,
        page_size=int(key_cache.shape[1]),
        gate=None,
        out=out,
        backend="tilelang",
    )


def mate_qsa_attention(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    packed_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    seq_lens_k: torch.Tensor,
    query_positions: torch.Tensor,
    num_requests: int,
    out: torch.Tensor,
    block_indices: torch.Tensor | None = None,
) -> torch.Tensor:
    return mate_qsa_attention_with_positions(
        query,
        key_cache,
        value_cache,
        packed_indices,
        block_table,
        token_to_req,
        seq_lens_k,
        query_positions,
        num_requests,
        out,
        block_indices=block_indices,
    )


def mate_query_positions(
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    token_to_req: torch.Tensor,
    num_tokens: int,
) -> torch.Tensor:
    """Per-token absolute KV positions for a mixed prefill/decode step.

    vLLM v1 metadata here has no ``positions`` tensor. ``query_start_loc`` marks
    each request's token range and ``seq_lens`` is the post-step length of that
    request, so token ``t`` of request ``r`` sits at
    ``seq_lens[r] - (query_start_loc[r + 1] - t)``. Everything is tensor ops
    (no host sync), so a decode graph can capture it.
    """
    if token_to_req.numel() > num_tokens:
        token_to_req = token_to_req[:num_tokens]
    reqs = token_to_req.to(torch.int64)
    ends = query_start_loc.index_select(0, reqs + 1).to(torch.int64)
    tokens = torch.arange(num_tokens, device=seq_lens.device, dtype=torch.int64)
    positions = seq_lens.to(torch.int64).index_select(0, reqs) - (ends - tokens)
    return positions.to(torch.int32)
