"""QSA sparse-attention adapter for the installed MATE kernels.

Maps vllm-musa's packed QSA selection buffer onto ``mate.qsa_sparse_attention``
from the installed MATE package (``/home/dist/software/mate`` in the dev
environment). The model hook decides whether a step uses MATE or the in-tree
kernel; this adapter is only entered for the MATE path.

Three layout facts drive this module:

* The last column of the packed buffer is the per-row valid count, not a token
  index, so it is stripped before the call.
* MATE's gate contract is a per-head scalar while vllm-musa's gate is per-dim,
  so ``gate=None`` is passed and the caller applies
  ``_apply_qsa_output_gate`` afterwards.
* vLLM keeps QSA K and V interleaved per page, so
  ``kv_cache.transpose(1, 2).split(head_size, -1)`` hands MATE strided views.
  MATE accepts them, but every fast path is gated on ``key.is_contiguous()``
  and the strided fallback is a scalar gather (10-37x slower, MUSA-100056).

Layout adaptation follows MATE's own mamba adapter: vLLM owns the cache layout
and the adapter restores what the kernel needs. Two ways to do that were
measured on S5000 (MUSA-100057):

* packing the whole page pool costs 1.39 GiB per K/V per layer *per step*
  (~4.5 ms/layer, a flat ~54 ms/step tax no matter the context);
* ``index_select`` over the pool is no better - it degenerates to a ~2.3 ms
  fixed-cost kernel on this strided layout;
* plain advanced indexing ``key[pages]`` is cheap (measured ~0.14 ms/layer) but
  on MUSA it returns a *view* that keeps the pool's strides, so MATE would
  still see a strided cache; one explicit ``.contiguous()`` is required.

The gather therefore costs ~0.2 ms/layer instead of ~4.5 ms.

So the adapter gathers only the pages named by ``block_table`` with advanced
indexing:

* the index is ``block_table`` reshaped to a static ``[requests * max_pages]``
  vector, so shapes never depend on the batch's current sequence length and
  the op can be captured in a decode graph;
* ``block_table`` is remapped to the gathered page numbers, which is the
  contract MATE's paged core expects (``physical = page * page_size + offset``);
* ``-1`` padding gathers page 0 and stays ``-1`` in the remap, so MATE masks
  those rows exactly as it did with the un-compacted table.

P0 is now implemented on the MATE side (relaxing the contiguity guards so the
paged core reads strides in place), so the default is to hand MATE the strided
views unchanged: no gather, no extra buffer. ``materialize_kv="pages"`` and
``"pool"`` remain only as A/B controls for the MUSA-100057 evidence.
"""

from __future__ import annotations

import inspect
from functools import lru_cache

import torch


def _load_qsa():
    from mate import qsa_sparse_attention

    return qsa_sparse_attention


@lru_cache(maxsize=1)
def _installed_mate_supports_strided_kv() -> bool:
    try:
        from mate.qsa_kernels.core import run_qsa_core_paged_prefill
        return "kv_page_size" in inspect.signature(
            run_qsa_core_paged_prefill
        ).parameters
    except Exception:
        return False


def mate_qsa_available(query: torch.Tensor, key_cache: torch.Tensor) -> bool:
    """Installed MATE must be BF16 and expose the strided-KV QSA ABI."""
    if query.dtype is not torch.bfloat16 or key_cache.dtype is not torch.bfloat16:
        return False
    return _installed_mate_supports_strided_kv()


def _materialized(tensor: torch.Tensor) -> torch.Tensor:
    """P1 behaviour: pack the whole page pool. Kept for A/B evidence only."""
    if tensor.is_contiguous():
        return tensor
    return tensor.contiguous()


def _compact_pages(
    key: torch.Tensor,
    value: torch.Tensor,
    block_table: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gather the pages ``block_table`` names into a dense, graph-safe cache.

    ``block_table`` is ``[requests, max_pages]`` int32 with ``-1`` padding. The
    flat form fixes the gather shape for a given capture, so a decode graph
    replays with new page numbers without re-capturing or reallocating.
    """
    requests, max_pages = block_table.shape
    if block_table.dtype is not torch.int32:
        block_table = block_table.to(torch.int32)
    flat = block_table.reshape(-1)
    valid = flat >= 0
    gather = torch.where(valid, flat, torch.zeros_like(flat))
    # On MUSA advanced indexing yields a view that keeps the pool strides, so
    # the explicit contiguous() is what actually hands MATE a dense page set.
    key_pages = key[gather].reshape(requests * max_pages, *key.shape[1:]).contiguous()
    value_pages = value[gather].reshape(
        requests * max_pages, *value.shape[1:]
    ).contiguous()
    remap = torch.where(
        valid,
        torch.arange(flat.numel(), dtype=torch.int32, device=flat.device),
        torch.full_like(flat, -1),
    ).view(requests, max_pages)
    return key_pages, value_pages, remap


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
    *,
    materialize_kv: str = "none",
) -> torch.Tensor:
    qsa_sparse_attention = _load_qsa()

    token_indices = packed_indices[:, :-1]
    if not token_indices.is_contiguous():
        token_indices = token_indices.contiguous()
    if materialize_kv not in ("pages", "pool", "none"):
        raise ValueError(f"unknown materialize_kv mode: {materialize_kv!r}")
    key = key_cache
    value = value_cache
    # Default "none": MATE's paged core consumes the strided views directly
    # (zero copy, MUSA-100057 P0). The other modes exist only for A/B.
    if materialize_kv == "pool":
        key = _materialized(key)
        value = _materialized(value)
    elif materialize_kv == "pages" and not (
        key.is_contiguous() and value.is_contiguous()
    ):
        key, value, block_table = _compact_pages(key, value, block_table)
    return qsa_sparse_attention(
        query,
        key,
        value,
        token_indices,
        token_to_req=token_to_req,
        num_requests=num_requests,
        seq_lens_k=seq_lens_k.to(torch.int32),
        query_positions=query_positions.to(torch.int32),
        block_table=block_table,
        page_size=int(key.shape[1]),
        gate=None,
        out=out,
        backend="tilelang",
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
