# SPDX-License-Identifier: Apache-2.0
import os
from functools import cache

_SMALL_MASKED_ROUTES = 128
_MASKED_CAPACITY_ALIGNMENT = 32
_MASKED_ROUTE_LIMIT = 384
_MASKED_ROW_LIMIT = 18432


def _max_masked_routes(experts: int) -> int:
    """Always allow 128 routes; larger batches must fit the load and row limits."""
    alignment = _MASKED_CAPACITY_ALIGNMENT
    row_limit = (_MASKED_ROW_LIMIT // experts // alignment) * alignment
    return max(_SMALL_MASKED_ROUTES, min(_MASKED_ROUTE_LIMIT, 32 * experts, row_limit))


def _masked_capacity(routes: int, experts: int) -> int:
    """Return the padded per-expert capacity, or zero for ragged dispatch."""
    if routes <= 32:
        return max(4, 1 << (routes - 1).bit_length())
    if routes > _SMALL_MASKED_ROUTES and routes > _max_masked_routes(experts):
        return 0
    alignment = _MASKED_CAPACITY_ALIGNMENT
    return (routes + alignment - 1) // alignment * alignment


@cache
def _groupwise_a_max_k() -> int | None:
    """Resolve the cached scale policy for this process before the first GEMM."""
    override = os.getenv("VLLM_MUSA_W4AFP8_GROUPWISE_A")
    if override is None:
        # Work around incorrect MATE masked GEMM results with group-128 at K > 256.
        return 256
    if override == "0":
        return 0
    if override == "1":
        return None
    raise ValueError("VLLM_MUSA_W4AFP8_GROUPWISE_A must be 0 or 1")
