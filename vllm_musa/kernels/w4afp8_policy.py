# SPDX-License-Identifier: Apache-2.0
_SMALL_MASKED_ROUTES = 128
_MASKED_CAPACITY_ALIGNMENT = 32
_MASKED_ROUTE_LIMIT = 384
_MASKED_ROW_LIMIT = 18432
_PREFILL_M256_MIN_TOKENS = 1024
_DSV41_EP8_SHAPE = (48, 2304, 5120, 6)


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


def _use_group128(capacity: int, k: int) -> bool:
    # At model widths, group-128 scales gave lower output cosine similarity
    # than per-token scales on MATE 0.2.8.post1.
    return capacity > 0 and k <= 256


def _ragged_alignment(
    tokens: int,
    experts: int,
    intermediate: int,
    hidden: int,
    topk: int,
    *,
    fp4: bool = False,
) -> int:
    """Select M256 ragged MUBIN tiles for FP4FP8 or large DSV4.1 EP8 prefill."""
    if fp4 or (
        tokens >= _PREFILL_M256_MIN_TOKENS
        and (experts, intermediate, hidden, topk) == _DSV41_EP8_SHAPE
    ):
        return 256
    return 128
