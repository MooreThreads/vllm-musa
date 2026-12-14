# SPDX-License-Identifier: Apache-2.0
_SMALL_MASKED_ROUTES = 128
_MASKED_CAPACITY_ALIGNMENT = 32
_MASKED_ROUTE_LIMIT = 384
_W4AFP8_MASKED_ROUTE_LIMIT = 768
_MASKED_ROW_LIMIT = 18432
_W4AFP8_MASKED_ROW_LIMIT = 36864
_PREFILL_M256_MIN_TOKENS = 1024
_DSV41_TOTAL_EXPERTS = 384
_DSV41_MOE_SHAPE = (2304, 5120, 6)
_SUPPORTED_EP_SIZES = (1, 2, 4, 8)


def _max_masked_routes(experts: int, *, fp4: bool = False) -> int:
    """Always allow 128 routes; larger batches must fit the load and row limits."""
    alignment = _MASKED_CAPACITY_ALIGNMENT
    route_limit = _MASKED_ROUTE_LIMIT if fp4 else _W4AFP8_MASKED_ROUTE_LIMIT
    max_rows = _MASKED_ROW_LIMIT if fp4 else _W4AFP8_MASKED_ROW_LIMIT
    row_limit = (max_rows // experts // alignment) * alignment
    return max(_SMALL_MASKED_ROUTES, min(route_limit, 32 * experts, row_limit))


def _masked_capacity(routes: int, experts: int, *, fp4: bool = False) -> int:
    """Return the padded per-expert capacity, or zero for ragged dispatch."""
    if routes <= 32:
        return max(4, 1 << (routes - 1).bit_length())
    if routes > _SMALL_MASKED_ROUTES and routes > _max_masked_routes(experts, fp4=fp4):
        return 0
    alignment = _MASKED_CAPACITY_ALIGNMENT
    return (routes + alignment - 1) // alignment * alignment


def _use_group128(capacity: int, k: int) -> bool:
    # At model widths, group-128 scales gave lower output cosine similarity
    # than per-token scales on MATE 0.2.8.post1.
    return capacity > 0 and k <= 256


def _ragged_alignment(
    tokens: int = 0,
    experts: int = 0,
    intermediate: int = 0,
    hidden: int = 0,
    topk: int = 0,
    total_experts: int | None = None,
    *,
    fp4: bool = False,
) -> int:
    """Select ragged MUBIN tile height (FP4FP8 requires 256; S4FP8 upgrades DSV4.1 prefill)."""
    if fp4:
        return 256
    resolved_total = _DSV41_TOTAL_EXPERTS if total_experts is None else total_experts
    if (
        tokens >= _PREFILL_M256_MIN_TOKENS
        and experts > 0
        and resolved_total == _DSV41_TOTAL_EXPERTS
        and resolved_total % experts == 0
        and resolved_total // experts in _SUPPORTED_EP_SIZES
        and (intermediate, hidden, topk) == _DSV41_MOE_SHAPE
    ):
        return 256
    return 128
