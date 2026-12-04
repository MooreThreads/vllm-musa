from __future__ import annotations

from math import prod

import torch
from vllm.triton_utils import tl, triton
from vllm.v1.worker.workspace import (
    current_workspace_manager,
    is_workspace_manager_initialized,
)

from vllm_musa.kernels.w4afp8_policy import _groupwise_a_max_k


@triton.jit
def _initialize_ragged_indices(
    indices_ptr,
    act_scales_ptr,
    inter_scales_ptr,
    ROWS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = rows < ROWS
    tl.store(indices_ptr + rows, tl.where(rows % 128 == 0, 0, -1), mask)
    tl.store(act_scales_ptr + rows, 1.0, mask)
    tl.store(inter_scales_ptr + rows, 1.0, mask)


@triton.jit
def _assign_expert_rows(
    topk_ids_ptr,
    expert_map_ptr,
    counts_ptr,
    local_ids_ptr,
    slots_ptr,
    ROUTES: tl.constexpr,
    TOTAL_EXPERTS: tl.constexpr,
    LOCAL_EXPERTS: tl.constexpr,
    HAS_MAP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    routes = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    global_ids = tl.load(topk_ids_ptr + routes, routes < ROUTES, other=-1).to(tl.int32)
    valid = (routes < ROUTES) & (global_ids >= 0) & (global_ids < TOTAL_EXPERTS)
    if HAS_MAP:
        local_ids = tl.load(expert_map_ptr + global_ids, valid, other=-1)
    else:
        local_ids = global_ids
    valid = valid & (local_ids >= 0) & (local_ids < LOCAL_EXPERTS)
    slots = tl.atomic_add(counts_ptr + local_ids, 1, mask=valid, sem="relaxed")
    tl.store(local_ids_ptr + routes, tl.where(valid, local_ids, -1), routes < ROUTES)
    tl.store(slots_ptr + routes, tl.where(valid, slots, -1), routes < ROUTES)


@triton.jit
def _quantize_tokens_group128(
    input_ptr,
    quantized_ptr,
    scales_ptr,
    HIDDEN: tl.constexpr,
    K_BLOCKS: tl.constexpr,
    GROUPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    groups = (tl.program_id(1) * GROUPS + tl.arange(0, GROUPS)).to(tl.int64)
    group_mask = groups < K_BLOCKS
    columns = groups[:, None] * BLOCK + tl.arange(0, BLOCK)[None, :]
    mask = group_mask[:, None] & (columns < HIDDEN)
    values = tl.load(input_ptr + token * HIDDEN + columns, mask, other=0.0).to(
        tl.float32
    )
    scale = tl.maximum(tl.max(tl.abs(values), 1), 1.0e-4) / 448.0
    quantized = tl.maximum(tl.minimum(values / scale[:, None], 448.0), -448.0)
    tl.store(
        quantized_ptr + token * HIDDEN + columns,
        quantized.to(quantized_ptr.dtype.element_ty),
        mask,
    )
    tl.store(scales_ptr + token * K_BLOCKS + groups, scale, group_mask)


@triton.jit
def _quantize_and_scatter_small(
    input_ptr,
    local_ids_ptr,
    slots_ptr,
    quantized_ptr,
    scales_ptr,
    TOPK: tl.constexpr,
    HIDDEN: tl.constexpr,
    CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    route = tl.program_id(0).to(tl.int64)
    expert = tl.load(local_ids_ptr + route)
    slot = tl.load(slots_ptr + route)
    if expert >= 0:
        token = (route // TOPK).to(tl.int64)
        destination = (expert.to(tl.int64) * CAPACITY + slot.to(tl.int64)).to(tl.int64)
        columns = tl.arange(0, BLOCK)
        mask = columns < HIDDEN
        values = tl.load(input_ptr + token * HIDDEN + columns, mask, other=0.0).to(
            tl.float32
        )
        scale = tl.maximum(tl.max(tl.abs(values), 0), 1.0e-4) / 448.0
        quantized = tl.maximum(tl.minimum(values / scale, 448.0), -448.0).to(
            quantized_ptr.dtype.element_ty
        )
        tl.store(quantized_ptr + destination * HIDDEN + columns, quantized, mask)
        tl.store(scales_ptr + destination, scale)


@triton.jit
def _quantize_tokens_per_row(
    input_ptr,
    quantized_ptr,
    scales_ptr,
    HIDDEN: tl.constexpr,
    BLOCK: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    if HIDDEN <= BLOCK:
        columns = tl.arange(0, BLOCK)
        mask = columns < HIDDEN
        values = tl.load(input_ptr + token * HIDDEN + columns, mask, other=0.0).to(
            tl.float32
        )
        scale = tl.maximum(tl.max(tl.abs(values), 0), 1.0e-4) / 448.0
        quantized = tl.maximum(tl.minimum(values / scale, 448.0), -448.0)
        tl.store(
            quantized_ptr + token * HIDDEN + columns,
            quantized.to(quantized_ptr.dtype.element_ty),
            mask,
        )
        tl.store(scales_ptr + token, scale)
    else:
        max_abs = 1.0e-4
        for start in range(0, HIDDEN, BLOCK):
            columns = start + tl.arange(0, BLOCK)
            values = tl.load(
                input_ptr + token * HIDDEN + columns, columns < HIDDEN, other=0.0
            ).to(tl.float32)
            max_abs = tl.maximum(max_abs, tl.max(tl.abs(values), 0))
        scale = max_abs / 448.0
        for start in range(0, HIDDEN, BLOCK):
            columns = start + tl.arange(0, BLOCK)
            values = tl.load(
                input_ptr + token * HIDDEN + columns, columns < HIDDEN, other=0.0
            ).to(tl.float32)
            quantized = tl.maximum(tl.minimum(values / scale, 448.0), -448.0)
            tl.store(
                quantized_ptr + token * HIDDEN + columns,
                quantized.to(quantized_ptr.dtype.element_ty),
                columns < HIDDEN,
            )
        tl.store(scales_ptr + token, scale)


@triton.jit
def _scatter_quantized_rows(
    token_quantized_i32_ptr,
    token_scales_ptr,
    local_ids_ptr,
    slots_ptr,
    offsets_ptr,
    quantized_i32_ptr,
    scales_ptr,
    indices_ptr,
    TOPK: tl.constexpr,
    HIDDEN_WORDS: tl.constexpr,
    K_BLOCKS: tl.constexpr,
    MASKED: tl.constexpr,
    CAPACITY: tl.constexpr,
    BLOCK_WORDS: tl.constexpr,
    SCALE_BLOCK: tl.constexpr,
):
    route = tl.program_id(0).to(tl.int64)
    expert = tl.load(local_ids_ptr + route)
    slot = tl.load(slots_ptr + route)
    if expert >= 0:
        token = (route // TOPK).to(tl.int64)
        expert_idx = expert.to(tl.int64)
        slot_idx = slot.to(tl.int64)
        if MASKED:
            destination = expert_idx * CAPACITY + slot_idx
        else:
            destination = tl.load(offsets_ptr + expert_idx) + slot_idx
        destination = destination.to(tl.int64)
        if HIDDEN_WORDS <= BLOCK_WORDS:
            words = tl.arange(0, BLOCK_WORDS)
            word_mask = words < HIDDEN_WORDS
            values = tl.load(
                token_quantized_i32_ptr + token * HIDDEN_WORDS + words,
                word_mask,
                other=0,
            )
            tl.store(
                quantized_i32_ptr + destination * HIDDEN_WORDS + words,
                values,
                word_mask,
            )
        else:
            for start in range(0, HIDDEN_WORDS, BLOCK_WORDS):
                words = start + tl.arange(0, BLOCK_WORDS)
                word_mask = words < HIDDEN_WORDS
                values = tl.load(
                    token_quantized_i32_ptr + token * HIDDEN_WORDS + words,
                    word_mask,
                    other=0,
                )
                tl.store(
                    quantized_i32_ptr + destination * HIDDEN_WORDS + words,
                    values,
                    word_mask,
                )
        if MASKED:
            if K_BLOCKS > 1:
                scale_cols = tl.arange(0, SCALE_BLOCK)
                scales = tl.load(
                    token_scales_ptr + token * K_BLOCKS + scale_cols,
                    scale_cols < K_BLOCKS,
                    other=1.0,
                )
                tl.store(
                    scales_ptr
                    + (expert_idx * K_BLOCKS + scale_cols) * CAPACITY
                    + slot_idx,
                    scales,
                    scale_cols < K_BLOCKS,
                )
            else:
                scale = tl.load(token_scales_ptr + token)
                tl.store(scales_ptr + destination, scale)
        else:
            scale = tl.load(token_scales_ptr + token)
            tl.store(scales_ptr + destination, scale)
            tl.store(indices_ptr + destination, expert)


@triton.jit
def _swiglu_quantized_rows(
    gateup_ptr,
    local_ids_ptr,
    slots_ptr,
    offsets_ptr,
    quantized_ptr,
    scales_ptr,
    INTERMEDIATE: tl.constexpr,
    K_BLOCKS: tl.constexpr,
    LIMIT: tl.constexpr,
    MASKED: tl.constexpr,
    CAPACITY: tl.constexpr,
    GROUPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    route = tl.program_id(0).to(tl.int64)
    expert = tl.load(local_ids_ptr + route)
    slot = tl.load(slots_ptr + route)
    if expert >= 0:
        expert_idx = expert.to(tl.int64)
        slot_idx = slot.to(tl.int64)
        if MASKED:
            row = expert_idx * CAPACITY + slot_idx
        else:
            row = tl.load(offsets_ptr + expert_idx) + slot_idx
        row = row.to(tl.int64)
        if MASKED and K_BLOCKS > 1:
            groups = (tl.program_id(1) * GROUPS + tl.arange(0, GROUPS)).to(tl.int64)
            group_mask = groups < K_BLOCKS
            columns = groups[:, None] * BLOCK + tl.arange(0, BLOCK)[None, :]
            mask = group_mask[:, None] & (columns < INTERMEDIATE)
            gate = tl.load(
                gateup_ptr + row * 2 * INTERMEDIATE + columns,
                mask,
                other=0.0,
            ).to(tl.float32)
            up = tl.load(
                gateup_ptr + row * 2 * INTERMEDIATE + INTERMEDIATE + columns,
                mask,
                other=0.0,
            ).to(tl.float32)
            if LIMIT is not None:
                gate = tl.minimum(gate, LIMIT)
                up = tl.maximum(tl.minimum(up, LIMIT), -LIMIT)
            values = (
                (gate / (1.0 + tl.exp(-gate)) * up)
                .to(gateup_ptr.dtype.element_ty)
                .to(tl.float32)
            )
            values = tl.where(mask, values, 0.0)
            scale = tl.maximum(tl.max(tl.abs(values), 1), 1.0e-4) / 448.0
            quantized = tl.maximum(tl.minimum(values / scale[:, None], 448.0), -448.0)
            tl.store(
                quantized_ptr + row * INTERMEDIATE + columns,
                quantized.to(quantized_ptr.dtype.element_ty),
                mask,
            )
            tl.store(
                scales_ptr + (expert_idx * K_BLOCKS + groups) * CAPACITY + slot_idx,
                scale,
                group_mask,
            )
        elif INTERMEDIATE <= BLOCK:
            columns = tl.arange(0, BLOCK)
            mask = columns < INTERMEDIATE
            gate = tl.load(
                gateup_ptr + row * 2 * INTERMEDIATE + columns,
                mask,
                other=0.0,
            ).to(tl.float32)
            up = tl.load(
                gateup_ptr + row * 2 * INTERMEDIATE + INTERMEDIATE + columns,
                mask,
                other=0.0,
            ).to(tl.float32)
            if LIMIT is not None:
                gate = tl.minimum(gate, LIMIT)
                up = tl.maximum(tl.minimum(up, LIMIT), -LIMIT)
            values = (
                (gate / (1.0 + tl.exp(-gate)) * up)
                .to(gateup_ptr.dtype.element_ty)
                .to(tl.float32)
            )
            values = tl.where(mask, values, 0.0)
            scale = tl.maximum(tl.max(tl.abs(values), 0), 1.0e-4) / 448.0
            quantized = tl.maximum(tl.minimum(values / scale, 448.0), -448.0)
            tl.store(
                quantized_ptr + row * INTERMEDIATE + columns,
                quantized.to(quantized_ptr.dtype.element_ty),
                mask,
            )
            tl.store(scales_ptr + row, scale)
        else:
            max_abs = 1.0e-4
            for start in range(0, INTERMEDIATE, BLOCK):
                columns = start + tl.arange(0, BLOCK)
                gate = tl.load(
                    gateup_ptr + row * 2 * INTERMEDIATE + columns,
                    columns < INTERMEDIATE,
                    other=0.0,
                ).to(tl.float32)
                up = tl.load(
                    gateup_ptr + row * 2 * INTERMEDIATE + INTERMEDIATE + columns,
                    columns < INTERMEDIATE,
                    other=0.0,
                ).to(tl.float32)
                if LIMIT is not None:
                    gate = tl.minimum(gate, LIMIT)
                    up = tl.maximum(tl.minimum(up, LIMIT), -LIMIT)
                values = (
                    (gate / (1.0 + tl.exp(-gate)) * up)
                    .to(gateup_ptr.dtype.element_ty)
                    .to(tl.float32)
                )
                values = tl.where(columns < INTERMEDIATE, values, 0.0)
                max_abs = tl.maximum(max_abs, tl.max(tl.abs(values), 0))
            scale = max_abs / 448.0
            for start in range(0, INTERMEDIATE, BLOCK):
                columns = start + tl.arange(0, BLOCK)
                gate = tl.load(
                    gateup_ptr + row * 2 * INTERMEDIATE + columns,
                    columns < INTERMEDIATE,
                    other=0.0,
                ).to(tl.float32)
                up = tl.load(
                    gateup_ptr + row * 2 * INTERMEDIATE + INTERMEDIATE + columns,
                    columns < INTERMEDIATE,
                    other=0.0,
                ).to(tl.float32)
                if LIMIT is not None:
                    gate = tl.minimum(gate, LIMIT)
                    up = tl.maximum(tl.minimum(up, LIMIT), -LIMIT)
                values = (
                    (gate / (1.0 + tl.exp(-gate)) * up)
                    .to(gateup_ptr.dtype.element_ty)
                    .to(tl.float32)
                )
                quantized = tl.maximum(tl.minimum(values / scale, 448.0), -448.0)
                tl.store(
                    quantized_ptr + row * INTERMEDIATE + columns,
                    quantized.to(quantized_ptr.dtype.element_ty),
                    columns < INTERMEDIATE,
                )
            tl.store(scales_ptr + row, scale)


@triton.jit
def _combine_expert_rows(
    expert_output_ptr,
    local_ids_ptr,
    slots_ptr,
    offsets_ptr,
    weights_ptr,
    output_ptr,
    TOPK: tl.constexpr,
    HIDDEN: tl.constexpr,
    MASKED: tl.constexpr,
    CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    columns = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    accumulator = tl.full((BLOCK,), 0, tl.float32)
    for selection in range(TOPK):
        route = token * TOPK + selection
        expert = tl.load(local_ids_ptr + route)
        slot = tl.load(slots_ptr + route)
        if expert >= 0:
            if MASKED:
                source = expert * CAPACITY + slot
            else:
                source = tl.load(offsets_ptr + expert) + slot
            source = source.to(tl.int64)
            values = tl.load(
                expert_output_ptr + source * HIDDEN + columns, columns < HIDDEN, other=0
            ).to(tl.float32)
            weight = tl.load(weights_ptr + route).to(tl.float32)
            accumulator += values * weight
    tl.store(output_ptr + token * HIDDEN + columns, accumulator, columns < HIDDEN)


_MASKED_ROUTE_LIMIT = 384
_MASKED_ROW_LIMIT = 18432


def _workspace_manager():
    if is_workspace_manager_initialized():
        return current_workspace_manager()
    return None


def _masked_capacity(routes):
    if routes <= 32:
        return max(4, triton.next_power_of_2(routes))
    return triton.cdiv(routes, 32) * 32


def _scratch_specs(
    tokens,
    topk,
    experts,
    hidden,
    intermediate,
    capacity,
    gateup_group128,
    down_group128,
):
    routes = tokens * topk
    if capacity:
        rows = experts * capacity
    else:
        rows = triton.cdiv(routes + min(experts, routes) * 127, 128) * 128
    fp8 = torch.float8_e4m3fn
    specs = [
        ((routes,), torch.int32),
        ((routes,), torch.int32),
        ((tokens, hidden), fp8),
        ((tokens, hidden // 128 if gateup_group128 else 1), torch.float32),
        (
            ((experts, hidden // 128, capacity) if gateup_group128 else (rows,)),
            torch.float32,
        ),
        ((rows, hidden), fp8),
        ((rows, 2 * intermediate), torch.bfloat16),
        ((rows, intermediate), fp8),
        (
            ((experts, intermediate // 128, capacity) if down_group128 else (rows,)),
            torch.float32,
        ),
        ((rows, hidden), torch.bfloat16),
    ]
    if not capacity:
        specs.append(((rows,), torch.int32))
    return specs


def _scratch_views(specs, storage=None, *, device=None):
    if storage is None:
        return [
            torch.empty(shape, dtype=dtype, device=device) for shape, dtype in specs
        ]
    views = []
    for (shape, _), buf in zip(specs, storage, strict=True):
        numel = prod(shape)
        if buf.numel() < numel:
            raise ValueError(
                f"Masked workspace slice too small: {buf.numel()} < {numel} for {shape}"
            )
        views.append(buf[:numel].view(shape))
    return views


def _masked_workspace(
    manager, device, experts, topk, hidden, intermediate, gateup_group128, down_group128
):
    def allocate():
        # All routes <= 128 are masked. Larger calls must also fit the
        # expected routes/expert limit and the 32-aligned expert row budget.
        max_routes = max(
            128,
            min(
                _MASKED_ROUTE_LIMIT,
                32 * experts,
                (_MASKED_ROW_LIMIT // experts // 32) * 32,
            ),
        )
        max_tokens = triton.cdiv(max_routes, topk)
        capacity = _masked_capacity(max_routes)
        specs = _scratch_specs(
            max_tokens,
            topk,
            experts,
            hidden,
            intermediate,
            capacity,
            gateup_group128,
            down_group128,
        )
        # Ensure route-indexed buffers cover max_routes exactly.
        specs[0] = ((max_routes,), torch.int32)
        specs[1] = ((max_routes,), torch.int32)
        sizes = [prod(shape) * dtype.itemsize for shape, dtype in specs]
        aligned = [triton.cdiv(nbytes, 256) * 256 for nbytes in sizes]
        buf = torch.empty((sum(aligned),), dtype=torch.uint8, device=device)
        views = []
        offset = 0
        for (_, dtype), nbytes, stride in zip(specs, sizes, aligned):
            views.append(buf[offset : offset + nbytes].view(dtype))
            offset += stride
        # Scale regions stay disjoint from other scratch at every active
        # capacity. Initialize unused expert slots once before graph capture.
        views[4].fill_(1.0)
        views[8].fill_(1.0)
        return views

    key = (
        w4afp8_moe,
        device,
        experts,
        topk,
        hidden,
        intermediate,
        gateup_group128,
        down_group128,
    )
    return manager.get_persistent_resource(key, allocate)


def w4afp8_moe(
    hidden_states: torch.Tensor,
    gateup_weight: torch.Tensor,
    down_weight: torch.Tensor,
    gateup_scale: torch.Tensor,
    down_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    expert_map: torch.Tensor | None = None,
    *,
    swiglu_limit: float | None = None,
) -> torch.Tensor:
    """Execute routed W4AFP8 experts without expanding packed INT4 weights."""
    if hidden_states.ndim != 2 or gateup_weight.ndim != 3:
        raise ValueError("W4AFP8 expects hidden states [T,H] and weights [E,N,K/2]")
    tokens, hidden = hidden_states.shape
    experts, doubled_intermediate, packed_hidden = gateup_weight.shape
    intermediate = doubled_intermediate // 2
    if (
        topk_ids.ndim != 2
        or topk_ids.shape[0] != tokens
        or topk_weights.shape != topk_ids.shape
        or topk_ids.shape[1] == 0
    ):
        raise ValueError(
            "W4AFP8 routing IDs and weights must have matching [T,topk] shapes"
        )
    if topk_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("W4AFP8 routing IDs must be INT32 or INT64")
    if expert_map is not None and (
        expert_map.ndim != 1 or expert_map.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("W4AFP8 expert map must be a one-dimensional integer tensor")
    topk = topk_ids.shape[1]
    if (
        experts == 0
        or hidden == 0
        or intermediate == 0
        or doubled_intermediate % 2
        or hidden != packed_hidden * 2
        or hidden % 128
        or intermediate % 128
    ):
        raise ValueError("W4AFP8 requires packed INT4 K/2 and group128 dimensions")
    if hidden_states.dtype != torch.bfloat16:
        raise ValueError("MUSA W4AFP8 currently requires BF16 hidden states")
    if gateup_weight.dtype != torch.int8 or down_weight.dtype != torch.int8:
        raise ValueError("W4AFP8 weights must be signed INT4 packed into INT8")
    if down_weight.shape != (experts, hidden, intermediate // 2):
        raise ValueError("W4AFP8 Down weight shape does not match GateUp")
    for scale, expected in (
        (gateup_scale, (experts, doubled_intermediate, hidden // 128)),
        (down_scale, (experts, hidden, intermediate // 128)),
    ):
        if scale.shape != expected or scale.dtype != torch.bfloat16:
            raise ValueError("W4AFP8 weight scales must be BF16 [E,N,K/128]")
    if tokens == 0:
        return torch.empty_like(hidden_states)
    import mate.gemm

    hidden_states_contig = hidden_states.contiguous()
    topk_ids = topk_ids.contiguous()
    topk_weights = topk_weights.contiguous()
    if expert_map is not None:
        expert_map = expert_map.contiguous()
    device = hidden_states.device
    routes = tokens * topk
    expect_tokens = triton.cdiv(routes, experts)
    masked_capacity = _masked_capacity(routes)
    masked = routes <= 128 or (
        expect_tokens <= 32
        and routes <= _MASKED_ROUTE_LIMIT
        and experts * masked_capacity <= _MASKED_ROW_LIMIT
    )
    capacity = masked_capacity if masked else 128
    hidden_k_blocks = hidden // 128
    intermediate_k_blocks = intermediate // 128
    hidden_words = hidden // 4
    groupwise_a_max_k = _groupwise_a_max_k()
    groupwise_gateup = groupwise_a_max_k is None or hidden <= groupwise_a_max_k
    groupwise_down = groupwise_a_max_k is None or intermediate <= groupwise_a_max_k
    gateup_group128 = masked and groupwise_gateup
    down_group128 = masked and groupwise_down
    gateup_scale_k_blocks = hidden_k_blocks if gateup_group128 else 1
    down_scale_k_blocks = intermediate_k_blocks if down_group128 else 1

    manager = _workspace_manager()
    storage = None
    if manager is not None:
        # Profile runs often select ragged. Reserve masked scratch there too,
        # before KV-cache sizing and the workspace lock.
        storage = _masked_workspace(
            manager,
            device,
            experts,
            topk,
            hidden,
            intermediate,
            groupwise_gateup,
            groupwise_down,
        )
    specs = _scratch_specs(
        tokens,
        topk,
        experts,
        hidden,
        intermediate,
        capacity if masked else 0,
        gateup_group128,
        down_group128,
    )
    if not masked and manager is not None:
        allocated = manager.get_simultaneous(*specs)
    else:
        allocated = _scratch_views(specs, storage if masked else None, device=device)
        if masked and storage is None:
            allocated[4].fill_(1.0)
            allocated[8].fill_(1.0)
    rows = specs[5][0][0]
    (
        local_ids,
        slots,
        token_quantized,
        token_scales,
        activation_scales_storage,
        quantized,
        gateup,
        intermediate_quantized,
        intermediate_scales_storage,
        expert_output,
    ) = allocated[:10]

    counts = torch.zeros(experts, dtype=torch.int32, device=device)
    total_experts = expert_map.numel() if expert_map is not None else experts
    _assign_expert_rows[(triton.cdiv(routes, 256),)](
        topk_ids,
        expert_map if expert_map is not None else counts,
        counts,
        local_ids,
        slots,
        routes,
        total_experts,
        experts,
        expert_map is not None,
        256,
    )
    fused_small_scatter = (
        masked and not gateup_group128 and tokens <= 8 and hidden <= 8192
    )
    if masked:
        offsets = counts
        indices = counts
        if gateup_group128:
            quant_groups = min(4, hidden_k_blocks)
            _quantize_tokens_group128[
                (tokens, triton.cdiv(hidden_k_blocks, quant_groups))
            ](
                hidden_states_contig,
                token_quantized,
                token_scales,
                hidden,
                hidden_k_blocks,
                quant_groups,
                128,
                num_warps=4,
            )
            activation_scales = activation_scales_storage.transpose(1, 2)
        elif fused_small_scatter:
            row_quant_block = min(8192, triton.next_power_of_2(hidden))
            _quantize_and_scatter_small[(routes,)](
                hidden_states_contig,
                local_ids,
                slots,
                quantized,
                activation_scales_storage,
                topk,
                hidden,
                capacity,
                row_quant_block,
                num_warps=4 if row_quant_block <= 1024 else 8,
            )
            activation_scales = activation_scales_storage.view(experts, capacity, 1)
        else:
            row_quant_block = min(8192, triton.next_power_of_2(hidden))
            _quantize_tokens_per_row[(tokens,)](
                hidden_states_contig,
                token_quantized,
                token_scales,
                hidden,
                row_quant_block,
                num_warps=4 if row_quant_block <= 1024 else 8,
            )
            activation_scales = activation_scales_storage.view(experts, capacity, 1)
        intermediate_scales = (
            intermediate_scales_storage.transpose(1, 2)
            if down_group128
            else intermediate_scales_storage.view(experts, capacity, 1)
        )
    else:
        offsets = torch.zeros(experts + 1, dtype=torch.int32, device=device)
        indices = allocated[10]
        _initialize_ragged_indices[(triton.cdiv(rows, 256),)](
            indices,
            activation_scales_storage,
            intermediate_scales_storage,
            rows,
            256,
        )
        torch.cumsum(
            ((counts + 127) // 128) * 128, dim=0, dtype=torch.int32, out=offsets[1:]
        )
        row_quant_block = min(8192, triton.next_power_of_2(hidden))
        _quantize_tokens_per_row[(tokens,)](
            hidden_states_contig,
            token_quantized,
            token_scales,
            hidden,
            row_quant_block,
            num_warps=4 if row_quant_block <= 1024 else 8,
        )
        activation_scales = activation_scales_storage.view(-1, 1)
        intermediate_scales = intermediate_scales_storage.view(-1, 1)

    if not fused_small_scatter:
        scatter_block_words = min(2048, triton.next_power_of_2(hidden_words))
        _scatter_quantized_rows[(routes,)](
            token_quantized.view(torch.int32),
            token_scales,
            local_ids,
            slots,
            offsets,
            quantized.view(torch.int32),
            activation_scales_storage,
            indices,
            topk,
            hidden_words,
            gateup_scale_k_blocks,
            masked,
            capacity,
            scatter_block_words,
            triton.next_power_of_2(gateup_scale_k_blocks),
            num_warps=4 if scatter_block_words <= 512 else 8,
        )

    def gemm(
        activation: torch.Tensor,
        scales: torch.Tensor,
        weight: torch.Tensor,
        weight_scales: torch.Tensor,
        output: torch.Tensor,
        use_group128: bool,
    ) -> None:
        if masked:
            mate.gemm.masked_moe_gemm_mixed_dtype(
                (
                    activation.view(experts, capacity, -1),
                    scales,
                ),
                (weight, weight_scales),
                counts,
                output.view(experts, capacity, -1),
                expect_tokens=expect_tokens,
                enable_overlap=False,
                signal=None,
                mixed_dtype=mate.gemm.GemmMixedDType.S4FP8,
                backend="mutlass",
                a_quant_recipe=(1, 128) if use_group128 else (1, -1),
                b_quant_recipe=(1, 128),
            )
        else:
            mate.gemm.ragged_moe_gemm_mixed_dtype(
                (activation, scales),
                (weight, weight_scales),
                indices,
                output,
                alignment_m=128,
                mixed_dtype=mate.gemm.GemmMixedDType.S4FP8,
                backend="mubin",
                a_quant_recipe=(1, -1),
                b_quant_recipe=(1, 128),
            )

    gemm(
        quantized,
        activation_scales,
        gateup_weight,
        gateup_scale,
        gateup,
        gateup_group128,
    )
    if down_group128:
        swiglu_groups = min(4, intermediate_k_blocks)
        swiglu_grid = (routes, triton.cdiv(intermediate_k_blocks, swiglu_groups))
        swiglu_block = 128
        swiglu_warps = 4
    else:
        swiglu_groups = 1
        swiglu_grid = (routes,)
        swiglu_block = min(8192, triton.next_power_of_2(intermediate))
        swiglu_warps = 4 if swiglu_block <= 1024 else 8

    _swiglu_quantized_rows[swiglu_grid](
        gateup,
        local_ids,
        slots,
        offsets,
        intermediate_quantized,
        intermediate_scales_storage,
        intermediate,
        down_scale_k_blocks,
        swiglu_limit,
        masked,
        capacity,
        swiglu_groups,
        swiglu_block,
        num_warps=swiglu_warps,
    )
    gemm(
        intermediate_quantized,
        intermediate_scales,
        down_weight,
        down_scale,
        expert_output,
        down_group128,
    )
    output = torch.empty_like(hidden_states, memory_format=torch.contiguous_format)
    _combine_expert_rows[(tokens, triton.cdiv(hidden, 256))](
        expert_output,
        local_ids,
        slots,
        offsets,
        topk_weights,
        output,
        topk,
        hidden,
        masked,
        capacity,
        256,
    )
    return output
