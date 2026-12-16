"""Compact local routes before moving FP8 expert inputs."""

import torch
from vllm.model_executor.layers.fused_moe.deep_gemm_utils import (
    _fwd_kernel_ep_scatter_1,
)
from vllm.triton_utils import tl, triton


@triton.jit
def _pack_routes(
    ids,
    mapping,
    counts,
    active,
    slots,
    ranks,
    size,
    NUM_GLOBAL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    experts = tl.load(ids + offsets, mask=offsets < size, other=-1)
    local = tl.load(
        mapping + experts, mask=(experts >= 0) & (experts < NUM_GLOBAL), other=-1
    )
    valid = local >= 0
    ordinal = tl.atomic_add(
        counts + tl.where(valid, local, 0), 1, mask=valid, sem="relaxed"
    )
    flags = valid.to(tl.int32)
    first = tl.atomic_add(active, tl.sum(flags, axis=0), sem="relaxed")
    index = first + tl.cumsum(flags, axis=0) - 1
    tl.store(slots + index, offsets, mask=valid)
    tl.store(ranks + index, ordinal, mask=valid)


@triton.jit
def _move_routes(
    source,
    scales,
    ids,
    mapping,
    starts,
    active,
    slots,
    ranks,
    output,
    output_scales,
    inverse,
    source_stride,
    scale_row,
    scale_col,
    TOP_K: tl.constexpr,
    WIDTH: tl.constexpr,
    GROUPS: tl.constexpr,
    BLOCK_WIDTH: tl.constexpr,
    BLOCK_GROUPS: tl.constexpr,
):
    columns = tl.arange(0, BLOCK_WIDTH)
    groups = tl.arange(0, BLOCK_GROUPS)
    for index in range(tl.program_id(0), tl.load(active), tl.num_programs(0)):
        slot = tl.load(slots + index)
        token = (slot // TOP_K).to(tl.int64)
        expert = tl.load(mapping + tl.load(ids + slot))
        dest = (tl.load(starts + expert) + tl.load(ranks + index)).to(tl.int64)
        data = tl.load(source + token * source_stride + columns, mask=columns < WIDTH)
        scale = tl.load(
            scales + token * scale_row + groups * scale_col, mask=groups < GROUPS
        )
        tl.store(inverse + slot, dest)
        tl.store(output + dest * WIDTH + columns, data, mask=columns < WIDTH)
        tl.store(output_scales + dest * GROUPS + groups, scale, mask=groups < GROUPS)


def pack_routes(
    source: torch.Tensor,
    scales: torch.Tensor,
    ids: torch.Tensor,
    mapping: torch.Tensor,
    num_experts: int,
    output: torch.Tensor,
    alignment: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return aligned scales, expert counts and the original-slot inverse map."""
    ids = ids.contiguous()
    counts = ids.new_zeros((num_experts + 1,), dtype=torch.int32)
    active = counts[num_experts:]
    slots = torch.empty_like(ids, dtype=torch.int32)
    ranks = torch.empty_like(slots)
    _pack_routes[(triton.cdiv(ids.numel(), 256),)](
        ids, mapping, counts, active, slots, ranks, ids.numel(), mapping.numel(), 256
    )
    starts = counts.new_empty((num_experts,))
    layout = torch.empty_like(starts)
    _fwd_kernel_ep_scatter_1[(num_experts,)](
        counts,
        starts,
        layout,
        num_experts=num_experts,
        num_warps=8,
        BLOCK_E=128,
        BLOCK_EXPERT_NUM=triton.next_power_of_2(num_experts),
        ALIGN_M=alignment,
        USE_PSUM_LAYOUT=False,
        USE_EXPERT_COUNTS=True,
    )
    width = source.shape[1]
    groups = scales.shape[1]
    inverse = torch.empty_like(slots)
    factors = scales.new_zeros((output.shape[0], groups))
    _move_routes[(min(8192, ids.shape[0]),)](
        source.view(torch.uint8),
        scales,
        ids,
        mapping,
        starts,
        active,
        slots,
        ranks,
        output.view(torch.uint8),
        factors,
        inverse,
        source.stride(0),
        scales.stride(0),
        scales.stride(1),
        ids.shape[1],
        width,
        groups,
        triton.next_power_of_2(width),
        triton.next_power_of_2(groups),
        num_warps=8,
    )
    return factors, layout, inverse
