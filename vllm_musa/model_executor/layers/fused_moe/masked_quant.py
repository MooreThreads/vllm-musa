# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Row-parallel variant of batched DeepGEMM's masked SiLU FP8 quantizer."""

from typing import Literal

import torch
from vllm.model_executor.layers.quantization.utils.quant_utils import get_fp8_min_max
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.deep_gemm import DeepGemmQuantScaleFMT


@triton.jit
def _row_split_masked_silu_mul_quant(
    x,
    counts,
    output,
    scales,
    stride_expert,
    stride_row,
    stride_col,
    stride_count,
    capacity,
    WIDTH: tl.constexpr,
    GROUP: tl.constexpr,
    SPLITS: tl.constexpr,
    FP8_MIN: tl.constexpr,
    FP8_MAX: tl.constexpr,
    CLAMP_LIMIT: tl.constexpr,
):
    groups = WIDTH // GROUP
    expert = (tl.program_id(0) // groups).to(tl.int64)
    group = tl.program_id(0) % groups
    rows = tl.load(counts + expert * stride_count).to(tl.int64)
    cols = group * GROUP + tl.arange(0, GROUP)
    gate_ptr = x + expert * stride_expert + cols * stride_col
    out_ptr = output + expert * capacity * WIDTH + cols
    scale_ptr = scales + (expert * groups + group) * capacity

    # Keep each 128-element reduction intact. Programs share only the row loop.
    for row in tl.range(tl.program_id(1), rows, SPLITS, num_stages=4):
        gate = tl.load(gate_ptr + row * stride_row).to(tl.float32)
        up = tl.load(gate_ptr + row * stride_row + WIDTH * stride_col)
        if CLAMP_LIMIT is not None:
            limit = tl.full((), CLAMP_LIMIT, x.dtype.element_ty).to(tl.float32)
            gate = tl.minimum(gate, limit)
            up = tl.clamp(up, -limit, limit)
        value = gate * (1.0 / (1.0 + tl.exp(-gate))) * up
        scale = tl.maximum(tl.max(tl.abs(value)), 1e-10) * (1.0 / FP8_MAX)
        quant = tl.clamp(value / scale, FP8_MIN, FP8_MAX).to(output.dtype.element_ty)
        tl.store(out_ptr + row * WIDTH, quant)
        tl.store(scale_ptr + row, scale)


def row_split_masked_silu_mul_quant(
    y: torch.Tensor,
    tokens_per_expert: torch.Tensor,
    *,
    quant_scale_fmt: Literal[DeepGemmQuantScaleFMT.FLOAT32],
    clamp_limit: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize valid expert rows with the column-major FP32 scales W2 expects."""
    group = 128
    experts, capacity, twice_width = y.shape
    width = twice_width // 2
    groups = width // group
    splits = 4
    output = torch.empty(
        (experts, capacity, width), device=y.device, dtype=current_platform.fp8_dtype()
    )
    scales = torch.zeros(
        (experts, groups, capacity), device=y.device, dtype=torch.float32
    ).transpose(1, 2)
    _row_split_masked_silu_mul_quant[(experts * groups, splits)](
        y,
        tokens_per_expert,
        output,
        scales,
        *y.stride(),
        tokens_per_expert.stride(0),
        capacity,
        width,
        group,
        splits,
        *get_fp8_min_max(),
        clamp_limit,
        num_warps=1,
    )
    return output, scales
