# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Write absorbed and rotary queries into a single head-padded MLA buffer."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _pack_query(
    nope,
    rope,
    out,
    n_row,
    n_head,
    n_col,
    r_row,
    r_head,
    r_col,
    HEADS: tl.constexpr,
    PADDED: tl.constexpr,
    NOPE: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(1)
    lane = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    head = lane // WIDTH
    col = lane % WIDTH
    content = tl.load(
        nope + row * n_row + head * n_head + col * n_col,
        (head < HEADS) & (col < NOPE),
        other=0,
    )
    position = tl.load(
        rope + row * r_row + head * r_head + (col - NOPE) * r_col,
        (head < HEADS) & (col >= NOPE),
        other=0,
    )
    tl.store(
        out + row * PADDED * WIDTH + lane,
        tl.where(col < NOPE, content, position),
        head < PADDED,
    )


def pack_query(
    nope: torch.Tensor, rope: torch.Tensor, padded_heads: int
) -> torch.Tensor:
    rows, heads, channels = nope.shape
    width = channels + rope.size(-1)
    output = nope.new_empty((rows, padded_heads, width))
    _pack_query[(triton.cdiv(padded_heads * width, 512), rows)](
        nope,
        rope,
        output,
        *nope.stride(),
        *rope.stride(),
        heads,
        padded_heads,
        channels,
        width,
        512,
    )
    return output
