"""Native small-M MoE GEMVs for FP8 weights with square block scales."""

from __future__ import annotations

import torch
from vllm.utils.torch_utils import direct_register_custom_op

from vllm_musa.jit_kernel.csrc.jit import load_musa_jit
from vllm_musa.jit_kernel.utils import cache_once

MAX_TOPK = 16
SUPPORTED_BLOCK_SIZES = (16, 32, 64, 128)


@cache_once
def _module():
    return load_musa_jit(
        "vllm_musa_fp8_block_moe_gemv_native",
        ("gemv/fp8_block_moe_gemv_native.mu",),
        extra_musa_cflags=("-fmusa-flush-denormals-to-zero",),
    )


def _w13_swiglu(
    x: torch.Tensor,
    w1: torch.Tensor,
    w1_scale: torch.Tensor,
    topk_ids: torch.Tensor,
    out: torch.Tensor,
    clamp_limit: float,
) -> None:
    _module().fp8_block_moe_w13_swiglu(x, w1, w1_scale, topk_ids, out, clamp_limit)


def _down_reduce(
    a: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    out: torch.Tensor,
) -> None:
    _module().fp8_block_moe_down_reduce(a, w2, w2_scale, topk_weights, topk_ids, out)


def _no_op(*args, **kwargs) -> None:
    return None


direct_register_custom_op(
    op_name="musa_fp8_block_moe_w13_swiglu",
    op_func=_w13_swiglu,
    mutates_args=["out"],
    fake_impl=_no_op,
)
direct_register_custom_op(
    op_name="musa_fp8_block_moe_down_reduce",
    op_func=_down_reduce,
    mutates_args=["out"],
    fake_impl=_no_op,
)


def fp8_block_moe_gemv_native(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    clamp_limit: float | None = None,
) -> torch.Tensor:
    """``sum_r topk_weights[r] * (silu(x @ w1[e].T) @ w2[e].T)`` for small M.

    The activation stays BF16 (W8A16); only the FP8 weights are dequantized with
    their square block scales (16/32/64/128). The intermediate is rounded to BF16
    once, and the top-k route sum is rounded once into the BF16 output.
    """
    num_tokens = hidden_states.shape[0]
    top_k = topk_ids.shape[1]
    inter = w1.shape[1] // 2
    act = torch.empty(
        (num_tokens, top_k, inter),
        dtype=hidden_states.dtype,
        device=hidden_states.device,
    )
    torch.ops.vllm.musa_fp8_block_moe_w13_swiglu(
        hidden_states,
        w1,
        w1_scale,
        topk_ids,
        act,
        float(clamp_limit) if clamp_limit is not None else 0.0,
    )
    out = torch.empty_like(hidden_states)
    torch.ops.vllm.musa_fp8_block_moe_down_reduce(
        act,
        w2,
        w2_scale,
        topk_weights,
        topk_ids,
        out,
    )
    return out


def supported(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w1_scale: torch.Tensor | None,
    w2_scale: torch.Tensor | None,
    block_shape: list[int] | None,
) -> bool:
    """Cheap shape/dtype/layout gate for the native block-scaled path."""
    if (
        block_shape is None
        or len(block_shape) != 2
        or block_shape[0] != block_shape[1]
        or block_shape[0] not in SUPPORTED_BLOCK_SIZES
        or hidden_states.dim() != 2
        or w1.dim() != 3
        or w2.dim() != 3
        or hidden_states.dtype != torch.bfloat16
        or w1.dtype != torch.float8_e4m3fn
        or w2.dtype != torch.float8_e4m3fn
        or topk_ids.dtype != torch.int32
        or topk_weights.dtype != torch.float32
        or w1_scale is None
        or w2_scale is None
        or w1_scale.dtype != torch.float32
        or w2_scale.dtype != torch.float32
        or not (
            hidden_states.is_contiguous()
            and w1.is_contiguous()
            and w2.is_contiguous()
            and topk_ids.is_contiguous()
            and topk_weights.is_contiguous()
            and w1_scale.is_contiguous()
            and w2_scale.is_contiguous()
        )
    ):
        return False
    block = block_shape[0]
    num_tokens, hidden_size = hidden_states.shape
    num_experts, w1_out, w1_k = w1.shape
    if (
        num_tokens <= 0
        or w1_out % 2 != 0
        or w1_k != hidden_size
        or hidden_size % block != 0
        or topk_ids.dim() != 2
        or topk_ids.shape != topk_weights.shape
        or topk_ids.shape[0] != num_tokens
        or not 0 < topk_ids.shape[1] <= MAX_TOPK
    ):
        return False
    inter = w1_out // 2
    if (
        inter % block != 0
        or w2.shape != (num_experts, hidden_size, inter)
        or w1_scale.shape != (num_experts, w1_out // block, hidden_size // block)
        or w2_scale.shape != (num_experts, hidden_size // block, inter // block)
    ):
        return False
    return (
        hidden_states.device
        == w1.device
        == w2.device
        == topk_weights.device
        == topk_ids.device
        == w1_scale.device
        == w2_scale.device
    )


def prewarm() -> None:
    """Compile the JIT module before graph capture."""
    _module()
