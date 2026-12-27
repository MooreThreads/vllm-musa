# SPDX-License-Identifier: Apache-2.0
"""Dense BF16 M=1 GEMV fast path for unquantized linear layers on MUSA."""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F
from vllm.utils.torch_utils import direct_register_custom_op

_DISABLE_ENV = "VLLM_MUSA_DENSE_BF16_GEMV"
# (out_features, in_features) -> (rows_per_block, threads_per_block).
# Tuned on MTT S4000 (mp_22) for the Qwen3-8B decode shapes where muDNN
# batch_gemv under-fills the device: fused q_proj/k_proj/v_proj, o_proj,
# and down_proj. Other shapes keep muDNN; in particular (5120, 5120) is
# faster with muDNN, so Qwen3-14B falls back.
_SHAPE_CONFIGS: dict[tuple[int, int], tuple[int, int]] = {
    (6144, 4096): (4, 256),
    (4096, 4096): (2, 512),
    (4096, 12288): (2, 512),
}


def _no_op(*args, **kwargs) -> None:
    return None


def _musa_dense_bf16_gemv_op(
    input: torch.Tensor, weight: torch.Tensor, out: torch.Tensor
) -> None:
    rows_per_block, threads = _SHAPE_CONFIGS[
        (int(weight.shape[0]), int(weight.shape[1]))
    ]
    torch.ops._C_musa_ops.musa_bf16_gemv(
        input,
        weight,
        out,
        rows_per_block,
        threads,
    )


direct_register_custom_op(
    op_name="musa_dense_bf16_gemv",
    op_func=_musa_dense_bf16_gemv_op,
    mutates_args=["out"],
    fake_impl=_no_op,
)


def dense_bf16_gemv_enabled() -> bool:
    return os.environ.get(_DISABLE_ENV, "1") != "0"


def can_use_dense_bf16_gemv(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None
) -> bool:
    if bias is not None:
        return False
    if x.dim() != 2 or x.shape[0] != 1 or not x.is_contiguous():
        return False
    if weight.dim() != 2 or not weight.is_contiguous():
        return False
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        return False
    if x.device.type != "musa" or weight.device != x.device:
        return False
    out_size, in_size = weight.shape
    return (int(out_size), int(in_size)) in _SHAPE_CONFIGS


def musa_unquantized_gemm(
    layer: torch.nn.Module,
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    del layer
    if dense_bf16_gemv_enabled() and can_use_dense_bf16_gemv(x, weight, bias):
        out = torch.empty(
            (x.shape[0], weight.shape[0]), dtype=x.dtype, device=x.device
        )
        torch.ops.vllm.musa_dense_bf16_gemv(x, weight, out)
        return out
    return F.linear(x, weight, bias)
