# SPDX-License-Identifier: Apache-2.0
"""Dense BF16 M=1 GEMV fast path for unquantized linear layers on MUSA."""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F
from vllm.utils.torch_utils import direct_register_custom_op

_DISABLE_ENV = "VLLM_MUSA_DENSE_BF16_GEMV"
# (out_features, in_features) -> (rows_per_block, threads_per_block).
# Tuned on MTT S4000 (mp_22, arch < 300) for the Qwen3-8B decode shapes
# where muDNN batch_gemv under-fills the device: fused q_proj/k_proj/v_proj,
# o_proj and down_proj. The values are passed as (rows_per_block, threads)
# into the existing musa_fused_gemv op (defaults 0/0 keep the general path),
# so this module is the single owner of the tuning table. Other shapes keep
# muDNN; in particular (5120, 5120) is faster with muDNN, so Qwen3-14B
# falls back.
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
    torch.ops._C_musa_ops.musa_fused_gemv(
        input,
        weight,
        out,
        None,
        None,
        False,
        False,
        False,
        None,
        1e-6,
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


# Per-device arch result, so the probe below is paid once per device rather
# than once per linear call.
_ARCH_IS_MP22: dict[int, bool] = {}


def _is_mp22(device: torch.device) -> bool:
    index = device.index if device.index is not None else 0
    if index not in _ARCH_IS_MP22:
        props = torch.musa.get_device_properties(index)
        _ARCH_IS_MP22[index] = props.major * 100 + props.minor < 300
    return _ARCH_IS_MP22[index]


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
    if (int(out_size), int(in_size)) not in _SHAPE_CONFIGS:
        return False
    # The whitelist is tuned for mp_22 (S4000-class, arch < 300). Untuned
    # architectures such as mp_31 (S5000) keep muDNN until measured. The arch
    # probe runs only for whitelisted shapes, and only once per device.
    return _is_mp22(x.device)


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
