# SPDX-License-Identifier: Apache-2.0
"""MATE MP31 MegaMoE and MegaGate adapter for native DeepSeek MXFP4 checkpoints."""

from __future__ import annotations

import os
from typing import Any

import torch
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe import (
    DeepGemmMegaMoEBackend,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import kFp8Dynamic128Sym

logger = init_logger(__name__)

_E2M1_LUT_VALUES = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)
_EXPANSION_EXPERT_CHUNK = 8
_MEGA_GATE_MAX_ROWS = 1 << 20
_MEGA_GATE_MAX_EXPERTS = 512
_MEGA_GATE_MAX_TOPK = 32
_MEGA_GATE_HIDDEN_ALIGNMENT = 256
_SUPPORTED_ACTIVATIONS = ("swiglu", "situ")
_ACTIVATION_ALIASES = {"silu": "swiglu"}


def mega_gate_min_tokens() -> int:
    """Minimum token count routed to MATE ``mega_gate`` (0 disables)."""
    if os.environ.get("VLLM_MUSA_USE_MEGA_GATE", "1") == "0":
        return 0
    raw = os.environ.get("VLLM_MUSA_MEGA_GATE_MIN_TOKENS")
    if raw is None or raw.strip() == "":
        return 1
    return max(0, int(raw))


def expand_mxfp4_for_mega_moe(
    packed: torch.Tensor, scales: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Expand E2M1/UE8M0 into MP31 E4M3/FP32 128x128 blocks without rounding weights."""
    if packed.ndim != 3 or packed.dtype not in (torch.uint8, torch.int8):
        raise ValueError("Expected packed MXFP4 expert bytes [E, N, K/2]")
    experts, rows, half_cols = packed.shape
    cols = half_cols * 2
    if (
        rows % 128
        or cols % 128
        or scales.shape != (experts, rows, cols // 32)
        or scales.dtype not in (torch.uint8, torch.float8_e8m0fnu)
        or scales.device != packed.device
    ):
        raise ValueError("Expected aligned MXFP4 and UE8M0 scales [E, N, K/32]")

    row_blocks = rows // 128
    col_blocks = cols // 128
    codes = scales.view(torch.uint8).reshape(experts, row_blocks, 128, col_blocks, 4)
    maximum = codes.amax(dim=(2, 4)).int()
    block_scale = torch.exp2(maximum.float() - (127 + 6))
    fp8 = torch.empty(
        (experts, rows, cols), device=packed.device, dtype=torch.float8_e4m3fn
    )
    lut = torch.tensor(_E2M1_LUT_VALUES, device=packed.device, dtype=torch.float32)
    invalid = (maximum == 255).any() | (block_scale == 0).any()

    for start in range(0, experts, _EXPANSION_EXPERT_CHUNK):
        end = min(start + _EXPANSION_EXPERT_CHUNK, experts)
        chunk = end - start
        raw = packed[start:end].view(torch.uint8)
        indices = torch.stack((raw & 15, raw >> 4), dim=-1)
        values = lut[indices.int()].reshape(chunk, row_blocks, 128, col_blocks, 4, 32)
        shift = codes[start:end].int() - maximum[start:end, :, None, :, None] + 6
        normalized = values * torch.exp2(shift.float()).unsqueeze(-1)
        target = fp8[start:end].view_as(normalized)
        target.copy_(normalized)
        invalid |= (target.float() != normalized).any()
        invalid |= ((shift < -149) & (values != 0).any(dim=-1)).any()

    if bool(invalid):
        raise ValueError("MXFP4 scale range exceeds lossless FP8 block conversion")
    return fp8, block_scale.contiguous()


def _is_16byte_aligned(tensor: torch.Tensor) -> bool:
    data_ptr = getattr(tensor, "data_ptr", None)
    return True if data_ptr is None else (int(data_ptr()) & 15) == 0


def _normalize_activation(activation: str | None) -> str:
    if activation is None:
        return "swiglu"
    key = activation.strip().lower()
    normalized = _ACTIVATION_ALIASES.get(key, key)
    if normalized not in _SUPPORTED_ACTIVATIONS:
        raise ValueError(
            f"Unsupported MATE MegaMoE activation {activation!r}; "
            f"expected one of {_SUPPORTED_ACTIVATIONS}."
        )
    return normalized


class MusaMegaMoEBackend(DeepGemmMegaMoEBackend):
    """MUSA MATE backend for DeepSeek native MXFP4 MegaMoE and BF16 MegaGate."""

    mma_type = "fp8xfp8"
    hidden_quant = kFp8Dynamic128Sym

    def __init__(self, experts: Any) -> None:
        from mate.mega_moe import MEGA_MOE_TOKEN_ALIGNMENT, check_mega_moe_support

        if experts.num_experts != getattr(
            experts, "num_logical_experts", experts.num_experts
        ):
            raise NotImplementedError(
                "MATE MegaMoE does not support redundant EPLB experts."
            )
        alignment = MEGA_MOE_TOKEN_ALIGNMENT
        capacity = (experts.max_num_tokens + alignment - 1) // alignment * alignment
        activation = _normalize_activation(getattr(experts, "activation", None))
        supported, reason = check_mega_moe_support(
            num_ranks=experts.num_experts // experts.num_local_experts,
            num_experts=experts.num_experts,
            num_topk=experts.top_k,
            num_max_tokens_per_rank=capacity,
            hidden=experts.hidden_size,
            intermediate_hidden=experts.intermediate_size,
            activation=activation,
            num_shared_experts=0,
            mma_type=self.mma_type,
            device=experts.w13_weight.device.index,
        )
        if not supported:
            raise ValueError(f"MATE MegaMoE is unavailable: {reason}")

        self._num_experts = int(experts.num_experts)
        self._top_k = int(experts.top_k)
        self._hidden_size = int(experts.hidden_size)
        self._static_mega_gate_supported = (
            self._hidden_size > 0
            and self._hidden_size % _MEGA_GATE_HIDDEN_ALIGNMENT == 0
            and 4 <= self._num_experts <= _MEGA_GATE_MAX_EXPERTS
            and self._num_experts % 4 == 0
            and 0 < self._top_k <= min(self._num_experts, _MEGA_GATE_MAX_TOPK)
        )

    def supports_shared_experts(self, deep_gemm: Any = None) -> bool:
        del deep_gemm
        return False

    def get_symm_buffer(
        self,
        *,
        group: Any,
        num_experts: int,
        max_num_tokens: int,
        top_k: int,
        hidden_size: int,
        intermediate_size: int,
        num_shared_experts: int = 0,
        activation: str | None = None,
    ) -> Any:
        from mate.mega_moe import get_symm_buffer_for_mega_moe

        if num_shared_experts != 0:
            raise ValueError(
                f"MATE MegaMoE does not support fused shared experts "
                f"(got num_shared_experts={num_shared_experts})."
            )
        return get_symm_buffer_for_mega_moe(
            group,
            num_experts,
            max_num_tokens,
            top_k,
            hidden_size,
            intermediate_size,
            activation=_normalize_activation(activation),
            num_shared_experts=0,
            mma_type=self.mma_type,
        )

    def transform_weights(
        self,
        *,
        w13_weight: torch.Tensor,
        w13_weight_scale: torch.Tensor,
        w2_weight: torch.Tensor,
        w2_weight_scale: torch.Tensor,
        num_local_experts: int,
        hidden_size: int,
        intermediate_size: int,
        activation: str | None = None,
    ) -> tuple[
        tuple[torch.Tensor, torch.Tensor],
        tuple[torch.Tensor, torch.Tensor],
    ]:
        from mate.mega_moe import transform_weights_for_mega_moe

        _normalize_activation(activation)
        gate_up_shape = (num_local_experts, 2 * intermediate_size, hidden_size // 2)
        down_shape = (num_local_experts, hidden_size, intermediate_size // 2)
        if w13_weight.shape != gate_up_shape or w2_weight.shape != down_shape:
            raise ValueError("Unexpected packed DeepSeek-V4.1 expert dimensions")
        return transform_weights_for_mega_moe(
            expand_mxfp4_for_mega_moe(w13_weight, w13_weight_scale),
            expand_mxfp4_for_mega_moe(w2_weight, w2_weight_scale),
        )

    def supports_bf16_mega_gate(self) -> bool:
        return self._static_mega_gate_supported and mega_gate_min_tokens() > 0

    def can_use_bf16_mega_gate(
        self,
        *,
        x: torch.Tensor,
        weight: torch.Tensor,
        image_bias: torch.Tensor | None = None,
        image_token_mask: torch.Tensor | None = None,
        fix_routing_mask: torch.Tensor | None = None,
        unmapped_topk_idx: torch.Tensor | None = None,
    ) -> bool:
        """Check per-step MATE ``mega_gate`` tensor alignment and mask pairing."""
        min_tokens = mega_gate_min_tokens()
        if not self._static_mega_gate_supported or min_tokens <= 0:
            return False
        if x.ndim != 2 or weight.ndim != 2:
            return False
        rows, hidden = x.shape
        if not (min_tokens <= rows <= _MEGA_GATE_MAX_ROWS):
            return False
        if (
            hidden != self._hidden_size
            or weight.shape != (self._num_experts, self._hidden_size)
            or x.dtype != torch.bfloat16
            or weight.dtype != torch.bfloat16
            or x.device.type != "musa"
            or weight.device != x.device
            or not x.is_contiguous()
            or not weight.is_contiguous()
            or not _is_16byte_aligned(x)
            or not _is_16byte_aligned(weight)
        ):
            return False
        if (image_bias is None) != (image_token_mask is None):
            return False
        return fix_routing_mask is None or unmapped_topk_idx is not None

    def bf16_mega_gate(self, **routing: Any) -> tuple[torch.Tensor, torch.Tensor]:
        from mate import mega_gate

        indices, weights = mega_gate(
            **routing, use_shared_as_routed=False, num_shared_experts=0
        )
        logger.info_once("MATE MegaGate executed (DeepSeek-V4.1)")
        return weights, indices

    def run_mega_moe(
        self,
        *,
        y: torch.Tensor,
        l1_weights: tuple[torch.Tensor, torch.Tensor],
        l2_weights: tuple[torch.Tensor, torch.Tensor],
        symm_buffer: Any,
        activation_clamp: float | None,
        fast_math: bool,
        activation: str | None = None,
        activation_alpha: float | None = None,
        activation_beta: float | None = None,
        shared_l1_weights: tuple[torch.Tensor, torch.Tensor] | None = None,
        shared_l2_weights: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> None:
        from mate.mega_moe import fp8_fp8_mega_moe

        if shared_l1_weights is not None or shared_l2_weights is not None:
            raise ValueError(
                "MATE MegaMoE does not support fused shared-expert weights."
            )
        resolved_activation = _normalize_activation(activation)
        kwargs: dict[str, Any] = {
            "activation": resolved_activation,
            "activation_clamp": activation_clamp,
            "fast_math": fast_math,
        }
        if activation_alpha is not None:
            kwargs["activation_alpha"] = activation_alpha
        if activation_beta is not None:
            kwargs["activation_beta"] = activation_beta
        fp8_fp8_mega_moe(
            y,
            l1_weights,
            l2_weights,
            symm_buffer,
            **kwargs,
        )
        logger.info_once("MATE MegaMoE executed (DeepSeek-V4.1 MXFP4 -> FP8xFP8)")
