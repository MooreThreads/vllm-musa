# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
from vllm.config import get_current_vllm_config_or_none
from vllm.model_executor.layers.layernorm import GemmaRMSNorm, RMSNorm, RMSNormGated

from vllm_musa.jit_kernel.csrc import norm as musa_jit_norm
from vllm_musa.optimization_contract import (
    OptimizationFeature,
    bind_optimization_contract,
    bind_quantized_piecewise_native_route,
    should_use_native_quantized_piecewise_op,
)


def _can_use_musa_jit_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
) -> bool:
    hidden_size = x.shape[-1]
    return (
        x.device.type == "musa"
        and weight.device.type == "musa"
        and x.dim() == 2
        and weight.dim() == 1
        and hidden_size > 0
        and hidden_size == weight.numel()
        and hidden_size <= 32768
        and x.dtype in (torch.float16, torch.bfloat16)
        and weight.dtype == x.dtype
        and x.is_contiguous()
        and weight.is_contiguous()
    )


@RMSNorm.register_oot
class MusaRMSNorm(RMSNorm):
    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        var_hidden_size: int | None = None,
        has_weight: bool = True,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__(hidden_size, eps, var_hidden_size, has_weight, dtype)
        vllm_config = get_current_vllm_config_or_none()
        bind_optimization_contract(self, vllm_config)
        bind_quantized_piecewise_native_route(self, vllm_config)

    def forward_oot(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if (
            should_use_native_quantized_piecewise_op(self)
            or self.variance_size_override is not None
        ):
            return self.forward_native(x, residual)

        if residual is not None:
            contract = self._musa_optimization_contract
            weight = self.weight.data
            if (
                contract.prefers(
                    OptimizationFeature.DEEPSEEK_V4_TP8_FUSED_ADD_RMSNORM_BLOCK256
                )
                and x.device.type == "musa"
                and x.dim() == 2
                and residual.shape == x.shape
                and x.shape[1] == 4096
                and weight.shape == (4096,)
                and x.dtype == torch.bfloat16
                and residual.dtype == x.dtype
                and weight.dtype == x.dtype
                and x.is_contiguous()
                and residual.is_contiguous()
                and weight.is_contiguous()
            ):
                from vllm_musa import _custom_ops as musa_ops

                musa_ops.musa_fused_add_rms_norm(
                    x,
                    residual,
                    weight,
                    self.variance_epsilon,
                    block_x=256,
                )
                return x, residual

            # All residual calls use IR. It validates donation and selects the
            # measured JIT kernel, the broad C-extension kernel, or native.
            return self.forward_native(x, residual)

        # Delegate standard RMSNorm (non-residual) and generic residual
        # fused-add RMSNorm to upstream forward_native -> vllm.ir.ops.{rms_norm,
        # fused_add_rms_norm}. MUSA's IR provider in vllm_musa/ir/layernorm.py
        # owns kernel selection (JIT vs C-ext vs native) and honors both eager
        # and Inductor IR priority.
        return self.forward_native(x, residual)


@GemmaRMSNorm.register_oot
class MusaGemmaRMSNorm(GemmaRMSNorm):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        bind_quantized_piecewise_native_route(self, get_current_vllm_config_or_none())

    def forward_oot(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if (
            should_use_native_quantized_piecewise_op(self)
            or getattr(self, "variance_size_override", None) is not None
        ):
            return self.forward_native(x, residual)

        if residual is not None:
            weight = self.weight.data
            if (
                _can_use_musa_jit_rmsnorm(x, weight)
                and residual.shape == x.shape
                and residual.dtype == x.dtype
                and residual.is_contiguous()
            ):
                # MUSA: fused residual-add + Gemma RMSNorm in one JIT kernel;
                # weight is the raw zero-centered param, gemma=True applies +1.
                return musa_jit_norm.fused_add_rmsnorm(
                    x, residual, weight, self.variance_epsilon, gemma=True
                )
            return self.forward_native(x, residual)

        weight = self.weight.data
        if x.dim() != 2:
            # MUSA: q/k GemmaRMSNorm gets a 3D [tokens, heads, head_dim] tensor;
            # the fused rmsnorm gate needs 2D, so reshape to 2D, run the fused
            # kernel, and reshape back (mirrors SGLang RMSNorm.forward_cuda).
            x2 = x.contiguous().reshape(-1, x.shape[-1])
            if x2.shape[0] > 0 and _can_use_musa_jit_rmsnorm(x2, weight):
                y = musa_jit_norm.gemma_rmsnorm(x2, weight, self.variance_epsilon)
                return y.reshape(x.shape)
            return self.forward_native(x, residual)

        if _can_use_musa_jit_rmsnorm(x, weight):
            return musa_jit_norm.gemma_rmsnorm(x, weight, self.variance_epsilon)

        return self.forward_native(x, residual)


@RMSNormGated.register_oot
class MusaRMSNormGated(RMSNormGated):
    def forward_oot(self, x, z=None):
        if (
            z is not None
            and self.bias is None
            and (self.group_size is None or self.group_size == x.shape[-1])
            and self.norm_before_gate
            and self.activation in ("silu", "swish", "sigmoid")
            and x.dtype in (torch.float16, torch.bfloat16)
            and x.stride(-1) == 1
            and z.stride(-1) == 1
        ):
            try:
                from vllm_musa.jit_kernel.tilelang.layernorm_gated import rms_norm_gated

                return rms_norm_gated(
                    x=x,
                    weight=self.weight.data,
                    bias=None,
                    z=z,
                    eps=self.eps,
                    group_size=None,
                    norm_before_gate=True,
                    is_rms_norm=True,
                    activation=self.activation,
                )
            except Exception:
                pass
        return self.forward_native(x, z)
