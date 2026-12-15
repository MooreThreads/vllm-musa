from __future__ import annotations

import torch
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.fused_moe_method_base import (
    FusedMoEMethodBase,
)
from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4MoEMethod

logger = init_logger(__name__)


def factor_fp4_scales(scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Factor per-row E8M0 block scales into (residual_e8m0, epilogue_fp32).

    Mirrors the contract SGLang uses for MATE FP4FP8: the row maximum is moved
    into a per-row fp32 epilogue (divided by 64) so the remaining residual
    scales give exact E4M3 products with the E2M1 weight codes.
    """
    if scale.dtype not in (torch.uint8, torch.float8_e8m0fnu):
        raise ValueError("MXFP4 requires UE8M0 scale bytes")
    codes = scale.view(torch.uint8)
    maximum = codes.amax(dim=-1).int()
    # UE8M0 code c is 2**(c-127). Set the largest residual to 64
    # (code 133) and apply the remaining power of two after accumulation.
    residual = codes.int() - maximum.unsqueeze(-1) + 133
    epilogue = torch.exp2(maximum.float() - 133)
    if bool((maximum == 255).any()) or not bool((epilogue > 0).all()):
        raise ValueError("MXFP4 requires finite, representable epilogue scales")
    # For E2M1 magnitude 0.5 the smallest exact E4M3 product is 2**-9.
    if bool((residual < 119).any()):
        raise ValueError("MXFP4 scale range exceeds lossless row-wise FP8 conversion")
    return residual.to(torch.uint8).contiguous(), epilogue.contiguous()


class MusaMxfp4MoEMethod(Mxfp4MoEMethod):
    """Native E2M1 expert weights executed by MATE FP4FP8 on MUSA.

    Reuses upstream packed-weight creation and loaders for MATE masked
    and ragged grouped GEMMs with per-token FP8 activations.
    """

    is_monolithic = False
    supports_pre_processed_weights = False

    def __init__(self, moe) -> None:
        FusedMoEMethodBase.__init__(self, moe)
        self.weight_dtype = "mxfp4"
        self.mxfp4_backend = None

    def maybe_roundup_sizes(
        self,
        hidden_size: int,
        intermediate_size_per_partition: int,
        act_dtype: torch.dtype,
        moe_parallel_config,
    ) -> tuple[int, int]:
        if hidden_size % 32 or intermediate_size_per_partition % 32:
            raise ValueError("MXFP4 expert dimensions must align to groups of 32")
        return hidden_size, intermediate_size_per_partition

    def process_weights_after_loading(self, layer) -> None:
        for name in ("w13", "w2"):
            scale = getattr(layer, f"{name}_weight_scale")
            residual, epilogue = factor_fp4_scales(scale.data)
            scale.data = residual
            # EPLB enumerates layer parameters when it moves expert rows.
            layer.register_parameter(
                f"{name}_fp4_epilogue",
                torch.nn.Parameter(epilogue, requires_grad=False),
            )
        logger.info_once(
            "MUSA MXFP4: packed E2M1 experts, residual E8M0 group32 + fp32 "
            "epilogue, MATE FP4FP8 grouped GEMM."
        )

    def get_fused_moe_quant_config(self, layer):
        return None

    def apply(
        self,
        layer,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts=None,
        shared_experts_input=None,
    ) -> torch.Tensor:
        from vllm_musa.kernels.packed_fp8_moe import mxfp4_moe

        if layer.apply_router_weight_on_input:
            raise NotImplementedError(
                "MUSA MXFP4 router weights must apply to the output"
            )
        return mxfp4_moe(
            x,
            layer.w13_weight.view(torch.int8),
            layer.w2_weight.view(torch.int8),
            layer.w13_weight_scale,
            layer.w13_fp4_epilogue,
            layer.w2_weight_scale,
            layer.w2_fp4_epilogue,
            topk_weights,
            topk_ids,
            layer.expert_map,
            swiglu_limit=self.moe.swiglu_limit,
        )
