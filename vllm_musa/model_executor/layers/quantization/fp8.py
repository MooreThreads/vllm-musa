import math

import torch
import vllm.model_executor.layers.quantization.fp8 as vllm_fp8
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts
from vllm.platforms import current_platform

logger = init_logger(__name__)


def _round_up(value: int, multiple: int) -> int:
    return ((value + multiple - 1) // multiple) * multiple


def _zero_fp8_weight(weight: torch.Tensor) -> None:
    # MUSA muDNN fill does not support FP8_E4M3 directly.
    weight.view(torch.uint8).zero_()


_ORIGINAL_FP8_MOE_MAYBE_ROUNDUP_SIZES = vllm_fp8.Fp8MoEMethod.maybe_roundup_sizes
_ORIGINAL_FP8_MOE_CREATE_WEIGHTS = vllm_fp8.Fp8MoEMethod.create_weights
_ORIGINAL_FP8_MOE_PROCESS_WEIGHTS = vllm_fp8.Fp8MoEMethod.process_weights_after_loading


def maybe_roundup_sizes(
    self,
    hidden_size: int,
    intermediate_size_per_partition: int,
    act_dtype: torch.dtype,
    moe_parallel_config,
) -> tuple[int, int]:
    hidden_size, intermediate_size_per_partition = (
        _ORIGINAL_FP8_MOE_MAYBE_ROUNDUP_SIZES(
            self,
            hidden_size,
            intermediate_size_per_partition,
            act_dtype,
            moe_parallel_config,
        )
    )

    if not (
        current_platform.is_musa()
        and getattr(self, "block_quant", False)
        and getattr(moe_parallel_config, "tp_size", 1) > 1
    ):
        return hidden_size, intermediate_size_per_partition

    # Pad to the block grid the kernel uses: the refined grid when the
    # checkpoint blocks were refined to fit the TP shard.
    weight_block_size = getattr(self, "moe_block_shape", None) or getattr(
        self, "weight_block_size", None
    )
    if weight_block_size is None:
        return hidden_size, intermediate_size_per_partition

    block_n, block_k = int(weight_block_size[0]), int(weight_block_size[1])
    block_multiple = math.lcm(block_n, block_k)
    padded_intermediate = _round_up(
        intermediate_size_per_partition,
        block_multiple,
    )
    if padded_intermediate != intermediate_size_per_partition:
        logger.info_once(
            "Padding MUSA FP8 MoE intermediate partition from %d to %d "
            "for block_shape=[%d, %d].",
            intermediate_size_per_partition,
            padded_intermediate,
            block_n,
            block_k,
        )
    return hidden_size, padded_intermediate


def create_weights(
    self,
    layer: torch.nn.Module,
    num_experts: int,
    hidden_size: int,
    intermediate_size_per_partition: int,
    params_dtype: torch.dtype,
    **extra_weight_attrs,
):
    _ORIGINAL_FP8_MOE_CREATE_WEIGHTS(
        self,
        layer=layer,
        num_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size_per_partition=intermediate_size_per_partition,
        params_dtype=params_dtype,
        **extra_weight_attrs,
    )

    if not (current_platform.is_musa() and getattr(self, "block_quant", False)):
        return

    unpadded_intermediate = getattr(
        layer.moe_config,
        "intermediate_size_per_partition_unpadded",
        intermediate_size_per_partition,
    )
    if intermediate_size_per_partition == unpadded_intermediate:
        return

    _zero_fp8_weight(layer.w13_weight.data)
    _zero_fp8_weight(layer.w2_weight.data)
    logger.debug(
        "Zero initialized padded MUSA FP8 MoE weights for %s "
        "(intermediate=%d, unpadded=%d).",
        getattr(layer, "prefix", "<unknown>"),
        intermediate_size_per_partition,
        unpadded_intermediate,
    )


def _fold_shared_expert_weights(self, layer: RoutedExperts) -> None:
    """Append the model's shared expert to the routed FP8 expert stack.

    The MoE block stashes its shared MLP and gate on the routed-experts layer
    when the two carry the same weight format. The shared gate_up/down
    projections and their block scales are concatenated as one extra expert, so
    a single grouped GEMM covers routed + shared work instead of running the
    shared expert as separate dense GEMMs on every MoE layer. The shared
    projections are freed afterwards. Runs once after load, before any graph
    capture.
    """
    mlp = getattr(layer, "_musa_shared_mlp", None)
    if mlp is None or getattr(layer, "_musa_shared_folded", False):
        return

    scale_name = self.weight_scale_name
    block_shape = getattr(self, "moe_block_shape", None) or getattr(
        self, "weight_block_size", None
    )

    routed_w13 = layer.w13_weight.data
    routed_w2 = layer.w2_weight.data
    routed_s13 = getattr(layer, f"w13_{scale_name}").data
    routed_s2 = getattr(layer, f"w2_{scale_name}").data
    if block_shape is None:
        # Preserve direct compatibility with already-quantized shared MLPs
        # when a custom method does not expose a block shape.
        shared_w13 = mlp.gate_up_proj.weight.data
        shared_s13 = getattr(mlp.gate_up_proj, scale_name).data
        shared_w2 = mlp.down_proj.weight.data
        shared_s2 = getattr(mlp.down_proj, scale_name).data
    else:
        from vllm_musa.model_executor.layers.fused_moe.shared_expert_fold import (
            prepare_shared_expert_weights_for_fp8_fold,
        )

        shared_w13, shared_s13, shared_w2, shared_s2 = (
            prepare_shared_expert_weights_for_fp8_fold(
                mlp,
                target_w13_shape=tuple(routed_w13.shape[1:]),
                target_w2_shape=tuple(routed_w2.shape[1:]),
                block_shape=list(block_shape),
                fp8_dtype=routed_w13.dtype,
            )
        )
    if (
        shared_w13.shape != routed_w13.shape[1:]
        or shared_w2.shape != routed_w2.shape[1:]
    ):
        raise RuntimeError(
            "MUSA shared-expert fold: shared weight shape does not match "
            f"routed experts: shared={tuple(shared_w13.shape)}/"
            f"{tuple(shared_w2.shape)} routed={tuple(routed_w13.shape[1:])}/"
            f"{tuple(routed_w2.shape[1:])}."
        )
    if shared_w13.dtype != routed_w13.dtype or shared_w2.dtype != routed_w2.dtype:
        raise RuntimeError(
            "MUSA shared-expert fold: prepared FP8 dtype does not match "
            "the routed expert stack."
        )
    if (
        shared_s13.shape != routed_s13.shape[1:]
        or shared_s2.shape != routed_s2.shape[1:]
        or shared_s13.dtype != routed_s13.dtype
        or shared_s2.dtype != routed_s2.dtype
    ):
        raise RuntimeError(
            "MUSA shared-expert fold: prepared scale layout does not match "
            f"routed scales: shared={tuple(shared_s13.shape)}/"
            f"{tuple(shared_s2.shape)} routed={tuple(routed_s13.shape[1:])}/"
            f"{tuple(routed_s2.shape[1:])}."
        )

    folded = {
        "w13_weight": torch.cat(
            [routed_w13, shared_w13.unsqueeze(0)], dim=0
        ).contiguous(),
        "w2_weight": torch.cat([routed_w2, shared_w2.unsqueeze(0)], dim=0).contiguous(),
        f"w13_{scale_name}": torch.cat(
            [routed_s13, shared_s13.unsqueeze(0)], dim=0
        ).contiguous(),
        f"w2_{scale_name}": torch.cat(
            [routed_s2, shared_s2.unsqueeze(0)], dim=0
        ).contiguous(),
    }

    num_routed = int(layer.w13_weight.shape[0])
    # Rebuild the quant config / kernel so they bind the folded tensors.
    self._setup_kernel(
        layer,
        folded["w13_weight"],
        folded["w2_weight"],
        folded[f"w13_{scale_name}"],
        folded[f"w2_{scale_name}"],
        layer.w13_input_scale,
        layer.w2_input_scale,
    )
    del folded
    from vllm_musa.model_executor.layers.fused_moe.shared_expert_fold import (
        release_shared_expert_weights,
    )

    release_shared_expert_weights(mlp, scale_name)
    layer._musa_shared_expert_id = num_routed
    layer._musa_shared_folded = True
    logger.info_once(
        "MUSA shared-expert fold active: shared expert folded into the routed "
        "FP8 grouped GEMM as slot %d (%d routed + 1 shared).",
        num_routed,
        num_routed,
    )


def process_weights_after_loading(self, layer: RoutedExperts) -> None:
    _ORIGINAL_FP8_MOE_PROCESS_WEIGHTS(self, layer)
    _fold_shared_expert_weights(self, layer)


def _extend_routing_with_shared_expert(
    layer: RoutedExperts,
    x: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    from vllm_musa.jit_kernel.extend_topk_shared import extend_topk_with_shared

    shared_logits, _ = layer._musa_shared_gate(x)
    return extend_topk_with_shared(
        topk_weights,
        topk_ids,
        shared_logits.view(-1),
        layer._musa_shared_expert_id,
    )


def apply(
    self,
    layer: RoutedExperts,
    x: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    shared_experts: object | None = None,
    shared_experts_input: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    ep_size = getattr(layer, "ep_size", None)
    if ep_size is None:
        ep_size = layer.moe_config.ep_size

    # A folded shared expert rides the routed grouped GEMM as one extra
    # always-selected slot, so extend the routing by a single column here.
    folded_shared = getattr(layer, "_musa_shared_folded", False)
    if folded_shared:
        assert shared_experts is None and shared_experts_input is None, (
            "folded shared expert expects shared_experts=None"
        )
        # The Qwen3.5 runner may fuse the routed and shared gate weights
        # before routing. In that case the MUSA top-k kernel already returns
        # the extra shared column; appending it again would create a duplicate
        # shared route (top-k=10) and corrupt the folded FP8 result.
        routed_topk = int(
            getattr(layer.moe_config, "experts_per_token", topk_ids.shape[1])
        )
        if topk_ids.shape[1] == routed_topk:
            topk_weights, topk_ids = _extend_routing_with_shared_expert(
                layer, x, topk_weights, topk_ids
            )
        else:
            assert topk_ids.shape[1] == routed_topk + 1
            assert topk_weights.shape[1] == routed_topk + 1
    global_num_experts = (
        layer._musa_shared_expert_id + 1 if folded_shared else layer.global_num_experts
    )

    if ep_size is not None and ep_size <= 1:
        # the legacy fused_experts() path only computes routed
        # experts. For the no-overlap path used by DeepSeek-V2/V3 on MUSA, the
        # MoE runner computes shared experts separately and combines them with
        # this routed output. Only compute shared experts here when the runner
        # explicitly delegated them to the quant method via MK overlap.
        run_shared_in_quant_method = (
            shared_experts is not None and self.mk_can_overlap_shared_experts
        )
        if run_shared_in_quant_method:
            se_input = shared_experts_input if shared_experts_input is not None else x
        routed = fused_experts(
            hidden_states=x,
            w1=layer.w13_weight,
            w2=layer.w2_weight,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=layer.activation,
            global_num_experts=global_num_experts,
            apply_router_weight_on_input=layer.apply_router_weight_on_input,
            expert_map=layer.expert_map,
            quant_config=self.moe_quant_config,
            musa_optimization_features=getattr(
                layer.moe_config, "musa_optimization_features", 0
            ),
        )
        if not run_shared_in_quant_method:
            return routed
        return routed + shared_experts._layer(se_input)
    else:
        assert not self.is_monolithic
        assert self.moe_kernel is not None
        return self.moe_kernel.apply(
            x,
            layer.w13_weight,
            layer.w2_weight,
            topk_weights,
            topk_ids,
            activation=layer.activation,
            global_num_experts=global_num_experts,
            expert_map=layer.expert_map,
            apply_router_weight_on_input=layer.apply_router_weight_on_input,
            shared_experts=shared_experts,
            shared_experts_input=shared_experts_input,
        )


_HOOKS_INSTALLED = False


def install_hooks() -> None:
    """Install MUSA overrides on ``Fp8MoEMethod`` (idempotent)."""
    global _HOOKS_INSTALLED
    if _HOOKS_INSTALLED:
        return
    vllm_fp8.Fp8MoEMethod.maybe_roundup_sizes = maybe_roundup_sizes
    vllm_fp8.Fp8MoEMethod.create_weights = create_weights
    vllm_fp8.Fp8MoEMethod.process_weights_after_loading = process_weights_after_loading
    vllm_fp8.Fp8MoEMethod.apply = apply
    _HOOKS_INSTALLED = True
