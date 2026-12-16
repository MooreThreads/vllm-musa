# SPDX-License-Identifier: Apache-2.0
"""Fold a DeepSeek-V4-family shared expert into the routed FP8 expert stack.

The shared MLP has the per-rank shape and FP8 block format of a routed expert, so
after loading its projections are appended to the routed weights as one more
expert (``quantization/fp8.py``) and the router gives every token one extra slot
at weight 1.0 on that expert. The MoE then runs routed and shared work in one
grouped kernel chain, without the shared expert's separate GEMMs, activation and
output add. Only models whose optimization contract prefers the fold take it.
"""

from __future__ import annotations

from types import SimpleNamespace

import torch
import torch.nn as nn
from vllm.config import VllmConfig

from vllm_musa.optimization_contract import (
    OptimizationFeature,
    resolve_optimization_contract,
)


def _block_size(method: object) -> list[int] | None:
    block = getattr(method, "weight_block_size", None)
    if block is None:
        block = getattr(
            getattr(method, "quant_config", None), "weight_block_size", None
        )
    return list(block) if block is not None else None


def qwen_shared_expert_foldable(
    shared_expert: nn.Module | None,
    quant_config: object,
) -> bool:
    """Whether a Qwen shared MLP can join the routed FP8 expert stack.

    Qwen4 checkpoints exclude the shared expert from quantization, while the
    routed experts remain block-FP8. That form is supported by quantizing and
    padding the shared projections to the routed stack after loading. A shared
    expert that is already quantized must carry the same block layout.
    """

    if shared_expert is None:
        return False
    gate_up = getattr(shared_expert, "gate_up_proj", None)
    down = getattr(shared_expert, "down_proj", None)
    if gate_up is None or down is None:
        return False
    projections = (gate_up, down)
    methods = tuple(getattr(proj, "quant_method", None) for proj in projections)
    if any(method is None for method in methods):
        return False

    def is_unquantized(method: object) -> bool:
        return type(method).__name__ == "UnquantizedLinearMethod"

    def is_block_fp8(method: object) -> bool:
        return (
            getattr(method, "block_quant", False)
            and _block_size(method) == [128, 128]
            and getattr(projections[0], "weight_scale_inv", None) is not None
            and getattr(projections[1], "weight_scale_inv", None) is not None
        )

    if quant_config is None:
        return all(is_unquantized(method) for method in methods)

    get_name = getattr(quant_config, "get_name", None)
    routed_block = getattr(quant_config, "expert_weight_block_size", None)
    if routed_block is None:
        routed_block = getattr(quant_config, "weight_block_size", None)
    routed_fp8 = (
        callable(get_name)
        and get_name() == "fp8"
        and bool(getattr(quant_config, "is_checkpoint_fp8_serialized", False))
        and list(routed_block or []) == [128, 128]
    )
    if all(is_unquantized(method) for method in methods):
        # The FP8 hook appends an online-quantized copy of the shared MLP.
        return routed_fp8
    if all(is_block_fp8(method) for method in methods):
        return routed_fp8
    return False


def qwen4_shared_expert_fold_requested(vllm_config: VllmConfig) -> bool:
    """Whether the loaded model is a Qwen4-Exp checkpoint that prefers folding."""

    model_config = getattr(vllm_config, "model_config", None)
    hf_config = getattr(model_config, "hf_config", None)
    text_config = getattr(hf_config, "text_config", None)
    architectures = set(getattr(model_config, "architectures", ()) or ())
    architectures.update(getattr(hf_config, "architectures", ()) or ())
    model_types = {
        getattr(model_config, "model_type", None),
        getattr(hf_config, "model_type", None),
        getattr(text_config, "model_type", None),
    }
    return bool(
        architectures
        & {"Qwen4ExpForConditionalGeneration", "Qwen4ExpForCausalLM"}
        or model_types & {"qwen4_exp", "qwen4_exp_text"}
    )


def _zero_float8_tensor(tensor: torch.Tensor) -> None:
    # MUSA's fill kernel does not support float8; clearing bytes is portable.
    if tensor.dtype in (
        torch.float8_e4m3fn,
        getattr(torch, "float8_e4m3fnuz", torch.float8_e4m3fn),
    ):
        tensor.view(torch.uint8).zero_()
    else:
        tensor.zero_()


def _pad_fold_weight(
    weight: torch.Tensor,
    target_shape: tuple[int, int],
    *,
    split_gate_up: bool,
) -> torch.Tensor:
    if (
        weight.ndim != 2
        or weight.shape[0] > target_shape[0]
        or weight.shape[1] > target_shape[1]
    ):
        raise RuntimeError(
            "MUSA shared-expert fold: shared weight shape "
            f"{tuple(weight.shape)} cannot be padded to {target_shape}."
        )
    padded = torch.empty(
        target_shape,
        dtype=weight.dtype,
        device=weight.device,
    )
    _zero_float8_tensor(padded)
    if not split_gate_up:
        padded[: weight.shape[0], : weight.shape[1]].copy_(weight)
        return padded

    if weight.shape[0] % 2 or target_shape[0] % 2:
        raise RuntimeError(
            "MUSA shared-expert fold: gate_up rows must split evenly into "
            f"gate/up shards, got shared={weight.shape[0]}, target={target_shape[0]}."
        )
    source_shard, target_shard = weight.shape[0] // 2, target_shape[0] // 2
    source = weight.reshape(2, source_shard, weight.shape[1])
    target = padded.view(2, target_shard, target_shape[1])
    target[:, :source_shard, : weight.shape[1]].copy_(source)
    return padded


def _pad_fold_scale(
    scale: torch.Tensor,
    target_shape: tuple[int, int],
    *,
    split_gate_up: bool,
    scale_dtype: torch.dtype,
) -> torch.Tensor:
    if (
        scale.ndim != 2
        or scale.shape[0] > target_shape[0]
        or scale.shape[1] > target_shape[1]
    ):
        raise RuntimeError(
            "MUSA shared-expert fold: shared scale shape "
            f"{tuple(scale.shape)} cannot be padded to {target_shape}."
        )
    # Empty padded weight blocks use a neutral scale of one.
    padded = torch.ones(
        target_shape,
        dtype=scale_dtype,
        device=scale.device,
    )
    if not split_gate_up:
        padded[: scale.shape[0], : scale.shape[1]].copy_(scale.to(scale_dtype))
        return padded

    if scale.shape[0] % 2 or target_shape[0] % 2:
        raise RuntimeError(
            "MUSA shared-expert fold: gate_up scale rows must split evenly, "
            f"got shared={tuple(scale.shape)}, target={target_shape}."
        )
    source_shard, target_shard = scale.shape[0] // 2, target_shape[0] // 2
    source = scale.reshape(2, source_shard, scale.shape[1])
    target = padded.view(2, target_shard, target_shape[1])
    target[:, :source_shard, : scale.shape[1]].copy_(source.to(scale_dtype))
    return padded


def _quantize_fold_weight(
    weight: torch.Tensor,
    block_shape: list[int],
    fp8_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    block_n, block_k = (int(block_shape[0]), int(block_shape[1]))
    rows, cols = weight.shape
    if rows % block_n or cols % block_k:
        raise RuntimeError(
            "MUSA shared-expert fold: padded shared weight must align to the "
            f"routed block grid, got shape={tuple(weight.shape)}, "
            f"block={tuple(block_shape)}."
        )
    fp8_max = torch.finfo(fp8_dtype).max
    blocks = weight.to(torch.float32).reshape(
        rows // block_n,
        block_n,
        cols // block_k,
        block_k,
    )
    # Match vLLM's online block-FP8 MoE converter, including its lower clamp
    # and reciprocal multiply, so the shared expert follows the same rounding
    # contract as routed experts loaded through that path.
    amax = blocks.abs().amax(dim=(1, 3)).clamp_min(1e-4)
    scale = amax / fp8_max
    quantized = blocks * (1.0 / scale[:, None, :, None])
    return quantized.to(fp8_dtype).reshape(rows, cols), scale


def prepare_shared_expert_weights_for_fp8_fold(
    shared_expert: nn.Module,
    *,
    target_w13_shape: tuple[int, int],
    target_w2_shape: tuple[int, int],
    block_shape: list[int],
    fp8_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Prepare shared MLP projections for concatenation onto routed FP8 weights.

    Unquantized shared experts are block-quantized on the fly. Existing FP8
    projections retain their values and scales. Both forms are padded shard by
    shard to the routed TP layout, so Qwen4's excluded shared MLP can join an
    FP8 routed stack even when the local intermediate shard is not block-aligned.
    """

    block_n, block_k = (int(block_shape[0]), int(block_shape[1]))
    for label, target_shape in (("w13", target_w13_shape), ("w2", target_w2_shape)):
        if target_shape[0] % block_n or target_shape[1] % block_k:
            raise RuntimeError(
                f"MUSA shared-expert fold: routed {label} shape {target_shape} "
                f"does not align to block {tuple(block_shape)}."
            )
    target_w13_scale_shape = (
        target_w13_shape[0] // block_n,
        target_w13_shape[1] // block_k,
    )
    target_w2_scale_shape = (
        target_w2_shape[0] // block_n,
        target_w2_shape[1] // block_k,
    )

    prepared: list[torch.Tensor] = []
    for proj, target_shape, target_scale_shape, split_gate_up in (
        (shared_expert.gate_up_proj, target_w13_shape, target_w13_scale_shape, True),
        (shared_expert.down_proj, target_w2_shape, target_w2_scale_shape, False),
    ):
        weight = proj.weight.data
        if weight.dtype == fp8_dtype:
            scale = getattr(proj, "weight_scale_inv", None)
            if not isinstance(scale, torch.Tensor):
                raise RuntimeError(
                    "MUSA shared-expert fold: quantized shared projection has "
                    "no weight_scale_inv tensor."
                )
            prepared_weight = _pad_fold_weight(
                weight,
                target_shape,
                split_gate_up=split_gate_up,
            )
            prepared_scale = _pad_fold_scale(
                scale,
                target_scale_shape,
                split_gate_up=split_gate_up,
                scale_dtype=scale.dtype,
            )
        else:
            padded = _pad_fold_weight(
                weight,
                target_shape,
                split_gate_up=split_gate_up,
            )
            prepared_weight, prepared_scale = _quantize_fold_weight(
                padded,
                block_shape,
                fp8_dtype,
            )
        if prepared_weight.shape != target_shape:
            raise RuntimeError(
                "MUSA shared-expert fold: prepared weight shape "
                f"{tuple(prepared_weight.shape)} != routed {target_shape}."
            )
        if prepared_scale.shape != target_scale_shape:
            raise RuntimeError(
                "MUSA shared-expert fold: prepared scale shape "
                f"{tuple(prepared_scale.shape)} != routed {target_scale_shape}."
            )
        prepared.extend((prepared_weight.contiguous(), prepared_scale.contiguous()))

    return prepared[0], prepared[1], prepared[2], prepared[3]


def _routed_block_size(
    config: object, quant_config: object, tp_size: int
) -> list[int] | None:
    """FP8 block of the routed experts' scales after loading: the checkpoint's expert
    block, refined like the FP8 MoE method does when it does not tile the TP shard."""
    from vllm.model_executor.layers.fused_moe.oracle.fp8 import (
        refine_fp8_moe_block_shape,
    )

    block = getattr(quant_config, "expert_weight_block_size", None) or getattr(
        quant_config, "weight_block_size", None
    )
    if block is None:
        return None
    shard = SimpleNamespace(
        intermediate_size_per_partition=config.moe_intermediate_size // tp_size,
        tp_size=tp_size,
        hidden_dim=config.hidden_size,
    )
    return refine_fp8_moe_block_shape(shard, list(block)) or list(block)


def deepseek_v4_shared_expert_foldable(
    vllm_config: VllmConfig, moe: nn.Module, config: object, quant_config: object
) -> bool:
    """Whether ``moe.shared_experts`` joins the routed FP8 experts: the optimization
    contract prefers the fold, routing is TP-only sqrt-softplus, and the single
    shared expert has the experts' FP8 blocks and per-rank intermediate size."""
    if not resolve_optimization_contract(vllm_config).prefers(
        OptimizationFeature.DEEPSEEK_V41_SHARED_EXPERT_FOLD
    ):
        return False
    parallel_config = vllm_config.parallel_config
    shared = getattr(moe, "shared_experts", None)
    if (
        shared is None
        or getattr(config, "n_shared_experts", None) != 1
        or parallel_config.enable_expert_parallel
        or parallel_config.enable_eplb
        or parallel_config.data_parallel_size != 1
        or getattr(parallel_config, "prefill_context_parallel_size", 1) != 1
        or getattr(moe, "use_sequence_parallel", False)
        or getattr(moe, "scoring_func", None) != "sqrtsoftplus"
        or moe.gate.tid2eid is not None
        or getattr(quant_config, "expert_dtype", None) != "fp8"
    ):
        return False
    tp_size = parallel_config.tensor_parallel_size
    inter = config.moe_intermediate_size
    if inter % tp_size:
        return False
    routed_block = _routed_block_size(config, quant_config, tp_size)
    for proj, rows in (
        (shared.gate_up_proj, 2 * inter // tp_size),
        (shared.down_proj, None),
    ):
        method = getattr(proj, "quant_method", None)
        if not getattr(method, "block_quant", False):
            return False
        if _block_size(method) != routed_block:
            return False
        if rows is not None and proj.weight.shape[0] != rows:
            return False
    return shared.down_proj.weight.shape[1] == inter // tp_size


def fold_shared_expert(experts: nn.Module, shared_experts: nn.Module) -> None:
    """Mark the routed experts to absorb ``shared_experts`` after loading and route
    every token to it."""
    routed = getattr(experts, "routed_experts", experts)
    routed._musa_shared_mlp = shared_experts
    experts.router.num_fused_shared_experts = 1


def release_shared_expert_weights(mlp: nn.Module, *scale_names: str) -> None:
    """Free a folded shared expert's projections, whose copy now lives in the routed
    expert stack, and return the cached blocks to the device.

    The stack is concatenated while the unfolded one is still alive, so the freed
    blocks leave expert-sized holes in the caching allocator. Left there, they are
    reserved-but-unusable and the KV cache later fails to find contiguous space.
    """
    for proj in (mlp.gate_up_proj, mlp.down_proj):
        for name in ("weight", *scale_names):
            tensor = getattr(proj, name, None)
            if isinstance(tensor, torch.Tensor):
                tensor.data = tensor.data.new_empty(0)

    from vllm.platforms import current_platform

    empty_cache = getattr(current_platform, "empty_cache", None)
    if callable(empty_cache):
        empty_cache()
    elif hasattr(torch, "musa"):
        torch.musa.empty_cache()
