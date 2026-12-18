from __future__ import annotations

from dataclasses import replace

from .types import (
    ExecutionSignature,
    FusedMoEOptimizationFeature,
    ModelFamily,
    ModelRole,
    ModelSignature,
    MusaOptimizationContract,
    OptimizationFeature,
)

_QWEN4_EXP_ARCHITECTURES = frozenset(
    {
        "Qwen4ExpForConditionalGeneration",
        "Qwen4ExpForCausalLM",
        "Qwen4MoeForConditionalGeneration",
    }
)
_QWEN4_EXP_MODEL_TYPES = frozenset(
    {
        "qwen4_exp",
        "qwen4_exp_text",
        "qwen4_moe",
        "qwen4_moe_text",
    }
)
_QWEN_FA3_SAMPLING_ARCHITECTURES = frozenset(
    {
        "Qwen2ForCausalLM",
        "Qwen2MoeForCausalLM",
        "Qwen3ForCausalLM",
        "Qwen3MoeForCausalLM",
        "Qwen3_5ForConditionalGeneration",
        "Qwen3_5MoeForConditionalGeneration",
    }
)
QWEN_V2_SAMPLING_ARCHITECTURES = frozenset(
    {
        "Qwen2ForCausalLM",
        "Qwen2MoeForCausalLM",
        "Qwen3ForCausalLM",
        "Qwen3MoeForCausalLM",
        "Qwen3_5ForConditionalGeneration",
        "Qwen3_5MoeForConditionalGeneration",
        "Qwen3_5ForCausalLM",
        "Qwen3_5MoeForCausalLM",
        "Qwen4ExpForConditionalGeneration",
        "Qwen4ExpForCausalLM",
        "Qwen4MoeForConditionalGeneration",
    }
)
QWEN_LEGACY_SAMPLING_ARCHITECTURES = frozenset(
    {
        *_QWEN_FA3_SAMPLING_ARCHITECTURES,
        "Qwen4ExpForConditionalGeneration",
        "Qwen4MoeForConditionalGeneration",
    }
)
QWEN_FA3_ARCHITECTURES = frozenset(
    {*_QWEN_FA3_SAMPLING_ARCHITECTURES, "CosyVoice3Model"}
)
_QWEN35_36_ARCHITECTURES = frozenset(
    {
        "Qwen3_5ForConditionalGeneration",
        "Qwen3_5MoeForConditionalGeneration",
        "Qwen3_5ForCausalLM",
        "Qwen3_5MoeForCausalLM",
    }
)
_QWEN35_36_MODEL_TYPES = frozenset(
    {
        "qwen3_5",
        "qwen3_5_text",
        "qwen3_5_moe",
        "qwen3_5_moe_text",
    }
)

# These bits are passed as one scalar through the fused-MoE custom op.  The
# symbolic model decision remains in OptimizationFeature; this mask only lets a
# graph-static call carry the already-resolved contract into the MUSA dispatcher.

# Local routed-expert shapes eligible for Qwen4 MoE GEMV. Qwen4-35B-A3B TP1
# (2048, 512, 128) is paused: dynamic decode batches can stall in both the
# native block-scaled path and calibrated dispatch-policy GEMV on MP64.
_QWEN4_PAUSED_FUSED_MOE_GEMV_SHAPES = frozenset({(2048, 512, 128)})
_QWEN4_FP8_BLOCK_MOE_GEMV_SHAPES = frozenset(
    {
        (2560, 128, 128),
        (2560, 160, 32),
        (2560, 320, 64),
    }
)
_QWEN4_DEEPGEMM_PREFILL_MIN_TOKENS = 16384


def fused_moe_optimization_features(
    contract: MusaOptimizationContract | None,
) -> int:
    """Return the graph-static feature mask selected by a resolved contract."""

    if contract is None:
        return 0
    features = FusedMoEOptimizationFeature(0)
    if contract.prefers(OptimizationFeature.QWEN4_EXP_FP8_BLOCK_MOE_GEMV):
        features |= FusedMoEOptimizationFeature.QWEN4_FP8_BLOCK_MOE_GEMV
    if contract.prefers(OptimizationFeature.QWEN4_EXP_DEEPGEMM_PREFILL):
        features |= FusedMoEOptimizationFeature.QWEN4_DEEPGEMM_PREFILL
    return int(features)


def matches_qwen4_fp8_block_moe_gemv_shape(
    *,
    hidden_size: int,
    intermediate_size: int,
    block_size: int,
    musa_optimization_features: int,
) -> bool:
    """Gate measured local expert shapes on the resolved Qwen4 FP8 feature."""

    return bool(
        musa_optimization_features
        & FusedMoEOptimizationFeature.QWEN4_FP8_BLOCK_MOE_GEMV
        and (hidden_size, intermediate_size, block_size)
        in _QWEN4_FP8_BLOCK_MOE_GEMV_SHAPES
    )


def qwen4_fused_moe_gemv_allowed(
    *,
    hidden_size: int,
    intermediate_size: int,
    block_shape: list[int] | None,
    musa_optimization_features: int,
) -> bool:
    """Gate all Qwen4 calibrated GEMV dispatches on the resolved contract."""

    if not (
        musa_optimization_features
        & FusedMoEOptimizationFeature.QWEN4_FP8_BLOCK_MOE_GEMV
    ):
        return True
    if (
        block_shape is None
        or len(block_shape) != 2
        or block_shape[0] != block_shape[1]
    ):
        return True
    return (hidden_size, intermediate_size, block_shape[0]) not in (
        _QWEN4_PAUSED_FUSED_MOE_GEMV_SHAPES
    )


def qwen4_deepgemm_prefill_min_tokens(
    *,
    local_experts: int,
    w1_output_size: int,
    hidden_size: int,
    top_k: int,
    block_shape: list[int] | None,
    musa_optimization_features: int,
) -> int | None:
    """Return the calibrated Qwen3.8 bucket, or ``None`` when ineligible."""

    if not (
        musa_optimization_features & FusedMoEOptimizationFeature.QWEN4_DEEPGEMM_PREFILL
        and block_shape == [128, 128]
        and w1_output_size == 256
        and hidden_size == 2560
        and (local_experts, top_k) in ((512, 10), (513, 11))
    ):
        return None
    return _QWEN4_DEEPGEMM_PREFILL_MIN_TOKENS


def matches_qwen35_moe_bf16_prefill_layer(
    hidden_states,
    w1,
    w2,
    topk_weights,
    topk_ids,
    global_num_experts: int | None,
    *,
    min_tokens: int,
) -> bool:
    """Match the layer-bound Qwen3.5/3.6-35B-A3B TP4 BF16 prefill signature.

    With shared expert folding (enabled by default on Qwen3.5/3.6 MoE), TP4
    local weights have ``E=257`` and ``top_k=9``; without folding they have
    ``E=256`` and ``top_k=8``.  Both share the same local ``N/K/V`` dimensions.
    The caller is the generic fused-MoE custom-op boundary, so tensor and
    layout checks remain here rather than attempting to recover model config
    from global runtime state on every token.
    """

    def dtype_name(value) -> str:
        return str(value).lower().removeprefix("torch.")

    try:
        folded = global_num_experts == 257
        unfolded = global_num_experts == 256
        expected_experts = 257 if folded else 256
        expected_top_k = 9 if folded else 8
        return (
            (folded or unfolded)
            and hidden_states.ndim == 2
            and dtype_name(hidden_states.dtype) == "bfloat16"
            and dtype_name(w1.dtype) == "bfloat16"
            and dtype_name(w2.dtype) == "bfloat16"
            and hidden_states.shape[0] >= min_tokens
            and hidden_states.shape[1] == 2048
            and tuple(w1.shape) == (expected_experts, 256, 2048)
            and tuple(w2.shape) == (expected_experts, 2048, 128)
            and topk_weights.ndim == 2
            and topk_ids.ndim == 2
            and topk_weights.shape == topk_ids.shape
            and topk_ids.shape[0] == hidden_states.shape[0]
            and topk_ids.shape[1] == expected_top_k
        )
    except (AttributeError, IndexError, TypeError, ValueError):
        return False


def matches_qwen35_moe_bf16_decode_gemv_layer(
    hidden_states,
    w1,
    w2,
    topk_weights,
    topk_ids,
    global_num_experts: int | None,
    *,
    max_tokens: int,
) -> bool:
    """Match the TP4-local Qwen3.5/3.6 BF16 decode GEMV shape.

    The local TP4 weights have two supported runtime forms.  With shared
    expert folding they are ``E=257`` and ``top_k=9``; without folding they
    are ``E=256`` and ``top_k=8``.  Both use the same local ``N/K/V`` sizes.
    Keeping this shape contract at the dispatch boundary makes the small-M
    native GEMV opt-in fail closed for other MoE families and for prefill.
    """

    def dtype_name(value) -> str:
        return str(value).lower().removeprefix("torch.")

    try:
        folded = global_num_experts == 257
        unfolded = global_num_experts == 256
        expected_experts = 257 if folded else 256
        expected_top_k = 9 if folded else 8
        return (
            (folded or unfolded)
            and hidden_states.ndim == 2
            and dtype_name(hidden_states.dtype) == "bfloat16"
            and dtype_name(w1.dtype) == "bfloat16"
            and dtype_name(w2.dtype) == "bfloat16"
            and 0 < hidden_states.shape[0] <= max_tokens
            and hidden_states.shape[1] == 2048
            and tuple(w1.shape) == (expected_experts, 256, 2048)
            and tuple(w2.shape) == (expected_experts, 2048, 128)
            and topk_weights.ndim == 2
            and topk_ids.ndim == 2
            and topk_weights.shape == topk_ids.shape
            and topk_ids.shape[0] == hidden_states.shape[0]
            and topk_ids.shape[1] == expected_top_k
        )
    except (AttributeError, IndexError, TypeError, ValueError):
        return False


def _has_architecture(model: ModelSignature, allowed: frozenset[str]) -> bool:
    architectures = model.outer_architectures or model.architectures
    return any(architecture in allowed for architecture in architectures)


def _single_device(execution: ExecutionSignature, *, include_dcp: bool) -> bool:
    sizes = (
        execution.tensor_parallel_size,
        execution.pipeline_parallel_size,
        execution.data_parallel_size,
    )
    if include_dcp:
        sizes = (*sizes, execution.decode_context_parallel_size)
    return all(size == 1 for size in sizes)


def _cache_supports_fused_qwen_attention(execution: ExecutionSignature) -> bool:
    return execution.cache_dtype in (None, "auto", "bfloat16") and (
        execution.cache_block_size in (None, 64)
    )


def _qwen2_rope_kv_preferred(
    model: ModelSignature,
    execution: ExecutionSignature,
) -> bool:
    if model.family is not ModelFamily.QWEN2:
        return False
    if model.model_type not in ("qwen2", "cosyvoice3"):
        return False
    if model.model_type == "qwen2":
        if model.num_key_value_heads != 2 or model.intermediate_size != 4864:
            return False
    elif model.num_key_value_heads not in (None, 2) or model.intermediate_size not in (
        None,
        4864,
    ):
        return False
    return (
        model.hidden_size == 896
        and model.num_hidden_layers == 24
        and model.num_attention_heads == 14
        and model.dtype == "bfloat16"
        and model.quantization in (None, "none")
        and not execution.has_quant_config
        and not execution.has_speculative_config
        and execution.has_parallel_config
        and _cache_supports_fused_qwen_attention(execution)
        and not model.enforce_eager
        and _single_device(execution, include_dcp=True)
    )


def _qwen3_rope_kv_preferred(
    model: ModelSignature,
    execution: ExecutionSignature,
) -> bool:
    geometry = (
        model.hidden_size,
        model.intermediate_size,
        model.num_hidden_layers,
        model.num_attention_heads,
        model.num_key_value_heads,
        model.head_dim,
    )
    return (
        model.architectures == ("Qwen3ForCausalLM",)
        and model.model_type == "qwen3"
        and geometry
        in {
            (1024, 3072, 28, 16, 8, 128),
            (4096, 12288, 36, 32, 8, 128),
        }
        and model.dtype == "bfloat16"
        and model.quantization in (None, "none")
        and not execution.has_quant_config
        and not execution.has_speculative_config
        and execution.has_parallel_config
        and _cache_supports_fused_qwen_attention(execution)
        and not model.enforce_eager
        and _single_device(execution, include_dcp=True)
    )


def _qwen3_dense_fp8_fusions_preferred(
    model: ModelSignature,
    execution: ExecutionSignature,
) -> bool:
    return (
        model.architectures == ("Qwen3ForCausalLM",)
        and model.model_type == "qwen3"
        and model.has_routed_experts is False
        and (
            model.hidden_size,
            model.intermediate_size,
            model.num_hidden_layers,
        )
        == (4096, 12288, 36)
        and model.quantization == "fp8"
        and model.dtype == "bfloat16"
        and not execution.has_speculative_config
        and _single_device(execution, include_dcp=False)
    )


def _qwen35_gdn_prefill_preferred(
    model: ModelSignature,
    execution: ExecutionSignature,
) -> bool:
    return (
        model.family is ModelFamily.QWEN35_36
        and model.has_routed_experts is False
        and model.dtype == "bfloat16"
        and model.gdn_conv_width == 4
        and model.gdn_conv_dim == 10240
        and execution.has_parallel_config
        and execution.tensor_parallel_size == 1
    )


def resolve_qwen_contract(
    model: ModelSignature,
    execution: ExecutionSignature,
) -> MusaOptimizationContract | None:
    architectures = set(model.outer_architectures or model.architectures)
    if "CosyVoice3Model" in architectures or model.model_type == "cosyvoice3":
        family = ModelFamily.QWEN2
        role = ModelRole.COSYVOICE_TALKER
    elif (
        architectures & _QWEN4_EXP_ARCHITECTURES
        or model.model_type in _QWEN4_EXP_MODEL_TYPES
        or model.outer_model_type in _QWEN4_EXP_MODEL_TYPES
    ):
        family = ModelFamily.QWEN4_EXP
        role = ModelRole.TEXT
    # Current Qwen3.6 checkpoints deliberately reuse the Qwen3.5 HF schema:
    # Qwen3_5[Moe]ForConditionalGeneration with qwen3_5[_moe][_text].
    # A future Qwen3.6 schema change fails closed until explicitly added.
    elif (
        architectures & _QWEN35_36_ARCHITECTURES
        or model.model_type in _QWEN35_36_MODEL_TYPES
    ):
        family = ModelFamily.QWEN35_36
        role = ModelRole.TEXT
    elif (
        architectures
        & {
            "Qwen3ForCausalLM",
            "Qwen3MoeForCausalLM",
        }
        or model.model_type == "qwen3"
    ):
        family = ModelFamily.QWEN3
        role = ModelRole.TEXT
    elif (
        architectures
        & {
            "Qwen2ForCausalLM",
            "Qwen2MoeForCausalLM",
        }
        or model.model_type == "qwen2"
    ):
        family = ModelFamily.QWEN2
        role = ModelRole.TEXT
    else:
        return None

    model = replace(model, family=family, role=role)
    preferred: set[OptimizationFeature] = set()
    has_v2_sampling = _has_architecture(model, QWEN_V2_SAMPLING_ARCHITECTURES)
    if (
        _has_architecture(model, QWEN_LEGACY_SAMPLING_ARCHITECTURES)
        and not execution.has_speculative_config
        and not execution.is_pooling_model
    ):
        preferred.add(OptimizationFeature.QWEN_LEGACY_SAMPLING)
    if _has_architecture(model, QWEN_FA3_ARCHITECTURES):
        preferred.add(OptimizationFeature.QWEN_FA3_SCHEDULER)
        if (
            execution.has_parallel_config
            and not execution.has_speculative_config
            and _single_device(execution, include_dcp=True)
            and execution.max_num_seqs is not None
            and execution.max_num_seqs > 0
        ):
            preferred.add(OptimizationFeature.QWEN_FA3_SINGLE_REQUEST_METADATA)
    if _qwen2_rope_kv_preferred(model, execution):
        preferred.add(OptimizationFeature.QWEN2_ROPE_KV_PRESPLIT)
    if _qwen3_rope_kv_preferred(model, execution):
        preferred.add(OptimizationFeature.QWEN3_QK_ROPE_KV_PRESPLIT)
    if _qwen3_dense_fp8_fusions_preferred(model, execution):
        preferred.add(OptimizationFeature.QWEN3_DENSE_FP8_POST_GRAD_FUSIONS)
    if _qwen35_gdn_prefill_preferred(model, execution):
        preferred.add(OptimizationFeature.QWEN35_GDN_WIDTH4_PREFILL)
    if (
        model.family is ModelFamily.QWEN4_EXP
        and model.dtype == "bfloat16"
        and model.quantization == "fp8"
    ):
        preferred.update(
            {
                OptimizationFeature.QWEN4_EXP_FP8_BLOCK_MOE_GEMV,
                OptimizationFeature.QWEN4_EXP_DEEPGEMM_PREFILL,
            }
        )
    if model.family is ModelFamily.QWEN35_36:
        # The FP8 fold is safe once the quant method observes a route that has
        # already been extended by the fused routed+shared gate. The quant
        # apply hook is idempotent for that combined top-k shape.
        if model.has_routed_experts is True:
            preferred.add(OptimizationFeature.QWEN35_SHARED_EXPERT_FOLD)
        if model.dtype == "bfloat16":
            preferred.add(OptimizationFeature.QWEN35_INTERLEAVED_MROPE_QK)

    if model.vocab_size in (151936, 152064, 248320):
        if has_v2_sampling:
            preferred.update(
                {
                    OptimizationFeature.QWEN_V2_GUMBEL,
                    OptimizationFeature.QWEN_UNIFORM_DECODE_VIEWS,
                    OptimizationFeature.QWEN_UNIFORM_SAMPLE_COUNTS,
                    OptimizationFeature.QWEN_SAMPLE_INPUT_VIEWS,
                }
            )
        if OptimizationFeature.QWEN_LEGACY_SAMPLING in preferred:
            preferred.add(OptimizationFeature.QWEN_LEGACY_GUMBEL)
        if (
            OptimizationFeature.QWEN_LEGACY_SAMPLING in preferred
            and execution.tensor_parallel_size == 4
            and execution.pipeline_parallel_size == 1
        ):
            preferred.add(OptimizationFeature.QWEN_TP4_SHARDED_GUMBEL)

    profile = f"{family.value}.{'moe' if model.has_routed_experts else role.value}"
    return MusaOptimizationContract(
        model=model,
        execution=execution,
        profile=profile,
        # Keep the two sets independent even while the first Qwen rollout
        # promotes every proven feature automatically. Future providers can
        # expose a supported-but-not-yet-preferred implementation safely.
        supported_features=frozenset(preferred),
        preferred_features=frozenset(preferred),
    )
