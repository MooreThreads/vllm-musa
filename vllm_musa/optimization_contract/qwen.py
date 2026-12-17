from __future__ import annotations

from dataclasses import replace

from .types import (
    ExecutionSignature,
    ModelFamily,
    ModelRole,
    ModelSignature,
    MusaOptimizationContract,
    OptimizationFeature,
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
    }
)
QWEN_LEGACY_SAMPLING_ARCHITECTURES = frozenset(
    {
        "Qwen2ForCausalLM",
        "Qwen2MoeForCausalLM",
        "Qwen3ForCausalLM",
        "Qwen3MoeForCausalLM",
        "Qwen3_5ForConditionalGeneration",
        "Qwen3_5MoeForConditionalGeneration",
    }
)
QWEN_FA3_ARCHITECTURES = frozenset(
    {*QWEN_LEGACY_SAMPLING_ARCHITECTURES, "CosyVoice3Model"}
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
_QWEN3_NEXT_80B_TP = 8
_QWEN3_NEXT_80B_MAX_SEQS = 128
_QWEN3_NEXT_80B_CONV_DIM = 8192
_QWEN3_NEXT_80B_CONV_WIDTH = 4
_QWEN3_NEXT_80B_V_HEADS = 32
_QWEN3_NEXT_80B_HEAD_DIM = 128
_QWEN3_NEXT_80B_LOCAL_CHANNELS = _QWEN3_NEXT_80B_CONV_DIM // _QWEN3_NEXT_80B_TP
_QWEN3_NEXT_80B_LOCAL_HEADS = _QWEN3_NEXT_80B_V_HEADS // _QWEN3_NEXT_80B_TP


def matches_qwen3_next_80b_gdn_layer(
    vllm_config,
    layer,
    *,
    gqa_interleaved_layout: bool,
) -> bool:
    """Match the interleaved Next-80B projection without KV transfer or reuse."""
    return (
        vllm_config.kv_transfer_config is None
        and not vllm_config.cache_config.enable_prefix_caching
        and gqa_interleaved_layout
        and layer.num_k_heads == 16
        and layer.num_v_heads == _QWEN3_NEXT_80B_V_HEADS
        and layer.head_k_dim == layer.head_v_dim == _QWEN3_NEXT_80B_HEAD_DIM
        and layer.tp_size == _QWEN3_NEXT_80B_TP
    )


def _matches_qwen3_next_80b_gdn_state(
    layer,
    conv_state,
    ssm_state,
    *,
    num_tokens: int,
) -> bool:
    """Match the packed state views and the weights used to update them."""
    if ssm_state.ndim != 4 or conv_state.ndim != 3:
        return False
    slots = ssm_state.shape[0]
    channels = _QWEN3_NEXT_80B_LOCAL_CHANNELS
    width = _QWEN3_NEXT_80B_CONV_WIDTH
    heads = _QWEN3_NEXT_80B_LOCAL_HEADS
    head_dim = _QWEN3_NEXT_80B_HEAD_DIM
    conv = layer.conv1d
    device = ssm_state.device
    return (
        slots >= num_tokens
        and conv_state.shape == (slots, channels, width - 1)
        and ssm_state.shape == (slots, heads, head_dim, head_dim)
        and conv.weight.shape == (channels, 1, width)
        and conv.weight.stride(-1) == 1
        and conv.bias is None
        and layer.A_log.shape == layer.dt_bias.shape == (heads,)
        and layer.A_log.is_contiguous()
        and layer.dt_bias.is_contiguous()
        and conv_state.device == conv.weight.device == device
        and layer.A_log.device == layer.dt_bias.device == device
    )


def matches_qwen3_next_80b_gdn_layout(
    layer,
    qkv,
    a,
    b,
    out,
    conv_state,
    ssm_state,
    indices,
    *,
    num_tokens: int,
) -> bool:
    """Match TP-local Next-80B decode tensors before convolution writes state.

    Conv and recurrent state share physical pages. Their page count can
    exceed the batch limit, and the output can include graph padding.
    """
    channels = _QWEN3_NEXT_80B_LOCAL_CHANNELS
    heads = _QWEN3_NEXT_80B_LOCAL_HEADS
    head_dim = _QWEN3_NEXT_80B_HEAD_DIM
    device = qkv.device
    return (
        0 < num_tokens <= _QWEN3_NEXT_80B_MAX_SEQS
        and indices.shape == (num_tokens,)
        and _matches_qwen3_next_80b_gdn_state(
            layer,
            conv_state,
            ssm_state,
            num_tokens=num_tokens,
        )
        and qkv.shape == (num_tokens, channels)
        and qkv.stride(-1) == 1
        and a.shape == b.shape == (num_tokens, heads)
        and a.is_contiguous()
        and b.is_contiguous()
        and out.ndim == 3
        and out.shape[1:] == (heads, head_dim)
        and out.shape[0] >= num_tokens
        and out.is_contiguous()
        and indices.device == ssm_state.device == device
        and a.device == b.device == out.device == device
    )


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


def _matches_qwen3_next_80b(model: ModelSignature) -> bool:
    if model.architectures != ("Qwen3NextForCausalLM",):
        return False
    geometry = (
        model.hidden_size,
        model.num_hidden_layers,
        model.num_experts,
        model.num_experts_per_tok,
        model.moe_intermediate_size,
    )
    return (
        model.model_type == "qwen3_next"
        and model.is_hybrid is True
        and model.has_routed_experts is True
        and geometry == (2048, 48, 512, 10, 512)
        and model.gdn_conv_width == _QWEN3_NEXT_80B_CONV_WIDTH
        and model.gdn_conv_dim == _QWEN3_NEXT_80B_CONV_DIM
    )


def _qwen3_next_80b_gdn_decode_supported(
    model: ModelSignature,
    execution: ExecutionSignature,
) -> bool:
    if not _matches_qwen3_next_80b(model):
        return False
    parallel_sizes = (
        execution.tensor_parallel_size,
        execution.pipeline_parallel_size,
        execution.data_parallel_size,
        execution.decode_context_parallel_size,
    )
    return (
        model.dtype == "bfloat16"
        and model.quantization in (None, "none")
        and not execution.has_quant_config
        and not model.enforce_eager
        and execution.has_parallel_config
        and parallel_sizes == (_QWEN3_NEXT_80B_TP, 1, 1, 1)
        and execution.max_num_seqs == _QWEN3_NEXT_80B_MAX_SEQS
        and not execution.has_speculative_config
        and not execution.is_pooling_model
    )


def _qwen3_next_80b_gdn_decode_preferred(execution: ExecutionSignature) -> bool:
    return (
        execution.v2_model_runner
        and execution.cudagraph_mode == "piecewise"
        and not execution.batch_invariant_enabled
    )


def resolve_qwen_contract(
    model: ModelSignature,
    execution: ExecutionSignature,
) -> MusaOptimizationContract | None:
    if _qwen3_next_80b_gdn_decode_supported(model, execution):
        features = frozenset({OptimizationFeature.QWEN3_NEXT_80B_GDN_DECODE})
        prefer_decode = _qwen3_next_80b_gdn_decode_preferred(execution)
        return MusaOptimizationContract(
            model=model,
            execution=execution,
            profile="qwen3_next.80b",
            supported_features=features,
            preferred_features=features if prefer_decode else frozenset(),
        )

    architectures = set(model.outer_architectures or model.architectures)
    if "CosyVoice3Model" in architectures or model.model_type == "cosyvoice3":
        family = ModelFamily.QWEN2
        role = ModelRole.COSYVOICE_TALKER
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
