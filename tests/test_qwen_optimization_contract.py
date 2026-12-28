from types import SimpleNamespace

import pytest

from vllm_musa.optimization_contract import (
    FusedMoEOptimizationFeature,
    ModelFamily,
    ModelRole,
    OptimizationFeature,
    fused_moe_optimization_features,
    matches_qwen4_fp8_block_moe_gemv_shape,
    qwen4_deepgemm_prefill_min_tokens,
    qwen4_fused_moe_gemv_allowed,
    resolve_optimization_contract,
)


def _config(
    *,
    architecture: str,
    model_type: str,
    outer_model_type: str | None = None,
    dtype: object = "bfloat16",
    quantization: str | None = None,
    hidden_size: int | None = None,
    intermediate_size: int | None = None,
    num_hidden_layers: int | None = None,
    num_attention_heads: int | None = None,
    num_key_value_heads: int | None = None,
    head_dim: int | None = None,
    vocab_size: int | None = None,
    num_experts: int | None = None,
    num_experts_per_tok: int | None = None,
    moe_intermediate_size: int | None = None,
    linear_num_key_heads: int | None = None,
    linear_num_value_heads: int | None = None,
    linear_key_head_dim: int | None = None,
    linear_value_head_dim: int | None = None,
    linear_conv_kernel_dim: int | None = None,
    tp: int = 1,
    pp: int = 1,
    dp: int = 1,
    dcp: int = 1,
    speculative: bool = False,
    cache_dtype: object = "auto",
    cache_block_size: int | None = 64,
    enforce_eager: bool = False,
):
    text_config = SimpleNamespace(
        model_type=model_type,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        vocab_size=vocab_size,
        num_experts=num_experts,
        num_experts_per_tok=num_experts_per_tok,
        moe_intermediate_size=moe_intermediate_size,
        linear_num_key_heads=linear_num_key_heads,
        linear_num_value_heads=linear_num_value_heads,
        linear_key_head_dim=linear_key_head_dim,
        linear_value_head_dim=linear_value_head_dim,
        linear_conv_kernel_dim=linear_conv_kernel_dim,
        quantization_config=(
            {"quant_method": quantization} if quantization is not None else None
        ),
    )
    hf_config = (
        SimpleNamespace(
            model_type=outer_model_type,
            architectures=[architecture],
            text_config=text_config,
        )
        if outer_model_type is not None
        else text_config
    )
    model_config = SimpleNamespace(
        architectures=[architecture],
        hf_text_config=text_config,
        hf_config=hf_config,
        dtype=dtype,
        quantization=quantization,
        enforce_eager=enforce_eager,
    )
    return SimpleNamespace(
        model_config=model_config,
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp,
            pipeline_parallel_size=pp,
            data_parallel_size=dp,
            decode_context_parallel_size=dcp,
        ),
        cache_config=SimpleNamespace(
            cache_dtype=cache_dtype,
            block_size=cache_block_size,
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=64),
        speculative_config=object() if speculative else None,
        quant_config=object() if quantization not in (None, "none") else None,
    )


@pytest.mark.parametrize(
    ("architecture", "model_type", "family", "role"),
    [
        ("Qwen2ForCausalLM", "qwen2", ModelFamily.QWEN2, ModelRole.TEXT),
        ("Qwen3ForCausalLM", "qwen3", ModelFamily.QWEN3, ModelRole.TEXT),
        (
            "Qwen3_5ForConditionalGeneration",
            "qwen3_5_text",
            ModelFamily.QWEN35_36,
            ModelRole.TEXT,
        ),
        (
            "Qwen3_5MoeForConditionalGeneration",
            "qwen3_5_moe_text",
            ModelFamily.QWEN35_36,
            ModelRole.TEXT,
        ),
        (
            "CosyVoice3Model",
            "cosyvoice3",
            ModelFamily.QWEN2,
            ModelRole.COSYVOICE_TALKER,
        ),
    ],
)
def test_resolves_qwen_family_without_model_name(
    architecture: str,
    model_type: str,
    family: ModelFamily,
    role: ModelRole,
) -> None:
    contract = resolve_optimization_contract(
        _config(architecture=architecture, model_type=model_type)
    )
    assert contract.model.family is family
    assert contract.model.role is role


@pytest.mark.parametrize(
    (
        "architecture",
        "outer_model_type",
        "text_model_type",
        "geometry",
        "tp",
        "expect_tp4_gumbel",
    ),
    [
        (
            "Qwen4MoeForConditionalGeneration",
            "qwen4_moe",
            "qwen4_moe_text",
            (2048, 40, 256, 8, 640),
            1,
            False,
        ),
        (
            "Qwen4MoeForConditionalGeneration",
            "qwen4_exp",
            "qwen4_exp_text",
            (2048, 40, 256, 8, 640),
            4,
            True,
        ),
        (
            "Qwen4ExpForConditionalGeneration",
            "qwen4_exp",
            "qwen4_exp_text",
            (2560, 48, 512, 10, 640),
            8,
            False,
        ),
    ],
)
def test_qwen4_exp_contract_uses_dedicated_family_and_tp_scope(
    architecture: str,
    outer_model_type: str,
    text_model_type: str,
    geometry: tuple[int, int, int, int, int],
    tp: int,
    expect_tp4_gumbel: bool,
) -> None:
    hidden_size, layers, experts, experts_per_tok, moe_intermediate = geometry
    contract = resolve_optimization_contract(
        _config(
            architecture=architecture,
            model_type=text_model_type,
            outer_model_type=outer_model_type,
            vocab_size=248320,
            dtype="bfloat16",
            quantization="fp8",
            hidden_size=hidden_size,
            num_hidden_layers=layers,
            num_attention_heads=24,
            num_key_value_heads=2,
            head_dim=256,
            num_experts=experts,
            num_experts_per_tok=experts_per_tok,
            moe_intermediate_size=moe_intermediate,
            tp=tp,
        )
    )

    assert contract.model.family is ModelFamily.QWEN4_EXP
    assert contract.model.role is ModelRole.TEXT
    assert contract.profile == "qwen4_exp.moe"
    assert contract.model.outer_model_type == outer_model_type
    assert contract.model.model_type == text_model_type
    for feature in (
        OptimizationFeature.QWEN_LEGACY_SAMPLING,
        OptimizationFeature.QWEN_V2_GUMBEL,
        OptimizationFeature.QWEN_LEGACY_GUMBEL,
        OptimizationFeature.QWEN_UNIFORM_DECODE_VIEWS,
        OptimizationFeature.QWEN_UNIFORM_SAMPLE_COUNTS,
        OptimizationFeature.QWEN_SAMPLE_INPUT_VIEWS,
    ):
        assert contract.prefers(feature), feature
    assert (
        contract.prefers(OptimizationFeature.QWEN_TP4_SHARDED_GUMBEL)
        is expect_tp4_gumbel
    )
    assert contract.prefers(OptimizationFeature.QWEN4_EXP_FP8_BLOCK_MOE_GEMV)
    assert contract.prefers(OptimizationFeature.QWEN4_EXP_DEEPGEMM_PREFILL)
    features = fused_moe_optimization_features(contract)
    assert features & int(FusedMoEOptimizationFeature.QWEN4_FP8_BLOCK_MOE_GEMV)
    assert features & int(FusedMoEOptimizationFeature.QWEN4_DEEPGEMM_PREFILL)
    for feature in (
        OptimizationFeature.QWEN35_GDN_WIDTH4_PREFILL,
        OptimizationFeature.QWEN35_SHARED_EXPERT_FOLD,
        OptimizationFeature.QWEN35_INTERLEAVED_MROPE_QK,
        OptimizationFeature.QWEN35_VISION_ROTARY_BF16,
        OptimizationFeature.QWEN_FA3_SCHEDULER,
    ):
        assert not contract.supports(feature), feature
        assert not contract.prefers(feature), feature


def test_qwen4_fp8_moe_features_gate_shape_predicates() -> None:
    qwen4 = resolve_optimization_contract(
        _config(
            architecture="Qwen4MoeForConditionalGeneration",
            model_type="qwen4_moe",
            dtype="bfloat16",
            quantization="fp8",
            hidden_size=2048,
            num_experts=256,
            num_experts_per_tok=8,
            moe_intermediate_size=512,
        )
    )
    features = fused_moe_optimization_features(qwen4)

    # The TP1 shape must stay off after its dynamic-decode hang on MP64.
    assert not matches_qwen4_fp8_block_moe_gemv_shape(
        hidden_size=2048,
        intermediate_size=512,
        block_size=128,
        musa_optimization_features=features,
    )
    assert not matches_qwen4_fp8_block_moe_gemv_shape(
        hidden_size=2048,
        intermediate_size=512,
        block_size=128,
        musa_optimization_features=0,
    )
    assert matches_qwen4_fp8_block_moe_gemv_shape(
        hidden_size=2560,
        intermediate_size=128,
        block_size=128,
        musa_optimization_features=features,
    )
    assert not qwen4_fused_moe_gemv_allowed(
        hidden_size=2048,
        intermediate_size=512,
        block_shape=[128, 128],
        musa_optimization_features=features,
    )
    assert qwen4_fused_moe_gemv_allowed(
        hidden_size=2048,
        intermediate_size=512,
        block_shape=[128, 128],
        musa_optimization_features=0,
    )
    assert qwen4_fused_moe_gemv_allowed(
        hidden_size=2560,
        intermediate_size=128,
        block_shape=[128, 128],
        musa_optimization_features=features,
    )
    assert (
        qwen4_deepgemm_prefill_min_tokens(
            local_experts=512,
            w1_output_size=256,
            hidden_size=2560,
            top_k=10,
            block_shape=[128, 128],
            musa_optimization_features=features,
        )
        == 16384
    )
    assert (
        qwen4_deepgemm_prefill_min_tokens(
            local_experts=512,
            w1_output_size=256,
            hidden_size=2560,
            top_k=10,
            block_shape=[128, 128],
            musa_optimization_features=0,
        )
        is None
    )


def test_same_moe_shape_without_qwen4_contract_stays_disabled() -> None:
    other = resolve_optimization_contract(
        _config(
            architecture="OtherMoeForCausalLM",
            model_type="other_moe",
            dtype="bfloat16",
            quantization="fp8",
            hidden_size=2048,
            num_experts=256,
            num_experts_per_tok=8,
            moe_intermediate_size=512,
        )
    )
    assert other.model.family is ModelFamily.UNKNOWN
    assert fused_moe_optimization_features(other) == 0


def test_qwen4_exp_model_types_resolve_without_a_known_architecture() -> None:
    for outer_model_type, text_model_type in (
        ("qwen4_exp", "qwen4_exp_text"),
        ("qwen4_moe", "qwen4_moe_text"),
    ):
        contract = resolve_optimization_contract(
            _config(
                architecture="FutureQwen4Wrapper",
                model_type=text_model_type,
                outer_model_type=outer_model_type,
            )
        )
        assert contract.model.family is ModelFamily.QWEN4_EXP
        assert contract.model.outer_model_type == outer_model_type
        assert contract.model.model_type == text_model_type
        # Unknown wrapper architectures fail closed for optimized sampling.
        assert not contract.supported_features


def test_qwen4_exp_causal_variant_keeps_v2_sampling_only() -> None:
    contract = resolve_optimization_contract(
        _config(
            architecture="Qwen4ExpForCausalLM",
            model_type="qwen4_exp_text",
            outer_model_type="qwen4_exp",
            vocab_size=248320,
            tp=1,
        )
    )
    assert contract.model.family is ModelFamily.QWEN4_EXP
    assert contract.prefers(OptimizationFeature.QWEN_V2_GUMBEL)
    assert not contract.prefers(OptimizationFeature.QWEN_LEGACY_SAMPLING)
    assert not contract.prefers(OptimizationFeature.QWEN_LEGACY_GUMBEL)


@pytest.mark.parametrize(
    "checkpoint",
    [
        "Qwen3.5-35B-A3B",
        "Qwen3.6-35B-A3B",
    ],
)
def test_qwen35_and_qwen36_share_the_current_hf_schema(checkpoint: str) -> None:
    """Both released checkpoints use the Qwen3.5 HF architecture/schema."""
    contract = resolve_optimization_contract(
        _config(
            architecture="Qwen3_5MoeForConditionalGeneration",
            model_type="qwen3_5_moe",
            hidden_size=2048,
            num_experts=256,
            num_experts_per_tok=8,
            moe_intermediate_size=512,
            linear_num_key_heads=16,
            linear_num_value_heads=32,
            linear_key_head_dim=128,
            linear_value_head_dim=128,
            linear_conv_kernel_dim=4,
            tp=4,
        )
    )

    assert contract.model.family is ModelFamily.QWEN35_36, checkpoint
    assert contract.prefers(OptimizationFeature.QWEN35_SHARED_EXPERT_FOLD)
    assert contract.prefers(OptimizationFeature.QWEN35_INTERLEAVED_MROPE_QK)


def test_qwen35_fp8_prefers_shared_expert_fold() -> None:
    contract = resolve_optimization_contract(
        _config(
            architecture="Qwen3_5MoeForConditionalGeneration",
            model_type="qwen3_5_moe",
            quantization="fp8",
            hidden_size=2048,
            num_experts=256,
            num_experts_per_tok=8,
            moe_intermediate_size=512,
            linear_num_key_heads=16,
            linear_num_value_heads=32,
            linear_key_head_dim=128,
            linear_value_head_dim=128,
            linear_conv_kernel_dim=4,
            tp=4,
        )
    )

    assert contract.model.quantization == "fp8"
    assert contract.prefers(OptimizationFeature.QWEN35_SHARED_EXPERT_FOLD)


def test_future_distinct_qwen36_schema_fails_closed() -> None:
    contract = resolve_optimization_contract(
        _config(
            architecture="Qwen3_6MoeForConditionalGeneration",
            model_type="qwen3_6_moe",
            hidden_size=2048,
            num_experts=256,
            num_experts_per_tok=8,
            moe_intermediate_size=512,
            linear_num_key_heads=16,
            linear_num_value_heads=32,
            linear_key_head_dim=128,
            linear_value_head_dim=128,
            linear_conv_kernel_dim=4,
            tp=4,
        )
    )

    assert contract.model.family is ModelFamily.UNKNOWN
    for feature in (
        OptimizationFeature.QWEN35_SHARED_EXPERT_FOLD,
        OptimizationFeature.QWEN35_INTERLEAVED_MROPE_QK,
    ):
        assert not contract.supports(feature)
        assert not contract.prefers(feature)


@pytest.mark.parametrize(
    "architecture",
    [
        "Qwen3VLForConditionalGeneration",
        "Qwen3OmniMoeForConditionalGeneration",
        "LlamaForCausalLM",
    ],
)
def test_unknown_or_future_families_fail_closed(architecture: str) -> None:
    contract = resolve_optimization_contract(
        _config(architecture=architecture, model_type="unknown")
    )
    assert contract.model.family is ModelFamily.UNKNOWN
    assert not contract.supported_features
    assert not contract.preferred_features


def test_supported_and_preferred_feature_sets_are_independent() -> None:
    contract = resolve_optimization_contract(
        _config(architecture="Qwen3ForCausalLM", model_type="qwen3")
    )
    assert contract.supported_features == contract.preferred_features
    assert contract.supported_features is not contract.preferred_features


def test_deepseek_v4_incomplete_facts_are_normalized_but_fail_closed() -> None:
    text_config = SimpleNamespace(
        model_type="deepseek_v4",
        kv_lora_rank=512,
        index_topk=2048,
        quantization_config={"weight_block_size": [128, 128]},
    )
    contract = resolve_optimization_contract(
        SimpleNamespace(
            model_config=SimpleNamespace(
                architectures=["DeepseekV4ForCausalLM"],
                hf_text_config=text_config,
                hf_config=text_config,
                dtype="bfloat16",
                quantization="fp8",
            ),
            parallel_config=SimpleNamespace(
                tensor_parallel_size=8,
                pipeline_parallel_size=1,
                data_parallel_size=1,
                decode_context_parallel_size=1,
            ),
            attention_config=SimpleNamespace(backend="FLASHMLA"),
            compilation_config=SimpleNamespace(
                mode="NONE",
                cudagraph_mode="FULL_DECODE_ONLY",
            ),
            quant_config=None,
        )
    )
    assert contract.model.family is ModelFamily.DEEPSEEK_V4
    assert contract.model.uses_mla is True
    assert contract.model.index_topk == 2048
    assert contract.model.quant_block_shape == (128, 128)
    assert contract.execution.attention_backend == "flashmla"
    assert contract.execution.cudagraph_mode == "full_decode_only"
    assert contract.supported_features == frozenset(
        {OptimizationFeature.DEEPSEEK_V4_CAR_GRAPH_INPUT_CAPTURE_GUARD}
    )
    assert not contract.preferred_features


def test_qwen_runner_and_fa3_architecture_sets_preserve_current_scope() -> None:
    causal_variant = resolve_optimization_contract(
        _config(
            architecture="Qwen3_5ForCausalLM",
            model_type="qwen3_5_text",
            vocab_size=248320,
        )
    )
    assert causal_variant.prefers(OptimizationFeature.QWEN_V2_GUMBEL)
    assert not causal_variant.prefers(OptimizationFeature.QWEN_LEGACY_SAMPLING)
    assert not causal_variant.prefers(OptimizationFeature.QWEN_FA3_SCHEDULER)

    conditional_variant = resolve_optimization_contract(
        _config(
            architecture="Qwen3_5ForConditionalGeneration",
            model_type="qwen3_5_text",
            vocab_size=248320,
        )
    )
    assert conditional_variant.prefers(OptimizationFeature.QWEN_V2_GUMBEL)
    assert conditional_variant.prefers(OptimizationFeature.QWEN_LEGACY_SAMPLING)
    assert conditional_variant.prefers(OptimizationFeature.QWEN_FA3_SCHEDULER)

    cosyvoice = resolve_optimization_contract(
        _config(
            architecture="CosyVoice3Model",
            model_type="cosyvoice3",
            vocab_size=248320,
        )
    )
    assert cosyvoice.prefers(OptimizationFeature.QWEN_FA3_SCHEDULER)
    assert not cosyvoice.prefers(OptimizationFeature.QWEN_V2_GUMBEL)


def test_exact_qwen3_dense_fp8_contract() -> None:
    config = _config(
        architecture="Qwen3ForCausalLM",
        model_type="qwen3",
        quantization="fp8",
        hidden_size=4096,
        intermediate_size=12288,
        num_hidden_layers=36,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
    )
    contract = resolve_optimization_contract(config)
    assert contract.prefers(OptimizationFeature.QWEN3_DENSE_FP8_POST_GRAD_FUSIONS)

    config.parallel_config.tensor_parallel_size = 2
    contract = resolve_optimization_contract(config)
    assert not contract.supports(OptimizationFeature.QWEN3_DENSE_FP8_POST_GRAD_FUSIONS)


@pytest.mark.parametrize(
    "geometry",
    [
        (1024, 3072, 28, 16, 8, 128),
        (4096, 12288, 36, 32, 8, 128),
    ],
)
def test_exact_qwen3_qk_rope_kv_contract(geometry: tuple[int, ...]) -> None:
    contract = resolve_optimization_contract(
        _config(
            architecture="Qwen3ForCausalLM",
            model_type="qwen3",
            hidden_size=geometry[0],
            intermediate_size=geometry[1],
            num_hidden_layers=geometry[2],
            num_attention_heads=geometry[3],
            num_key_value_heads=geometry[4],
            head_dim=geometry[5],
        )
    )
    assert contract.prefers(OptimizationFeature.QWEN3_QK_ROPE_KV_PRESPLIT)


def test_exact_qwen2_and_cosyvoice_rope_kv_contracts() -> None:
    qwen2 = _config(
        architecture="Qwen2ForCausalLM",
        model_type="qwen2",
        hidden_size=896,
        intermediate_size=4864,
        num_hidden_layers=24,
        num_attention_heads=14,
        num_key_value_heads=2,
    )
    assert resolve_optimization_contract(qwen2).prefers(
        OptimizationFeature.QWEN2_ROPE_KV_PRESPLIT
    )

    cosyvoice = _config(
        architecture="CosyVoice3Model",
        model_type="cosyvoice3",
        hidden_size=896,
        intermediate_size=None,
        num_hidden_layers=24,
        num_attention_heads=14,
        num_key_value_heads=None,
    )
    assert resolve_optimization_contract(cosyvoice).prefers(
        OptimizationFeature.QWEN2_ROPE_KV_PRESPLIT
    )


def test_qwen35_dense_gdn_and_moe_prefill_static_contracts() -> None:
    dense = _config(
        architecture="Qwen3_5ForConditionalGeneration",
        model_type="qwen3_5_text",
        hidden_size=5120,
        intermediate_size=17408,
        num_experts=None,
        linear_num_key_heads=16,
        linear_num_value_heads=48,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
    )
    dense_contract = resolve_optimization_contract(dense)
    assert dense_contract.model.gdn_conv_dim == 10240
    assert dense_contract.prefers(OptimizationFeature.QWEN35_GDN_WIDTH4_PREFILL)
    assert dense_contract.prefers(OptimizationFeature.QWEN35_INTERLEAVED_MROPE_QK)
    assert not dense_contract.prefers(OptimizationFeature.QWEN35_SHARED_EXPERT_FOLD)

    moe = _config(
        architecture="Qwen3_5MoeForConditionalGeneration",
        model_type="qwen3_5_moe_text",
        hidden_size=2048,
        num_experts=256,
        num_experts_per_tok=8,
        moe_intermediate_size=512,
        linear_num_key_heads=16,
        linear_num_value_heads=32,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        tp=4,
    )
    moe_contract = resolve_optimization_contract(moe)
    assert moe_contract.model.gdn_conv_dim == 8192
    assert moe_contract.prefers(OptimizationFeature.QWEN35_SHARED_EXPERT_FOLD)
    assert moe_contract.prefers(OptimizationFeature.QWEN35_INTERLEAVED_MROPE_QK)
    assert not moe_contract.prefers(OptimizationFeature.QWEN35_GDN_WIDTH4_PREFILL)


def test_static_contract_rejects_one_field_mismatches() -> None:
    config = _config(
        architecture="Qwen3ForCausalLM",
        model_type="qwen3",
        hidden_size=4096,
        intermediate_size=12288,
        num_hidden_layers=36,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
    )
    config.speculative_config = object()
    contract = resolve_optimization_contract(config)
    assert not contract.prefers(OptimizationFeature.QWEN3_QK_ROPE_KV_PRESPLIT)
    assert not contract.prefers(OptimizationFeature.QWEN_LEGACY_SAMPLING)

    config.speculative_config = None
    config.cache_config.block_size = 16
    contract = resolve_optimization_contract(config)
    assert not contract.prefers(OptimizationFeature.QWEN3_QK_ROPE_KV_PRESPLIT)
