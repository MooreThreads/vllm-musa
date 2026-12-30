import sys
from dataclasses import replace
from types import SimpleNamespace

import pytest

from vllm_musa.optimization_contract import (
    OptimizationFeature,
    resolve_glm_contract,
    resolve_optimization_contract,
)
from vllm_musa.optimization_contract.policy import (
    ExactIndexerMaterializationMode,
    exact_indexer_materialization_mode,
    per_expert_fp8_gemm_token_threshold,
    select_masked_fp8_quant,
)


def _config(
    *,
    architecture="GlmMoeDsaForCausalLM",
    model_type="glm_moe_dsa",
    dtype="bfloat16",
    quantization="fp8",
    use_mla=True,
    index_topk=2048,
):
    text = SimpleNamespace(
        architectures=[architecture],
        model_type=model_type,
        hidden_size=4096,
        intermediate_size=13696,
        num_hidden_layers=78,
        num_attention_heads=64,
        num_key_value_heads=1,
        head_dim=128,
        index_topk=index_topk,
        quantization_config={"quant_method": quantization},
    )
    return SimpleNamespace(
        model_config=SimpleNamespace(
            architectures=[architecture],
            model_type=model_type,
            hf_text_config=text,
            dtype=dtype,
            quantization=quantization,
            use_mla=use_mla,
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=8,
            pipeline_parallel_size=2,
            data_parallel_size=1,
            decode_context_parallel_size=1,
        ),
        cache_config=SimpleNamespace(cache_dtype="auto", block_size=64),
        scheduler_config=SimpleNamespace(max_num_seqs=1, async_scheduling=True),
        speculative_config=None,
        quant_config=None,
    )


@pytest.mark.parametrize(
    "ep,tp,dp,eplb,expected",
    [
        (True, 8, 1, False, True),
        (False, 8, 1, False, False),
        (True, 4, 1, False, True),
        (True, 8, 2, False, True),
        (True, 8, 1, True, False),
    ],
)
def test_packed_routes_require_ep_without_eplb(ep, tp, dp, eplb, expected):
    config = _config()
    config.parallel_config.enable_expert_parallel = ep
    config.parallel_config.tensor_parallel_size = tp
    config.parallel_config.data_parallel_size = dp
    config.parallel_config.enable_eplb = eplb
    contract = resolve_optimization_contract(config)
    assert contract.prefers(OptimizationFeature.MOE_PACKED_ROUTES) is expected


def test_glm_contract_prefers_expected_features() -> None:
    contract = resolve_optimization_contract(_config())
    assert contract.prefers(OptimizationFeature.SPARSE_INDEXER_CONTIGUOUS_PREFILL)
    assert contract.prefers(OptimizationFeature.GLM5_PER_EXPERT_FP8_GEMM)
    assert contract.prefers(OptimizationFeature.GLM5_SHARED_EXPERT_OVERLAP)
    assert contract.prefers(OptimizationFeature.GLM5_EAGER_MCCL_INIT)
    assert contract.prefers(OptimizationFeature.GLM5_SPARSE_MLA_MATE_PREFILL)
    assert contract.prefers(OptimizationFeature.MOE_MASKED_FP8_ROW_SPLIT)


@pytest.mark.parametrize(
    "override",
    [
        {"dtype": "float16"},
        {"quantization": "compressed-tensors"},
        {"use_mla": False},
        {"index_topk": 1024},
    ],
)
def test_glm_mate_sparse_prefill_requires_full_signature(override) -> None:
    contract = resolve_optimization_contract(_config(**override))
    assert not contract.prefers(OptimizationFeature.SPARSE_MLA_QKV_A_ROW_SPLIT)
    assert not contract.prefers(OptimizationFeature.SPARSE_INDEXER_CONTIGUOUS_PREFILL)
    assert contract.prefers(OptimizationFeature.GLM5_EAGER_MCCL_INIT)
    assert not contract.prefers(OptimizationFeature.GLM5_SPARSE_MLA_MATE_PREFILL)
    assert not contract.prefers(OptimizationFeature.SPARSE_INDEXER_PREFILL_SCHEDULE)
    assert not contract.prefers(OptimizationFeature.SPARSE_MLA_SHARD_Q)


@pytest.mark.parametrize(
    "override,expected",
    [
        ({}, True),
        ({"index_topk": 1024}, True),
        ({"use_mla": False}, False),
        ({"dtype": "float16"}, False),
        ({"quantization": "compressed-tensors"}, False),
    ],
)
def test_glm_mla_layouts_do_not_depend_on_indexer_topk(override, expected):
    contract = resolve_optimization_contract(_config(**override))
    assert contract.prefers(OptimizationFeature.SPARSE_MLA_PACK_WEIGHTS) is expected
    assert contract.prefers(OptimizationFeature.SPARSE_MLA_DIRECT_V_UP) is expected
    assert (
        contract.prefers(OptimizationFeature.SPARSE_MLA_PACK_DECODE_QUERY) is expected
    )


@pytest.mark.parametrize(
    "override, expected",
    [
        ({"dtype": "float16"}, False),
        ({"quantization": "compressed-tensors"}, False),
        ({"use_mla": False, "index_topk": 1024}, True),
    ],
)
def test_glm_fp8_moe_features_require_bfloat16_fp8(override, expected) -> None:
    contract = resolve_optimization_contract(_config(**override))
    assert contract.prefers(OptimizationFeature.GLM5_SHARED_EXPERT_OVERLAP) is expected
    assert contract.prefers(OptimizationFeature.GLM5_PER_EXPERT_FP8_GEMM) is expected
    assert contract.prefers(OptimizationFeature.MOE_MASKED_FP8_ROW_SPLIT) is expected


@pytest.mark.parametrize(
    "override,expected",
    [
        ({}, ExactIndexerMaterializationMode.STANDARD),
        (
            {"architecture": "Qwen3ForCausalLM", "model_type": "qwen3"},
            ExactIndexerMaterializationMode.DISABLED,
        ),
    ],
)
def test_exact_indexer_materialization_mode(override, expected):
    assert exact_indexer_materialization_mode(_config(**override)) is expected


@pytest.mark.parametrize(
    "architecture,model_type",
    [("Qwen3ForCausalLM", "qwen3"), ("DeepseekV3ForCausalLM", "deepseek_v3")],
)
def test_non_glm_contract_fails_closed(architecture, model_type) -> None:
    contract = resolve_optimization_contract(
        _config(architecture=architecture, model_type=model_type)
    )
    assert not contract.prefers(OptimizationFeature.GLM5_EAGER_MCCL_INIT)
    assert not contract.prefers(OptimizationFeature.GLM5_SPARSE_MLA_MATE_PREFILL)
    assert not contract.prefers(OptimizationFeature.SPARSE_MLA_PACK_WEIGHTS)
    assert not contract.prefers(OptimizationFeature.SPARSE_MLA_DIRECT_V_UP)
    assert not contract.prefers(OptimizationFeature.SPARSE_MLA_PACK_DECODE_QUERY)
    assert not contract.prefers(OptimizationFeature.GLM5_SHARED_EXPERT_OVERLAP)
    assert not contract.prefers(OptimizationFeature.GLM5_PER_EXPERT_FP8_GEMM)
    assert not contract.prefers(OptimizationFeature.MOE_MASKED_FP8_ROW_SPLIT)
    assert resolve_glm_contract(contract.model, contract.execution) is None
    assert not contract.prefers(OptimizationFeature.SPARSE_MLA_QKV_A_ROW_SPLIT)
    assert not contract.prefers(OptimizationFeature.SPARSE_INDEXER_CONTIGUOUS_PREFILL)
    assert not contract.prefers(OptimizationFeature.SPARSE_INDEXER_PREFILL_SCHEDULE)


@pytest.mark.parametrize(
    "dcp,dbo,expected",
    [
        (1, False, True),
        (2, False, False),
        (1, True, False),
    ],
)
def test_prefill_schedule_contract(dcp, dbo, expected):
    config = _config()
    config.parallel_config.decode_context_parallel_size = dcp
    config.parallel_config.enable_dbo = dbo
    assert (
        resolve_optimization_contract(config).prefers(
            OptimizationFeature.SPARSE_INDEXER_PREFILL_SCHEDULE
        )
        is expected
    )


@pytest.mark.parametrize(
    "enabled,threshold,model_tag,expected",
    [
        (True, 1024, "backbone", 1024),
        (True, 0, "backbone", 0),
        (False, 0, "backbone", None),
        (True, 0, "draft_model", None),
    ],
)
def test_per_expert_threshold_requires_eligible_layer(
    monkeypatch, enabled, threshold, model_tag, expected
) -> None:
    config = _config()
    config.kernel_config = SimpleNamespace(
        enable_moe_per_expert_gemm=enabled,
        moe_per_expert_gemm_token_threshold=threshold,
    )
    for module, attrs in {
        "vllm.config": {"get_current_vllm_config_or_none": lambda: config},
        "vllm.compilation.backends": {"model_tag": model_tag},
        "vllm.platforms": {
            "current_platform": SimpleNamespace(
                is_device_capability=lambda cap: cap == 31
            )
        },
    }.items():
        monkeypatch.setitem(sys.modules, module, SimpleNamespace(**attrs))
    assert per_expert_fp8_gemm_token_threshold() == expected


@pytest.mark.parametrize(
    "enabled,threshold,expected",
    [(False, 0, False), (True, None, False), (True, 512, True)],
)
def test_route_packing_switch(monkeypatch, enabled, threshold, expected):
    from vllm_musa.optimization_contract.policy import use_packed_routes

    config = _config()
    config.parallel_config.enable_expert_parallel = True
    config.kernel_config = SimpleNamespace(enable_moe_packed_routes=enabled)
    monkeypatch.setitem(
        sys.modules,
        "vllm.config",
        SimpleNamespace(get_current_vllm_config=lambda: config),
    )
    layer = SimpleNamespace(per_expert_gemm_token_threshold=threshold)
    assert use_packed_routes(layer) is expected


@pytest.mark.parametrize("dcp", [1, 2])
@pytest.mark.parametrize("pcp", [1, 2])
@pytest.mark.parametrize("dbo", [False, True])
def test_shardq_requires_no_context_parallelism(dcp, pcp, dbo):
    config = _config()
    config.parallel_config.decode_context_parallel_size = dcp
    config.parallel_config.prefill_context_parallel_size = pcp
    config.parallel_config.enable_dbo = dbo
    contract = resolve_optimization_contract(config)
    assert contract.prefers(OptimizationFeature.SPARSE_MLA_SHARD_Q) == (
        dcp == 1 and pcp == 1
    )


@pytest.mark.parametrize(
    "override,expected",
    [
        ({}, True),
        ({"tensor_parallel_size": 4}, True),
        ({"batch_invariant_enabled": True}, True),
        ({"cudagraph_mode": "full"}, True),
        ({"compilation_mode": "vllm_compile"}, False),
        ({"compilation_mode": None}, False),
        ({"decode_context_parallel_size": 2}, False),
        ({"prefill_context_parallel_size": 2}, False),
        ({"enable_dbo": True}, False),
    ],
)
def test_projection_contract_defers_runtime_eligibility_to_shardq(override, expected):
    config = _config()
    config.speculative_config = SimpleNamespace(method="mtp", num_speculative_tokens=5)
    config.compilation_config = SimpleNamespace(
        mode="NONE", cudagraph_mode="FULL_DECODE_ONLY"
    )
    contract = resolve_optimization_contract(config)
    execution = replace(contract.execution, **override)
    feature = OptimizationFeature.SPARSE_MLA_QKV_A_ROW_SPLIT
    assert resolve_glm_contract(contract.model, execution).prefers(feature) is expected


@pytest.mark.parametrize("cache_dtype", ["auto", "fp8", "fp8_ds_mla"])
def test_shardq_model_preference_defers_runtime_eligibility(cache_dtype):
    config = _config()
    config.cache_config.cache_dtype = cache_dtype
    config.parallel_config.tensor_parallel_size = 4
    config.model_config.hf_text_config.num_attention_heads = 32
    config.speculative_config = SimpleNamespace(num_speculative_tokens=2)
    assert resolve_optimization_contract(config).prefers(
        OptimizationFeature.SPARSE_MLA_SHARD_Q
    )


@pytest.mark.parametrize(
    "config,enabled,deep_ep_ll,expected",
    [
        (_config(), True, True, True),
        (_config(), False, True, False),
        (_config(), True, False, False),
        (None, True, True, False),
        (
            _config(architecture="Qwen3ForCausalLM", model_type="qwen3"),
            True,
            True,
            False,
        ),
    ],
)
def test_masked_quant_binds_only_selected_experts(
    monkeypatch, config, enabled, deep_ep_ll, expected
) -> None:
    if config is not None:
        config.kernel_config = SimpleNamespace(enable_moe_masked_fp8_row_split=enabled)
    moe = SimpleNamespace(use_deepep_ll_kernels=deep_ep_ll)
    native, split = object(), object()
    monkeypatch.setitem(
        sys.modules,
        "vllm.config",
        SimpleNamespace(get_current_vllm_config_or_none=lambda: config),
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm_musa.model_executor.layers.fused_moe.masked_quant",
        SimpleNamespace(row_split_masked_silu_mul_quant=split) if expected else None,
    )
    assert select_masked_fp8_quant(moe, native) is (split if expected else native)


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_shardq_contract_preserves_requested_async_mode(async_scheduling):
    config = _config()
    config.cache_config.cache_dtype = "fp8"
    config.scheduler_config.async_scheduling = async_scheduling
    assert resolve_optimization_contract(config).prefers(
        OptimizationFeature.SPARSE_MLA_SHARD_Q
    )
