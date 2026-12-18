from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _source(path: str) -> str:
    return (ROOT / path).read_text(encoding="utf-8")


def test_platform_uses_contract_without_model_derived_kernel_envs() -> None:
    source = _source("vllm_musa/platform.py")
    policy = _source("vllm_musa/optimization_contract/policy.py")

    assert "DEEPSEEK_V4_TP8_FLASHMLA_SPARSE_PAGE256" in policy
    assert "deepseek_v4_flashmla_sparse_page_size" in policy
    assert "_is_deepseek_v4_model" not in source
    assert "VLLM_MUSA_GEMV_MOE_BLOCK" not in source
    assert "VLLM_MUSA_FUSED_ADD_RMSNORM_BLOCK_X" not in source


def test_shared_mlp_owner_guards_and_rmsnorm_instance_contract() -> None:
    linear = _source("vllm_musa/model_executor/layers/linear.py")
    layernorm = _source("vllm_musa/model_executor/layers/layernorm.py")
    model_patch = _source(
        "vllm_musa/patches/series/"
        "02-models/vllm/models/deepseek_v4/nvidia/model.py.patch"
    )

    assert "def forward_swiglu_clamp(" in linear
    assert "This hook is only called by DeepSeek-V4's MLP" in linear
    assert "not envs.VLLM_BATCH_INVARIANT" in linear
    assert "_deepgemm_block_fp8(self.quant_method)" in linear
    assert (
        'tuple(getattr(self, "weight_block_size", None) or ()) == (128, 128)' in linear
    )
    assert "swiglu_limit == 10.0" in linear
    assert "bind_optimization_contract(self.down_proj" in model_patch
    assert "bind_optimization_contract(self" in layernorm
    assert "DEEPSEEK_V4_TP8_FUSED_ADD_RMSNORM_BLOCK256" in layernorm
    assert "block_x=256" in layernorm


def test_v4_passes_its_materialized_mode_to_the_indexer() -> None:
    patch = _source(
        "vllm_musa/patches/series/02-models/vllm/models/deepseek_v4/attention.py.patch"
    )
    indexer = _source(
        "vllm_musa/patches/series/01-components/vllm/model_executor/layers/sparse_attn_indexer.py.patch"
    )

    assert "DEEPSEEK_V4_NATIVE_SPARSE_INDEXER" in patch
    assert "use_musa_materialized_prefill" not in patch
    assert "contract=optimization_contract" in patch
    assert "materialized_mode=materialized_mode" in patch
    assert "self.exact_indexer_materialization_mode = materialized_mode" in indexer
    assert "materialized_mode=self.exact_indexer_materialization_mode.value" in indexer


@pytest.mark.parametrize(
    ("model", "rel_patch"),
    [
        ("deepseek_v4", "02-models/vllm/models/deepseek_v4/nvidia/flashmla.py.patch"),
        ("deepseek_v41", "02-models/vllm/models/deepseek_v41/nvidia/flashmla.py.patch"),
    ],
)
def test_sparse_prefill_direct_out_gate(model: str, rel_patch: str) -> None:
    patch = ROOT / "vllm_musa" / "patches" / "series" / rel_patch
    path = f"vllm/models/{model}/nvidia/flashmla.py"
    diff = patch.read_text(encoding="utf-8").split(f"+++ b/{path}\n", 1)[1]
    diff = diff.split("\ndiff --git ", 1)[0]
    # Compare the resulting code, including context lines retained by the patch.
    source = " ".join(
        line[1:].strip() for line in diff.splitlines() if line.startswith((" ", "+"))
    )
    assert (
        "self._allow_sparse_direct_out = ( current_platform.is_musa() "
        "and self.padded_heads == 64 )"
    ) in source
    assert "allow_sparse_direct_out=self._allow_sparse_direct_out," in source


def test_mtp_sparse_prefill_fixes_are_bound_at_the_dsv4_owner() -> None:
    patch = _source(
        "vllm_musa/patches/series/00-foundation/vllm/v1/worker/gpu_worker.py.patch"
    )

    assert "extra_kv_cache_headroom_reserve_bytes" in patch
    assert "available_kv_cache_memory_bytes - sparse_prefill_reserve" in patch
    assert "current_platform.is_musa()" in patch

    runner = _source(
        "vllm_musa/patches/series/00-foundation/vllm/v1/worker/gpu/model_runner.py.patch"
    )
    assert "async_prefill_queue_fence_fn" not in runner
    assert "torch.musa.synchronize()" not in runner
    contract = _source("vllm_musa/optimization_contract/deepseek_v4.py")
    assert (
        "if execution.async_scheduling and not execution.v2_model_runner:" in contract
    )
    policy = _source("vllm_musa/optimization_contract/policy.py")
    assert "deepseek_v4_mtp_prefill_step_requires_sync" in policy
    assert "extra_kv_cache_headroom_reserve_bytes" in policy
    assert "scheduled_spec_decode_tokens" not in policy
    assert "scheduled_new_reqs" in policy
    assert '0 in getattr(cached_reqs, "num_output_tokens", ())' in policy


def test_fused_add_rmsnorm_argument_is_graph_static_and_env_override_wins() -> None:
    schema = _source("csrc/musa/torch_bindings.cpp")
    kernel = _source("csrc/musa/fused_add_rmsnorm.mu")

    assert "float eps, int block_x=0) -> ()" in schema
    assert "int requested_block" in kernel
    assert "env_forced_block > 0 ? env_forced_block : requested_block" in kernel


def test_deepseek_tp8_moe_tile_is_selected_by_exact_runtime_shape() -> None:
    source = _source("vllm_musa/model_executor/layers/fused_moe/fused_moe.py")

    assert "is_deepseek_v4_flash_tp8_shape" in source
    assert 'gemv_block = "16x8" if is_deepseek_v4_flash_tp8_shape else "auto"' in source
    assert 'os.environ.get("VLLM_MUSA_GEMV_MOE_BLOCK")' in source


def test_custom_all_reduce_uses_contract_identity_and_dynamic_capture_guard() -> None:
    source = _source(
        "vllm_musa/distributed/device_communicators/musa_jit_custom_all_reduce.py"
    )

    assert "DEEPSEEK_V4_CAR_GRAPH_INPUT_CAPTURE_GUARD" in source
    assert "deepseek_v4_mtp_car_graph_staging_plan" in source
    assert "plan.allows_descriptor(descriptor)" in source
    assert "_DSV4_MTP_MAX_CAPTURE_SIZE" not in source
    assert "self._pending_graph_inputs: list[torch.Tensor] = []" in source
    assert "self._graph_input_refs: list[torch.Tensor] = []" in source
    assert "contract.model.family is not ModelFamily.DEEPSEEK_V4" in source
    assert "contract.supports(" in source
    assert "cudagraph_capture_sizes" in source
    assert '"DeepseekV4" in str(arch)' not in source
    assert 'getattr(hf_config, "model_type", None)' not in source
