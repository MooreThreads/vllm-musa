import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
SERIES = ROOT / "vllm_musa" / "patches" / "series"
MODEL = (
    ROOT
    / "third_party"
    / "vllm"
    / "vllm"
    / "models"
    / "deepseek_v4"
    / "nvidia"
    / "model.py"
)
DSPARK = (
    ROOT
    / "third_party"
    / "vllm"
    / "vllm"
    / "models"
    / "deepseek_v4"
    / "nvidia"
    / "dspark.py"
)


def _patch(rel_path: str) -> str:
    return (SERIES / rel_path).read_text()


def test_dspark_context_kv_uses_musa_custom_op() -> None:
    patch = (
        _patch("02-models/vllm/models/deepseek_v41/attention.py.patch")
        + "\n"
        + _patch("02-models/vllm/models/deepseek_v41/nvidia/dspark.py.patch")
    )
    assert "from vllm.platforms import current_platform" in patch
    assert "if cache_dtype == torch.uint8 and current_platform.is_musa():" in patch
    assert "_musa_custom_ops.deepseek_v4_qnorm_rope_kv_insert(" in patch
    assert "+        torch.ops._C.fused_deepseek_v4_qnorm_rope_kv_rope" not in patch


def test_dspark_rejection_sampler_preserves_optional_feature_flags() -> None:
    patch = _patch(
        "01-components/vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py.patch"
    )
    assert "synthetic_mode = synthetic_conditional_rates is not None" in patch
    assert 'target_logits.device.type == "musa"' in patch
    assert "draft_logits = target_logits.new_empty((1, 1, 1))" in patch
    assert "SYNTHETIC_MODE=synthetic_mode" in patch


def test_mega_and_v41_use_the_v4_expert_dtype_resolver() -> None:
    model = _patch("02-models/vllm/models/deepseek_v4/nvidia/model.py.patch")
    model_v41 = _patch("02-models/vllm/models/deepseek_v41/nvidia/model.py.patch")
    assert "_resolve_expert_dtype(config, quant_config)" in model
    assert 'self.use_native_mega_moe and resolved_expert_dtype != "fp4"' in model
    assert "def _resolve_expert_dtype" not in model_v41
    assert "+    _resolve_expert_dtype," in model_v41
    assert "_resolve_expert_dtype(config, vllm_config.quant_config)" in model_v41
    assert "+            mega_gate_result = bf16_mega_gate(" in model
    assert "+            if mega_gate_result is None:" in model
    assert "+            topk_weights, topk_ids = bf16_mega_gate(" not in model
    assert "+            if current_platform.is_musa():" in model
    assert "+    if current_platform.is_musa():\n+        return True" in model


@pytest.mark.parametrize(
    ("configured", "quantized", "method", "expected"),
    [
        (None, None, None, "fp4"),
        (None, "fp8", "fp8", "fp8"),
        ("fp4", "fp8", "fp8", "fp8"),
        ("fp8", "fp4", "fp8", "fp8"),
        ("fp4", "fp4", "fp8", "fp4"),
        ("fp4", "int4", "w4afp8", "int4"),
    ],
)
def test_expert_dtype_resolution(configured, quantized, method, expected) -> None:
    tree = ast.parse(MODEL.read_text())
    tree.body = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_resolve_expert_dtype"
    ]
    namespace = {}
    exec(compile(tree, str(MODEL), "exec"), namespace)
    config = SimpleNamespace(expert_dtype=configured)
    quant_config = (
        SimpleNamespace(expert_dtype=quantized, get_name=lambda: method)
        if method is not None
        else None
    )
    assert namespace["_resolve_expert_dtype"](config, quant_config) == expected


def test_final_model_and_dspark_loaders_resolve_expert_dtype_independently() -> None:
    model = MODEL.read_text()
    dspark = DSPARK.read_text()

    model_start = model.index(
        "    def __init__(", model.index("class DeepseekV4ForCausalLM")
    )
    model_end = model.index("    def ", model_start + 1)
    model_init = model[model_start:model_end]
    assert "_resolve_expert_dtype(config, vllm_config.quant_config)" in model_init
    assert (
        "self.hf_to_vllm_mapper = _make_deepseek_v4_weights_mapper(expert_dtype)"
        in model_init
    )

    dspark_start = dspark.index("class DSparkDeepseekV4ForCausalLM")
    dspark_end = len(dspark)
    dspark_class = dspark[dspark_start:dspark_end]
    assert "_resolve_expert_dtype(self.config, self.quant_config)" in dspark_class
    assert (
        '".weight_scale" if expert_dtype == "fp4" else ".weight_scale_inv"'
        in dspark_class
    )
