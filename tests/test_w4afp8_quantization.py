from __future__ import annotations

import ast
import logging
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "vllm_musa/model_executor/layers/quantization/w4afp8.py"


@pytest.fixture
def implementation():
    class BaseConfig:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)
            self.ignored_layers = kwargs.get("ignored_layers") or []
            self.packed_modules_mapping = kwargs.get("packed_modules_mapping", {})

        def get_quant_method(self, layer, prefix):
            return "dense_fp8", self.is_scale_e8m0

    parser_namespace = {"QuantizationConfig": BaseConfig}
    quantization_root = (
        ROOT / "third_party/vllm/vllm/model_executor/layers/quantization"
    )
    for filename, class_name, method_names in (
        ("base_config.py", "QuantizationConfig", {"get_from_keys", "get_from_keys_or"}),
        ("fp8.py", "Fp8Config", {"from_config"}),
    ):
        path = quantization_root / filename
        if not path.is_file():
            pytest.skip(f"requires pinned vLLM config source: {path}")
        tree = ast.parse(path.read_text())
        definition = next(
            node
            for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == class_name
        )
        tree.body = [
            node
            for node in definition.body
            if isinstance(node, ast.FunctionDef) and node.name in method_names
        ]
        exec(
            compile(tree, str(path), "exec", flags=__future_annotations_flag()),
            parser_namespace,
        )
        for method_name in method_names:
            setattr(BaseConfig, method_name, parser_namespace[method_name])

    class BaseMoE:
        def __init__(self, config):
            self.moe = config

    def set_attrs(parameter, attrs):
        for name, value in attrs.items():
            setattr(parameter, name, value)

    tree = ast.parse(SOURCE.read_text())
    kept_nodes = [
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef)
        or (
            isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name) and target.id.startswith("_DSV41_")
                for target in node.targets
            )
        )
    ]
    tree.body = kept_nodes
    namespace = dict(
        torch=torch,
        Parameter=torch.nn.Parameter,
        DeepseekV4FP8Config=BaseConfig,
        FusedMoEMethodBase=BaseMoE,
        RoutedExperts=torch.nn.Linear,
        FusedMoeWeightScaleSupported=SimpleNamespace(
            GROUP=SimpleNamespace(value="group")
        ),
        set_weight_attrs=set_attrs,
        is_layer_skipped=lambda prefix, ignored_layers, fused_mapping: (
            prefix in ignored_layers
        ),
        logger=SimpleNamespace(info_once=lambda *args: None),
    )
    exec(
        compile(tree, str(SOURCE), "exec", flags=__future_annotations_flag()), namespace
    )
    return namespace["MusaW4AFp8Config"], namespace["MusaW4AFp8MoEMethod"]


def __future_annotations_flag():
    import __future__

    return __future__.annotations.compiler_flag


def test_config_keeps_dense_scale_format_separate_from_int4_experts(implementation):
    config_type, _ = implementation
    config = config_type.from_config(
        dict(
            quant_method="w4afp8",
            activation_scheme="dynamic",
            moe_group_size=128,
            weight_block_size=[32, 32],
            scale_fmt="ue8m0",
        )
    )
    assert config.get_name() == "w4afp8"
    assert config.expert_dtype == "int4"
    assert config.is_scale_e8m0
    assert config.weight_block_size == [32, 32]
    assert config.get_quant_method(torch.nn.Identity(), "shared_expert") == (
        "dense_fp8",
        True,
    )


def test_routed_experts_use_w4afp8_method(implementation):
    config_type, method_type = implementation
    config = config_type()
    layer = torch.nn.Linear(128, 128)
    layer.moe_config = SimpleNamespace(swiglu_limit=10.0)

    method = config.get_quant_method(layer, "model.layers.0.mlp.experts")

    assert isinstance(method, method_type)
    assert method.quant_config is config
    assert method.moe is layer.moe_config


def test_ignored_experts_keep_parent_dispatch(implementation):
    config_type, _ = implementation
    prefix = "model.layers.0.mlp.experts"
    config = config_type(ignored_layers=[prefix])

    assert config.get_quant_method(torch.nn.Linear(128, 128), prefix) == (
        "dense_fp8",
        True,
    )


@pytest.mark.parametrize("scale_fmt,expected", [("ue8m0", True), ("float32", False)])
def test_dense_scale_format_does_not_change_routed_expert_dtype(
    implementation, scale_fmt, expected
):
    config_type, _ = implementation
    config = config_type.from_config(
        dict(
            quant_method="w4afp8",
            activation_scheme="dynamic",
            scale_fmt=scale_fmt,
        )
    )

    assert config.is_scale_e8m0 is expected
    assert config.expert_dtype == "int4"
    assert config.get_quant_method(torch.nn.Identity(), "shared_expert") == (
        "dense_fp8",
        expected,
    )


def test_config_preserves_required_parent_activation_scheme(implementation):
    config_type, _ = implementation
    with pytest.raises(ValueError, match="activation_scheme"):
        config_type.from_config(dict(quant_method="w4afp8", scale_fmt="ue8m0"))


@pytest.mark.parametrize(
    "overrides", [dict(moe_group_size=32), dict(activation_scheme="static")]
)
def test_unsupported_checkpoint_contract_is_rejected(implementation, overrides):
    config_type, _ = implementation
    with pytest.raises(ValueError):
        config_type.from_config(dict(quant_method="w4afp8", **overrides))


def test_tp8_unaligned_groups_fail_instead_of_silently_slicing_scales(implementation):
    config_type, method_type = implementation
    method = method_type(config_type(), SimpleNamespace())
    assert method.maybe_roundup_sizes(5120, 2304, torch.bfloat16, None) == (5120, 2304)
    with pytest.raises(ValueError, match="enable-expert-parallel"):
        method.maybe_roundup_sizes(5120, 288, torch.bfloat16, None)


def test_packed_weight_allocation_and_scale_conversion(implementation):
    config_type, method_type = implementation
    method = method_type(config_type(), SimpleNamespace())
    layer = torch.nn.Module()
    loader = object()
    method.create_weights(layer, 2, 256, 384, torch.bfloat16, weight_loader=loader)
    assert layer.w13_weight.shape == (2, 768, 128)
    assert layer.w2_weight.shape == (2, 256, 192)
    assert layer.w13_weight_scale_inv.shape == (2, 768, 2)
    assert layer.w2_weight_scale_inv.shape == (2, 256, 3)
    assert layer.w13_weight.dtype == torch.int8
    assert layer.w13_weight.weight_loader is loader
    assert layer.w2_weight_scale_inv.quant_method == "group"
    scales = torch.linspace(
        0.001, 0.013, layer.w13_weight_scale_inv.numel()
    ).reshape_as(layer.w13_weight_scale_inv)
    layer.w13_weight_scale_inv.data.copy_(scales)
    layer.w2_weight_scale_inv.data.fill_(0.007)
    method.process_weights_after_loading(layer)
    assert layer.w13_weight.dtype == torch.int8
    assert layer.w13_weight_scale_inv.dtype == torch.bfloat16
    torch.testing.assert_close(
        layer.w13_weight_scale_inv, scales.to(torch.bfloat16), rtol=0, atol=0
    )


@pytest.mark.parametrize(
    "invalid", [float("nan"), float("inf"), -0.1, 0.0, 1.0e-42, 3.4e38]
)
@pytest.mark.parametrize("scale_name", ["w13_weight_scale_inv", "w2_weight_scale_inv"])
def test_invalid_loaded_scales_fail_before_kernel_launch(
    implementation, invalid, scale_name
):
    config_type, method_type = implementation
    method = method_type(config_type(), SimpleNamespace())
    layer = torch.nn.Module()
    method.create_weights(layer, 1, 128, 128, torch.bfloat16, weight_loader=object())
    layer.w13_weight_scale_inv.data.fill_(0.01)
    layer.w2_weight_scale_inv.data.fill_(0.01)
    getattr(layer, scale_name).data.fill_(invalid)
    with pytest.raises(
        ValueError, match=f"Invalid W4AFP8 weight scale in {scale_name}"
    ):
        method.process_weights_after_loading(layer)


@pytest.mark.parametrize("tp_size,tp_rank", [(1, 0), (2, 0), (2, 1)])
def test_packed_weights_and_group128_scales_use_matching_loader_shards(
    implementation, tp_size, tp_rank
):
    path = (
        ROOT / "third_party/vllm/vllm/model_executor/layers/fused_moe/routed_experts.py"
    )
    if not path.exists():
        pytest.skip("requires the pinned patched vLLM source tree")
    tree = ast.parse(path.read_text())
    loader_class = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "RoutedExperts"
    )
    methods = {
        "_load_model_weight_or_group_weight_scale",
        "_load_w13",
        "_load_w2",
        "_tp_shard_indices",
        "_get_hidden_dim",
        "_narrow_expert_data_for_padding",
    }
    loader_class.bases = []
    loader_class.decorator_list = []
    loader_class.body = [
        node
        for node in loader_class.body
        if isinstance(node, ast.FunctionDef) and node.name in methods
    ]
    tree.body = [loader_class]
    namespace = {"torch": torch}
    exec(compile(tree, str(path), "exec", flags=__future_annotations_flag()), namespace)
    loader = namespace["RoutedExperts"]()
    loader.moe_config = SimpleNamespace(
        tp_shard_with_padding=False,
        is_act_and_mul=True,
        moe_parallel_config=SimpleNamespace(tp_size=tp_size),
    )
    config_type, method_type = implementation
    method = method_type(config_type(), SimpleNamespace())
    layer = torch.nn.Module()
    intermediate, hidden = 256, 128
    partition = intermediate // tp_size
    method.create_weights(layer, 1, hidden, partition, torch.bfloat16)
    for shard_id, parameter_name, shape, shard_dim, dtype in (
        ("w1", "w13_weight", (intermediate, hidden // 2), 0, torch.int8),
        ("w3", "w13_weight", (intermediate, hidden // 2), 0, torch.int8),
        ("w2", "w2_weight", (hidden, intermediate // 2), 1, torch.int8),
        ("w1", "w13_weight_scale_inv", (intermediate, hidden // 128), 0, torch.float32),
        ("w3", "w13_weight_scale_inv", (intermediate, hidden // 128), 0, torch.float32),
        ("w2", "w2_weight_scale_inv", (hidden, intermediate // 128), 1, torch.float32),
    ):
        checkpoint = torch.arange(shape[0] * shape[1]).reshape(shape).to(dtype)
        destination = getattr(layer, parameter_name).data[0]
        loader._load_model_weight_or_group_weight_scale(
            shard_dim,
            destination,
            shard_id,
            checkpoint,
            tp_rank,
            is_scale="scale" in parameter_name,
        )
        expected = checkpoint.chunk(tp_size, dim=shard_dim)[tp_rank]
        if shard_id in ("w1", "w3"):
            destination = destination.chunk(2, dim=0)[shard_id == "w3"]
        torch.testing.assert_close(destination, expected, rtol=0, atol=0)


def test_model_resolves_int4_despite_checkpoint_fp4_placeholder(implementation):
    path = ROOT / "third_party/vllm/vllm/models/deepseek_v41/nvidia/model.py"
    if not path.exists():
        pytest.skip("requires the pinned patched vLLM source tree")
    tree = ast.parse(path.read_text())
    tree.body = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_resolve_expert_dtype"
    ]
    if not tree.body:
        pytest.skip("requires the MUSA patch series applied to third_party/vllm")
    namespace = {}
    exec(compile(tree, str(path), "exec", flags=__future_annotations_flag()), namespace)
    config_type, _ = implementation
    resolved = namespace["_resolve_expert_dtype"](
        SimpleNamespace(expert_dtype="fp4"), config_type()
    )
    assert resolved == "int4"


@pytest.fixture
def kernel_entrypoint():
    path = ROOT / "vllm_musa/kernels/packed_fp8_moe.py"
    tree = ast.parse(path.read_text())
    helpers = {
        "packed_fp8_moe",
        "w4afp8_moe",
        "mxfp4_moe",
        "_scratch_specs",
        "_masked_workspace",
        "_scratch_views",
        "_workspace_manager",
        "_is_compiling",
    }
    constants = {
        "_ATOMIC_FREE_ROUTE_THRESHOLD",
        "_ROUTE_SCAN_MAX_EXPERTS",
        "_ROUTE_SCAN_BLOCK",
    }
    tree.body = [
        node
        for node in tree.body
        if (isinstance(node, ast.FunctionDef) and node.name in helpers)
        or (
            isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name) and target.id in constants
                for target in node.targets
            )
        )
    ]
    from math import prod

    from vllm_musa.kernels.packed_fp8_policy import (
        _masked_capacity,
        _max_masked_routes,
        _ragged_alignment,
        _use_group128,
    )

    namespace = {
        "torch": torch,
        "prod": prod,
        "logger": SimpleNamespace(
            info=logging.getLogger("vllm_musa.kernels.packed_fp8_moe").info,
            info_once=logging.getLogger("vllm_musa.kernels.packed_fp8_moe").info,
        ),
        "_masked_capacity": _masked_capacity,
        "_max_masked_routes": _max_masked_routes,
        "_ragged_alignment": _ragged_alignment,
        "_use_group128": _use_group128,
        "is_workspace_manager_initialized": lambda: False,
        "is_current_stream_capturing": lambda: False,
    }
    exec(compile(tree, str(path), "exec", flags=__future_annotations_flag()), namespace)
    return namespace["w4afp8_moe"]


def test_empty_kernel_input_does_not_require_mate_or_launch(kernel_entrypoint):
    output = kernel_entrypoint(
        torch.empty(0, 128, dtype=torch.bfloat16),
        torch.empty(1, 256, 64, dtype=torch.int8),
        torch.empty(1, 128, 64, dtype=torch.int8),
        torch.ones(1, 256, 1, dtype=torch.bfloat16),
        torch.ones(1, 128, 1, dtype=torch.bfloat16),
        torch.empty(0, 1),
        torch.empty(0, 1, dtype=torch.int32),
    )
    assert output.shape == (0, 128)
    assert output.dtype == torch.bfloat16


@pytest.fixture
def stubbed_kernel_entrypoint(kernel_entrypoint, monkeypatch):
    launches = []

    class RecordingKernel:
        def __init__(self, name):
            self.name = name

        def __getitem__(self, grid):
            def _launch(*args, **kwargs):
                launches.append((self.name, grid, args, kwargs))

            return _launch

    gemm = ModuleType("mate.gemm")
    calls = []
    gemm.GemmMixedDType = SimpleNamespace(S4FP8=object(), FP4FP8=object())
    gemm.masked_moe_gemm_mixed_dtype = lambda *args, **kwargs: calls.append(
        (args, kwargs)
    )
    gemm.ragged_moe_gemm_mixed_dtype = lambda *args, **kwargs: calls.append(
        (args, kwargs)
    )
    mate = ModuleType("mate")
    mate.gemm = gemm
    monkeypatch.setitem(sys.modules, "mate", mate)
    monkeypatch.setitem(sys.modules, "mate.gemm", gemm)
    monkeypatch.setitem(
        kernel_entrypoint.__globals__,
        "triton",
        SimpleNamespace(
            cdiv=lambda numerator, denominator: (
                (numerator + denominator - 1) // denominator
            ),
            next_power_of_2=lambda value: 1 << (value - 1).bit_length(),
        ),
    )
    for name in (
        "_initialize_ragged_indices",
        "_assign_expert_rows",
        "_route_local_ranks",
        "_route_chunk_prefix",
        "_route_expert_offsets",
        "_route_finalize_slots",
        "_quantize_tokens_group128",
        "_quantize_and_scatter_small",
        "_quantize_tokens_per_row",
        "_scatter_quantized_rows",
        "_swiglu_quantized_rows",
        "_combine_expert_rows",
    ):
        monkeypatch.setitem(kernel_entrypoint.__globals__, name, RecordingKernel(name))
    kernel_entrypoint.launches = launches
    return kernel_entrypoint, calls


def test_output_allocation_is_contiguous_for_transposed_input(
    stubbed_kernel_entrypoint,
):
    kernel_entrypoint, _ = stubbed_kernel_entrypoint
    states = torch.empty(128, 2, dtype=torch.bfloat16).T
    assert not states.is_contiguous()

    output = kernel_entrypoint(
        states,
        torch.empty(1, 256, 64, dtype=torch.int8),
        torch.empty(1, 128, 64, dtype=torch.int8),
        torch.ones(1, 256, 1, dtype=torch.bfloat16),
        torch.ones(1, 128, 1, dtype=torch.bfloat16),
        torch.ones(2, 1),
        torch.zeros(2, 1, dtype=torch.int32),
    )

    assert output.is_contiguous()
    assert output.shape == states.shape
    assert output.dtype == states.dtype


@pytest.mark.parametrize(
    "experts,tokens,topk,backend,capacity",
    [
        (1, 1, 1, "mutlass", 4),
        (1, 1, 6, "mutlass", 8),
        (1, 16, 2, "mutlass", 32),
        (1, 33, 1, "mutlass", 64),
        (1, 17, 2, "mutlass", 64),
        (1, 64, 2, "mutlass", 128),
        (5, 160, 1, "mutlass", 160),
        (5, 161, 1, "mubin", None),
        (96, 192, 1, "mutlass", 192),
        (96, 384, 1, "mutlass", 384),
        (96, 385, 1, "mubin", None),
        (48, 15, 6, "mutlass", 96),
        (48, 40, 6, "mutlass", 256),
        (48, 64, 6, "mutlass", 384),
        (48, 65, 6, "mutlass", 416),
        (48, 128, 6, "mutlass", 768),
        (48, 129, 6, "mubin", None),
        (1, 65, 2, "mubin", None),
        (4, 65, 2, "mubin", None),
    ],
)
def test_small_masked_capacity_and_backend_preserve_large_paths(
    stubbed_kernel_entrypoint, experts, tokens, topk, backend, capacity
):
    kernel_entrypoint, calls = stubbed_kernel_entrypoint
    hidden, intermediate = 256, 384
    kernel_entrypoint(
        torch.empty(tokens, hidden, dtype=torch.bfloat16),
        torch.empty(experts, 2 * intermediate, hidden // 2, dtype=torch.int8),
        torch.empty(experts, hidden, intermediate // 2, dtype=torch.int8),
        torch.ones(experts, 2 * intermediate, hidden // 128, dtype=torch.bfloat16),
        torch.ones(experts, hidden, intermediate // 128, dtype=torch.bfloat16),
        torch.full((tokens, topk), 1.0 / topk),
        torch.zeros(tokens, topk, dtype=torch.int32),
    )

    routes = tokens * topk
    expected_per_expert = (routes + experts - 1) // experts
    assert len(calls) == 2
    expected_dims = (hidden, intermediate)
    for (arguments, options), dim in zip(calls, expected_dims):
        assert options["backend"] == backend
        if capacity is None:
            assert arguments[0][0].ndim == 2
            assert options["alignment_m"] == 128
            assert options["a_quant_recipe"] == (1, -1)
        else:
            scale_a = arguments[0][1]
            assert arguments[0][0].shape[:2] == (experts, capacity)
            assert options["expect_tokens"] == expected_per_expert
            if dim <= 256:
                assert options["a_quant_recipe"] == (1, 128)
                assert scale_a.shape == (experts, capacity, dim // 128)
                assert scale_a.stride(1) == 1
            else:
                assert options["a_quant_recipe"] == (1, -1)
                assert scale_a.shape == (experts, capacity, 1)
                assert scale_a.stride(-1) == 1
            assert (capacity * 4) % 16 == 0


@pytest.mark.parametrize("verify_group128", [False, True], ids=["default", "group128"])
def test_model_dimensions_masked_gemm_scales(
    stubbed_kernel_entrypoint, monkeypatch, verify_group128
):
    kernel_entrypoint, calls = stubbed_kernel_entrypoint
    if verify_group128:
        # Exercise the candidate recipe without changing the serving policy.
        monkeypatch.setitem(
            kernel_entrypoint.__globals__, "_use_group128", lambda cap, k: cap > 0
        )
    experts, tokens, topk, hidden, intermediate = 48, 5, 6, 5120, 2304
    kernel_entrypoint(
        torch.empty(tokens, hidden, dtype=torch.bfloat16),
        torch.empty(experts, 2 * intermediate, hidden // 2, dtype=torch.int8),
        torch.empty(experts, hidden, intermediate // 2, dtype=torch.int8),
        torch.ones(experts, 2 * intermediate, hidden // 128, dtype=torch.bfloat16),
        torch.ones(experts, hidden, intermediate // 128, dtype=torch.bfloat16),
        torch.full((tokens, topk), 1.0 / topk),
        torch.zeros(tokens, topk, dtype=torch.int32),
    )

    assert len(calls) == 2
    for (arguments, options), k in zip(calls, (hidden, intermediate), strict=True):
        assert options["backend"] == "mutlass"
        assert options["a_quant_recipe"] == (1, 128 if verify_group128 else -1)
        scales = arguments[0][1]
        assert scales.shape == (experts, 32, k // 128 if verify_group128 else 1)
        if verify_group128:
            assert scales.stride() == (32 * (k // 128), 1, 32)


def test_glue_kernels_quantize_per_token_and_launch_active_routes_only(
    stubbed_kernel_entrypoint, monkeypatch
):
    kernel_entrypoint, _ = stubbed_kernel_entrypoint
    zeros_shapes = []
    real_zeros = torch.zeros

    def tracked_zeros(*args, **kwargs):
        result = real_zeros(*args, **kwargs)
        zeros_shapes.append(tuple(result.shape))
        return result

    monkeypatch.setattr(torch, "zeros", tracked_zeros)
    tokens, topk, experts, hidden, intermediate = 5, 6, 48, 5120, 2304
    routes = tokens * topk
    kernel_entrypoint(
        torch.empty(tokens, hidden, dtype=torch.bfloat16),
        torch.empty(experts, 2 * intermediate, hidden // 2, dtype=torch.int8),
        torch.empty(experts, hidden, intermediate // 2, dtype=torch.int8),
        torch.ones(experts, 2 * intermediate, hidden // 128, dtype=torch.bfloat16),
        torch.ones(experts, hidden, intermediate // 128, dtype=torch.bfloat16),
        torch.full((tokens, topk), 1.0 / topk),
        torch.zeros(tokens, topk, dtype=torch.int32),
    )

    launch_grids = {name: grid for name, grid, _, _ in kernel_entrypoint.launches}
    assert launch_grids["_quantize_and_scatter_small"] == (routes,)
    assert "_scatter_quantized_rows" not in launch_grids
    assert launch_grids["_swiglu_quantized_rows"] == (routes,)
    assert "_initialize_ragged_indices" not in launch_grids
    assert zeros_shapes == [(tokens, topk), (experts,)]


@pytest.mark.parametrize("experts", [48, 96])
def test_ragged_atomic_free_routing_and_m256_prefill_alignment(
    stubbed_kernel_entrypoint, monkeypatch, caplog, experts
):
    kernel_entrypoint, calls = stubbed_kernel_entrypoint
    zeros_shapes = []
    real_zeros = torch.zeros

    def tracked_zeros(*args, **kwargs):
        result = real_zeros(*args, **kwargs)
        zeros_shapes.append(tuple(result.shape))
        return result

    monkeypatch.setattr(torch, "zeros", tracked_zeros)
    tokens, topk, hidden, intermediate = 1024, 6, 5120, 2304
    routes = tokens * topk
    chunks = (routes + 255) // 256
    topk_ids = real_zeros(tokens, topk, dtype=torch.int32)
    caplog.set_level(logging.INFO, logger="vllm_musa.kernels.packed_fp8_moe")
    kernel_entrypoint(
        torch.empty(tokens, hidden, dtype=torch.bfloat16),
        torch.empty(experts, 2 * intermediate, hidden // 2, dtype=torch.int8),
        torch.empty(experts, hidden, intermediate // 2, dtype=torch.int8),
        torch.ones(experts, 2 * intermediate, hidden // 128, dtype=torch.bfloat16),
        torch.ones(experts, hidden, intermediate // 128, dtype=torch.bfloat16),
        torch.full((tokens, topk), 1.0 / topk),
        topk_ids,
    )

    launch_grids = {name: grid for name, grid, _, _ in kernel_entrypoint.launches}
    if experts <= 64:
        assert "_assign_expert_rows" not in launch_grids
        assert launch_grids["_route_local_ranks"] == (experts, chunks)
        assert launch_grids["_route_chunk_prefix"] == (experts,)
        assert launch_grids["_route_expert_offsets"] == (1,)
        assert launch_grids["_route_finalize_slots"] == (chunks,)
        # Atomic-free routing eliminates torch.zeros(experts) and offsets fills.
        assert zeros_shapes == []
    else:
        assert "_assign_expert_rows" in launch_grids
    assert launch_grids["_initialize_ragged_indices"] == (
        (((routes + experts * 255 + 255) // 256) * 256) // 256,
    )
    assert len(calls) == 2
    for arguments, options in calls:
        assert options["backend"] == "mubin"
        assert options["alignment_m"] == 256
        assert arguments[0][0].shape[0] % 256 == 0
    assert any(
        "Using M256 ragged W4AFP8 MUBIN tiles" in r.message for r in caplog.records
    )


def test_ragged_glue_eliminates_ones_and_zero_fills(
    stubbed_kernel_entrypoint, monkeypatch
):
    kernel_entrypoint, _ = stubbed_kernel_entrypoint
    zeros_shapes = []
    ones_shapes = []
    real_zeros = torch.zeros
    real_ones = torch.ones

    def tracked_zeros(*args, **kwargs):
        result = real_zeros(*args, **kwargs)
        zeros_shapes.append(tuple(result.shape))
        return result

    def tracked_ones(*args, **kwargs):
        result = real_ones(*args, **kwargs)
        ones_shapes.append(tuple(result.shape))
        return result

    monkeypatch.setattr(torch, "zeros", tracked_zeros)
    monkeypatch.setattr(torch, "ones", tracked_ones)
    tokens, topk, experts, hidden, intermediate = 200, 6, 48, 512, 256
    gateup_scale = real_ones(
        experts, 2 * intermediate, hidden // 128, dtype=torch.bfloat16
    )
    down_scale = real_ones(experts, hidden, intermediate // 128, dtype=torch.bfloat16)
    topk_ids = real_zeros(tokens, topk, dtype=torch.int32)
    kernel_entrypoint(
        torch.empty(tokens, hidden, dtype=torch.bfloat16),
        torch.empty(experts, 2 * intermediate, hidden // 2, dtype=torch.int8),
        torch.empty(experts, hidden, intermediate // 2, dtype=torch.int8),
        gateup_scale,
        down_scale,
        torch.full((tokens, topk), 1.0 / topk),
        topk_ids,
    )

    launch_grids = {name: grid for name, grid, _, _ in kernel_entrypoint.launches}
    assert "_initialize_ragged_indices" in launch_grids
    assert launch_grids["_quantize_tokens_per_row"] == (tokens,)
    assert launch_grids["_scatter_quantized_rows"] == (tokens * topk,)
    assert launch_grids["_swiglu_quantized_rows"] == (tokens * topk,)
    assert ones_shapes == []
    assert zeros_shapes == [(experts,), (experts + 1,)]


@pytest.mark.parametrize(
    "experts,routes", [(256, 129), (512, 130), (2, 129), (48, 769)]
)
def test_ragged_capacity_bounds_only_potentially_active_experts(
    stubbed_kernel_entrypoint, experts, routes
):
    kernel_entrypoint, calls = stubbed_kernel_entrypoint
    kernel_entrypoint(
        torch.empty(routes, 128, dtype=torch.bfloat16),
        torch.empty(experts, 256, 64, dtype=torch.int8),
        torch.empty(experts, 128, 64, dtype=torch.int8),
        torch.ones(experts, 256, 1, dtype=torch.bfloat16),
        torch.ones(experts, 128, 1, dtype=torch.bfloat16),
        torch.ones(routes, 1),
        torch.zeros(routes, 1, dtype=torch.int32),
    )

    active_experts = min(experts, routes)
    expected_rows = ((routes + active_experts * 127 + 127) // 128) * 128
    counts = [routes - active_experts + 1] + [1] * (active_experts - 1)
    for distribution in (counts, [routes], [0] * experts):
        needed_rows = sum(((count + 127) // 128) * 128 for count in distribution)
        assert needed_rows <= expected_rows

    assert len(calls) == 2
    for arguments, options in calls:
        assert options["backend"] == "mubin"
        assert options["alignment_m"] == 128
        assert arguments[0][0].shape[0] == expected_rows
        assert arguments[0][1].shape == (expected_rows, 1)
        assert arguments[2].shape == (expected_rows,)
        assert arguments[3].shape[0] == expected_rows


@pytest.mark.parametrize(
    "kernel_name,index_name",
    [
        ("_quantize_tokens_group128", "token"),
        ("_quantize_and_scatter_small", "route"),
        ("_quantize_and_scatter_small", "token"),
        ("_quantize_and_scatter_small", "destination"),
        ("_quantize_tokens_per_row", "token"),
        ("_scatter_quantized_rows", "route"),
        ("_scatter_quantized_rows", "token"),
        ("_scatter_quantized_rows", "destination"),
        ("_swiglu_quantized_rows", "route"),
        ("_swiglu_quantized_rows", "row"),
        ("_combine_expert_rows", "token"),
        ("_combine_expert_rows", "source"),
    ],
)
def test_large_row_pointer_offsets_promote_indices_before_multiplication(
    kernel_name, index_name
):
    tree = ast.parse((ROOT / "vllm_musa/kernels/packed_fp8_moe.py").read_text())
    kernel = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == kernel_name
    )
    casts = [
        node
        for node in ast.walk(kernel)
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == index_name
            for target in node.targets
        )
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Attribute)
        and node.value.func.attr == "to"
        and any(
            isinstance(argument, ast.Attribute)
            and isinstance(argument.value, ast.Name)
            and argument.value.id == "tl"
            and argument.attr == "int64"
            for argument in node.value.args
        )
    ]
    assert casts, f"{kernel_name}.{index_name} must use 64-bit pointer arithmetic"


def test_kernel_forward_gates_host_scalar_reads_and_avoids_weight_dequantization():
    source = (ROOT / "vllm_musa/kernels/packed_fp8_moe.py").read_text()
    tree = ast.parse(source)
    names = [node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)]
    assert "cpu" not in names
    assert "tolist" not in names
    assert names.count("item") == 1
    scalar_casts = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in {"int", "float", "bool"}
        and node.args
        and isinstance(node.args[0], ast.Subscript)
    ]
    assert not scalar_casts

    # Verify _initialize_ragged_indices takes total_rows dynamically (not constexpr)
    # so varying EP active-row counts do not trigger Triton recompilation.
    init_kernel = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "_initialize_ragged_indices"
    )
    total_rows_arg = next(
        arg for arg in init_kernel.args.args if arg.arg == "total_rows"
    )
    assert total_rows_arg.annotation is None
    assert "ragged_moe_gemm_mixed_dtype" in names
    assert "masked_moe_gemm_mixed_dtype" in names
    assert "GemmMixedDType" in names


def test_ep_ragged_moe_trims_eager_rows_and_skips_host_sync_under_capture(
    stubbed_kernel_entrypoint, monkeypatch
):
    run, calls = stubbed_kernel_entrypoint
    experts, tokens, topk, hidden, intermediate = 4, 257, 2, 256, 256
    expert_map = torch.tensor([0, -1, 1, -1, 2, -1, 3, -1], dtype=torch.int32)
    weights = (
        torch.empty(experts, 2 * intermediate, hidden // 2, dtype=torch.int8),
        torch.empty(experts, hidden, intermediate // 2, dtype=torch.int8),
        torch.ones(experts, 2 * intermediate, hidden // 128, dtype=torch.bfloat16),
        torch.ones(experts, hidden, intermediate // 128, dtype=torch.bfloat16),
    )
    full_rows = (((tokens * topk + experts * 127) + 127) // 128) * 128

    class FakeAssignKernel:
        def __getitem__(self, grid):
            def _launch(*args, **kwargs):
                run.launches.append(("_assign_expert_rows", grid, args, kwargs))
                counts_out = args[2]
                counts_out.zero_()
                counts_out[0] = 150

            return _launch

    monkeypatch.setitem(run.__globals__, "_assign_expert_rows", FakeAssignKernel())

    # 1. Eager EP forward trims active rows after launching _quantize_tokens_per_row.
    calls.clear()
    run.launches.clear()
    monkeypatch.setitem(run.__globals__, "is_current_stream_capturing", lambda: False)
    monkeypatch.setitem(run.__globals__, "_is_compiling", lambda: False)
    run(
        torch.empty(tokens, hidden, dtype=torch.bfloat16),
        *weights,
        torch.full((tokens, topk), 0.5),
        torch.zeros(tokens, topk, dtype=torch.int32),
        expert_map,
    )
    launch_order = [name for name, _, _, _ in run.launches]
    assert launch_order.index("_quantize_tokens_per_row") < launch_order.index(
        "_initialize_ragged_indices"
    )
    assert len(calls) == 2
    for arguments, _ in calls:
        assert arguments[0][0].shape[0] == 256
        assert arguments[0][1].shape == (256, 1)
        assert arguments[2].shape == (256,)
        assert arguments[3].shape[0] == 256

    # 2. Stream capture and torch.compile keep the static full_rows bound with
    # zero host synchronization (even if all routes map to remote experts).
    for capturing, compiling in ((True, False), (False, True)):
        calls.clear()
        run.launches.clear()
        monkeypatch.setitem(
            run.__globals__, "is_current_stream_capturing", lambda c=capturing: c
        )
        monkeypatch.setitem(run.__globals__, "_is_compiling", lambda c=compiling: c)
        run(
            torch.empty(tokens, hidden, dtype=torch.bfloat16),
            *weights,
            torch.full((tokens, topk), 0.5),
            torch.zeros(tokens, topk, dtype=torch.int32),
            expert_map,
        )
        assert len(calls) == 2
        for arguments, _ in calls:
            assert arguments[0][0].shape[0] == full_rows
            assert arguments[0][1].shape == (full_rows, 1)
            assert arguments[2].shape == (full_rows,)
            assert arguments[3].shape[0] == full_rows


def test_ragged_profile_reserves_masked_workspace_before_lock(
    stubbed_kernel_entrypoint, monkeypatch, caplog
):
    run, calls = stubbed_kernel_entrypoint
    resources = {}
    locked = False

    def get_persistent_resource(key, factory):
        if key not in resources:
            assert not locked, "late workspace allocation"
            resources[key] = factory()
        return resources[key]

    manager = SimpleNamespace(
        get_persistent_resource=get_persistent_resource,
        get_simultaneous=lambda *specs: [
            torch.empty(shape, dtype=dtype) for shape, dtype in specs
        ],
    )
    monkeypatch.setitem(run.__globals__, "_workspace_manager", lambda: manager)
    experts, hidden, intermediate, topk = 4, 384, 256, 6
    weights = (
        torch.empty(experts, 2 * intermediate, hidden // 2, dtype=torch.int8),
        torch.empty(experts, hidden, intermediate // 2, dtype=torch.int8),
        torch.ones(experts, 2 * intermediate, hidden // 128, dtype=torch.bfloat16),
        torch.ones(experts, hidden, intermediate // 128, dtype=torch.bfloat16),
    )

    def execute(tokens):
        run(
            torch.empty(tokens, hidden, dtype=torch.bfloat16),
            *weights,
            torch.ones(tokens, topk),
            torch.zeros(tokens, topk, dtype=torch.int32),
        )

    caplog.set_level(logging.INFO, logger="vllm_musa.kernels.packed_fp8_moe")
    execute(257)
    assert calls[-1][1]["backend"] == "mubin"
    assert len(resources) == 1
    locked = True
    ptrs = []
    for tokens in (1, 15, 21, 1):
        execute(tokens)
        assert calls[-1][1]["backend"] == "mutlass"
        gateup_x, gateup_scale = calls[-2][0][0]
        ptrs.append(gateup_x.data_ptr())
        assert torch.all(gateup_scale == 1)
    assert len(set(ptrs)) == 1
    views = next(iter(resources.values()))
    nbytes = views[0].untyped_storage().nbytes()
    records = [
        r for r in caplog.records if r.name == "vllm_musa.kernels.packed_fp8_moe"
    ]
    assert len(records) == 1
    assert records[0].args == (
        nbytes,
        nbytes / (1 << 20),
        "W4AFP8",
        torch.device("cpu"),
        4,
        128,
        512,
    )


def test_masked_workspace_handles_large_topk_exceeding_128(
    stubbed_kernel_entrypoint, monkeypatch
):
    run, calls = stubbed_kernel_entrypoint
    resources = {}
    manager = SimpleNamespace(
        get_persistent_resource=lambda key, factory: resources.setdefault(
            key, factory()
        ),
        get_simultaneous=lambda *specs: [
            torch.empty(shape, dtype=dtype) for shape, dtype in specs
        ],
    )
    monkeypatch.setitem(run.__globals__, "_workspace_manager", lambda: manager)
    experts, hidden, intermediate, topk = 2, 256, 256, 128
    run(
        torch.empty(1, hidden, dtype=torch.bfloat16),
        torch.empty(experts, 2 * intermediate, hidden // 2, dtype=torch.int8),
        torch.empty(experts, hidden, intermediate // 2, dtype=torch.int8),
        torch.ones(experts, 2 * intermediate, hidden // 128, dtype=torch.bfloat16),
        torch.ones(experts, hidden, intermediate // 128, dtype=torch.bfloat16),
        torch.ones(1, topk),
        torch.zeros(1, topk, dtype=torch.int32),
    )
    assert calls[-1][1]["backend"] == "mutlass"
    assert calls[-1][0][0][0].shape == (experts, 128, intermediate)


def test_large_ragged_prefill_uses_atomic_free_routing_and_policy_owned_m256(
    implementation,
    stubbed_kernel_entrypoint,
    monkeypatch,
):
    config_type, method_type = implementation
    run, calls = stubbed_kernel_entrypoint
    experts, tokens, topk, hidden, intermediate = 48, 1024, 6, 5120, 2304
    routes = tokens * topk

    # Non-DSV4.1 shapes stay at M128 for S4FP8 without explicit ragged_alignment.
    run(
        torch.empty(tokens, hidden, dtype=torch.bfloat16),
        torch.empty(experts, 2 * 2048, hidden // 2, dtype=torch.int8),
        torch.empty(experts, hidden, 2048 // 2, dtype=torch.int8),
        torch.ones(experts, 2 * 2048, hidden // 128, dtype=torch.bfloat16),
        torch.ones(experts, hidden, 2048 // 128, dtype=torch.bfloat16),
        torch.full((tokens, topk), 1.0 / topk),
        torch.zeros(tokens, topk, dtype=torch.int32),
    )
    chunks = (routes + 255) // 256
    launch_grids = {name: grid for name, grid, _, _ in run.launches}
    assert launch_grids["_route_local_ranks"] == (experts, chunks)
    assert launch_grids["_route_chunk_prefix"] == (experts,)
    assert launch_grids["_route_expert_offsets"] == (1,)
    assert launch_grids["_route_finalize_slots"] == (chunks,)
    assert "_assign_expert_rows" not in launch_grids
    assert [options["alignment_m"] for _, options in calls] == [128, 128]

    # MusaW4AFp8MoEMethod delegates ragged_alignment=None so packed_fp8_policy
    # owns the M256 schedule from 1,024 tokens upward across DSV4.1 EP widths.
    received_kwargs: list[dict] = []

    def spy_w4afp8_moe(*args, **kwargs):
        received_kwargs.append(dict(kwargs))
        return run(*args, **kwargs)

    for ep_experts in (48, 96):
        calls.clear()
        received_kwargs.clear()
        fake_module = ModuleType("vllm_musa.kernels.packed_fp8_moe")
        fake_module.w4afp8_moe = spy_w4afp8_moe
        monkeypatch.setitem(
            sys.modules, "vllm_musa.kernels.packed_fp8_moe", fake_module
        )
        method = method_type(config_type(), SimpleNamespace(swiglu_limit=10.0))
        layer = SimpleNamespace(
            apply_router_weight_on_input=False,
            w13_weight=torch.empty(
                ep_experts, 2 * intermediate, hidden // 2, dtype=torch.int8
            ),
            w2_weight=torch.empty(
                ep_experts, hidden, intermediate // 2, dtype=torch.int8
            ),
            w13_weight_scale_inv=torch.ones(
                ep_experts, 2 * intermediate, hidden // 128, dtype=torch.bfloat16
            ),
            w2_weight_scale_inv=torch.ones(
                ep_experts, hidden, intermediate // 128, dtype=torch.bfloat16
            ),
            expert_map=None,
        )
        method.apply(
            layer,
            torch.empty(tokens, hidden, dtype=torch.bfloat16),
            torch.full((tokens, topk), 1.0 / topk),
            torch.zeros(tokens, topk, dtype=torch.int32),
        )
        assert received_kwargs[-1].get("ragged_alignment") is None
        assert [options["alignment_m"] for _, options in calls] == [256, 256]

    calls.clear()
    received_kwargs.clear()
    method.apply(
        layer,
        torch.empty(1023, hidden, dtype=torch.bfloat16),
        torch.full((1023, topk), 1.0 / topk),
        torch.zeros(1023, topk, dtype=torch.int32),
    )
    assert received_kwargs[-1].get("ragged_alignment") is None
    assert [options["alignment_m"] for _, options in calls] == [128, 128]


def test_mxfp4_validation_errors_name_active_variant(kernel_entrypoint):
    mxfp4_run = kernel_entrypoint.__globals__["mxfp4_moe"]
    with pytest.raises(ValueError, match=r"^MXFP4 expects hidden states"):
        mxfp4_run(
            torch.empty(2, 4, 32, dtype=torch.bfloat16),
            torch.empty(2, 64, 16, dtype=torch.int8),
            torch.empty(2, 32, 16, dtype=torch.int8),
            torch.ones(2, 64, 1, dtype=torch.uint8),
            torch.ones(2, 64, dtype=torch.float32),
            torch.ones(2, 32, 1, dtype=torch.uint8),
            torch.ones(2, 32, dtype=torch.float32),
            torch.ones(2, 1),
            torch.zeros(2, 1, dtype=torch.int32),
        )
    with pytest.raises(ValueError, match=r"^MUSA MXFP4 currently requires BF16"):
        mxfp4_run(
            torch.empty(2, 32, dtype=torch.float16),
            torch.empty(2, 64, 16, dtype=torch.int8),
            torch.empty(2, 32, 16, dtype=torch.int8),
            torch.ones(2, 64, 1, dtype=torch.uint8),
            torch.ones(2, 64, dtype=torch.float32),
            torch.ones(2, 32, 1, dtype=torch.uint8),
            torch.ones(2, 32, dtype=torch.float32),
            torch.ones(2, 1),
            torch.zeros(2, 1, dtype=torch.int32),
        )
