# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import operator
from types import SimpleNamespace

import pytest
import torch
import torchada
from torch import fx
from vllm.model_executor.layers.attention import attention  # noqa: F401

import vllm_musa.jit_kernel.csrc.rope  # noqa: F401
from vllm_musa.compilation.qwen2_rope_kv_presplit import (
    FUSED_SPLITTING_OP,
    KV_UPDATE_SPLITTING_OP,
    _arg,
    _is_call,
    apply_qwen2_rope_kv_presplit,
    plan_qwen2_rope_kv_presplit,
    qwen2_rope_kv_backend_supported,
)


@pytest.fixture(scope="module", autouse=True)
def rope_fusion():
    """Load the real RoPE op without requiring unrelated native fusion matchers."""
    with pytest.MonkeyPatch.context() as patch:
        if torchada.is_cpu_platform():
            for name in (
                "rotary_embedding",
                "static_scaled_fp8_quant",
                "dynamic_scaled_fp8_quant",
                "dynamic_per_token_scaled_fp8_quant",
                "silu_and_mul",
                "fused_add_rms_norm",
                "rms_norm_static_fp8_quant",
                "fused_add_rms_norm_static_fp8_quant",
                "rms_norm_dynamic_per_token_quant",
            ):
                if not hasattr(torch.ops._C, name):
                    patch.setattr(
                        torch.ops._C,
                        name,
                        SimpleNamespace(default=object()),
                        raising=False,
                    )
        from vllm.compilation.passes.fusion import rope_kvcache_fusion

    return rope_kvcache_fusion


def _set_tensor_meta(node: fx.Node, shape: tuple[int, ...], dtype=torch.bfloat16):
    node.meta["example_value"] = torch.empty(shape, dtype=dtype)


def _make_graph(
    sites: int,
    *,
    malformed_site: int | None = None,
    duplicate_layer_name: bool = False,
    hoist_names: bool = False,
) -> fx.GraphModule:
    graph = fx.Graph()
    qkv = graph.placeholder("qkv")
    positions = graph.placeholder("positions")
    cos_sin_cache = graph.placeholder("cos_sin_cache")
    output = graph.placeholder("output")
    names = (
        [graph.placeholder(f"layer_{index}") for index in range(sites)]
        if hoist_names
        else []
    )
    attention_nodes = []

    for index in range(sites):
        split = graph.call_method(
            "split",
            args=(qkv, [896, 128, 128]),
            kwargs={"dim": -1},
        )
        query_base = graph.call_function(operator.getitem, args=(split, 0))
        key_base = graph.call_function(operator.getitem, args=(split, 1))
        value_base = graph.call_function(operator.getitem, args=(split, 2))
        graph.call_function(
            torch.ops.vllm.musa_rotary_embedding.default,
            args=(positions, query_base, key_base, 64, cos_sin_cache, True),
        )
        query = graph.call_method("view", args=(query_base, -1, 14, 64))
        key = graph.call_method("view", args=(key_base, -1, 2, 64))
        value = graph.call_method("view", args=(value_base, -1, 2, 64))
        query_dtype = torch.float32 if index == malformed_site else torch.bfloat16
        _set_tensor_meta(query, (1, 14, 64), query_dtype)
        _set_tensor_meta(key, (1, 2, 64))
        _set_tensor_meta(value, (1, 2, 64))

        layer_index = 0 if duplicate_layer_name else index
        layer_name = (
            names[layer_index]
            if hoist_names
            else f"model.layers.{layer_index}.self_attn.attn"
        )
        kv_update = graph.call_function(
            torch.ops.vllm.unified_kv_cache_update.default,
            args=(key, value, layer_name),
        )
        _set_tensor_meta(kv_update, (0,))
        attention_node = graph.call_function(
            torch.ops.vllm.unified_attention_with_output.default,
            args=(query, key, value, output, layer_name),
            kwargs={"kv_cache_dummy_dep": kv_update},
        )
        attention_nodes.append(attention_node)

    graph.output(tuple(attention_nodes))
    return fx.GraphModule({}, graph)


def _count_calls(graph_module: fx.GraphModule, qualified_name: str) -> int:
    return sum(_is_call(node, qualified_name) for node in graph_module.graph.nodes)


@pytest.mark.parametrize("hoist_names", [False, True])
def test_qwen2_rope_kv_presplit_rewrites_all_24_sites(hoist_names):
    graph_module = _make_graph(24, hoist_names=hoist_names)
    candidates = plan_qwen2_rope_kv_presplit(graph_module)

    assert candidates is not None
    assert apply_qwen2_rope_kv_presplit(graph_module, candidates) == 24
    assert _count_calls(graph_module, "vllm::musa_rotary_embedding") == 0
    assert _count_calls(graph_module, KV_UPDATE_SPLITTING_OP) == 0
    assert _count_calls(graph_module, FUSED_SPLITTING_OP) == 24

    for candidate in candidates:
        node = candidate.attention
        outputs = (
            _arg(node, 7, "kv_cache_dummy_dep"),
            _arg(node, 0, "query"),
            _arg(node, 1, "key"),
        )
        fused = outputs[0].args[0]
        assert _is_call(fused, FUSED_SPLITTING_OP)
        assert fused.kwargs["layer_name"] is candidate.layer_name
        for index, result in enumerate(outputs):
            assert result.target is operator.getitem
            assert result.args == (fused, index)
            assert result.meta["example_value"] is fused.meta["example_value"][index]
    graph_module.graph.lint()


@pytest.mark.parametrize("has_slots", [True, False])
def test_qwen2_attention_consumes_rotated_outputs(rope_fusion, monkeypatch, has_slots):
    class InPlaceBackend:
        def do_rope_and_kv_cache_update(self, layer, query, key, *args):
            query.add_(3)
            key.sub_(5)

    layer = SimpleNamespace(impl=InPlaceBackend())
    slots = torch.tensor([0]) if has_slots else None
    monkeypatch.setattr(
        rope_fusion, "get_attention_context", lambda name: (None, layer, None, slots)
    )

    class RunGraph(fx.Interpreter):
        def call_function(self, target, args, kwargs):
            if target is torch.ops.vllm.fused_rope_and_unified_kv_cache_update.default:
                return rope_fusion.fused_rope_and_unified_kv_cache_update_impl(**kwargs)
            if target is torch.ops.vllm.unified_attention_with_output.default:
                assert kwargs["kv_cache_dummy_dep"].numel() == 0
                return args[:3]
            return super().call_function(target, args, kwargs)

    graph_module = _make_graph(1)
    candidates = plan_qwen2_rope_kv_presplit(graph_module, expected_sites=1)
    assert candidates is not None
    apply_qwen2_rope_kv_presplit(graph_module, candidates)
    qkv = torch.zeros(1, 1152, dtype=torch.bfloat16)
    ((query, key, value),) = RunGraph(graph_module).run(qkv, None, None, None)
    assert (query == (3 if has_slots else 0)).all()
    assert (key == (-5 if has_slots else 0)).all()
    assert not value.any() and not qkv.any()


@pytest.mark.parametrize("hoist_names", [False, True])
@pytest.mark.parametrize(
    ("sites", "malformed_site", "duplicate_layer_name"),
    [
        (23, None, False),
        (25, None, False),
        (24, 7, False),
        (24, None, True),
    ],
)
def test_qwen2_rope_kv_presplit_is_atomic_on_mismatch(
    sites: int,
    malformed_site: int | None,
    duplicate_layer_name: bool,
    hoist_names: bool,
):
    graph_module = _make_graph(
        sites,
        malformed_site=malformed_site,
        duplicate_layer_name=duplicate_layer_name,
        hoist_names=hoist_names,
    )
    graph_before = str(graph_module.graph)

    assert plan_qwen2_rope_kv_presplit(graph_module) is None
    assert str(graph_module.graph) == graph_before
    assert _count_calls(graph_module, "vllm::musa_rotary_embedding") == sites
    assert _count_calls(graph_module, KV_UPDATE_SPLITTING_OP) == sites
    assert _count_calls(graph_module, FUSED_SPLITTING_OP) == 0


def test_qwen2_rope_kv_backend_gate_requires_all_24_layers(monkeypatch):
    def set_layers(
        count: int, unsupported: int | None = None
    ) -> dict[str, SimpleNamespace]:
        layers = {
            f"model.layers.{index}.self_attn.attn": SimpleNamespace(
                impl=SimpleNamespace(
                    fused_rope_kvcache_supported=lambda index=index: (
                        index != unsupported
                    )
                )
            )
            for index in range(count)
        }
        monkeypatch.setattr(
            "vllm.config.get_layers_from_vllm_config",
            lambda _config, _layer_type: layers,
        )
        return layers

    set_layers(24)
    assert qwen2_rope_kv_backend_supported(object())

    set_layers(23)
    assert not qwen2_rope_kv_backend_supported(object())

    set_layers(24, unsupported=7)
    assert not qwen2_rope_kv_backend_supported(object())

    layers = set_layers(24)

    def raise_backend_error() -> bool:
        raise RuntimeError("backend capability probe failed")

    failing_impl = layers["model.layers.7.self_attn.attn"].impl
    failing_impl.fused_rope_kvcache_supported = raise_backend_error
    assert not qwen2_rope_kv_backend_supported(object())
