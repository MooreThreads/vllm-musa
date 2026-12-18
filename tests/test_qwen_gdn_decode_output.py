# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: I001
"""Focused caller-output contract for the MUSA Qwen GDN decode path."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

# isort: off
import torchada  # noqa: F401
import torch

# isort: on

from tests.qwen_contract_test_utils import qwen_hybrid_contract
from vllm_musa.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as gdn


def test_registered_gdn_forwards_projection_and_norm_options(monkeypatch):
    base = gdn.QwenGatedDeltaNetAttention
    init = Mock(return_value=None)
    monkeypatch.setattr(base, "__init__", init)
    monkeypatch.setattr(base, "enable_packed_recurrent_decode", False, raising=False)
    monkeypatch.setattr(gdn, "resolve_optimization_contract", lambda config: None)
    config = SimpleNamespace()
    vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(cudagraph_capture_sizes=[]), lora_config=None
    )
    options = dict(
        reduce_results=False,
        overlap_ba_proj=True,
        fused_gdn_gated_rms_norm=Mock(),
        norm_eps=1e-6,
        a_log_dtype=torch.bfloat16,
    )
    layer = base(config, vllm_config, "linear_attn", False, **options)
    assert isinstance(layer, gdn.MusaQwenGatedDeltaNetAttention)
    init.assert_called_once_with(config, vllm_config, "linear_attn", False, **options)


@pytest.mark.parametrize(
    ("prequantized", "fused_norm"), [(True, False), (True, True), (False, True)]
)
def test_gdn_keeps_quantized_qkvz_separate_from_ba_input(
    monkeypatch, prequantized, fused_norm
):
    layer = _fake_attention()
    layer.prefix = "linear_attn"
    layer.gqa_interleaved_layout = False
    layer._ba_stream = None
    layer.disable_tp_for_ba_proj = False
    layer.enable_fused_gdn_spec_decode = False
    hidden = torch.zeros(2, 4)
    quantized = object() if prequantized else None
    layer.in_proj_qkvz = Mock(return_value=(torch.ones(2, 16), None))
    layer.in_proj_ba = Mock(return_value=(hidden, None))
    layer.norm = Mock(
        side_effect=lambda core, gate: core,
        weight=torch.ones(2),
        eps=1e-6,
        norm_before_gate=False,
        activation="silu",
    )
    layer.out_proj = Mock(side_effect=lambda tensor: (tensor, None))
    layer._fused_gdn_gated_rms_norm = (
        Mock(side_effect=lambda **kwargs: kwargs["x"]) if fused_norm else None
    )

    def fill_core(mixed_qkv, beta, alpha, output, layer_name):
        output.fill_(7)

    monkeypatch.setattr(torch.ops.vllm, "qwen_gdn_attention_core", fill_core)
    output = layer.forward_cuda(hidden, qkvz_input=quantized)
    expected_input = quantized if prequantized else hidden
    assert layer.in_proj_qkvz.call_args.args[0] is expected_input
    assert layer.in_proj_ba.call_args.args[0] is hidden
    if fused_norm:
        assert layer._fused_gdn_gated_rms_norm.call_args.kwargs["z"].shape == (2, 4)
        layer.norm.assert_not_called()
    else:
        assert layer.norm.call_args.args[1].shape == (2, 2, 2)
    torch.testing.assert_close(output, torch.full_like(hidden, 7))


def _fake_attention() -> gdn.MusaQwenGatedDeltaNetAttention:
    attention = object.__new__(gdn.MusaQwenGatedDeltaNetAttention)
    attention.key_dim = 4
    attention.value_dim = 4
    attention.head_k_dim = 2
    attention.head_v_dim = 2
    attention.num_v_heads = 2
    attention.tp_size = 1
    attention.activation = "silu"
    attention.A_log = torch.ones(2)
    attention.dt_bias = torch.ones(2)
    attention.conv1d = SimpleNamespace(weight=torch.ones(4, 1, 1), bias=torch.zeros(4))
    attention.kv_cache = (
        torch.zeros(2, 4, 1),
        torch.zeros(4, 2, 2, 2, dtype=torch.float32),
    )
    attention._musa_optimization_contract = qwen_hybrid_contract()
    return attention


def _patch_decode_prerequisites(monkeypatch) -> None:
    monkeypatch.setattr(
        "vllm.model_executor.layers.mamba.mamba_utils.is_conv_state_dim_first",
        lambda: True,
    )
    monkeypatch.setattr(
        "vllm.model_executor.layers.mamba.ops.causal_conv1d.causal_conv1d_update",
        lambda x, *_args, **_kwargs: x,
    )


def test_mate_prefill_requires_split_at_prefix_cache_boundary():
    from vllm.model_executor.layers.mamba.abstract import (
        get_mamba_prefill_checkpoint_alignment,
    )

    attention = _fake_attention()
    attention._checkpoint_alignment = 64
    config = SimpleNamespace(
        cache_config=SimpleNamespace(enable_prefix_caching=True),
        compilation_config=SimpleNamespace(static_forward_context={"gdn": attention}),
    )
    assert get_mamba_prefill_checkpoint_alignment(config) is None


def _metadata(num_decode_tokens: int, state_indices: list[int]) -> SimpleNamespace:
    return SimpleNamespace(
        spec_sequence_masks=None,
        num_decodes=num_decode_tokens,
        num_decode_tokens=num_decode_tokens,
        non_spec_query_start_loc=torch.arange(num_decode_tokens + 1, dtype=torch.int32),
        non_spec_state_indices_tensor=torch.tensor(state_indices, dtype=torch.int64),
    )


def test_mate_decode_writes_caller_output_and_ignores_decoy(monkeypatch) -> None:
    attention = _fake_attention()
    num_tokens = 2
    mixed_qkv = torch.randn(num_tokens, 12)
    a = torch.ones(num_tokens, 2)
    b = torch.ones(num_tokens, 2)
    core_attn_out = torch.zeros(num_tokens, 2, 2)
    metadata = _metadata(num_tokens, [0, 1])
    captured = {}

    _patch_decode_prerequisites(monkeypatch)

    def fake_decode(**kwargs):
        captured.update(kwargs)
        kwargs["output"].fill_(7)
        return torch.full_like(kwargs["output"], 99), None

    monkeypatch.setattr(gdn, "gated_delta_rule_decode", fake_decode)
    assert attention._try_mate_decode(mixed_qkv, b, a, core_attn_out, metadata)

    assert captured["output"].shape == (num_tokens, 1, 2, 2)
    assert captured["output"].data_ptr() == core_attn_out.data_ptr()
    assert torch.equal(core_attn_out, torch.full_like(core_attn_out, 7))
    assert not torch.any(core_attn_out == 99)


def test_mate_decode_gather_scatter_reuses_output_and_updates_active_state(
    monkeypatch,
) -> None:
    attention = _fake_attention()
    conv_state, ssm_state = attention.kv_cache
    attention.kv_cache = (conv_state, ssm_state.transpose(-1, -2))
    assert not gdn._mate_state_pool_zero_copy(attention.kv_cache[1])
    num_tokens = 2
    mixed_qkv = torch.randn(num_tokens, 12)
    a = torch.ones(num_tokens, 2)
    b = torch.ones(num_tokens, 2)
    core_attn_out = torch.zeros(num_tokens, 2, 2)
    metadata = _metadata(num_tokens, [1, 3])
    original_state = attention.kv_cache[1].clone()

    _patch_decode_prerequisites(monkeypatch)

    def fake_decode(**kwargs):
        kwargs["output"].fill_(7)
        return kwargs["output"], torch.full_like(kwargs["state"], 5)

    monkeypatch.setattr(gdn, "gated_delta_rule_decode", fake_decode)
    assert attention._try_mate_decode(mixed_qkv, b, a, core_attn_out, metadata)

    assert torch.equal(core_attn_out, torch.full_like(core_attn_out, 7))
    assert torch.equal(attention.kv_cache[1][[1, 3]], torch.full((2, 2, 2, 2), 5.0))
    assert torch.equal(attention.kv_cache[1][[0, 2]], original_state[[0, 2]])


def test_mate_decode_output_reuse_only_writes_decode_prefix(monkeypatch) -> None:
    attention = _fake_attention()
    num_tokens = 3
    num_decode_tokens = 2
    mixed_qkv = torch.randn(num_tokens, 12)
    a = torch.ones(num_tokens, 2)
    b = torch.ones(num_tokens, 2)
    core_attn_out = torch.full((num_tokens, 2, 2), -3.0)
    metadata = _metadata(num_decode_tokens, [0, 1])

    _patch_decode_prerequisites(monkeypatch)

    def fake_decode(**kwargs):
        kwargs["output"].fill_(7)
        return kwargs["output"], None

    monkeypatch.setattr(gdn, "gated_delta_rule_decode", fake_decode)
    assert attention._try_mate_decode(mixed_qkv, b, a, core_attn_out, metadata)

    assert torch.equal(core_attn_out[:num_decode_tokens], torch.full((2, 2, 2), 7.0))
    assert torch.equal(core_attn_out[num_decode_tokens:], torch.full((1, 2, 2), -3.0))
