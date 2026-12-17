# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: I001
"""Focused caller-output contract for the MUSA Qwen GDN decode path."""

from types import SimpleNamespace

import pytest

# isort: off
import torchada  # noqa: F401
import torch

# isort: on

from vllm_musa.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as gdn


def _fake_attention() -> gdn.MusaQwenGatedDeltaNetAttention:
    attention = object.__new__(gdn.MusaQwenGatedDeltaNetAttention)
    attention._musa_next_80b_decode = False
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
    # Non-dense inner strides force the copied path even with a shared pool.
    conv, pool = attention.kv_cache
    attention.kv_cache = conv, pool.transpose(-1, -2)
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
        assert "state_indices" not in kwargs
        assert kwargs["state"].shape[0] == 2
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


def test_next_80b_vk_indices_follow_block_table_and_forward(monkeypatch) -> None:
    context = SimpleNamespace()
    monkeypatch.setattr(gdn, "get_forward_context", lambda: context)
    tables = torch.tensor([[7, 0], [0, 5], [-1, 1]], dtype=torch.int32)
    groups = tables.unbind()
    convert = gdn._get_next_80b_vk_indices
    first = [convert(group, 2) for group in groups]
    assert [v.tolist() for v in first] == [[7, -1], [-1, 5], [-1, 1]]
    for layer in range(3, 36):
        i = layer % 3
        assert convert(groups[i], 2) is first[i]
    assert convert(groups[1], 1).tolist() == [-1]
    assert convert(groups[1], 2) is first[1]
    assert tables.tolist() == [[7, 0], [0, 5], [-1, 1]]

    # The runner can reuse the same tensor in a later forward.
    context = SimpleNamespace()
    tables[1, 0] = 6
    assert convert(groups[1], 2).tolist() == [6, 5]


def _next_80b_attention() -> gdn.MusaQwenGatedDeltaNetAttention:
    attention = _fake_attention()
    attention._musa_next_80b_decode = True
    attention.tp_size = 8
    attention.key_dim, attention.value_dim = 2048, 4096
    attention.num_v_heads = 32
    attention.head_k_dim = attention.head_v_dim = 128
    attention.A_log = torch.ones(4)
    attention.dt_bias = torch.ones(4, dtype=torch.bfloat16)
    attention.conv1d = SimpleNamespace(weight=torch.ones(1024, 1, 4), bias=None)
    # Each page holds BF16 conv, FP32 recurrent state and 128 unused bytes.
    pages = torch.zeros(7, 6144 + 262144 + 128, dtype=torch.uint8)
    conv = pages[:, :6144].view(torch.bfloat16).view(7, 3, 1024).transpose(1, 2)
    pool = pages[:, 6144:-128].view(torch.float32).view(7, 4, 128, 128)
    attention.kv_cache = conv, pool
    return attention


def test_next_80b_decode_rejects_incompatible_pools_before_conv(monkeypatch) -> None:
    attention = _next_80b_attention()
    conv, pool = attention.kv_cache
    metadata = _metadata(1, [1])
    metadata.non_spec_state_indices_tensor = torch.ones(1, dtype=torch.int32)
    qkv = torch.ones(1, 1024, dtype=torch.bfloat16)
    gates = torch.ones(1, 4, dtype=torch.bfloat16)
    out = torch.zeros(1, 4, 128, dtype=torch.bfloat16)
    _patch_decode_prerequisites(monkeypatch)

    def unexpected_conv(*args, **kwargs):
        raise AssertionError("invalid pools must not advance convolution state")

    monkeypatch.setattr(
        "vllm.model_executor.layers.mamba.ops.causal_conv1d.causal_conv1d_update",
        unexpected_conv,
    )
    for invalid in (
        (conv, pool.transpose(-1, -2)),
        (conv, pool.as_strided(pool.shape, (pool.stride(0) - 1, *pool.stride()[1:]))),
        (conv, pool.as_strided(pool.shape, pool.stride(), pool.storage_offset() + 1)),
        (conv, pool[:-1]),
        (conv[:-1], pool),
        (conv[:, :, :2], pool),
        (conv.to("meta"), pool),
        (conv, pool.to("meta")),
    ):
        attention.kv_cache = invalid
        assert not attention._try_mate_decode(qkv, gates, gates, out, metadata)


def test_next_80b_decode_isolates_padding_and_uses_live_weights(monkeypatch) -> None:
    attention = _next_80b_attention()
    context = SimpleNamespace()
    monkeypatch.setattr(gdn, "get_forward_context", lambda: context)
    metadata = _metadata(4, [2, 0, 1, 0])
    table = torch.tensor([[6, 4], [0, 5], [1, 6], [0, 7]], dtype=torch.int32)
    metadata.non_spec_state_indices_tensor = table[:, 0]
    original = table.clone()
    qkv = torch.ones(4, 1024, dtype=torch.bfloat16)
    gates = torch.ones(4, 4, dtype=torch.bfloat16)
    out = torch.zeros(4, 4, 128, dtype=torch.bfloat16)
    calls = []

    def fake_conv(x, *args, **kwargs):
        assert torch.equal(kwargs["conv_state_indices"], original[:, 0])
        calls.append("conv")
        return x

    def fake_decode(**kwargs):
        assert kwargs["state_layout"] == "VK"
        assert kwargs["state"] is attention.kv_cache[1]
        assert all(kwargs[name].stride(0) == 1024 for name in ("q", "k", "v"))
        assert kwargs["state_indices"].tolist() == [6, -1, 1, -1]
        assert not kwargs["state"].is_contiguous()
        for slot in kwargs["state_indices"].tolist():
            if slot >= 0:
                kwargs["state"][slot].add_(1)
        assert kwargs["state_indices"].is_contiguous()
        assert kwargs["A_log"] is attention.A_log
        assert kwargs["dt_bias"] is attention.dt_bias
        calls.append("mate")
        return kwargs["output"], kwargs["state"]

    _patch_decode_prerequisites(monkeypatch)
    monkeypatch.setattr(
        "vllm.model_executor.layers.mamba.ops.causal_conv1d.causal_conv1d_update",
        fake_conv,
    )
    monkeypatch.setattr(gdn, "gated_delta_rule_decode", fake_decode)
    assert attention._try_mate_decode(qkv, gates, gates, out, metadata)
    attention.A_log = torch.full_like(attention.A_log, 2)
    attention.dt_bias.fill_(3)
    context = SimpleNamespace()
    assert attention._try_mate_decode(qkv, gates, gates, out, metadata)
    assert calls == ["conv", "mate"] * 2
    assert torch.equal(table, original)

    conv, pool = attention.kv_cache
    assert not conv.any()
    assert torch.all(pool[[1, 6]] == 2)
    assert not pool[[0, 2, 3, 4, 5]].any()


def test_next_80b_write_then_error_does_not_retry(monkeypatch) -> None:
    attention = _next_80b_attention()
    metadata = _metadata(1, [3])
    metadata.num_prefills = 0
    metadata.non_spec_state_indices_tensor = torch.tensor([3], dtype=torch.int32)
    _patch_decode_prerequisites(monkeypatch)
    context = SimpleNamespace()
    monkeypatch.setattr(gdn, "get_forward_context", lambda: context)
    monkeypatch.setattr(attention, "_get_gdn_attention_metadata", lambda _: metadata)

    def write_then_fail(**kwargs):
        kwargs["state"][3].add_(1)
        raise RuntimeError("failed after state update")

    def unexpected_retry(*args, **kwargs):
        pytest.fail("a fallback would advance the same request twice")

    monkeypatch.setattr(gdn, "gated_delta_rule_decode", write_then_fail)
    monkeypatch.setattr(
        "vllm.third_party.flash_linear_attention.ops.fused_sigmoid_gating_delta_rule_update",
        unexpected_retry,
    )
    monkeypatch.setattr(
        gdn.QwenGatedDeltaNetAttention, "_forward_core", unexpected_retry
    )
    qkv = torch.ones(1, 1024, dtype=torch.bfloat16)
    gates = torch.ones(1, 4, dtype=torch.bfloat16)
    out = torch.empty(1, 4, 128, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="failed after state update"):
        attention._forward_core(qkv, gates, gates, out)
    assert torch.all(attention.kv_cache[1][3] == 1)
