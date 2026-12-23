# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Byte-level checks for GLM sparse MLA FP8 layouts."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest


@pytest.fixture(scope="module")
def torch():
    pytest.importorskip("torchada")
    torch = pytest.importorskip("torch")
    if not hasattr(torch, "musa") or not torch.musa.is_available():
        pytest.skip("requires a MUSA device")
    return torch


@pytest.mark.parametrize("packed", [False, True])
def test_mla_projection_reload_and_v_up(torch, monkeypatch, packed):
    from vllm.model_executor.layers.attention import mla_attention as mla

    from vllm_musa.v1.attention.backends.mla.common import _v_up_proj

    monkeypatch.setattr(mla, "split_kv_b_proj", lambda kv, *args: kv)
    monkeypatch.setattr(mla, "should_load_quant_weights", lambda method: True)
    model = torch.nn.Module()
    model.impl = SimpleNamespace(
        pack_mla_weights=packed, process_weights_after_loading=lambda dtype: None
    )
    model.is_amx_bmm_enabled = model.dcp_q_replicate = False
    model.dcp_manager = None
    model.act_dtype = torch.bfloat16
    model.is_aiter_triton_fp4_bmm_enabled = model.is_aiter_triton_fp8_bmm_enabled = (
        False
    )
    model.quant_config = None
    model.num_heads, model.kv_lora_rank = 8, 512
    model.qk_nope_head_dim, model.v_head_dim = 192, 256
    opts = dict(device="musa", dtype=torch.bfloat16)
    previous = None
    for _ in range(2):
        weights = torch.randn(512, 8, 448, **opts)
        k, v = weights.split((192, 256), dim=-1)
        model.kv_b_proj = (k, v)
        mla.MLAAttention.process_weights_after_loading(model)
        assert torch.equal(model.W_UK_T, k.permute(1, 2, 0))
        assert torch.equal(model.W_UV, v.transpose(0, 1))
        if packed:
            assert model.W_UK_T.is_contiguous() and model.W_UV.is_contiguous()
        pointers = (model.W_UK_T.data_ptr(), model.W_UV.data_ptr())
        if previous is not None:
            assert pointers == previous
        previous = pointers

    x = torch.randn(5, 64, 512, **opts)[:, :8]

    def apply_lora(inputs, destination, *, is_query):
        assert not is_query
        assert torch.equal(inputs, x.transpose(0, 1))
        assert destination.shape == (5, 8, 256)
        destination.add_(1)

    model._apply_lora_projection = apply_lora
    outputs = torch.full((2, 7, 8 * 256), float("nan"), **opts)
    for direct, out in zip((False, True), outputs.unbind()):
        model.impl.direct_v_up = direct
        _v_up_proj(model, x, out[1:-1])
    assert torch.isnan(outputs[:, 0]).all() and torch.isnan(outputs[:, -1]).all()
    assert torch.isfinite(outputs[:, 1:-1]).all()
    assert torch.equal(outputs[0, 1:-1], outputs[1, 1:-1])
    reference = torch.bmm(x.transpose(0, 1), model.W_UV).transpose(0, 1)
    assert torch.equal(outputs[0, 1:-1], (reference + 1).flatten(1))


@pytest.mark.parametrize(
    "rows,heads,padded_heads", [(1, 8, 64), (7, 32, 64), (16, 64, 64), (3, 96, 128)]
)
def test_query_pack_and_mixed_fallback(torch, rows, heads, padded_heads):
    from vllm_musa.v1.attention.backends.mla import flashmla_sparse as sparse

    class Probe(sparse.MUSAFlashMLASparseImpl):
        need_to_return_lse_for_decode = False

    impl = object.__new__(Probe)
    impl.pack_decode_query = True
    meta = SimpleNamespace(num_prefills=0)
    opts = dict(device="musa", dtype=torch.bfloat16)
    nope = torch.randn(heads, rows, 512, **opts).transpose(0, 1)
    rope = torch.randn(rows, heads, 256, **opts)[:, :, 192:]
    pair = (nope, rope)
    expected = torch.zeros(rows, padded_heads, 576, **opts)
    expected[:, :heads].copy_(torch.cat(pair, dim=-1))
    with patch.object(
        sparse._core_sparse.FlashMLASparseImpl,
        "forward_mqa",
        side_effect=lambda q, *_: (q, None),
    ) as core:
        out, _ = impl.forward_mqa(pair, None, meta, None)
        assert torch.equal(core.call_args.args[0], expected)
        assert torch.equal(out, expected[:, :heads])
        impl.forward_mqa(expected, None, meta, None)
        assert core.call_args.args[0] is expected
        for enabled, prefills in [(False, 0), (True, 1)]:
            impl.pack_decode_query = enabled
            meta.num_prefills = prefills
            impl.forward_mqa(pair, None, meta, None)
            assert core.call_args.args[0] is pair
