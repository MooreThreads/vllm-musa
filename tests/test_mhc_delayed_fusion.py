# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import pytest


def _inputs(tokens):
    torch = pytest.importorskip("torch")
    if not getattr(torch.version, "musa", None):
        pytest.skip("requires a MUSA device")
    import torchada  # noqa: F401

    generator = torch.Generator().manual_seed(tokens)

    def rand(*shape):
        return torch.randn(*shape, generator=generator)

    residual = rand(tokens, 4, 5120).bfloat16().to("musa")
    x = rand(tokens, 5120).bfloat16().to("musa")
    prev_post = rand(tokens, 4, 1).to("musa")
    prev_comb = rand(tokens, 4, 4).to("musa")
    fn = (rand(24, 20480) * 0.005).to("musa")
    scales = torch.tensor([0.25, 0.5, 0.75], device="musa")
    base = rand(24).to("musa")
    carried = rand(tokens, 4).to("musa")
    weight = rand(5120).bfloat16().to("musa")
    return (
        x,
        residual,
        prev_post,
        prev_comb,
        fn,
        scales,
        base,
        1e-5,
        2e-5,
        3e-5,
        1.7,
        20,
    ), dict(pre_mix=carried, norm_weight=weight, norm_eps=4e-5)


def _no_fallback(*args, **kwargs):
    raise AssertionError("unexpected decomposed delayed mHC path")


@pytest.mark.parametrize("tokens,capture_aux", [(257, False), (4096, True)])
def test_prefill_matches_decomposed_delayed_seam(tokens, capture_aux, monkeypatch):
    args, kwargs = _inputs(tokens)
    import torch

    import vllm_musa.deepseek_v4_mhc as mhc

    monkeypatch.setattr(mhc, "MHC_COLLAPSE_TRITON_ENABLED", False)
    expected = mhc.mhc_fused_post_pre_delayed_musa(
        *args, **kwargs, capture_aux=capture_aux
    )
    monkeypatch.setattr(mhc, "MHC_COLLAPSE_TRITON_ENABLED", True)
    monkeypatch.setattr(mhc, "_mhc_pre_delayed_big_fuse", _no_fallback)
    actual = mhc.mhc_fused_post_pre_delayed_musa(
        *args, **kwargs, capture_aux=capture_aux
    )
    for output, reference in zip(actual, expected, strict=True):
        if output.dtype == torch.float32:
            torch.testing.assert_close(output, reference, rtol=2e-5, atol=2e-6)
        else:
            torch.testing.assert_close(output, reference, rtol=0.01, atol=1e-5)


@pytest.mark.parametrize("tokens", [1, 5, 8, 12, 13, 64, 256])
def test_first_layer_h_projection_replay(tokens, monkeypatch):
    args, kwargs = _inputs(tokens)
    import torch

    import vllm_musa.deepseek_v4_mhc as mhc

    x = args[0]
    residual = x[:, None, :].expand(-1, 4, -1).contiguous()
    fn = args[4].view(24, 4, 5120).sum(1)
    weights, identity = mhc._mhc_pre_delayed_broadcast_inputs(residual, fn)
    kwargs = dict(kwargs, pre_mix=None, x=x)

    def first():
        return mhc.mhc_pre_delayed_musa(residual, fn, *args[5:], **kwargs)

    assert fn._musa_hc_full_fn[1] is weights
    del fn._musa_hc_full_fn
    from importlib import import_module

    torch_impl = import_module("vllm.model_executor.kernels.mhc.torch")
    monkeypatch.setattr(torch_impl, "mhc_pre_delayed_torch", _no_fallback)
    first()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = first()
    for scale in (0, 1, 8, 0.03125):
        x.normal_().mul_(scale)
        residual.copy_(x[:, None, :].expand_as(residual))
        graph.replay()
        assert not hasattr(fn, "_musa_hc_full_fn")
        expected = mhc._mhc_pre_delayed_decode_norm_fuse(
            residual,
            weights,
            *args[5:],
            identity,
            kwargs["norm_weight"],
            kwargs["norm_eps"],
        )
        for i, (a, b) in enumerate(zip(actual, expected, strict=True)):
            if i == 2:
                torch.testing.assert_close(a, b, rtol=0, atol=0)
            else:
                torch.testing.assert_close(a, b, rtol=2e-5, atol=2e-6)
