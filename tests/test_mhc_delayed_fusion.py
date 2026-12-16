# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import pytest


@pytest.mark.parametrize(
    ("tokens", "decode_norm_fuse", "prefill_mixes_only"),
    [(0, False, False), (256, True, False), (257, False, True)],
)
def test_delayed_dispatch_boundary(tokens, decode_norm_fuse, prefill_mixes_only):
    from vllm_musa.kernels.mhc_config import (
        mhc_decode_norm_fuse_supports_tokens,
        mhc_delayed_prefill_mixes_only,
    )

    assert mhc_decode_norm_fuse_supports_tokens(tokens) is decode_norm_fuse
    assert mhc_delayed_prefill_mixes_only(tokens) is prefill_mixes_only


def _inputs(tokens):
    torch = pytest.importorskip("torch")
    if not hasattr(torch, "musa") or not torch.musa.is_available():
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


@pytest.mark.parametrize("tokens,capture_aux", [(257, False), (4093, True)])
def test_prefill_matches_decomposed_delayed_seam(
    tokens: int, capture_aux: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    args, kwargs = _inputs(tokens)
    import torch

    import vllm_musa.deepseek_v4_mhc as mhc
    from vllm_musa.kernels.mhc_collapse import mhc_collapse

    run = mhc._mhc_pre_deepgemm_big_fuse_run

    def full_kernel(*params, **options):
        options["mixes_only"] = False
        return run(*params, **options)

    residual = mhc.mhc_post_musa(*args[:4])
    with monkeypatch.context() as ctx:
        ctx.setattr(mhc, "_mhc_pre_deepgemm_big_fuse_run", full_kernel)
        post, comb, next_pre = mhc._mhc_pre_delayed_big_fuse(residual, *args[4:])
    collapsed = (kwargs["pre_mix"].unsqueeze(-1) * residual.float()).sum(dim=1)
    layer = torch.nn.functional.rms_norm(
        collapsed.to(residual.dtype).float(),
        (residual.shape[-1],),
        kwargs["norm_weight"].float(),
        eps=kwargs["norm_eps"],
    ).to(residual.dtype)
    aux = mhc_collapse(residual) if capture_aux else residual.new_empty((0, 5120))
    expected = (residual, post, comb, layer, next_pre, aux)

    completed_modes = []

    def record_kernel(*params, **options):
        result = run(*params, **options)
        completed_modes.append(options.get("mixes_only", False))
        return result

    monkeypatch.setenv("VLLM_MUSA_USE_MEGA_MHC", "0")
    monkeypatch.setattr(mhc, "_mhc_pre_deepgemm_big_fuse_run", record_kernel)
    actual = mhc.mhc_fused_post_pre_delayed_musa(
        *args, **kwargs, capture_aux=capture_aux
    )
    assert completed_modes == [True]
    for i, (output, reference) in enumerate(zip(actual, expected, strict=True)):
        if i == 3:
            # Collapse and RMSNorm each round to BF16; the FP32 sums can differ.
            torch.testing.assert_close(output, reference, rtol=1.6e-2, atol=2e-6)
        else:
            torch.testing.assert_close(output, reference, rtol=0, atol=0)


def test_256_tokens_keep_decode_path(monkeypatch: pytest.MonkeyPatch) -> None:
    args, kwargs = _inputs(256)
    import torch

    import vllm_musa.deepseek_v4_mhc as mhc

    monkeypatch.setenv("VLLM_MUSA_USE_MEGA_MHC", "0")
    residual = mhc.mhc_post_musa(*args[:4])
    expected = mhc._mhc_pre_delayed_decode_norm_fuse(residual, *args[4:], **kwargs)
    monkeypatch.setattr(mhc, "_mhc_pre_delayed_big_fuse", _no_fallback)
    actual = mhc.mhc_fused_post_pre_delayed_musa(*args, **kwargs)
    for output, reference in zip(actual[1:5], expected, strict=True):
        torch.testing.assert_close(output, reference, rtol=0, atol=0)


@pytest.mark.parametrize("tokens", [1, 5, 8, 12, 13, 64, 256])
def test_first_layer_h_projection_replay(tokens, monkeypatch):
    args, kwargs = _inputs(tokens)
    import torch
    from vllm.model_executor.kernels.mhc.torch import mhc_pre_delayed_torch

    import vllm_musa.deepseek_v4_mhc as mhc

    x = args[0]
    residual = x[:, None, :].expand(-1, 4, -1).contiguous()
    fn = args[4].view(24, 4, 5120).sum(1)
    weights, identity = mhc._mhc_pre_delayed_broadcast_inputs(residual, fn)
    kwargs = dict(kwargs, pre_mix=None, x=x)

    def first():
        return mhc.mhc_pre_delayed_musa(residual, fn, *args[5:], **kwargs)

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

        post, comb, layer, pre = mhc_pre_delayed_torch(residual, fn, *args[5:], x=x)
        normed = torch.nn.functional.rms_norm(
            layer.float(),
            (layer.shape[-1],),
            kwargs["norm_weight"].float(),
            eps=kwargs["norm_eps"],
        ).to(layer.dtype)
        torch.testing.assert_close(actual[2], normed, rtol=8e-3, atol=0)
        # Above 12 tokens the projection uses DeepGEMM's TF32 prenorm.
        mix_rtol = 2e-5 if tokens <= 12 else 2e-3
        for a, b in zip(
            (actual[0], actual[1], actual[3]), (post, comb, pre), strict=True
        ):
            torch.testing.assert_close(a, b, rtol=mix_rtol, atol=2e-6)
