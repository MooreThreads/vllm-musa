# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the MATE-backed W4A16 linear kernel and Triton fallback wiring."""

from __future__ import annotations

import pytest
import torch

K, N, GROUP, M = 1024, 512, 128, 8

requires_musa = pytest.mark.skipif(
    not (hasattr(torch, "musa") and torch.musa.is_available()),
    reason="the numeric arms need a MUSA device",
)


def _config(
    has_g_idx: bool,
    *,
    group_size: int = GROUP,
    act_type=torch.float16,
    size_k: int = K,
):
    from vllm.model_executor.kernels.linear.mixed_precision.MPLinearKernel import (
        MPLinearLayerConfig,
    )
    from vllm.scalar_type import scalar_types

    return MPLinearLayerConfig(
        full_weight_shape=(size_k, N),
        partition_weight_shape=(size_k, N),
        weight_type=scalar_types.uint4b8,
        act_type=act_type,
        group_size=group_size,
        zero_points=False,
        has_g_idx=has_g_idx,
        out_type=None,
    )


def _kernel():
    pytest.importorskip("mate.marlin", reason="mate.marlin is not installed")
    from vllm_musa.model_executor.kernels.linear.mixed_precision.mate_w4a16 import (
        MateW4A16LinearKernel,
    )

    return MateW4A16LinearKernel


def test_registration_keeps_triton_w4a16_fallback(monkeypatch: pytest.MonkeyPatch):
    """When MATE W4A16 registers on PlatformEnum.OOT, Triton W4A16 stays behind it."""
    import sys
    import types

    from vllm.model_executor.kernels.linear import _POSSIBLE_KERNELS
    from vllm.model_executor.kernels.linear.mixed_precision.triton_w4a16 import (
        TritonW4A16LinearKernel,
    )
    from vllm.platforms.interface import PlatformEnum

    import vllm_musa.model_executor.kernels.linear.mixed_precision as mp_mod

    fake_marlin = types.ModuleType("mate.marlin")
    fake_marlin.apply_gptq_marlin_linear = lambda *a, **kw: None
    fake_marlin.prepare_w4a16_from_gptq_frame = lambda *a, **kw: None
    fake_marlin.unpack_zero_points = lambda *a, **kw: None
    monkeypatch.setitem(sys.modules, "mate.marlin", fake_marlin)

    orig_registered = mp_mod._REGISTERED
    orig_oot_kernels = list(_POSSIBLE_KERNELS.get(PlatformEnum.OOT, []))
    try:
        mp_mod._REGISTERED = False
        _POSSIBLE_KERNELS.pop(PlatformEnum.OOT, None)
        mp_mod.install_hooks()
        oot_kernels = _POSSIBLE_KERNELS.get(PlatformEnum.OOT, [])
        assert len(oot_kernels) == 2
        assert oot_kernels[0].__name__ == "MateW4A16LinearKernel"
        assert oot_kernels[1] is TritonW4A16LinearKernel
    finally:
        mp_mod._REGISTERED = orig_registered
        if orig_oot_kernels:
            _POSSIBLE_KERNELS[PlatformEnum.OOT] = orig_oot_kernels
        else:
            _POSSIBLE_KERNELS.pop(PlatformEnum.OOT, None)


def test_accepts_the_serving_shape():
    ok, reason = _kernel().can_implement(_config(has_g_idx=False))
    assert ok, reason


def test_accepts_act_order_because_it_is_servable():
    ok, reason = _kernel().can_implement(_config(has_g_idx=True))
    assert ok, reason


@pytest.mark.parametrize("group_size", [32, 64, 256])
def test_refuses_other_group_sizes(group_size):
    ok, reason = _kernel().can_implement(_config(False, group_size=group_size))
    assert not ok
    assert reason is not None and "group size" in reason


def test_refuses_k_not_multiple_of_256():
    ok, reason = _kernel().can_implement(_config(False, size_k=K + 128))
    assert not ok
    assert reason is not None and "K % 256" in reason


def test_refuses_non_fp16_activation():
    ok, reason = _kernel().can_implement(_config(False, act_type=torch.bfloat16))
    assert not ok
    assert reason is not None and "fp16" in reason


def test_zero_point_orientation_is_named_from_the_shape():
    _kernel()
    from vllm_musa.model_executor.kernels.linear.mixed_precision.mate_w4a16 import (
        _packed_zero_point_dim,
    )

    groups = K // GROUP
    assert _packed_zero_point_dim((groups, N // 8), groups, N) == 1
    assert _packed_zero_point_dim((N // 8, groups), groups, N) == 0
    with pytest.raises(ValueError, match="neither"):
        _packed_zero_point_dim((groups + 1, N // 8), groups, N)


def _quantize_symmetric(w: torch.Tensor, group: int):
    g = w.shape[0] // group
    wg = w.reshape(g, group, w.shape[1])
    amax = wg.abs().amax(dim=1, keepdim=True)
    scale = torch.where(amax > 0, amax / 7.0, torch.ones_like(amax))
    q = torch.clamp(torch.round(wg / scale), -7, 7).to(torch.int64) + 8
    return q.reshape(w.shape), scale.reshape(g, w.shape[1])


def _pack_rows(u: torch.Tensor) -> torch.Tensor:
    k, n = u.shape
    u = u.to(torch.int64).reshape(k // 8, 8, n)
    words = torch.zeros((k // 8, n), dtype=torch.int64, device=u.device)
    for j in range(8):
        words |= (u[:, j, :] & 0xF) << (4 * j)
    return words.to(torch.int32)


def _dummy_layer(words, scales, gidx, qzeros):
    layer = torch.nn.Module()
    layer.register_parameter("qweight", torch.nn.Parameter(words, requires_grad=False))
    layer.register_parameter("scales", torch.nn.Parameter(scales, requires_grad=False))
    layer.register_parameter("qzeros", torch.nn.Parameter(qzeros, requires_grad=False))
    layer.register_parameter("g_idx", torch.nn.Parameter(gidx, requires_grad=False))
    return layer


@requires_musa
def test_garbage_g_idx_is_ignored_when_the_config_has_no_act_order():
    cls = _kernel()
    dev = "musa"
    torch.manual_seed(0)
    w = (torch.randn(K, N) * 0.05).float()
    codes, scales = _quantize_symmetric(w, GROUP)
    wdq = (
        (codes.reshape(K // GROUP, GROUP, N) - 8) * scales.reshape(-1, 1, N)
    ).reshape(K, N)

    words = _pack_rows(codes).to(dev)
    sc = scales.half().to(dev)
    x = (torch.randn(M, K, device=dev) * 0.1).half()
    ref = (x.float() @ wdq.to(dev).float()).half()

    cfg = _config(False)
    ok, reason = cls.can_implement(cfg)
    assert ok, reason
    garbage = torch.randint(0, 999, (K,), dtype=torch.int32, device=dev)
    garbage_zp = torch.full((K // GROUP, N // 8), 7, dtype=torch.int32, device=dev)

    out = []
    for _ in range(2):
        kernel = cls(
            cfg,
            w_q_param_name="qweight",
            w_s_param_name="scales",
            w_zp_param_name="qzeros",
            w_gidx_param_name="g_idx",
        )
        layer = _dummy_layer(
            words.clone(), sc.clone(), garbage.clone(), garbage_zp.clone()
        )
        kernel.process_weights_after_loading(layer)
        out.append(kernel.apply_weights(layer, x))

    err = (out[0].float() - ref.float()).abs()
    rms = (err.pow(2).mean().sqrt() / ref.float().pow(2).mean().sqrt()).item()
    assert rms < 5e-3, f"rms_rel={rms:.3e}"
    assert torch.equal(out[0], out[1])


@requires_musa
def test_act_order_cancels_instead_of_shifting_the_result():
    cls = _kernel()
    dev = "musa"
    torch.manual_seed(0)
    w = (torch.randn(K, N) * 0.05).float()
    codes, scales = _quantize_symmetric(w, GROUP)

    g = torch.arange(K, dtype=torch.int64) // GROUP
    pg = g.reshape(K // GROUP, GROUP).flip(0).reshape(K).to(torch.int32)
    perm = torch.argsort(pg.to(torch.int64), stable=True)
    assert torch.equal(pg[perm].to(torch.int64), torch.arange(K) // GROUP)

    w_act = ((codes - 8).float() * scales.float()[pg.to(torch.int64)]).to(dev)
    words = _pack_rows(codes).to(dev)
    sc = scales.half().to(dev)
    x = (torch.randn(M, K, device=dev) * 0.1).half()
    ref = (x.float() @ w_act.float()).half()

    cfg = _config(True)
    ok, reason = cls.can_implement(cfg)
    assert ok, reason
    kernel = cls(
        cfg,
        w_q_param_name="qweight",
        w_s_param_name="scales",
        w_zp_param_name="qzeros",
        w_gidx_param_name="g_idx",
    )
    garbage_zp = torch.full((K // GROUP, N // 8), 7, dtype=torch.int32, device=dev)
    layer = _dummy_layer(words, sc, pg, garbage_zp)
    kernel.process_weights_after_loading(layer)
    out = kernel.apply_weights(layer, x)

    err = (out.float() - ref.float()).abs()
    rms = (err.pow(2).mean().sqrt() / ref.float().pow(2).mean().sqrt()).item()
    assert rms < 5e-3, f"rms_rel={rms:.3e}"

    skipped = (x.float() @ w_act.float()[perm].float()).half()
    assert not torch.allclose(out.float(), skipped.float(), atol=1e-2)
