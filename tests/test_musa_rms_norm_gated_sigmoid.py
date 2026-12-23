# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: I001
"""MUSA RMSNormGated sigmoid gating and strided-gate fast path."""

import sys
from types import ModuleType

import pytest

# isort: off
import torchada  # noqa: F401
import torch

# isort: on

from vllm_musa.model_executor.layers.layernorm import MusaRMSNormGated


def _reference(x, z, weight, eps, activation):
    xf = x.float()
    zf = z.float()
    wf = weight.float()
    variance = xf.pow(2).mean(dim=-1, keepdim=True)
    out = xf * torch.rsqrt(variance + eps) * wf
    gate = (
        torch.sigmoid(zf) if activation == "sigmoid" else torch.nn.functional.silu(zf)
    )
    return (out * gate).to(x.dtype)


def test_musa_rms_norm_gated_dispatches_sigmoid_with_strided_gate(monkeypatch):
    calls = []

    def _fake_rms_norm_gated(**kwargs):
        calls.append(kwargs)
        return torch.empty_like(kwargs["x"])

    fake_module = ModuleType("vllm_musa.jit_kernel.tilelang.layernorm_gated")
    setattr(fake_module, "rms_norm_gated", _fake_rms_norm_gated)
    monkeypatch.setitem(sys.modules, fake_module.__name__, fake_module)
    norm = object.__new__(MusaRMSNormGated)
    torch.nn.Module.__init__(norm)
    norm.bias = None
    norm.group_size = None
    norm.norm_before_gate = True
    norm.activation = "sigmoid"
    norm.eps = 1e-6
    norm.weight = torch.nn.Parameter(torch.ones(3072, dtype=torch.bfloat16))

    mixed = torch.randn(4, 8192, dtype=torch.bfloat16)
    z = mixed.split([5120, 3072], dim=-1)[1].reshape(4, 24, 128)
    x = torch.randn(4, 24, 128, dtype=torch.bfloat16)
    assert not z.is_contiguous()

    norm.forward_oot(x, z)

    assert len(calls) == 1
    assert calls[0]["activation"] == "sigmoid"
    assert calls[0]["z"] is z


@pytest.mark.skipif(
    not hasattr(torch, "musa") or not torch.musa.is_available(),
    reason="requires MUSA hardware",
)
@pytest.mark.parametrize("activation", ["silu", "sigmoid"])
@pytest.mark.parametrize("rows", [1, 4])
def test_musa_rms_norm_gated_matches_reference(activation, rows):
    from vllm_musa.jit_kernel.tilelang.layernorm_gated import rms_norm_gated

    torch.musa.set_device(0)
    device = torch.device("musa:0")
    heads, head_dim = 24, 128
    mixed = torch.randn(
        rows,
        5120 + heads * head_dim,
        dtype=torch.bfloat16,
        device=device,
    )
    z = mixed.split([5120, heads * head_dim], dim=-1)[1].reshape(rows, heads, head_dim)
    x = torch.randn(rows, heads, head_dim, dtype=torch.bfloat16, device=device)
    weight = torch.randn(head_dim, dtype=torch.bfloat16, device=device)

    out = rms_norm_gated(
        x=x,
        weight=weight,
        bias=None,
        z=z,
        eps=1e-6,
        group_size=None,
        norm_before_gate=True,
        is_rms_norm=True,
        activation=activation,
    )
    ref = _reference(x, z, weight, 1e-6, activation)
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)
