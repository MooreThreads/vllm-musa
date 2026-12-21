# SPDX-License-Identifier: Apache-2.0
"""MUSA GDN prefill conv+SiLU+Q/K L2Norm fusion tests."""

import types

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not (hasattr(torch, "musa") and torch.musa.is_available()),
    reason="requires a MUSA device",
)


def _api():
    from mate.gdn_kernels.tilelang.gdn_l2norm import gdn_l2norm_

    from vllm_musa.jit_kernel.tilelang.causal_conv1d import (
        musa_tilelang_causal_conv1d_fn,
        musa_tilelang_causal_conv1d_fn_l2norm,
    )

    return (
        musa_tilelang_causal_conv1d_fn,
        musa_tilelang_causal_conv1d_fn_l2norm,
        gdn_l2norm_,
    )


def _check_case(
    *,
    dim: int,
    q_dim: int,
    seq_lens: tuple[int, ...],
    init: tuple[bool, ...],
    inject_nonfinite: bool = False,
) -> None:
    baseline_conv, fused_conv, gdn_l2norm_ = _api()
    torch.manual_seed(100080)
    device = torch.device("musa")
    torch.musa.set_device(0)
    total = sum(seq_lens)

    x = torch.randn((total, dim), dtype=torch.bfloat16, device=device)
    if inject_nonfinite:
        x[3, 1234 % dim] = float("nan")
        x[min(total - 1, 7), (2 * q_dim + 77) % dim] = float("inf")
        x[min(total - 1, 11), (q_dim + 19) % dim] = float("-inf")
    weight = torch.randn((dim, 4), dtype=torch.bfloat16, device=device) * 0.25
    bias = torch.randn((dim,), dtype=torch.bfloat16, device=device) * 0.1
    state0 = torch.randn((len(seq_lens), dim, 3), dtype=torch.bfloat16, device=device)
    state_base = state0.clone()
    state_fused = state0.clone()
    cache_indices = torch.arange(len(seq_lens), dtype=torch.int32, device=device)
    has_initial = torch.tensor(init, dtype=torch.bool, device=device)
    qsl_cpu = torch.tensor(
        [0, *torch.tensor(seq_lens).cumsum(0).tolist()], dtype=torch.int32
    )
    qsl = qsl_cpu.to(device)
    metadata = types.SimpleNamespace(non_spec_query_start_loc_cpu=qsl_cpu)

    base = baseline_conv(
        x.transpose(0, 1),
        weight,
        bias,
        state_base,
        qsl,
        cache_indices=cache_indices,
        has_initial_state=has_initial,
        activation="silu",
        metadata=metadata,
    ).transpose(0, 1)
    heads = q_dim // 128
    q = base[:, :q_dim].view(total, heads, 128).unsqueeze(0)
    k = base[:, q_dim : 2 * q_dim].view(total, heads, 128).unsqueeze(0)
    gdn_l2norm_(q)
    gdn_l2norm_(k)

    fused = fused_conv(
        x.transpose(0, 1),
        weight,
        bias,
        state_fused,
        qsl,
        cache_indices,
        has_initial_state=has_initial,
        activation="silu",
        qk_l2norm_dim=2 * q_dim,
        qk_l2norm_head_dim=128,
        metadata=metadata,
    )
    assert fused is not None
    fused = fused.transpose(0, 1)
    torch.musa.synchronize()

    assert torch.equal(torch.isfinite(base), torch.isfinite(fused))
    assert torch.allclose(
        base.float(), fused.float(), atol=8e-3, rtol=8e-3, equal_nan=True
    )
    assert torch.equal(state_base, state_fused)


@pytest.mark.parametrize(
    "dim,q_dim,seq_lens,init,inject_nonfinite",
    [
        (
            8192,
            2048,
            (33, 17, 1, 2, 3, 7, 15, 16, 31),
            (True, False, True, True, False, True, False, True, False),
            False,
        ),
        (2048, 512, (48, 31, 2, 16), (False, False, False, False), False),
        (
            1280,
            256,
            (48, 33, 1, 15, 16, 17),
            (True, False, True, False, True, True),
            False,
        ),
        (2048, 512, (35, 19), (True, True), True),
    ],
)
def test_fused_conv_parity(
    dim: int,
    q_dim: int,
    seq_lens: tuple[int, ...],
    init: tuple[bool, ...],
    inject_nonfinite: bool,
) -> None:
    _check_case(
        dim=dim,
        q_dim=q_dim,
        seq_lens=seq_lens,
        init=init,
        inject_nonfinite=inject_nonfinite,
    )


def test_fused_conv_fail_closed_guards() -> None:
    _, fused_conv, _ = _api()
    device = torch.device("musa")
    x = torch.zeros((1, 2048), dtype=torch.bfloat16, device=device).transpose(0, 1)
    weight = torch.zeros((2048, 4), dtype=torch.bfloat16, device=device)
    state = torch.zeros((1, 2048, 3), dtype=torch.bfloat16, device=device)
    qsl = torch.tensor([0, 1], dtype=torch.int32, device=device)
    cache = torch.zeros((1,), dtype=torch.int32, device=device)

    assert (
        fused_conv(
            x,
            weight,
            None,
            state,
            qsl,
            cache,
            qk_l2norm_dim=1024,
            qk_l2norm_head_dim=128,
        )
        is not None
    )
    assert (
        fused_conv(
            x.float(),
            weight.float(),
            None,
            state.float(),
            qsl,
            cache,
            qk_l2norm_dim=1024,
            qk_l2norm_head_dim=128,
        )
        is None
    )
    assert (
        fused_conv(
            x,
            weight,
            None,
            state,
            qsl,
            cache,
            qk_l2norm_dim=128,
            qk_l2norm_head_dim=128,
        )
        is None
    )
    assert (
        fused_conv(
            x,
            weight,
            None,
            state,
            qsl,
            cache,
            activation="relu",
            qk_l2norm_dim=1024,
            qk_l2norm_head_dim=128,
        )
        is None
    )


def test_fused_conv_rejects_non_128_wide_qk_heads() -> None:
    _, fused_conv, _ = _api()
    device = torch.device("musa")
    x = torch.zeros((1, 2048), dtype=torch.bfloat16, device=device).transpose(0, 1)
    weight = torch.zeros((2048, 4), dtype=torch.bfloat16, device=device)
    state = torch.zeros((1, 2048, 3), dtype=torch.bfloat16, device=device)
    qsl = torch.tensor([0, 1], dtype=torch.int32, device=device)
    cache = torch.zeros((1,), dtype=torch.int32, device=device)

    assert (
        fused_conv(
            x,
            weight,
            None,
            state,
            qsl,
            cache,
            qk_l2norm_dim=1024,
            qk_l2norm_head_dim=64,
        )
        is None
    )


def test_fused_conv_graph_capture_replay() -> None:
    _, fused_conv, _ = _api()
    device = torch.device("musa")
    dim, q_dim, tokens = 2048, 512, 32
    torch.manual_seed(100080)
    x = torch.randn((tokens, dim), dtype=torch.bfloat16, device=device)
    weight = torch.randn((dim, 4), dtype=torch.bfloat16, device=device) * 0.25
    bias = torch.randn((dim,), dtype=torch.bfloat16, device=device) * 0.1
    state0 = torch.randn((1, dim, 3), dtype=torch.bfloat16, device=device)
    qsl_cpu = torch.tensor([0, tokens], dtype=torch.int32)
    qsl = qsl_cpu.to(device)
    cache = torch.zeros((1,), dtype=torch.int32, device=device)
    has_initial = torch.tensor([True], dtype=torch.bool, device=device)
    metadata = types.SimpleNamespace(non_spec_query_start_loc_cpu=qsl_cpu)

    # Compile before capture.
    fused_conv(
        x.transpose(0, 1),
        weight,
        bias,
        state0.clone(),
        qsl,
        cache,
        has_initial_state=has_initial,
        activation="silu",
        qk_l2norm_dim=2 * q_dim,
        qk_l2norm_head_dim=128,
        metadata=metadata,
    )
    torch.musa.synchronize()

    graph = torch.musa.CUDAGraph()
    x_static = x.clone()
    state_static = state0.clone()
    with torch.musa.graph(graph):
        captured = fused_conv(
            x_static.transpose(0, 1),
            weight,
            bias,
            state_static,
            qsl,
            cache,
            has_initial_state=has_initial,
            activation="silu",
            qk_l2norm_dim=2 * q_dim,
            qk_l2norm_head_dim=128,
            metadata=metadata,
        )
    assert captured is not None

    x_new = torch.randn_like(x)
    state_new = torch.randn_like(state0)
    x_static.copy_(x_new)
    state_static.copy_(state_new)
    graph.replay()
    torch.musa.synchronize()

    state_eager = state_new.clone()
    eager = fused_conv(
        x_new.transpose(0, 1),
        weight,
        bias,
        state_eager,
        qsl,
        cache,
        has_initial_state=has_initial,
        activation="silu",
        qk_l2norm_dim=2 * q_dim,
        qk_l2norm_head_dim=128,
        metadata=metadata,
    )
    assert eager is not None
    assert torch.equal(captured, eager)
    assert torch.equal(state_static, state_eager)
