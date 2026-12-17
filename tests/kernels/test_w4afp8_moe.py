from __future__ import annotations

import contextlib

import pytest

from vllm_musa.kernels import packed_fp8_policy as policy

with contextlib.suppress(ModuleNotFoundError):
    __import__("torchada")

import torch

requires_musa = pytest.mark.skipif(
    getattr(torch.version, "musa", None) is None,
    reason="requires leased MUSA hardware",
)


def _pack_int4(weight):
    return (
        (weight[..., ::2].to(torch.int16) & 15)
        | ((weight[..., 1::2].to(torch.int16) & 15) << 4)
    ).to(torch.int8)


def _dynamic_fp8(values, group_size=None):
    if group_size is not None:
        grouped = values.reshape(*values.shape[:-1], -1, group_size)
        return _dynamic_fp8(grouped).reshape_as(values)
    scale = values.float().abs().amax(dim=-1, keepdim=True).clamp_min(1.0e-4) / 448.0
    quantized = (values.float() / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
    return quantized.float() * scale


def _reference_group_sizes(routes, experts, hidden_k, intermediate_k):
    if not policy._masked_capacity(routes, experts):
        return None, None
    return (
        128 if hidden_k <= 256 else None,
        128 if intermediate_k <= 256 else None,
    )


def test_ep8_reference_scale_granularity():
    assert _reference_group_sizes(64 * 6, 48, 512, 256) == (None, 128)
    assert _reference_group_sizes(128 * 6, 48, 512, 256) == (None, 128)
    assert _reference_group_sizes(129 * 6, 48, 512, 256) == (None, None)


def _reference(
    hidden, gateup, down, gateup_scale, down_scale, weights, ids, expert_map
):
    output = torch.zeros_like(hidden, dtype=torch.float32)
    hidden_group_size, inter_group_size = _reference_group_sizes(
        ids.numel(), gateup.shape[0], hidden.shape[1], down.shape[2]
    )
    gateup = gateup.float() * gateup_scale.float().repeat_interleave(128, dim=-1)
    down = down.float() * down_scale.float().repeat_interleave(128, dim=-1)
    quantized_hidden = _dynamic_fp8(hidden, group_size=hidden_group_size)
    for token in range(hidden.shape[0]):
        for selection in range(ids.shape[1]):
            expert = int(ids[token, selection])
            if expert_map is not None:
                expert = int(expert_map[expert])
            if expert < 0:
                continue
            projections = (quantized_hidden[token] @ gateup[expert].T).to(
                torch.bfloat16
            )
            gate, up = projections.float().chunk(2)
            activated = (
                torch.nn.functional.silu(gate.clamp(max=10)) * up.clamp(-10, 10)
            ).to(torch.bfloat16)
            expert_output = (
                _dynamic_fp8(activated, group_size=inter_group_size) @ down[expert].T
            ).to(torch.bfloat16)
            output[token] += expert_output.float() * weights[token, selection]
    return output.to(torch.bfloat16)


def _check_model_k_masked_gemm(k, *, group128):
    import mate
    import torch_musa  # noqa: F401

    # Both recipes encode the same dense activation: per-token uses a unit
    # scale, while group-128 factors out an exactly representable power of two.
    rows = 32
    n = 2 * 2304 if k == 5120 else 5120
    gen = torch.Generator().manual_seed(399)
    values = torch.randint(-2, 3, (1, rows, k), generator=gen).float()
    factors = 2.0 ** torch.randint(-1, 3, (1, k // 128, rows), generator=gen)
    scales = factors.transpose(1, 2)
    dense = values * scales.repeat_interleave(128, dim=-1)
    weights = torch.randint(-3, 4, (1, n, k), generator=gen, dtype=torch.int8)
    expected = dense @ weights.float().transpose(1, 2)
    device = torch.device("musa")
    packed = _pack_int4(weights).to(device)
    weight_scales = torch.ones(1, n, k // 128, dtype=torch.bfloat16, device=device)
    counts = torch.tensor([rows], dtype=torch.int32, device=device)
    if group128:
        x, a_scales, recipe = values, scales, (1, 128)
    else:
        x, a_scales, recipe = dense, torch.ones(1, rows, 1), (1, -1)
    output = torch.empty(1, rows, n, dtype=torch.bfloat16, device=device)
    mate.gemm.masked_moe_gemm_mixed_dtype(
        (x.to(device=device, dtype=torch.float8_e4m3fn), a_scales.to(device)),
        (packed, weight_scales),
        counts,
        output,
        expect_tokens=rows,
        enable_overlap=False,
        signal=None,
        mixed_dtype=mate.gemm.GemmMixedDType.S4FP8,
        backend="mutlass",
        a_quant_recipe=recipe,
        b_quant_recipe=(1, 128),
    )
    actual = output.cpu().float()
    cosine = torch.nn.functional.cosine_similarity(
        actual.flatten(), expected.flatten(), dim=0
    )
    print(f"K={k} N={n} recipe={recipe} cosine={cosine.item():.8f}")
    torch.testing.assert_close(
        actual,
        expected,
        rtol=0.01,
        atol=0.5,
        msg=lambda msg: f"K={k}, recipe={recipe}: {msg}",
    )


@requires_musa
@pytest.mark.parametrize("k", [5120, 2304])
def test_model_k_masked_gemm(k):
    _check_model_k_masked_gemm(k, group128=policy._use_group128(32, k))


def _make_case(tokens, routing):
    generator = torch.Generator().manual_seed(128 + tokens)
    experts, hidden, intermediate = 4, 256, 256
    states = (torch.randn(tokens, hidden, generator=generator) * 0.3).to(torch.bfloat16)
    gateup = torch.randint(
        -8,
        8,
        (experts, 2 * intermediate, hidden),
        generator=generator,
        dtype=torch.int8,
    )
    down = torch.randint(
        -8, 8, (experts, hidden, intermediate), generator=generator, dtype=torch.int8
    )
    gateup_scale = (
        torch.rand(experts, 2 * intermediate, hidden // 128, generator=generator) * 0.01
        + 0.002
    ).to(torch.bfloat16)
    down_scale = (
        torch.rand(experts, hidden, intermediate // 128, generator=generator) * 0.01
        + 0.002
    ).to(torch.bfloat16)
    mapped = routing in ("mapped", "all_remote")
    total_experts = experts * 2 if mapped else experts
    ids = torch.stack(
        [torch.randperm(total_experts, generator=generator)[:2] for _ in range(tokens)]
    ).to(torch.int32)
    if routing == "all_remote":
        ids.remainder_(experts)
    elif routing == "hot_expert":
        ids.zero_()
    weights = torch.softmax(torch.randn(tokens, 2, generator=generator), dim=-1)
    expert_map = (
        torch.cat((torch.full((experts,), -1), torch.arange(experts))).to(torch.int32)
        if mapped
        else None
    )
    expected = _reference(
        states, gateup, down, gateup_scale, down_scale, weights, ids, expert_map
    )
    arguments = [
        states,
        _pack_int4(gateup),
        _pack_int4(down),
        gateup_scale,
        down_scale,
        weights,
        ids,
    ]
    arguments = [value.to("musa") for value in arguments]
    device_map = expert_map.to("musa") if expert_map is not None else None
    return arguments, device_map, expected


@pytest.mark.parametrize("tokens", [1, 8, 16, 17, 65, 257])
@pytest.mark.parametrize("routing", ["local", "mapped", "all_remote", "hot_expert"])
@requires_musa
def test_mate_s4fp8_moe_matches_dynamic_quantized_reference(tokens, routing):
    from vllm_musa.kernels.packed_fp8_moe import w4afp8_moe

    arguments, device_map, expected = _make_case(tokens, routing)
    actual = w4afp8_moe(*arguments, device_map, swiglu_limit=10.0)
    torch.testing.assert_close(actual.cpu(), expected, rtol=0.04, atol=0.008)


@requires_musa
def test_small_masked_capacity_handles_all_six_routes_in_one_expert():
    from vllm_musa.kernels.packed_fp8_moe import w4afp8_moe

    arguments, device_map, expected = _make_case(1, "hot_expert")
    arguments[-1] = arguments[-1].repeat(1, 3)
    arguments[-2] = arguments[-2].repeat(1, 3) / 3

    actual = w4afp8_moe(*arguments, device_map, swiglu_limit=10.0)

    torch.testing.assert_close(actual.cpu(), expected, rtol=0.04, atol=0.008)


@pytest.mark.parametrize("tokens", [1, 17])
@pytest.mark.parametrize("routing", ["mapped", "all_remote", "hot_expert"])
@requires_musa
def test_masked_moe_ignores_nan_poisoned_padding(tokens, routing, monkeypatch):
    from vllm.v1.worker.workspace import WorkspaceManager

    from vllm_musa.kernels import packed_fp8_moe as kernel

    arguments, device_map, expected = _make_case(tokens, routing)
    device = arguments[0].device
    manager = WorkspaceManager(device)
    monkeypatch.setattr(kernel, "_workspace_manager", lambda: manager)
    # Seed the managed backing storage with NaNs before scale initialization.
    allocate = torch.empty

    def poisoned_empty(*args, **kwargs):
        result = allocate(*args, **kwargs)
        if result.dtype == torch.uint8:
            result.fill_(0xFF)
        return result

    monkeypatch.setattr(torch, "empty", poisoned_empty)
    kernel.w4afp8_moe(*arguments, device_map, swiglu_limit=10.0)
    manager.lock()
    actual = kernel.w4afp8_moe(*arguments, device_map, swiglu_limit=10.0)

    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual.cpu(), expected, rtol=0.04, atol=0.008)


@pytest.mark.parametrize("tokens", [2, 17, 65, 257])
@requires_musa
def test_mate_s4fp8_moe_accepts_noncontiguous_hidden_states(tokens):
    from vllm_musa.kernels.packed_fp8_moe import w4afp8_moe

    arguments, device_map, expected = _make_case(tokens, "mapped")
    arguments[0] = arguments[0].T.contiguous().T
    assert not arguments[0].is_contiguous()

    actual = w4afp8_moe(*arguments, device_map, swiglu_limit=10.0)

    assert actual.is_contiguous()
    torch.testing.assert_close(actual.cpu(), expected, rtol=0.04, atol=0.008)


@pytest.mark.parametrize("tokens", [1, 8, 16, 17, 65, 257])
@requires_musa
def test_mate_s4fp8_graph_replay_resets_routing_metadata(tokens):
    from vllm_musa.kernels.packed_fp8_moe import w4afp8_moe

    arguments, device_map, expected = _make_case(tokens, "mapped")
    for _ in range(3):
        w4afp8_moe(*arguments, device_map, swiglu_limit=10.0)
    torch.musa.synchronize()
    graph = torch.musa.MUSAGraph()
    with torch.musa.graph(graph):
        actual = w4afp8_moe(*arguments, device_map, swiglu_limit=10.0)
    graph.replay()
    torch.testing.assert_close(actual.cpu(), expected, rtol=0.04, atol=0.008)
    original_ids = arguments[-1].clone()
    experts = arguments[1].shape[0]
    for hot_expert in (experts, 2 * experts - 1):
        arguments[-1].fill_(hot_expert)
        eager = w4afp8_moe(*arguments, device_map, swiglu_limit=10.0)
        graph.replay()
        torch.testing.assert_close(actual.cpu(), eager.cpu(), rtol=0.04, atol=0.008)
        arguments[-1].zero_()
        graph.replay()
        torch.testing.assert_close(
            actual.cpu(), torch.zeros_like(expected), rtol=0, atol=0
        )
        arguments[-1].copy_(original_ids)
        for _ in range(2):
            graph.replay()
            torch.testing.assert_close(actual.cpu(), expected, rtol=0.04, atol=0.008)


@pytest.mark.parametrize("tokens", [1, 32, 64, 65, 128, 129, 1024])
@requires_musa
def test_ep8_expert_count_boundary_and_workspace_reuse(tokens, monkeypatch):
    from vllm.v1.worker.workspace import WorkspaceManager

    from vllm_musa.kernels import packed_fp8_moe as kernel

    generator = torch.Generator().manual_seed(2048 + tokens)
    experts, hidden, intermediate, topk = 48, 512, 256, 6
    states = (torch.randn(tokens, hidden, generator=generator) * 0.3).to(torch.bfloat16)
    gateup = torch.randint(
        -8,
        8,
        (experts, 2 * intermediate, hidden),
        generator=generator,
        dtype=torch.int8,
    )
    down = torch.randint(
        -8, 8, (experts, hidden, intermediate), generator=generator, dtype=torch.int8
    )
    gateup_scale = (
        torch.rand(experts, 2 * intermediate, hidden // 128, generator=generator) * 0.01
        + 0.002
    ).to(torch.bfloat16)
    down_scale = (
        torch.rand(experts, hidden, intermediate // 128, generator=generator) * 0.01
        + 0.002
    ).to(torch.bfloat16)
    ids = torch.stack(
        [torch.randperm(experts, generator=generator)[:topk] for _ in range(tokens)]
    ).to(torch.int32)
    weights = torch.softmax(torch.randn(tokens, topk, generator=generator), dim=-1)
    expected = _reference(
        states, gateup, down, gateup_scale, down_scale, weights, ids, None
    )
    arguments = [
        value.to("musa")
        for value in (
            states,
            _pack_int4(gateup),
            _pack_int4(down),
            gateup_scale,
            down_scale,
            weights,
            ids,
        )
    ]

    manager = WorkspaceManager(arguments[0].device)
    monkeypatch.setattr(kernel, "_workspace_manager", lambda: manager)
    first = kernel.w4afp8_moe(*arguments, swiglu_limit=10.0)
    manager.lock()
    second = kernel.w4afp8_moe(*arguments, swiglu_limit=10.0)
    torch.testing.assert_close(first.cpu(), expected, rtol=0.04, atol=0.008)
    torch.testing.assert_close(second.cpu(), expected, rtol=0.04, atol=0.008)


@pytest.mark.parametrize("routing", ["mapped", "all_remote", "hot_expert"])
@requires_musa
def test_dsv41_ep8_m256_prefill_and_zero_dummy_expert0(routing):
    from vllm_musa.kernels.packed_fp8_moe import w4afp8_moe

    generator = torch.Generator().manual_seed(4096)
    tokens, experts, total_experts, hidden, intermediate, topk = (
        1024,
        48,
        384,
        5120,
        2304,
        6,
    )
    states = (torch.randn(tokens, hidden, generator=generator) * 0.1).to(torch.bfloat16)
    gateup = torch.randint(
        -8,
        8,
        (experts, 2 * intermediate, hidden),
        generator=generator,
        dtype=torch.int8,
    )
    down = torch.randint(
        -8,
        8,
        (experts, hidden, intermediate),
        generator=generator,
        dtype=torch.int8,
    )
    gateup_scale = (
        torch.rand(experts, 2 * intermediate, hidden // 128, generator=generator) * 0.01
        + 0.002
    ).to(torch.bfloat16)
    down_scale = (
        torch.rand(experts, hidden, intermediate // 128, generator=generator) * 0.01
        + 0.002
    ).to(torch.bfloat16)
    # Local rank owns global experts [48, 96).
    expert_map = torch.full((total_experts,), -1, dtype=torch.int32)
    expert_map[48:96] = torch.arange(experts, dtype=torch.int32)
    ids = (
        torch.arange(tokens * topk, dtype=torch.int32).reshape(tokens, topk) * 37
    ) % total_experts
    if routing == "all_remote":
        ids = ids % 48
    elif routing == "hot_expert":
        ids = (
            torch.arange(topk, dtype=torch.int32).unsqueeze(0).expand(tokens, topk) + 48
        )
    weights = torch.softmax(torch.randn(tokens, topk, generator=generator), dim=-1)
    expected = _reference(
        states, gateup, down, gateup_scale, down_scale, weights, ids, expert_map
    )
    actual = w4afp8_moe(
        states.to("musa"),
        _pack_int4(gateup).to("musa"),
        _pack_int4(down).to("musa"),
        gateup_scale.to("musa"),
        down_scale.to("musa"),
        weights.to("musa"),
        ids.to("musa"),
        expert_map.to("musa"),
        swiglu_limit=10.0,
    )
    if routing == "hot_expert":
        baseline_m128 = w4afp8_moe(
            states.to("musa"),
            _pack_int4(gateup).to("musa"),
            _pack_int4(down).to("musa"),
            gateup_scale.to("musa"),
            down_scale.to("musa"),
            weights.to("musa"),
            ids.to("musa"),
            expert_map.to("musa"),
            swiglu_limit=10.0,
            ragged_alignment=128,
        )
        torch.testing.assert_close(actual.cpu(), baseline_m128.cpu(), rtol=0, atol=0)
    # 6-expert BF16 accumulation at K=5120/2304 reaches 0.0117 max abs diff vs CPU
    # FP32-summed reference (identical on M128 and M256; p99.99 = 0.0068).
    torch.testing.assert_close(actual.cpu(), expected, rtol=0.04, atol=0.012)


if __name__ == "__main__":
    # Release qualification: check both recipes independently of serving policy.
    failures = []
    for k in (5120, 2304):
        for group128 in (False, True):
            try:
                _check_model_k_masked_gemm(k, group128=group128)
            except AssertionError as exc:
                failures.append(str(exc))
    if failures:
        raise SystemExit("\n".join(failures))
