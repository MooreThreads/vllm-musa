"""Routed MATE FP4FP8 parity, including experts with partially filled M256 tiles."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

pytestmark = pytest.mark.skipif(
    getattr(torch.version, "musa", None) is None, reason="requires MUSA"
)


def _weights():
    # Set the path to exercise the exact DSV4.1 projections. The default
    # synthetic case uses the same packed nibbles and per-row group32 scales.
    model = os.getenv("DSV41_MXFP4_CHECKPOINT")
    tensors = []
    if model:
        from safetensors import safe_open

        with safe_open(
            Path(model) / "model-00003-of-00048.safetensors", framework="pt"
        ) as shard:
            for proj in ("w1", "w3", "w2"):
                keys = [f"layers.0.ffn.experts.{e}.{proj}" for e in range(2)]
                tensors.append(
                    tuple(
                        torch.stack(
                            [
                                shard.get_tensor(f"{k}.{suffix}").view(dtype)
                                for k in keys
                            ]
                        )
                        for suffix, dtype in (
                            ("weight", torch.int8),
                            ("scale", torch.uint8),
                        )
                    )
                )
    else:
        rng = torch.Generator().manual_seed(18)
        for n, k in ((288, 512), (288, 512), (512, 288)):
            tensors.append(
                (
                    torch.randint(
                        -128, 128, (2, n, k // 2), dtype=torch.int8, generator=rng
                    ),
                    torch.randint(
                        118, 123, (2, n, k // 32), dtype=torch.uint8, generator=rng
                    ),
                )
            )
    return tensors


def _dequant(packed, scales):
    positive = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
    lut = torch.cat([positive, -positive])
    codes = torch.stack((packed & 15, (packed >> 4) & 15), dim=-1)
    values = lut[codes.long()].flatten(-2)
    return values * torch.exp2(scales.float() - 127).repeat_interleave(32, dim=-1)


def _activation(x):
    scale = x.float().abs().amax(-1, keepdim=True).clamp_min(1e-4) / 448
    return (x.float() / scale).clamp(-448, 448).to(torch.float8_e4m3fn).float() * scale


@pytest.mark.parametrize("use_expert_map", [True, False], ids=["ep_map", "no_map"])
@pytest.mark.parametrize("tokens", [8, 137, 2048])
def test_routed_fp4(tokens, use_expert_map):
    from vllm_musa.kernels.packed_fp8_moe import mxfp4_moe
    from vllm_musa.model_executor.layers.quantization.mxfp4 import factor_fp4_scales

    (w1, s1), (w3, s3), (w2, s2) = _weights()
    w13, s13 = torch.cat([w1, w3], dim=1), torch.cat([s1, s3], dim=1)
    x = torch.randn(tokens, w2.shape[1], generator=torch.Generator().manual_seed(19))
    x = (0.25 * x).bfloat16()
    num_global = 3 if use_expert_map else 2
    global_to_local = (0, 2) if use_expert_map else (0, 1)
    ids = (torch.arange(tokens)[:, None] + torch.arange(2)) % num_global
    weights = torch.tensor([0.25, 0.75]).expand(tokens, 2)
    expected = torch.zeros_like(x, dtype=torch.float32)
    for local_id, global_id in enumerate(global_to_local):
        selected, slot = torch.where(ids == global_id)
        gateup = _activation(x[selected]) @ _dequant(w13[local_id], s13[local_id]).T
        gate, up = gateup.bfloat16().float().chunk(2, dim=-1)
        inter = torch.nn.functional.silu(gate.clamp(max=10)) * up.clamp(-10, 10)
        down = _activation(inter.bfloat16()) @ _dequant(w2[local_id], s2[local_id]).T
        expected[selected] += down.bfloat16().float() * weights[selected, slot, None]

    expert_map = torch.tensor([0, -1, 1], device="musa") if use_expert_map else None
    actual = (
        mxfp4_moe(
            x.musa(),
            w13.musa(),
            w2.musa(),
            *factor_fp4_scales(s13.musa()),
            *factor_fp4_scales(s2.musa()),
            weights.musa(),
            ids.int().musa(),
            expert_map,
            swiglu_limit=10.0,
        )
        .float()
        .cpu()
    )
    rel_l2 = (actual - expected).norm() / expected.norm()
    print(f"tokens={tokens} map={use_expert_map} relative_l2={rel_l2.item():.6f}")
    assert torch.isfinite(actual).all()
    assert rel_l2 < 0.02


@pytest.mark.parametrize("tokens", [137, 2048])
def test_routed_fp4_all_remote_ep_rank_returns_zeros_in_eager_and_graph_capture(
    tokens, monkeypatch
):
    import mate.gemm

    from vllm_musa.kernels.packed_fp8_moe import mxfp4_moe
    from vllm_musa.model_executor.layers.quantization.mxfp4 import factor_fp4_scales

    (w1, s1), (w3, s3), (w2, s2) = _weights()
    w13, s13 = torch.cat([w1, w3], dim=1), torch.cat([s1, s3], dim=1)
    x = (
        0.25
        * torch.randn(tokens, w2.shape[1], generator=torch.Generator().manual_seed(23))
    ).bfloat16()
    x_gpu = x.musa()
    w13_gpu, w2_gpu = w13.musa(), w2.musa()
    s13_res, s13_epi = factor_fp4_scales(s13.musa())
    s2_res, s2_epi = factor_fp4_scales(s2.musa())
    # Route every token to remote global expert 1 (mapped to -1 on this rank).
    ids = torch.ones((tokens, 2), dtype=torch.int32, device="musa")
    weights = torch.full((tokens, 2), 0.5, device="musa")
    expert_map = torch.tensor([0, -1, 1], dtype=torch.int32, device="musa")

    recorded_shapes = []
    recorded_eager_heads = []
    real_ragged = mate.gemm.ragged_moe_gemm_mixed_dtype

    def wrapped_ragged(input_a, input_b, ragged_tokens_info, *args, **kwargs):
        recorded_shapes.append(int(input_a[0].shape[0]))
        recorded_eager_heads.append(ragged_tokens_info[::256].cpu().tolist())
        return real_ragged(input_a, input_b, ragged_tokens_info, *args, **kwargs)

    monkeypatch.setattr(mate.gemm, "ragged_moe_gemm_mixed_dtype", wrapped_ragged)
    actual = mxfp4_moe(
        x_gpu,
        w13_gpu,
        w2_gpu,
        s13_res,
        s13_epi,
        s2_res,
        s2_epi,
        weights,
        ids,
        expert_map,
        swiglu_limit=10.0,
    )
    assert recorded_shapes == [256, 256]
    assert recorded_eager_heads == [[0], [0]]
    assert torch.equal(actual.cpu(), torch.zeros_like(x))

    # Graph capture keeps static full_rows and marks tail M256 tile heads -1 on device.
    full_rows = (((tokens * 2 + 2 * 255) + 255) // 256) * 256
    captured_indices_views = []

    def capture_ragged(input_a, input_b, ragged_tokens_info, *args, **kwargs):
        captured_indices_views.append(ragged_tokens_info)
        return real_ragged(input_a, input_b, ragged_tokens_info, *args, **kwargs)

    monkeypatch.setattr(mate.gemm, "ragged_moe_gemm_mixed_dtype", capture_ragged)
    torch.musa.synchronize()
    graph = torch.musa.MUSAGraph()
    with torch.musa.graph(graph):
        captured = mxfp4_moe(
            x_gpu,
            w13_gpu,
            w2_gpu,
            s13_res,
            s13_epi,
            s2_res,
            s2_epi,
            weights,
            ids,
            expert_map,
            swiglu_limit=10.0,
        )
    monkeypatch.setattr(mate.gemm, "ragged_moe_gemm_mixed_dtype", real_ragged)
    assert [int(v.shape[0]) for v in captured_indices_views] == [full_rows, full_rows]
    graph.replay()
    for view in captured_indices_views:
        heads = view[::256].cpu().tolist()
        assert len(heads) == full_rows // 256
        assert heads[0] == 0
        assert all(h == -1 for h in heads[1:])
    assert torch.equal(captured.cpu(), torch.zeros_like(x))
    ids.zero_()
    eager_local = mxfp4_moe(
        x_gpu,
        w13_gpu,
        w2_gpu,
        s13_res,
        s13_epi,
        s2_res,
        s2_epi,
        weights,
        ids,
        expert_map,
        swiglu_limit=10.0,
    )
    graph.replay()
    torch.testing.assert_close(captured.cpu(), eager_local.cpu(), rtol=0, atol=0)


def test_lossless_row_scale_factoring():
    from vllm_musa.model_executor.layers.quantization.mxfp4 import factor_fp4_scales

    codes = torch.tensor([[110, 124], [100, 100]], dtype=torch.uint8)
    residual, epilogue = factor_fp4_scales(codes.musa())
    restored = torch.exp2(residual.float().cpu() - 127) * epilogue.cpu()[:, None]
    torch.testing.assert_close(
        restored, torch.exp2(codes.float() - 127), atol=0, rtol=0
    )
    for bad in ([109, 124], [254, 255]):
        with pytest.raises(ValueError):
            factor_fp4_scales(torch.tensor([bad], dtype=torch.uint8, device="musa"))


def test_tp8_expert_partition_needs_no_padding():
    from vllm_musa.model_executor.layers.quantization.mxfp4 import MusaMxfp4MoEMethod

    # TP8 splits the official 2304-wide intermediate dimension into 288.
    method = MusaMxfp4MoEMethod.__new__(MusaMxfp4MoEMethod)
    assert method.maybe_roundup_sizes(5120, 288, torch.bfloat16, None) == (5120, 288)
    with pytest.raises(ValueError, match="groups of 32"):
        method.maybe_roundup_sizes(5120, 287, torch.bfloat16, None)


def test_mxfp4_masked_workspace_uses_tight_policy_capacity():
    from vllm.v1.worker.workspace import WorkspaceManager

    from vllm_musa.kernels import packed_fp8_moe as kernel
    from vllm_musa.kernels.packed_fp8_policy import _masked_capacity, _max_masked_routes

    device = torch.device("musa")
    manager = WorkspaceManager(device)
    views = kernel._masked_workspace(
        manager, device, experts=48, topk=6, hidden=512, intermediate=256, fp4=True
    )
    expected_capacity = _masked_capacity(_max_masked_routes(48, fp4=True), 48, fp4=True)
    assert expected_capacity == 384
    assert views[4].numel() == 48 * expected_capacity
    assert views[5].numel() == 48 * expected_capacity * 512
