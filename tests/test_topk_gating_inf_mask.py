# SPDX-License-Identifier: Apache-2.0
"""Source and MUSA kernel tests for topk_gating.mu -inf / extreme-negative masking."""

from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
KERNEL = ROOT / "vllm_musa/jit_kernel/csrc/topk/topk_gating.mu"


def test_topk_gating_uses_two_tier_finite_sentinels() -> None:
    source = KERNEL.read_text(encoding="utf-8")
    assert "-10000.0f" not in source
    assert "constexpr float kMaskedLogit = -1.0e38f;" in source
    assert "constexpr float kFloatMinimum = -FLT_MAX;" in source
    assert "sanitize_logit(" in source


@pytest.mark.parametrize("num_experts", [64, 128, 256, 512, 1024])
@pytest.mark.parametrize("is_softmax", [True, False])
@pytest.mark.parametrize("renormalize", [True, False])
def test_topk_gating_musa_unique_experts_under_inf_and_extreme_negatives(
    num_experts: int, is_softmax: bool, renormalize: bool
) -> None:
    pytest.importorskip("torchada")
    torch = pytest.importorskip("torch")
    if not (hasattr(torch, "musa") and torch.musa.is_available()):
        pytest.skip("MUSA hardware required")

    from vllm_musa.jit_kernel.csrc.topk import _topk_sigmoid_impl, _topk_softmax_impl

    device = torch.device("musa")
    topk = 8
    # Row 0: only 3 finite logits, rest -inf -> must still pick 8 unique experts.
    # Row 1: extreme negative logits (-25000, -50000) + -inf -> must preserve order.
    # Row 2: all -inf -> must pick [0..7] uniquely with finite zero weights.
    logits = torch.full(
        (3, num_experts), float("-inf"), dtype=torch.float32, device=device
    )
    logits[0, 5] = 3.0
    logits[0, 17] = 1.5
    logits[0, 42] = -2.0

    # Non-monotonic expert indices (19, 42, 5) ensure neither ascending nor
    # descending index order can masquerade as value-sorted selection.
    logits[1, 19] = -15000.0
    logits[1, 42] = -25000.0
    logits[1, 5] = -50000.0

    for dtype in (torch.float32, torch.bfloat16, torch.float16):
        inp = logits.to(dtype)
        weights = torch.empty((3, topk), dtype=torch.float32, device=device)
        ids = torch.empty((3, topk), dtype=torch.int32, device=device)

        if is_softmax:
            _topk_softmax_impl(weights, ids, inp, renormalize=renormalize)
        else:
            _topk_sigmoid_impl(weights, ids, inp, renormalize=renormalize)
        torch.musa.synchronize()

        assert torch.isfinite(weights).all()
        ids_cpu = ids.cpu().tolist()
        for r in range(3):
            assert len(set(ids_cpu[r])) == topk, (
                f"duplicate experts selected for E={num_experts} "
                f"dtype={dtype}: {ids_cpu[r]}"
            )
            assert all(0 <= eid < num_experts for eid in ids_cpu[r])
        assert ids_cpu[0][:3] == [5, 17, 42]
        if dtype == torch.float32:
            assert ids_cpu[1][:3] == [19, 42, 5]
        assert ids_cpu[2] == list(range(topk))
        assert torch.equal(weights[2], torch.zeros_like(weights[2]))


def test_topk_gating_musa_combined_shared1_unique_under_inf() -> None:
    pytest.importorskip("torchada")
    torch = pytest.importorskip("torch")
    if not (hasattr(torch, "musa") and torch.musa.is_available()):
        pytest.skip("MUSA hardware required")

    from vllm_musa.jit_kernel.csrc.topk import _topk_softmax_impl

    device = torch.device("musa")
    logits = torch.full((2, 257), float("-inf"), dtype=torch.bfloat16, device=device)
    logits[0, 10] = 2.0
    logits[0, 200] = 1.0
    logits[0, 256] = 0.5
    logits[1, 256] = -1.0

    weights = torch.empty((2, 9), dtype=torch.float32, device=device)
    ids = torch.empty((2, 9), dtype=torch.int32, device=device)
    _topk_softmax_impl(
        weights, ids, logits, renormalize=True, num_fused_shared_experts=1
    )
    torch.musa.synchronize()

    assert torch.isfinite(weights).all()
    ids_cpu = ids.cpu().tolist()
    for r in range(2):
        assert len(set(ids_cpu[r])) == 9
        assert ids_cpu[r][-1] == 256
    assert ids_cpu[0][:2] == [10, 200]
