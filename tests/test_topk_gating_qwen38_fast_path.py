# SPDX-License-Identifier: Apache-2.0
"""Focused coverage for the Qwen3.8 E=512/top-k=10 router fast path."""

from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
KERNEL = ROOT / "vllm_musa/jit_kernel/csrc/topk/topk_gating.mu"


def _reference(
    logits,
    topk: int = 10,
    *,
    renormalize: bool = True,
):
    torch = pytest.importorskip("torch")
    masked = -1.0e38
    values = logits.float().cpu()
    values = torch.where(torch.isnan(values), masked, values)
    values = torch.where(torch.isneginf(values), masked, values)
    values = values.clamp_min(masked)

    # torch.sort is stable, so equal logits use the same lower-expert-id tie
    # break as the MUSA kernel.
    ids = torch.argsort(values, dim=-1, descending=True, stable=True)[:, :topk]
    selected = values.gather(1, ids)
    if renormalize:
        row_max = selected[:, :1]
        finite = row_max > masked
        weights = torch.where(
            finite & (selected > masked),
            torch.exp(selected - row_max),
            torch.zeros_like(selected),
        )
        denominator = weights.sum(dim=-1, keepdim=True)
        weights = torch.where(
            denominator > 0,
            weights / denominator.clamp_min(torch.finfo(weights.dtype).tiny),
            torch.zeros_like(weights),
        )
    else:
        probabilities = torch.softmax(values, dim=-1)
        weights = probabilities.gather(1, ids)
    return ids.int(), weights.float()


def _assert_matches_reference(logits, *, renormalize: bool = True) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchada")
    if not (hasattr(torch, "musa") and torch.musa.is_available()):
        pytest.skip("MUSA hardware required")

    from vllm_musa.jit_kernel.csrc.topk import topk_softmax

    device = torch.device("musa")
    rows = logits.shape[0]
    out_weights = torch.empty((rows, 10), device=device, dtype=torch.float32)
    out_ids = torch.empty((rows, 10), device=device, dtype=torch.int32)
    topk_softmax(
        out_weights,
        out_ids,
        logits.to(device=device, dtype=torch.bfloat16),
        renormalize=renormalize,
    )
    torch.musa.synchronize()

    ref_ids, ref_weights = _reference(logits, renormalize=renormalize)
    assert torch.equal(out_ids.cpu(), ref_ids)
    torch.testing.assert_close(
        out_weights.cpu(), ref_weights, atol=1.0e-5, rtol=1.0e-5
    )


def test_qwen38_e512_topk10_dispatch_is_fail_closed() -> None:
    source = KERNEL.read_text(encoding="utf-8")
    assert "topk_softmax_bf16_e512_no_bias_renorm_packed_key_kernel<10>" in source
    assert (
        "topk == 10 && renormalize && !has_correction_bias &&\n"
        "                 moe_softcapping <= 0.0f"
    ) in source
    assert "topk == 10 && !has_correction_bias && moe_softcapping <= 0.0f" not in source
    assert "NumExperts = 512;" in source
    assert "static_cast<uint32_t>(511 - expert)" in source


def test_qwen38_e512_topk10_matches_unique_logits() -> None:
    torch = pytest.importorskip("torch")
    generator = torch.Generator().manual_seed(100075)
    base = torch.arange(-256, 256, dtype=torch.float32).to(torch.bfloat16)
    rows = []
    for _ in range(37):
        rows.append(base[torch.randperm(512, generator=generator)])
    _assert_matches_reference(torch.stack(rows))


def test_qwen38_e512_topk10_matches_ties_and_masked_values() -> None:
    torch = pytest.importorskip("torch")
    cases = []

    cases.append(torch.zeros((19, 512), dtype=torch.bfloat16))

    masked = torch.full((5, 512), float("-inf"), dtype=torch.bfloat16)
    masked[0, [503, 17, 300, 4, 18, 499, 250, 100, 7, 44]] = (
        torch.tensor([9, 8, 7, 6, 5, 4, 3, 2, 1, 0]).to(torch.bfloat16)
    )
    masked[1, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]] = 1
    masked[2, [300, 4, 77]] = torch.tensor([3, 3, 2]).to(torch.bfloat16)
    masked[3, [10, 11, 12]] = torch.tensor(
        [float("-inf"), float("nan"), -500.0]
    ).to(torch.bfloat16)
    masked[4, [20, 30, 40]] = torch.tensor([-2.0e38, -1.0e38, -1.1e38]).to(
        torch.bfloat16
    )
    cases.append(masked)

    _assert_matches_reference(torch.cat(cases, dim=0))


def test_qwen38_e512_topk10_unrenormalized_falls_back_correctly() -> None:
    torch = pytest.importorskip("torch")
    generator = torch.Generator().manual_seed(100076)
    base = torch.arange(-256, 256, dtype=torch.float32).to(torch.bfloat16)
    logits = torch.stack(
        [base[torch.randperm(512, generator=generator)] for _ in range(7)]
    )
    _assert_matches_reference(logits, renormalize=False)
