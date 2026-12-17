# SPDX-License-Identifier: Apache-2.0
"""Source and MUSA execution tests for DeepGEMM TileLang preprocess block_m=1."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PREPROCESS = ROOT / "vllm_musa/jit_kernel/tilelang/deep_gemm_contig_preprocess.py"


def test_every_prim_func_builder_in_deep_gemm_preprocess_is_tilelang_jit_wrapped() -> (
    None
):
    tree = ast.parse(PREPROCESS.read_text(encoding="utf-8"))
    prim_builders = []
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef):
            continue
        has_prim_func = any(
            isinstance(child, ast.FunctionDef)
            and any(
                isinstance(dec, ast.Attribute) and dec.attr == "prim_func"
                for dec in child.decorator_list
            )
            for child in ast.walk(node)
        )
        if not has_prim_func:
            continue
        prim_builders.append(node.name)
        decorator_names = []
        for dec in node.decorator_list:
            target = dec.func if isinstance(dec, ast.Call) else dec
            if isinstance(target, ast.Attribute):
                decorator_names.append(target.attr)
        assert "lru_cache" in decorator_names, f"{node.name} missing @lru_cache"
        assert "jit" in decorator_names, f"{node.name} missing @tilelang.jit"

    assert "_prefix_counts_no_pad_kernel" in prim_builders


@pytest.mark.parametrize("num_tokens", [8, 256])
def test_deep_gemm_contig_preprocess_musa_block_m_1_bf16_and_fp8(
    num_tokens: int,
) -> None:
    pytest.importorskip("torchada")
    torch = pytest.importorskip("torch")
    if not (hasattr(torch, "musa") and torch.musa.is_available()):
        pytest.skip("MUSA hardware required")

    from vllm_musa.jit_kernel.tilelang.deep_gemm_contig_preprocess import (
        deep_gemm_contig_preprocess_bf16_tilelang,
        deep_gemm_contig_preprocess_fp8_tilelang,
    )

    torch.manual_seed(7)
    device = torch.device("musa")
    hidden = 2048
    topk = 8
    num_experts = 16
    block_m = 1
    total_slots = num_tokens * topk

    hidden_states = torch.randn(
        (num_tokens, hidden), dtype=torch.bfloat16, device=device
    )
    topk_ids = torch.randint(
        -1, num_experts, (num_tokens, topk), dtype=torch.int32, device=device
    )

    ref_counts = torch.zeros((num_experts,), dtype=torch.int32, device=device)
    for eid in range(num_experts):
        ref_counts[eid] = int((topk_ids == eid).sum().item())

    # BF16 block_m == 1
    out_bf16 = torch.zeros((total_slots, hidden), dtype=torch.bfloat16, device=device)
    m_indices = torch.full((total_slots,), -1, dtype=torch.int32, device=device)
    src2dst = torch.full((total_slots,), -1, dtype=torch.int32, device=device)
    combine_ids = torch.full_like(topk_ids, -1)
    counts = torch.zeros((num_experts,), dtype=torch.int32, device=device)
    cursor = torch.zeros((num_experts,), dtype=torch.int32, device=device)

    deep_gemm_contig_preprocess_bf16_tilelang(
        hidden_states,
        topk_ids,
        out_bf16,
        m_indices,
        src2dst,
        combine_ids,
        counts,
        cursor,
        num_experts,
        block_m,
    )
    torch.musa.synchronize()
    assert torch.equal(counts, ref_counts)
    valid_slots = int(ref_counts.sum().item())
    valid_mask = topk_ids.reshape(-1) >= 0
    dst_positions = src2dst[valid_mask]
    assert int(dst_positions.min().item()) >= 0
    assert int(dst_positions.max().item()) < valid_slots
    assert int(dst_positions.unique().numel()) == valid_slots
    for slot_idx in torch.nonzero(valid_mask, as_tuple=False).flatten().tolist():
        tok = slot_idx // topk
        dst = int(src2dst[slot_idx].item())
        eid = int(topk_ids.reshape(-1)[slot_idx].item())
        assert int(m_indices[dst].item()) == eid
        assert torch.equal(out_bf16[dst], hidden_states[tok])

    # FP8 block_m == 1
    out_fp8 = torch.zeros(
        (total_slots, hidden), dtype=torch.float8_e4m3fn, device=device
    )
    out_scale = torch.zeros(
        (total_slots, hidden // 128), dtype=torch.float32, device=device
    )
    m_indices.fill_(-1)
    src2dst.fill_(-1)
    combine_ids.fill_(-1)
    counts.zero_()
    cursor.zero_()

    deep_gemm_contig_preprocess_fp8_tilelang(
        hidden_states,
        topk_ids,
        out_fp8,
        out_scale,
        m_indices,
        src2dst,
        combine_ids,
        counts,
        cursor,
        num_experts,
        block_m,
    )
    torch.musa.synchronize()
    assert torch.equal(counts, ref_counts)
    dst_positions_fp8 = src2dst[valid_mask]
    assert int(dst_positions_fp8.unique().numel()) == valid_slots


def test_deep_gemm_contig_preprocess_musa_gt1024_experts_populates_counts() -> None:
    pytest.importorskip("torchada")
    torch = pytest.importorskip("torch")
    if not (hasattr(torch, "musa") and torch.musa.is_available()):
        pytest.skip("MUSA hardware required")

    from vllm_musa.jit_kernel.tilelang.deep_gemm_contig_preprocess import (
        deep_gemm_contig_preprocess_bf16_tilelang,
        deep_gemm_contig_preprocess_fp8_tilelang,
    )

    torch.manual_seed(11)
    device = torch.device("musa")
    num_tokens = 8
    hidden = 2048
    topk = 8
    num_experts = 1040
    block_m = 64
    num_slots = num_tokens * topk
    max_padded_rows = num_slots + num_experts * block_m

    hidden_states = torch.randn(
        (num_tokens, hidden), dtype=torch.bfloat16, device=device
    )
    topk_ids = torch.randint(
        0, num_experts, (num_tokens, topk), dtype=torch.int32, device=device
    )

    ref_counts = torch.zeros((num_experts,), dtype=torch.int32, device=device)
    for eid in range(num_experts):
        ref_counts[eid] = int((topk_ids == eid).sum().item())

    # Poison counts with large garbage to verify block_m != 1, num_slots <= 1024,
    # num_local_experts > 1024 clears and populates counts before prefix scan.
    out_bf16 = torch.zeros(
        (max_padded_rows, hidden), dtype=torch.bfloat16, device=device
    )
    m_indices = torch.full((max_padded_rows,), -1, dtype=torch.int32, device=device)
    src2dst = torch.full((num_slots,), -1, dtype=torch.int32, device=device)
    combine_ids = torch.full_like(topk_ids, -1)
    counts = torch.full((num_experts,), 999999, dtype=torch.int32, device=device)
    cursor = torch.full((num_experts,), 999999, dtype=torch.int32, device=device)

    deep_gemm_contig_preprocess_bf16_tilelang(
        hidden_states,
        topk_ids,
        out_bf16,
        m_indices,
        src2dst,
        combine_ids,
        counts,
        cursor,
        num_experts,
        block_m,
    )
    torch.musa.synchronize()
    assert torch.equal(counts, ref_counts)
    assert int(src2dst.min().item()) >= 0
    assert int(src2dst.max().item()) < max_padded_rows

    out_fp8 = torch.zeros(
        (max_padded_rows, hidden), dtype=torch.float8_e4m3fn, device=device
    )
    out_scale = torch.zeros(
        (max_padded_rows, hidden // 128), dtype=torch.float32, device=device
    )
    m_indices.fill_(-1)
    src2dst.fill_(-1)
    combine_ids.fill_(-1)
    counts.fill_(999999)
    cursor.fill_(999999)

    deep_gemm_contig_preprocess_fp8_tilelang(
        hidden_states,
        topk_ids,
        out_fp8,
        out_scale,
        m_indices,
        src2dst,
        combine_ids,
        counts,
        cursor,
        num_experts,
        block_m,
    )
    torch.musa.synchronize()
    assert torch.equal(counts, ref_counts)
    assert int(src2dst.min().item()) >= 0
    assert int(src2dst.max().item()) < max_padded_rows
