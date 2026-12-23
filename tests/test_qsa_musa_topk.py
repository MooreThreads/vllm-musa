# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Checks for the MUSA QSA top-k dispatch."""

from pathlib import Path

import pytest
import torch
from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer


@pytest.mark.parametrize("columns,block_topk", [(8, 4), (3, 5), (0, 4)])
def test_musa_topk_ignores_unwritten_logits(monkeypatch, columns, block_topk):
    monkeypatch.setattr(qsa_indexer.current_platform, "is_musa", lambda: True)
    lengths = [0, min(2, columns), columns]
    logits = torch.full((len(lengths), columns), float("nan"))
    expected = []
    for row, length in enumerate(lengths):
        logits[row, :length] = torch.arange(length, dtype=torch.float32)
        selected = list(range(length - 1, max(-1, length - block_topk - 1), -1))
        expected.append(selected + [-1] * (block_topk - len(selected)))
    visible = torch.tensor(lengths, dtype=torch.int32)
    out = torch.full((len(lengths), block_topk), 123, dtype=torch.int32)
    qsa_indexer._topk(
        logits, visible, block_topk * 4, 4, out, torch.empty(0), "auto", prefill=True
    )
    torch.testing.assert_close(out, torch.tensor(expected, dtype=torch.int32))


def test_musa_topk_handles_empty_batch(monkeypatch):
    monkeypatch.setattr(qsa_indexer.current_platform, "is_musa", lambda: True)
    logits = torch.empty((0, 3), dtype=torch.float32)
    visible = torch.empty(0, dtype=torch.int32)
    out = torch.empty((0, 5), dtype=torch.int32)
    qsa_indexer._topk(
        logits, visible, 20, 4, out, torch.empty(0), "auto", prefill=False
    )
    assert out.shape == (0, 5)


def test_musa_fast_topk_initializes_shared_selection_state():
    source_path = (
        Path(__file__).resolve().parents[1]
        / "vllm_musa/jit_kernel/csrc/topk/qsa_fast_topk.mu"
    )
    source = source_path.read_text()

    assert "s_counter = 0;" in source
    assert "s_threshold_bin_id = 0;" in source
    assert "s_num_input[0] = 0;" in source
    assert "s_num_input[1] = 0;" in source
    assert "s_last_remain = 0;" in source
    assert "s_topk = kTopK;" in source
    assert "warp_scan_select(" in source
    assert "struct SharedState" not in source


@pytest.mark.skipif(
    not hasattr(torch, "musa") or not torch.musa.is_available(), reason="MUSA required"
)
@pytest.mark.parametrize(
    "block_topk,lengths",
    [
        (512, [0, 1, 17, 511, 512, 513, 1024, 4096]),
        (2048, [0, 1, 1024, 2047, 2048, 2049, 4096, 4095]),
    ],
)
def test_musa_fast_topk_matches_torch(block_topk, lengths):
    device = torch.device("musa")
    columns = 4096
    torch.manual_seed(0)
    logits = torch.randn((len(lengths), columns), dtype=torch.float32, device=device)
    visible = torch.tensor(lengths, dtype=torch.int32, device=device)
    out = torch.full((len(lengths), block_topk), -2, dtype=torch.int32, device=device)
    workspace = torch.empty(len(lengths) * 4, dtype=torch.uint8, device=device)

    qsa_indexer._topk(
        logits, visible, block_topk * 4, 4, out, workspace, "auto", prefill=True
    )
    torch.musa.synchronize()

    for row, length in enumerate(lengths):
        got = set(int(x) for x in out[row].tolist() if int(x) >= 0)
        assert len(got) == min(length, block_topk)
        if length <= block_topk:
            expected = set(range(length))
        else:
            expected = set(
                int(x)
                for x in torch.topk(logits[row, :length], block_topk).indices.tolist()
            )
        assert got == expected, (block_topk, row, length, got ^ expected)


@pytest.mark.skipif(
    not hasattr(torch, "musa") or not torch.musa.is_available(), reason="MUSA required"
)
def test_musa_fast_topk_reuses_preallocated_workspace():
    device = torch.device("musa")
    rows, columns, block_topk = 8, 4096, 512
    logits = torch.randn((rows, columns), dtype=torch.float32, device=device)
    visible = torch.full((rows,), columns, dtype=torch.int32, device=device)
    out = torch.empty((rows, block_topk), dtype=torch.int32, device=device)
    workspace = torch.empty(rows * 4, dtype=torch.uint8, device=device)

    qsa_indexer._topk(
        logits, visible, block_topk * 4, 4, out, workspace, "auto", prefill=False
    )
    torch.musa.synchronize()
    before = torch.musa.memory_allocated()
    for _ in range(8):
        qsa_indexer._topk(
            logits, visible, block_topk * 4, 4, out, workspace, "auto", prefill=False
        )
    torch.musa.synchronize()
    after = torch.musa.memory_allocated()
    assert after == before, (before, after)


@pytest.mark.skipif(
    not hasattr(torch, "musa") or not torch.musa.is_available(), reason="MUSA required"
)
@pytest.mark.parametrize(
    "rows,columns,block_topk,length",
    [
        (64, 1024, 512, 1024),  # decode: 1024-thread CTA
        (1030, 1024, 512, 1024),  # prefill: rows > columns, 128-thread CTA
        (2, 65536, 512, 65536),  # maximum 16-bit candidate index
        (2, 65537, 512, 65537),  # 32-bit fallback above uint16 range
    ],
)
def test_musa_fast_topk_specialization_paths(rows, columns, block_topk, length):
    device = torch.device("musa")
    torch.manual_seed(7)
    logits = torch.randn((rows, columns), dtype=torch.float32, device=device)
    visible = torch.full((rows,), length, dtype=torch.int32, device=device)
    out = torch.empty((rows, block_topk), dtype=torch.int32, device=device)
    workspace = torch.empty(rows * 4, dtype=torch.uint8, device=device)

    qsa_indexer._topk(
        logits, visible, block_topk * 4, 4, out, workspace, "auto", prefill=True
    )
    torch.musa.synchronize()

    expected = torch.topk(logits, block_topk, dim=1).indices.cpu().tolist()
    got = out.cpu().tolist()
    for row in range(rows):
        assert len(got[row]) == block_topk
        assert len(set(got[row])) == block_topk
        assert set(got[row]) == set(expected[row]), (
            rows,
            columns,
            row,
            len(set(got[row]) ^ set(expected[row])),
        )


@pytest.mark.skipif(
    not hasattr(torch, "musa") or not torch.musa.is_available(), reason="MUSA required"
)
def test_musa_fast_topk_equal_and_near_equal_scores():
    device = torch.device("musa")
    columns, block_topk = 4096, 512
    lengths = [4096, 700, 513]
    equal = torch.ones((len(lengths), columns), dtype=torch.float32, device=device)
    visible = torch.tensor(lengths, dtype=torch.int32, device=device)
    out = torch.full((len(lengths), block_topk), -2, dtype=torch.int32, device=device)
    workspace = torch.empty(len(lengths) * 4, dtype=torch.uint8, device=device)

    qsa_indexer._topk(
        equal, visible, block_topk * 4, 4, out, workspace, "auto", prefill=False
    )
    torch.musa.synchronize()

    for row, length in enumerate(lengths):
        selected = out[row].tolist()
        assert len(selected) == block_topk
        assert len(set(selected)) == block_topk
        assert all(0 <= idx < length for idx in selected)

    # All values differ below one FP16 ulp, so the coarse FP16 histogram puts
    # them in one bin and the 32-bit refinement must still choose the largest
    # FP32 values.
    base_bits = torch.full((columns,), 0x3F800000, dtype=torch.int32, device=device)
    near = (base_bits + torch.arange(columns, dtype=torch.int32, device=device)).view(
        torch.float32
    )
    logits = near.unsqueeze(0)
    visible = torch.tensor([columns], dtype=torch.int32, device=device)
    out = torch.empty((1, block_topk), dtype=torch.int32, device=device)
    workspace = torch.empty(4, dtype=torch.uint8, device=device)

    qsa_indexer._topk(
        logits, visible, block_topk * 4, 4, out, workspace, "auto", prefill=True
    )
    torch.musa.synchronize()
    assert set(out[0].tolist()) == set(range(columns - block_topk, columns))


@pytest.mark.skipif(
    not hasattr(torch, "musa") or not torch.musa.is_available(), reason="MUSA required"
)
def test_musa_fast_topk_nonzero_row_starts_are_relative():
    from vllm_musa.jit_kernel.csrc.qsa_topk import qsa_fast_topk

    device = torch.device("musa")
    rows, columns, block_topk = 2, 4096, 512
    starts = [0, 37]
    lengths = [3000, 3000]
    torch.manual_seed(9)
    logits = torch.randn((rows, columns), dtype=torch.float32, device=device)
    visible = torch.tensor(lengths, dtype=torch.int32, device=device)
    row_starts = torch.tensor(starts, dtype=torch.int32, device=device)
    out = torch.empty((rows, block_topk), dtype=torch.int32, device=device)

    qsa_fast_topk(logits, visible, out, block_topk, row_starts)
    torch.musa.synchronize()

    for row, (start, length) in enumerate(zip(starts, lengths)):
        expected = set(
            torch.topk(logits[row, start : start + length], block_topk).indices.tolist()
        )
        assert set(out[row].tolist()) == expected
