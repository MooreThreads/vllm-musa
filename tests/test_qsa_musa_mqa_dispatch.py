from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


def _install_fake_prefill_kernel(monkeypatch, native):
    package = types.ModuleType("vllm_musa.jit_kernel.tilelang")
    package.__path__ = []
    module = types.ModuleType("vllm_musa.jit_kernel.tilelang.qsa_mqa_prefill")
    module.qsa_mqa_prefill = native
    monkeypatch.setitem(sys.modules, package.__name__, package)
    monkeypatch.setitem(sys.modules, module.__name__, module)


@pytest.mark.parametrize(
    ("query_offset", "num_queries"),
    [(0, 4), (2, 2)],
)
def test_prefill_dispatch_returns_native_logits(monkeypatch, query_offset, num_queries):
    from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer

    monkeypatch.setattr(qsa_indexer.current_platform, "is_musa", lambda: True)
    seen = {}

    def native(*args):
        seen["args"] = args
        return True

    _install_fake_prefill_kernel(monkeypatch, native)
    rows, page_size, width = 4, 64, 128
    q = torch.zeros((rows, 4, 128), dtype=torch.bfloat16)
    k_cache = torch.zeros((4, page_size, 1, 128), dtype=torch.bfloat16)
    page_table = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32)
    query_start_loc = torch.tensor([0, 2, 4], dtype=torch.int32)
    visible = torch.tensor([32, 64, 32, 64], dtype=torch.int32)
    workspace = torch.empty(rows * width, dtype=torch.float32)

    logits = qsa_indexer._prefill_logits(
        q,
        k_cache,
        page_table,
        query_start_loc,
        visible,
        workspace,
        max_query_len=2,
        logits_width=width,
        query_offset=query_offset,
        num_queries=num_queries,
    )

    assert logits.shape == (num_queries, width)
    assert logits.data_ptr() == workspace.data_ptr()
    assert seen["args"][0] is q
    assert seen["args"][2] is page_table
    assert seen["args"][5] is logits
    assert seen["args"][-3:] == (2, query_offset, num_queries)


def test_paged_prefill_kernel_stores_chunk_relative_logits():
    source = (ROOT / "vllm_musa/jit_kernel/tilelang/qsa_mqa_prefill.py").read_text()
    assert source.count("logits[row - query_offset, key_base + n]") == 2
    assert source.count("row < query_offset + num_queries") == 2
    assert "logits[group_row + qi, key_base + n]" not in source
    assert "logits[tile_start + qi, key_base + n]" not in source


def test_decode_dispatch_keeps_topk_separate(monkeypatch):
    from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer

    from vllm_musa.jit_kernel.csrc import qsa_mqa_decode

    monkeypatch.setattr(qsa_indexer.current_platform, "is_musa", lambda: True)
    seen = {}

    def native(q, k_cache, page_table, visible, logits, decode_query_len):
        seen["native"] = (q, k_cache, page_table, visible, logits, decode_query_len)
        return True

    def topk(
        logits,
        visible,
        token_topk,
        compress_ratio,
        output,
        workspace,
        topk_backend,
        prefill,
    ):
        seen["topk"] = (
            logits,
            visible,
            token_topk,
            compress_ratio,
            output,
            workspace,
            topk_backend,
            prefill,
        )

    monkeypatch.setattr(qsa_mqa_decode, "qsa_mqa_decode", native)
    monkeypatch.setattr(qsa_indexer, "_topk", topk)
    q = torch.zeros((4, 4, 128), dtype=torch.bfloat16)
    k_cache = torch.zeros((4, 64, 1, 128), dtype=torch.bfloat16)
    page_table = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32)
    visible = torch.tensor([32, 64, 32, 64], dtype=torch.int32)
    block_indices = torch.empty((4, 8), dtype=torch.int32)

    qsa_indexer.qsa_select_paged_decode(
        q,
        k_cache,
        page_table,
        visible,
        token_topk=32,
        compress_ratio=4,
        decode_query_len=2,
        block_indices=block_indices,
    )

    assert seen["native"][0] is q
    assert seen["native"][2] is page_table
    assert seen["native"][5] == 2
    assert seen["topk"][0].shape == (4, 128)
    assert seen["topk"][2] == 32
    assert seen["topk"][3] == 4
    assert seen["topk"][4] is block_indices
    assert seen["topk"][6:] == ("auto", False)
