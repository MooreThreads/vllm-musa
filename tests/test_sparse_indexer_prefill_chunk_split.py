# SPDX-License-Identifier: Apache-2.0
"""Multi-request sparse-indexer prefill chunks split into single-request chunks."""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[1]
PATCH = (
    ROOT
    / "vllm_musa/patches/series"
    / "01-components/vllm/model_executor/layers/sparse_attn_indexer.py.patch"
)


OOT_INDEXER = ROOT / "vllm_musa/kernels/sparse_attn_indexer.py"


def _oot_lines() -> list[str]:
    return [line.strip() for line in OOT_INDEXER.read_text().splitlines()]


def test_patch_only_changes_the_sparse_indexer() -> None:
    text = PATCH.read_text()
    changed = {
        line[len("+++ b/") :] for line in text.splitlines() if line.startswith("+++ b/")
    }
    assert changed == {"vllm/model_executor/layers/sparse_attn_indexer.py"}
    assert "From: musa <musa@local>" in text


def test_refused_chunks_are_split_before_the_row_loop() -> None:
    lines = _oot_lines()
    split = lines.index("sub_chunks = _musa_split_prefill_chunk_per_request(chunk)")
    requeue = lines.index("chunks[:0] = sub_chunks")
    assert split < requeue
    assert "num_reqs=1," in lines


@pytest.fixture
def sparse(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    from vllm.platforms import current_platform
    from vllm.platforms.interface import Platform

    if not callable(getattr(current_platform, "is_musa", None)):
        monkeypatch.setattr(Platform, "is_musa", lambda self: False, raising=False)
    from vllm_musa.kernels import sparse_attn_indexer

    return sparse_attn_indexer


def test_applied_indexer_imports_oot_entry_point(sparse: ModuleType) -> None:
    from vllm.model_executor.layers import sparse_attn_indexer

    assert (
        sparse_attn_indexer._musa_fill_exact_sparse_indexer_indices
        is sparse._musa_fill_exact_sparse_indexer_indices
    )


def _chunk(seq_lens: list[int], query_lens: list[int]):
    import torch
    from vllm.v1.attention.backends.mla import indexer

    offsets = [0]
    for seq_len in seq_lens:
        offsets.append(offsets[-1] + seq_len)
    ks: list[int] = []
    ke: list[int] = []
    for req, (seq_len, query_len) in enumerate(zip(seq_lens, query_lens)):
        for row in range(query_len):
            ks.append(offsets[req])
            ke.append(offsets[req] + max(0, seq_len - query_len + 1 + row))
    token_to_seq = [req for req, n in enumerate(seq_lens) for _ in range(n)]
    cu_seq_lens = torch.tensor(offsets, dtype=torch.int32)
    token_start = 3
    return indexer.DeepseekV32IndexerPrefillChunkMetadata(
        block_table=torch.arange(len(seq_lens) * 4, dtype=torch.int32).view(-1, 4),
        cu_seqlen_ks=torch.tensor(ks, dtype=torch.int32),
        cu_seqlen_ke=torch.tensor(ke, dtype=torch.int32),
        cu_seq_lens=cu_seq_lens,
        token_to_seq=torch.tensor(token_to_seq, dtype=torch.int32),
        total_seq_lens=offsets[-1],
        max_seqlen_k=max(seq_lens),
        req_start=2,
        token_start=token_start,
        token_end=token_start + sum(query_lens),
        num_reqs=len(seq_lens),
        local_cu_seq_lens=cu_seq_lens,
        local_total_seq_lens=offsets[-1],
        max_local_total_seq_lens=offsets[-1],
    )


@pytest.mark.parametrize(
    "raises", [False, True], ids=["short-logits", "provider-error"]
)
def test_rejected_contiguous_tile_retries_whole_chunk_paged(
    sparse, monkeypatch, raises
):
    import torch
    from vllm import _custom_ops

    chunk = _chunk([64], [8])
    chunk.contiguous_tile_rows = 4
    second_tile = RuntimeError("unsupported shape") if raises else torch.empty(4, 63)
    contiguous = Mock(side_effect=[torch.ones(4, 64), second_tile])
    paged = Mock(return_value=torch.full((8, 64), 2))
    provider = SimpleNamespace(
        fp8_mqa_logits=contiguous,
        fp8_paged_mqa_logits=paged,
        get_paged_mqa_logits_metadata=Mock(),
    )
    monkeypatch.setitem(sys.modules, "mate", SimpleNamespace(deep_gemm=provider))
    monkeypatch.setitem(sys.modules, "mate.deep_gemm", provider)
    monkeypatch.setattr(_custom_ops, "cp_gather_indexer_k_quant_cache", Mock())
    monkeypatch.setattr(sparse, "get_tp_group", lambda: SimpleNamespace(world_size=1))
    monkeypatch.setattr(sparse, "get_forward_context", SimpleNamespace)
    monkeypatch.setattr(
        sparse,
        "_musa_select_indexer_topk",
        lambda logits, ends, output, *_: output.copy_(logits[:, :1]),
    )
    output = torch.full((8, 1), -1, dtype=torch.int32)
    assert sparse._musa_try_fill_prefill_topk_from_materialized_logits(
        torch.empty(8, 32, 128),
        torch.empty(1, 64, 132, dtype=torch.uint8),
        torch.empty(8, 32),
        chunk,
        output,
        1,
        sparse.ExactIndexerMaterializationMode.STANDARD,
        topk_backend="deep_select",
    )
    assert contiguous.call_count == 2
    paged.assert_called_once()
    assert (output == 2).all()


def test_split_selects_the_same_rows_as_the_whole_chunk(sparse: ModuleType) -> None:
    import torch

    chunk = _chunk(seq_lens=[37, 50, 23], query_lens=[5, 7, 4])
    sub_chunks = sparse._musa_split_prefill_chunk_per_request(chunk)

    assert [(c.token_start, c.token_end) for c in sub_chunks] == [
        (3, 8),
        (8, 15),
        (15, 19),
    ]
    for req, sub in enumerate(sub_chunks):
        assert sub.num_reqs == 1
        assert sub.max_seqlen_k == sub.total_seq_lens
        assert sub.req_start == chunk.req_start + req
        assert sub.cu_seq_lens.tolist() == [0, sub.total_seq_lens]
        assert sub.token_to_seq.tolist() == [0] * sub.total_seq_lens
        assert torch.equal(sub.block_table, chunk.block_table[req : req + 1])
    assert [c.total_seq_lens for c in sub_chunks] == [37, 50, 23]

    pcp = dataclasses.replace(chunk, pcp_deinterleave_idx=torch.arange(16))
    assert sparse._musa_split_prefill_chunk_per_request(pcp) is None

    gen = torch.Generator().manual_seed(0)
    rows, heads, head_dim, topk = chunk.token_end, 4, 8, 6
    q = torch.randn(rows, heads, head_dim, generator=gen)
    k = torch.randn(chunk.total_seq_lens, head_dim, generator=gen)
    weights = torch.rand(rows, heads, generator=gen)
    whole = torch.full((rows, topk), -1, dtype=torch.int32)
    split = torch.full((rows, topk), -1, dtype=torch.int32)

    start, end = chunk.token_start, chunk.token_end
    sparse._musa_fill_topk_rows_from_indexer_logits(
        q[start:end],
        k,
        weights[start:end],
        chunk.cu_seqlen_ks,
        chunk.cu_seqlen_ke,
        whole[start:end],
        topk,
    )
    offsets = chunk.cu_seq_lens.tolist()
    for req, sub in enumerate(sub_chunks):
        start, end = sub.token_start, sub.token_end
        sparse._musa_fill_topk_rows_from_indexer_logits(
            q[start:end],
            k[offsets[req] : offsets[req + 1]],
            weights[start:end],
            sub.cu_seqlen_ks,
            sub.cu_seqlen_ke,
            split[start:end],
            topk,
        )
    assert torch.equal(whole, split)


def test_split_declines_single_and_keyless_requests(sparse: ModuleType) -> None:
    assert sparse._musa_split_prefill_chunk_per_request(_chunk([37], [5])) is None
    keyless = _chunk(seq_lens=[37, 0, 9], query_lens=[5, 2, 3])
    assert sparse._musa_split_prefill_chunk_per_request(keyless) is None
