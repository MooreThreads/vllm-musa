# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the dense FA3 QSA prefill adapter."""

from __future__ import annotations

import torch

from vllm_musa.v1.attention.backends import fa_utils
from vllm_musa.v1.attention.ops import qsa_fa3


def test_qsa_fa3_available_reflects_varlen_symbol(monkeypatch):
    monkeypatch.setattr(fa_utils, "is_flash_attn_varlen_func_available", lambda: False)
    assert not qsa_fa3.qsa_fa3_available()

    monkeypatch.setattr(fa_utils, "is_flash_attn_varlen_func_available", lambda: True)
    assert qsa_fa3.qsa_fa3_available()


def test_qsa_dense_attention_builds_padded_batch_layout(monkeypatch):
    captured = {}

    def fake_flash_attn(*args, **kwargs):
        captured["args"] = args
        captured.update(kwargs)
        return kwargs["out"]

    monkeypatch.setattr(fa_utils, "is_flash_attn_varlen_func_available", lambda: True)
    monkeypatch.setattr(
        fa_utils, "flash_attn_varlen_func", fake_flash_attn, raising=False
    )

    query_start_loc = torch.tensor([0, 2, 5, 5], dtype=torch.int32)
    seq_lens = torch.tensor([10, 7, 99], dtype=torch.int32)
    query = torch.empty(5, 6, 256, dtype=torch.bfloat16)
    key_cache = torch.empty(2, 16, 1, 256, dtype=torch.bfloat16)
    value_cache = torch.empty_like(key_cache)
    block_table = torch.zeros(3, 1, dtype=torch.int32)
    out = torch.empty_like(query)

    result = qsa_fa3.qsa_dense_attention(
        query,
        key_cache,
        value_cache,
        block_table,
        query_start_loc,
        seq_lens,
        max_query_len=3,
        max_seq_len=10,
        out=out,
    )

    assert result is out
    assert captured["args"][0] is query
    assert captured["args"][1] is key_cache
    assert captured["args"][2] is value_cache
    assert torch.equal(captured["cu_seqlens_q"], query_start_loc)
    assert torch.equal(
        captured["seqused_q"], torch.tensor([2, 3, 0], dtype=torch.int32)
    )
    assert torch.equal(
        captured["seqused_k"], torch.tensor([10, 7, 0], dtype=torch.int32)
    )
    assert captured["max_seqlen_q"] == 3
    assert captured["max_seqlen_k"] == 10
    assert captured["block_table"] is block_table
    assert captured["softmax_scale"] == 256**-0.5
    assert captured["causal"] is True
    assert captured["out"] is out
