import torch

from vllm_musa.v1.attention.ops import qsa_mate


def test_mate_qsa_attention_forwards_structured_block_indices(monkeypatch):
    captured = {}

    def fake_qsa(query, key, value, token_indices, **kwargs):
        captured["query"] = query
        captured["token_indices"] = token_indices
        captured.update(kwargs)
        return kwargs["out"]

    monkeypatch.setattr(qsa_mate, "_load_qsa", lambda: fake_qsa)

    query = torch.empty(2, 3, 256, dtype=torch.bfloat16)
    key_cache = torch.empty(2, 4, 1, 256, dtype=torch.bfloat16)
    value_cache = torch.empty_like(key_cache)
    packed_indices = torch.zeros(2, 2052, dtype=torch.int32)
    block_indices = torch.full((2, 512), -1, dtype=torch.int32)
    block_indices[:, 0] = 0
    out = torch.empty_like(query)

    result = qsa_mate.mate_qsa_attention(
        query,
        key_cache,
        value_cache,
        packed_indices,
        block_indices=block_indices,
        block_table=torch.zeros(1, 1, dtype=torch.int32),
        token_to_req=torch.zeros(2, dtype=torch.int32),
        seq_lens_k=torch.tensor([4], dtype=torch.int32),
        query_positions=torch.arange(2, dtype=torch.int32),
        num_requests=1,
        out=out,
    )

    assert result is out
    assert captured["token_indices"].shape == (2, 2051)
    assert captured["block_indices"] is block_indices
    assert captured["page_size"] == 4


def test_mate_qsa_attention_falls_back_on_non_four_token_width(monkeypatch):
    captured = {}

    def fake_qsa(query, key, value, token_indices, **kwargs):
        captured.update(kwargs)
        return kwargs["out"]

    monkeypatch.setattr(qsa_mate, "_load_qsa", lambda: fake_qsa)
    query = torch.empty(1, 3, 256, dtype=torch.bfloat16)
    key_cache = torch.empty(1, 4, 1, 256, dtype=torch.bfloat16)
    out = torch.empty_like(query)

    qsa_mate.mate_qsa_attention(
        query,
        key_cache,
        torch.empty_like(key_cache),
        torch.zeros(1, 8, dtype=torch.int32),
        block_indices=torch.zeros(1, 2, dtype=torch.int32),
        block_table=torch.zeros(1, 1, dtype=torch.int32),
        token_to_req=torch.zeros(1, dtype=torch.int32),
        seq_lens_k=torch.tensor([4], dtype=torch.int32),
        query_positions=torch.zeros(1, dtype=torch.int32),
        num_requests=1,
        out=out,
    )

    assert captured["block_indices"] is None
