import os
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize("decodes,heads,rows", [(0, 8, 16), (3, 16, 13), (1, 8, 1)])
def test_unshard_for_v_up(decodes, heads, rows, monkeypatch):
    if os.environ.get("TRITON_INTERPRET") == "1":
        import torch
        import triton
        import triton.language as tl
        from vllm import triton_utils
        from vllm.platforms.interface import Platform

        monkeypatch.setattr(Platform, "is_musa", lambda self: False, raising=False)
        monkeypatch.setattr(triton_utils, "triton", triton)
        monkeypatch.setattr(triton_utils, "tl", tl)
        device = "cpu"
    else:
        pytest.importorskip("torchada")
        torch = pytest.importorskip("torch")
        if not torch.musa.is_available():
            pytest.skip("requires MUSA")
        device = "musa"

    from vllm.v1.attention.ops import shardq

    from vllm_musa.v1.attention.ops.shardq import unshard_out

    token_ids = torch.randperm(rows).to(device)
    counts = [rows // 2, rows - rows // 2]
    plan = shardq.ShardQMetadata(
        decodes, counts, token_ids, torch.tensor([0, counts[0], rows])
    )
    plan.attn_metadata = SimpleNamespace(head_major_output=True)
    local = torch.randn(counts[1], 2 * heads, 512, dtype=torch.bfloat16).to(device)
    received = torch.randn(rows, heads, 512, dtype=torch.bfloat16).to(device)
    prefix = local.new_full((decodes, heads, 512), -7) if decodes else None

    def exchange(send, recv, send_counts, recv_counts):
        assert send_counts is None and recv_counts == counts
        assert torch.equal(send, torch.stack(local.chunk(2, dim=1)))
        recv.copy_(received)

    monkeypatch.setattr(shardq, "_workspace", None)
    monkeypatch.setattr(shardq, "_all_to_all", exchange)
    result = unshard_out(local, plan, prefix)
    assert result.transpose(0, 1).is_contiguous()
    assert torch.equal(result[decodes:][token_ids], received)
    assert (result[:decodes] == -7).all()
