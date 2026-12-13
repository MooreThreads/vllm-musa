# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for MATE QSA integration and FlashMLASparse block-64 shared-pool stride."""

from __future__ import annotations

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_mate_qsa_sparse_adapter_strips_trailing_count_and_casts_positions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import vllm_musa.kernels.mate_qsa as mate_qsa

    captured: dict[str, object] = {}

    def fake_sparse_attention(
        query,
        key,
        value,
        token_indices,
        *,
        token_to_req=None,
        num_requests=None,
        seq_lens_k=None,
        query_positions=None,
        block_table=None,
        scale=None,
        gate=None,
        warp_specialized=False,
        out=None,
    ):
        captured["token_indices"] = token_indices
        captured["token_to_req"] = token_to_req
        captured["num_requests"] = num_requests
        captured["seq_lens_k"] = seq_lens_k
        captured["query_positions"] = query_positions
        captured["block_table"] = block_table
        captured["scale"] = scale
        captured["gate"] = gate
        captured["warp_specialized"] = warp_specialized
        out.fill_(2.0)
        return out

    monkeypatch.setattr(mate_qsa, "_mate_qsa_sparse_attention", fake_sparse_attention)
    monkeypatch.setattr(mate_qsa, "_mate_qsa_mqa_decode", lambda *a, **kw: None)
    monkeypatch.setattr(mate_qsa, "mate_qsa_sparse_eligible", lambda *a, **kw: True)

    rows = 16
    query = torch.zeros((rows, 24, 256), dtype=torch.bfloat16)
    key_cache = torch.zeros((4, 16, 2, 256), dtype=torch.bfloat16)
    value_cache = torch.zeros((4, 16, 2, 256), dtype=torch.bfloat16)
    # 2052 columns = 2051 token IDs + trailing valid-entry count
    logical_indices = torch.full((rows, 2052), -1, dtype=torch.int32)
    logical_indices[:, 0] = 3
    logical_indices[:, -1] = 2051
    block_table = torch.zeros((2, 4), dtype=torch.int32)
    seq_lens = torch.tensor([16, 32, 0, 0], dtype=torch.int32)
    token_to_req = torch.zeros((rows,), dtype=torch.int32)
    logical_positions = torch.arange(rows, dtype=torch.int64)
    out = torch.empty_like(query)

    handled = mate_qsa.try_mate_qsa_sparse_attention(
        query=query,
        key_cache=key_cache,
        value_cache=value_cache,
        logical_indices=logical_indices,
        block_table=block_table,
        seq_lens=seq_lens,
        token_to_req=token_to_req,
        logical_positions=logical_positions,
        use_prefill_config=True,
        out=out,
        scale=256**-0.5,
    )

    assert handled is True
    assert captured["token_indices"].shape == (rows, 2051)
    assert captured["query_positions"].dtype == torch.int32
    assert captured["num_requests"] == 2
    assert captured["seq_lens_k"].shape == (2,)
    assert captured["gate"] is None
    assert captured["warp_specialized"] is True
    torch.testing.assert_close(out, torch.full_like(out, 2.0))

    # Sub-threshold 8-row prefill stays on Triton (where 8-row A/B is 0.95x).
    assert (
        mate_qsa.try_mate_qsa_sparse_attention(
            query=query[:8],
            key_cache=key_cache,
            value_cache=value_cache,
            logical_indices=logical_indices[:8],
            block_table=block_table,
            seq_lens=seq_lens,
            token_to_req=token_to_req[:8],
            logical_positions=logical_positions[:8],
            use_prefill_config=True,
            out=out[:8],
            scale=256**-0.5,
        )
        is False
    )

    # Decode defaults back to Triton split-k unless VLLM_MUSA_MATE_QSA_DECODE=1
    assert (
        mate_qsa.try_mate_qsa_sparse_attention(
            query=query[:1],
            key_cache=key_cache,
            value_cache=value_cache,
            logical_indices=logical_indices[:1],
            block_table=block_table,
            seq_lens=seq_lens,
            token_to_req=token_to_req[:1],
            logical_positions=logical_positions[:1],
            use_prefill_config=False,
            out=out[:1],
            scale=256**-0.5,
        )
        is False
    )


def test_mate_qsa_sparse_rejects_fp8_kv_scales(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import vllm_musa.kernels.mate_qsa as mate_qsa

    monkeypatch.setattr(mate_qsa, "_mate_qsa_sparse_attention", lambda *a, **kw: None)
    monkeypatch.setattr(mate_qsa, "_mate_qsa_mqa_decode", lambda *a, **kw: None)

    q = torch.zeros((2, 24, 256), dtype=torch.bfloat16)
    k = torch.zeros((2, 16, 2, 256), dtype=torch.float8_e4m3fn)
    v = torch.zeros((2, 16, 2, 256), dtype=torch.float8_e4m3fn)
    assert mate_qsa.mate_qsa_sparse_eligible(q, k, v, k_scale=0.5, v_scale=0.5) is False


def test_mate_qsa_mqa_decode_adapter_uses_unscaled_relu_sum(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import vllm_musa.kernels.mate_qsa as mate_qsa

    captured: dict[str, object] = {}

    def fake_mqa_decode(q, k_cache, page_table, context_lens, max_model_len, *, scale):
        captured["max_model_len"] = max_model_len
        captured["scale"] = scale
        captured["page_table_dtype"] = page_table.dtype
        captured["context_lens_dtype"] = context_lens.dtype
        return torch.zeros((q.shape[0], max_model_len), dtype=torch.float32)

    monkeypatch.setattr(mate_qsa, "_mate_qsa_mqa_decode", fake_mqa_decode)
    monkeypatch.setattr(mate_qsa, "_mate_qsa_sparse_attention", lambda *a, **kw: None)
    monkeypatch.setattr(mate_qsa, "mate_qsa_mqa_decode_eligible", lambda *a, **kw: True)

    q = torch.zeros((3, 4, 128), dtype=torch.bfloat16)
    k_cache = torch.zeros((8, 16, 1, 128), dtype=torch.bfloat16)
    page_table = torch.zeros((3, 5), dtype=torch.int64)
    visible_blocks = torch.tensor([4, 8, 12], dtype=torch.int64)

    logits = mate_qsa.try_mate_qsa_mqa_decode(
        q, k_cache, page_table, visible_blocks, decode_query_len=1
    )
    assert logits is not None
    assert logits.shape == (3, 80)
    assert captured == {
        "max_model_len": 80,
        "scale": 1.0,
        "page_table_dtype": torch.int32,
        "context_lens_dtype": torch.int32,
    }


def test_qsa_patches_and_flashmla_sparse_oot_wire_musa_hooks() -> None:
    series_dir = REPO_ROOT / "vllm_musa/patches/series/02-models/vllm"
    qsa_patch = (series_dir / "models/qwen4_exp/nvidia/qsa.py.patch").read_text(
        encoding="utf-8"
    )
    idx_patch = (
        series_dir / "models/qwen4_exp/nvidia/ops/qsa_indexer.py.patch"
    ).read_text(encoding="utf-8")
    warmup_patch = (
        series_dir / "model_executor/warmup/qwen4_exp_qsa_warmup.py.patch"
    ).read_text(encoding="utf-8")
    sparse_mla_oot = (
        REPO_ROOT / "vllm_musa/v1/attention/backends/mla/flashmla_sparse.py"
    ).read_text(encoding="utf-8")

    assert "try_mate_qsa_sparse_attention" in qsa_patch
    assert "_apply_qsa_output_gate(out, gate)" in qsa_patch
    assert "logical_positions=side_metadata.logical_positions" in qsa_patch
    assert "try_mate_qsa_mqa_decode" in idx_patch
    assert "warmup_mate_qsa" in warmup_patch
    assert "_core_sparse._fp8_kv_pages = _musa_fp8_kv_pages" in sparse_mla_oot
    assert "align_blocks_to_rows(spec, rows=64)" in sparse_mla_oot


def test_qsa_mate_caller_applies_output_gate_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ast
    from types import SimpleNamespace

    import vllm_musa.kernels.mate_qsa as mate_qsa

    applied_qsa = REPO_ROOT / "third_party/vllm/vllm/models/qwen4_exp/nvidia/qsa.py"
    if not applied_qsa.is_file():
        pytest.skip("requires applied third_party/vllm tree")

    tree = ast.parse(applied_qsa.read_text(encoding="utf-8"))
    apply_gate_node = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_apply_qsa_output_gate"
    )
    impl_cls = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef)
        and node.name == "Qwen4ExpQSAFlashAttentionImpl"
    )
    forward_node = next(
        node
        for node in impl_cls.body
        if isinstance(node, ast.FunctionDef) and node.name == "forward_qsa"
    )
    # Verify all three custom MUSA branches (TileLang prefill, TileLang decode,
    # MATE QSA) call _apply_qsa_output_gate(out, gate) before returning.
    gate_calls = [
        node
        for node in ast.walk(forward_node)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_apply_qsa_output_gate"
    ]
    assert len(gate_calls) == 3

    fake_platform = SimpleNamespace(is_musa=lambda: True)
    ns: dict[str, object] = {
        "torch": torch,
        "os": __import__("os"),
        "current_platform": fake_platform,
        "logger": SimpleNamespace(info_once=lambda *a, **kw: None),
        "FlashAttentionMetadata": object,
    }
    exec(
        compile(
            ast.Module(body=[apply_gate_node, forward_node], type_ignores=[]),
            str(applied_qsa),
            "exec",
        ),
        ns,
    )
    forward_qsa = ns["forward_qsa"]

    monkeypatch.setattr(
        mate_qsa,
        "_mate_qsa_sparse_attention",
        lambda *_a, out=None, **_kw: out.fill_(2.0),
    )
    monkeypatch.setattr(mate_qsa, "_mate_qsa_mqa_decode", lambda *a, **kw: None)
    monkeypatch.setattr(mate_qsa, "mate_qsa_sparse_eligible", lambda *a, **kw: True)

    rows = 16
    impl = SimpleNamespace(
        alibi_slopes=None,
        sinks=None,
        sliding_window=(-1, -1),
        head_size=256,
        kv_cache_dtype="bfloat16",
        scale=256**-0.5,
        _musa_tilelang_ok=lambda *_a, **_kw: False,
    )
    layer = SimpleNamespace(
        topk_indices_buffer=torch.zeros((rows, 2052), dtype=torch.int32)
    )
    attn_metadata = SimpleNamespace(
        num_actual_tokens=rows,
        max_seq_len=4096,
        max_query_len=rows,
        query_start_loc=torch.tensor([0, rows], dtype=torch.int32),
        seq_lens=torch.tensor([rows], dtype=torch.int32),
        block_table=torch.zeros((1, 4), dtype=torch.int32),
    )
    query = torch.zeros((rows, 24, 256), dtype=torch.bfloat16)
    dummy_kv = torch.zeros((rows, 2, 256), dtype=torch.bfloat16)
    kv_cache = torch.zeros((4, 2, 16, 512), dtype=torch.bfloat16)
    output = torch.empty_like(query)
    # gate=0 -> sigmoid(0)=0.5 -> 2.0 * 0.5 == 1.0 (twice: 0.5; un-gated: 2.0)
    output_gate = torch.zeros_like(query)
    token_to_req = torch.zeros((rows,), dtype=torch.int32)
    logical_positions = torch.arange(rows, dtype=torch.int32)

    res = forward_qsa(
        impl,
        layer,
        query,
        dummy_kv,
        dummy_kv,
        kv_cache,
        attn_metadata,
        output,
        token_to_req,
        True,
        output_gate,
        logical_positions=logical_positions,
    )
    torch.testing.assert_close(res, torch.ones_like(res))


def test_musa_fp8_kv_pages_flattens_non_contiguous_block64_shared_pool() -> None:
    from vllm_musa.v1.attention.backends.mla.flashmla_sparse import _musa_fp8_kv_pages

    # Simulate a shared BLHNC pool with 3 blocks, 2 interleaved 64x656 layers,
    # and a nonzero spec offset (layer 1 starts at byte offset 64 * 656).
    page_bytes = 64 * 656
    slab = torch.arange(3 * 2 * page_bytes, dtype=torch.int32).to(torch.uint8)
    layer1 = torch.as_strided(
        slab,
        size=(3, 64, 656),
        stride=(2 * page_bytes, 656, 1),
        storage_offset=page_bytes,
    )
    assert not layer1.is_contiguous()
    pages, block_stride_rows = _musa_fp8_kv_pages(layer1, block_size=64)
    assert block_stride_rows == 128
    # Consecutive rows within pages can now be viewed flat as (-1, 1, 656)!
    flat = pages.view(-1, 1, 656)
    assert torch.equal(flat[0, 0], layer1[0, 0])
    assert torch.equal(flat[128, 0], layer1[1, 0])
    assert torch.equal(flat[256, 0], layer1[2, 0])
