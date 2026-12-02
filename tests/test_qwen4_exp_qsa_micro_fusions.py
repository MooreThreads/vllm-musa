# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""QSA micro-fusions: host-only metadata check and fused output gate."""

from types import SimpleNamespace

import pytest
import torch

from vllm.models.qwen4_exp.nvidia.indexer_qsa import (
    _check_positions,
    _positions_are_host_resident,
)


def _side(positions: torch.Tensor) -> SimpleNamespace:
    return SimpleNamespace(logical_positions=positions)


def _musa_available() -> bool:
    return hasattr(torch, "musa") and torch.musa.is_available()


def test_cpu_positions_still_raise_on_mismatch():
    with pytest.raises(
        RuntimeError, match="QSA side-cache metadata positions disagree"
    ):
        _check_positions(
            _side(torch.tensor([1, 2, 3])), _side(torch.tensor([1, 2, 4]))
        )


def test_matching_cpu_positions_pass():
    _check_positions(_side(torch.tensor([1, 2, 3])), _side(torch.tensor([1, 2, 3])))


def test_device_positions_skip_the_comparison(monkeypatch):
    # ``meta`` is a device tensor without needing MUSA hardware.
    device = torch.empty(3, dtype=torch.int64, device="meta")
    assert not _positions_are_host_resident(device)

    def fail(*args, **kwargs):
        raise AssertionError("device tensors must not be compared")

    monkeypatch.setattr(torch, "equal", fail)
    _check_positions(_side(device), _side(device))


def test_amd_indexer_uses_the_same_host_predicate():
    try:
        from vllm.models.qwen4_exp.amd import indexer_qsa as amd
    except ImportError as exc:  # pragma: no cover - platform specific
        pytest.skip(f"AMD QSA module unavailable: {exc}")
    assert amd._positions_are_host_resident(torch.tensor([1]))
    assert not amd._positions_are_host_resident(
        torch.empty(1, dtype=torch.int64, device="meta")
    )


@pytest.mark.skipif(not _musa_available(), reason="needs a MUSA device")
def test_decode_gate_fusion_matches_unfused_path():
    from vllm_musa.jit_kernel.tilelang.qsa_sparse_attn_v2 import (
        qsa_decode_attention,
    )

    torch.manual_seed(0)
    device = torch.device("musa")
    num_rows, group, head_dim, topk = 3, 4, 256, 32
    page_size, num_blocks, num_reqs = 16, 8, 2
    q = torch.randn(num_rows, group, head_dim, device=device, dtype=torch.bfloat16)
    k = torch.randn(
        num_blocks, page_size, 1, head_dim, device=device, dtype=torch.bfloat16
    )
    v = torch.randn(
        num_blocks, page_size, 1, head_dim, device=device, dtype=torch.bfloat16
    )
    block_table = (
        torch.arange(num_blocks, device=device, dtype=torch.int32)
        .view(1, -1)
        .expand(num_reqs, -1)
        .contiguous()
    )
    token_to_req = torch.tensor([0, 1, 1], device=device, dtype=torch.int32)
    selected = torch.randint(
        0, num_blocks * page_size, (num_rows, topk), device=device, dtype=torch.int32
    )
    logical = torch.cat(
        [
            selected,
            torch.full((num_rows, 1), topk, device=device, dtype=torch.int32),
        ],
        dim=1,
    )
    gate = torch.randn(num_rows, group, head_dim, device=device, dtype=torch.bfloat16)
    base = torch.empty(num_rows, group, head_dim, device=device, dtype=torch.bfloat16)
    fused = torch.empty_like(base)

    qsa_decode_attention(q, k, v, logical, block_table, token_to_req, base)
    expected = (base.float() * torch.sigmoid(gate.float())).to(base.dtype)
    qsa_decode_attention(
        q, k, v, logical, block_table, token_to_req, fused, output_gate=gate
    )

    assert not torch.isnan(fused).any()
    assert torch.allclose(fused.float(), expected.float(), atol=0.02, rtol=0.02)


@pytest.mark.skipif(not _musa_available(), reason="needs a MUSA device")
def test_prefill_gate_fusion_matches_unfused_path():
    from vllm_musa.jit_kernel.tilelang.qsa_sparse_attn_v2 import (
        qsa_prefill_attention_v2,
    )

    torch.manual_seed(1)
    device = torch.device("musa")
    num_rows, group, head_dim, topk = 4, 4, 256, 32
    page_size, num_blocks, num_reqs = 16, 8, 1
    q = torch.randn(num_rows, group, head_dim, device=device, dtype=torch.bfloat16)
    k = torch.randn(
        num_blocks, page_size, 1, head_dim, device=device, dtype=torch.bfloat16
    )
    v = torch.randn(
        num_blocks, page_size, 1, head_dim, device=device, dtype=torch.bfloat16
    )
    block_table = (
        torch.arange(num_blocks, device=device, dtype=torch.int32)
        .view(1, -1)
        .expand(num_reqs, -1)
        .contiguous()
    )
    token_to_req = torch.zeros(num_rows, device=device, dtype=torch.int32)
    selected = torch.randint(
        0, num_blocks * page_size, (num_rows, topk), device=device, dtype=torch.int32
    )
    logical = torch.cat(
        [
            selected,
            torch.full((num_rows, 1), topk, device=device, dtype=torch.int32),
        ],
        dim=1,
    )
    gate = torch.randn(num_rows, group, head_dim, device=device, dtype=torch.bfloat16)
    base = torch.empty(num_rows, group, head_dim, device=device, dtype=torch.bfloat16)
    fused = torch.empty_like(base)

    qsa_prefill_attention_v2(q, k, v, logical, block_table, token_to_req, base)
    expected = (base.float() * torch.sigmoid(gate.float())).to(base.dtype)
    qsa_prefill_attention_v2(
        q, k, v, logical, block_table, token_to_req, fused, output_gate=gate
    )

    assert not torch.isnan(fused).any()
    assert torch.allclose(fused.float(), expected.float(), atol=0.02, rtol=0.02)


@pytest.mark.skipif(not _musa_available(), reason="needs a MUSA device")
def test_dense_row_gate_only_touches_prefix_rows():
    from vllm_musa.jit_kernel.tilelang.qsa_sparse_attn_v2 import (
        _qsa_gate_rows_kernel,
    )

    torch.manual_seed(2)
    device = torch.device("musa")
    num_rows, group, head_dim = 4, 4, 256
    out = torch.randn(num_rows, group, head_dim, device=device, dtype=torch.bfloat16)
    gate = torch.randn_like(out)
    positions = torch.tensor([0, 5, 64, 65], device=device, dtype=torch.int64)
    expected = out.clone()
    dense = positions < 64
    expected[dense] = (
        out[dense].float() * torch.sigmoid(gate[dense].float())
    ).to(out.dtype)

    kernel = _qsa_gate_rows_kernel(group, head_dim, "bfloat16", 256)
    kernel(out, gate, positions, 64)

    assert not torch.isnan(out).any()
    assert torch.allclose(out.float(), expected.float(), atol=0.02, rtol=0.02)

@pytest.mark.skipif(not _musa_available(), reason="needs a MUSA device")
def test_tilelang_guard_still_rejects_fp8_kv():
    import torch

    # qsa imports the layer module back, so load the model module first.
    import vllm.models.qwen4_exp.nvidia.model  # noqa: F401
    from vllm.models.qwen4_exp.nvidia.qsa import Qwen4ExpQSAFlashAttentionImpl

    impl = SimpleNamespace(head_size=128)
    q = torch.empty(2, 4, 128, dtype=torch.bfloat16)
    k = torch.empty(8, 16, 1, 128, dtype=torch.bfloat16)
    v = torch.empty(8, 16, 1, 128, dtype=torch.bfloat16)
    assert Qwen4ExpQSAFlashAttentionImpl._musa_tilelang_ok(impl, q, k, v, False)

    fp8_k = torch.empty(8, 16, 1, 128, dtype=torch.float8_e4m3fn)
    assert not Qwen4ExpQSAFlashAttentionImpl._musa_tilelang_ok(
        impl, q, fp8_k, v, False
    )
