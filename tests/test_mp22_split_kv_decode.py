# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for MP22 (MTT S4000) Split-KV paged decode fast path."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[1]
KERNEL_PATH = ROOT / "vllm_musa/kernels/mp22_split_kv_decode.py"


def _load_kernel_module():
    pytest.importorskip("torch")
    pytest.importorskip("vllm.triton_utils")
    spec = importlib.util.spec_from_file_location("mp22_split_kv_decode", KERNEL_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_kernels_init_keeps_mp22_lazy() -> None:
    kernels_init = (ROOT / "vllm_musa/kernels/__init__.py").read_text()
    assert "mp22_split_kv_decode" not in kernels_init


def test_pick_num_splits_is_monotonic_and_power_of_two() -> None:
    mod = _load_kernel_module()
    assert mod.pick_num_splits(1) == 16
    assert mod.pick_num_splits(4) == 16
    assert mod.pick_num_splits(5) == 8
    assert mod.pick_num_splits(16) == 8
    assert mod.pick_num_splits(17) == 4
    assert mod.pick_num_splits(128) == 4
    for b in (1, 4, 8, 16, 32, 64, 128):
        splits = mod.pick_num_splits(b)
        assert splits & (splits - 1) == 0


def test_scratch_is_stream_isolated_and_guards_capture() -> None:
    torch = pytest.importorskip("torch")
    mod = _load_kernel_module()
    mod._SCRATCH.clear()
    dev = torch.device("cpu")

    # Different streams must receive distinct scratch storages.
    with (
        patch.object(mod, "is_current_stream_capturing", return_value=False),
        patch.object(mod, "_current_stream_id", return_value=101),
    ):
        s1 = mod._get_scratch(dev, 4, 32, 16, 128)
    with (
        patch.object(mod, "is_current_stream_capturing", return_value=False),
        patch.object(mod, "_current_stream_id", return_value=202),
    ):
        s2 = mod._get_scratch(dev, 4, 32, 16, 128)
    assert s1 is not None and s2 is not None
    assert s1[0].data_ptr() != s2[0].data_ptr()
    assert s1[1].data_ptr() != s2[1].data_ptr()

    # Un-warmed key during graph capture must return None (no allocation).
    with (
        patch.object(mod, "is_current_stream_capturing", return_value=True),
        patch.object(mod, "_current_stream_id", return_value=303),
    ):
        assert mod._get_scratch(dev, 4, 32, 16, 128) is None

    # Pre-warmed key on the same stream remains usable during capture.
    with (
        patch.object(mod, "is_current_stream_capturing", return_value=True),
        patch.object(mod, "_current_stream_id", return_value=101),
    ):
        s1_cap = mod._get_scratch(dev, 4, 32, 16, 128)
    assert s1_cap is not None
    assert s1_cap[0].data_ptr() == s1[0].data_ptr()

    # mp22_split_kv_decode must propagate None cleanly when capture lacks scratch.
    q = torch.zeros((4, 32, 128), dtype=torch.bfloat16)
    k = torch.zeros((4, 32, 8, 128), dtype=torch.bfloat16)
    v = torch.zeros((4, 32, 8, 128), dtype=torch.bfloat16)
    bt = torch.zeros((4, 4), dtype=torch.int32)
    sl = torch.ones((4,), dtype=torch.int32)
    out = torch.empty_like(q)
    with (
        patch.object(mod, "is_current_stream_capturing", return_value=True),
        patch.object(mod, "_current_stream_id", return_value=404),
    ):
        assert mod.mp22_split_kv_decode(q, k, v, bt, sl, out, 128**-0.5) is None


def test_can_use_rejects_non_mp22_and_unsupported_shapes() -> None:
    torch = pytest.importorskip("torch")
    mod = _load_kernel_module()

    q = torch.zeros((2, 32, 128), dtype=torch.bfloat16)
    k_cache = torch.zeros((4, 32, 8, 128), dtype=torch.bfloat16)
    v_cache = torch.zeros((4, 32, 8, 128), dtype=torch.bfloat16)
    page_table = torch.zeros((2, 4), dtype=torch.int32)
    seqlens = torch.tensor([64, 32], dtype=torch.int32)
    out = torch.empty_like(q)

    # CPU tensors must always fall back.
    assert not mod.can_use_mp22_split_kv_decode(
        q,
        k_cache,
        v_cache,
        page_table,
        seqlens,
        out,
        layer_eligible=True,
        max_seqlen_q=1,
    )

    with patch.object(mod, "is_mp22_device", return_value=True):
        assert mod.can_use_mp22_split_kv_decode(
            q,
            k_cache,
            v_cache,
            page_table,
            seqlens,
            out,
            layer_eligible=True,
            max_seqlen_q=1,
        )
        assert not mod.can_use_mp22_split_kv_decode(
            q,
            k_cache,
            v_cache,
            page_table,
            seqlens,
            out,
            layer_eligible=False,
            max_seqlen_q=1,
        )
        assert not mod.can_use_mp22_split_kv_decode(
            q,
            k_cache,
            v_cache,
            page_table,
            seqlens,
            out,
            layer_eligible=True,
            max_seqlen_q=2,
        )
        assert not mod.can_use_mp22_split_kv_decode(
            q.to(torch.float32),
            k_cache.to(torch.float32),
            v_cache.to(torch.float32),
            page_table,
            seqlens,
            out.to(torch.float32),
            layer_eligible=True,
            max_seqlen_q=1,
        )
        assert not mod.can_use_mp22_split_kv_decode(
            q,
            torch.zeros((4, 16, 8, 128), dtype=torch.bfloat16),
            torch.zeros((4, 16, 8, 128), dtype=torch.bfloat16),
            page_table,
            seqlens,
            out,
            layer_eligible=True,
            max_seqlen_q=1,
        )
        assert not mod.can_use_mp22_split_kv_decode(
            torch.zeros((2, 32, 64), dtype=torch.bfloat16),
            torch.zeros((4, 32, 8, 64), dtype=torch.bfloat16),
            torch.zeros((4, 32, 8, 64), dtype=torch.bfloat16),
            page_table,
            seqlens,
            torch.empty((2, 32, 64), dtype=torch.bfloat16),
            layer_eligible=True,
            max_seqlen_q=1,
        )


def test_is_mp22_device_checks_capability() -> None:
    torch = pytest.importorskip("torch")
    mod = _load_kernel_module()
    mod._MP22_DEVICE_CACHE.clear()

    fake_dev = SimpleNamespace(type="musa", index=0)
    with patch.object(
        torch,
        "musa",
        SimpleNamespace(
            is_available=lambda: True,
            current_device=lambda: 0,
            get_device_capability=lambda idx: (3, 1),
        ),
        create=True,
    ):
        assert mod.is_mp22_device(fake_dev) is False

    mod._MP22_DEVICE_CACHE.clear()
    with patch.object(
        torch,
        "musa",
        SimpleNamespace(
            is_available=lambda: True,
            current_device=lambda: 0,
            get_device_capability=lambda idx: (2, 2),
        ),
        create=True,
    ):
        assert mod.is_mp22_device(fake_dev) is True


def test_musa_mp22_split_kv_accuracy_and_empty_seq() -> None:
    torch = pytest.importorskip("torch")
    if not hasattr(torch, "musa") or not torch.musa.is_available():
        pytest.skip("MUSA device unavailable")
    if tuple(torch.musa.get_device_capability()) != (2, 2):
        pytest.skip("Test requires MTT S4000 (mp_22)")

    mod = _load_kernel_module()
    device = torch.device("musa:0")
    torch.manual_seed(0)

    batch, h_q, h_kv, head_dim, page_size = 4, 32, 8, 128, 32
    seqlens = torch.tensor([0, 17, 513, 1024], dtype=torch.int32, device=device)
    max_blocks = (1024 + page_size - 1) // page_size
    num_blocks = batch * max_blocks

    q = torch.randn((batch, h_q, head_dim), dtype=torch.bfloat16, device=device)
    # Match FlashAttentionImpl's transposed+split non-contiguous NHD view.
    kv = torch.randn(
        (num_blocks, h_kv, page_size, 2 * head_dim),
        dtype=torch.bfloat16,
        device=device,
    )
    k_cache, v_cache = kv.transpose(1, 2).split(head_dim, dim=-1)
    page_table = torch.randperm(num_blocks, dtype=torch.int32, device=device).view(
        batch, max_blocks
    )
    out = torch.empty_like(q)
    scale = head_dim**-0.5

    res = mod.mp22_split_kv_decode(q, k_cache, v_cache, page_table, seqlens, out, scale)
    assert res is not None
    torch.musa.synchronize()

    # Empty padded slot must be exact zeros (no NaN/Inf).
    assert torch.isfinite(out).all()
    assert torch.all(out[0] == 0)

    group = h_q // h_kv
    for b in range(1, batch):
        s_len = int(seqlens[b].item())
        blk_ids = page_table[b, : (s_len + page_size - 1) // page_size].long()
        k_seq = k_cache[blk_ids].reshape(-1, h_kv, head_dim)[:s_len].float()
        v_seq = v_cache[blk_ids].reshape(-1, h_kv, head_dim)[:s_len].float()
        k_seq = k_seq.repeat_interleave(group, dim=1)
        v_seq = v_seq.repeat_interleave(group, dim=1)
        scores = torch.einsum("hd,shd->hs", q[b].float(), k_seq) * scale
        probs = torch.softmax(scores, dim=-1)
        ref = torch.einsum("hs,shd->hd", probs, v_seq)
        max_err = (out[b].float() - ref).abs().max().item()
        assert max_err < 2e-2, f"batch {b} max_err={max_err}"


def test_musa_mp22_split_kv_int64_block_offset() -> None:
    torch = pytest.importorskip("torch")
    if not hasattr(torch, "musa") or not torch.musa.is_available():
        pytest.skip("MUSA device unavailable")
    if tuple(torch.musa.get_device_capability()) != (2, 2):
        pytest.skip("Test requires MTT S4000 (mp_22)")
    if torch.musa.get_device_properties(0).total_memory < 8 * (1024**3):
        pytest.skip("Needs >= 8 GiB VRAM for >32k block offset test")

    mod = _load_kernel_module()
    device = torch.device("musa:0")
    torch.manual_seed(0)

    num_blocks = 32772
    target_blks = [32768, 32769, 32770, 32771]
    kv = torch.zeros((num_blocks, 8, 32, 256), dtype=torch.bfloat16, device=device)
    kv[0:4] = 10.0  # Poison wrap destination for int32 overflow.
    kv[target_blks] = torch.randn((4, 8, 32, 256), dtype=torch.bfloat16, device=device)
    k_cache, v_cache = kv.transpose(1, 2).split(128, dim=-1)

    q = torch.randn((1, 32, 128), dtype=torch.bfloat16, device=device)
    bt = torch.tensor([target_blks], dtype=torch.int32, device=device)
    sl = torch.tensor([128], dtype=torch.int32, device=device)
    out = torch.empty_like(q)
    scale = 128**-0.5

    res = mod.mp22_split_kv_decode(q, k_cache, v_cache, bt, sl, out, scale)
    assert res is not None
    torch.musa.synchronize()

    k_ref = k_cache[target_blks].reshape(-1, 8, 128).float().repeat_interleave(4, dim=1)
    v_ref = v_cache[target_blks].reshape(-1, 8, 128).float().repeat_interleave(4, dim=1)
    scores = torch.einsum("hd,shd->hs", q[0].float(), k_ref) * scale
    ref = torch.einsum("hs,shd->hd", torch.softmax(scores, dim=-1), v_ref)
    assert (out[0].float() - ref).abs().max().item() < 1e-2
