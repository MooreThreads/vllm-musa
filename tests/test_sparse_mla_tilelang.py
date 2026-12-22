# SPDX-License-Identifier: Apache-2.0
"""Unit and MUSA kernel tests for TileLang sparse-MLA prefill."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
TILELANG_OPS = ROOT / "vllm_musa/v1/attention/ops/sparse_mla_tilelang.py"
SPARSE_BACKEND = ROOT / "vllm_musa/v1/attention/backends/mla/flashmla_sparse.py"


def _load_isolated_function(path: Path, name: str, namespace: dict):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    func = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == name
    )
    exec(
        compile(ast.Module(body=[func], type_ignores=[]), str(path), "exec"),
        namespace,
    )
    return namespace[name]


def test_sparse_mla_tilelang_does_not_disable_global_cache() -> None:
    source = TILELANG_OPS.read_text(encoding="utf-8")
    assert "disable_cache()" not in source
    assert "sumexp[h_i] > 0" in source
    assert "padded_heads = ((num_heads + 63) // 64) * 64" in source


def test_sparse_mla_tilelang_predicate_rejects_empty_kv_offline() -> None:
    class _FakeTensor:
        def __init__(self, shape, dtype="bf16", device="musa", contiguous=True):
            self.shape = shape
            self.dtype = dtype
            self.device = device
            self._contiguous = contiguous

        def dim(self) -> int:
            return len(self.shape)

        def is_contiguous(self) -> bool:
            return self._contiguous

        def numel(self) -> int:
            out = 1
            for s in self.shape:
                out *= s
            return out

    fake_torch = SimpleNamespace(
        bfloat16="bf16",
        int32="i32",
        Tensor=_FakeTensor,
    )
    pred = _load_isolated_function(
        SPARSE_BACKEND,
        "_can_use_tilelang_sparse_prefill",
        {
            "torch": fake_torch,
            "getenv": lambda _k, default="1": default,
            "_is_power_of_two": lambda v: v > 0 and (v & (v - 1)) == 0,
        },
    )
    q = _FakeTensor((2, 16, 576))
    kv_ok = _FakeTensor((4, 1, 576))
    kv_empty = _FakeTensor((0, 1, 576))
    q_zero_heads = _FakeTensor((2, 0, 576))
    indices = _FakeTensor((2, 1, 2048), dtype="i32")

    assert pred(q, kv_ok, indices, 512, None, None) is True
    assert pred(q, kv_empty, indices, 512, None, None) is False
    assert pred(q_zero_heads, kv_ok, indices, 512, None, None) is False


@pytest.mark.parametrize("num_heads,actual_heads", [(16, 8), (32, 16), (64, 32), (96, 64)])
@pytest.mark.parametrize("with_prealloc_out", [False, True])
def test_musa_backend_sparse_fwd_returns_2d_lse_for_single_tensor_tilelang(
    monkeypatch,
    num_heads: int,
    actual_heads: int,
    with_prealloc_out: bool,
) -> None:
    import sys
    import types

    torch = pytest.importorskip("torch")
    fake_ops = types.ModuleType("vllm_musa.v1.attention.ops.sparse_mla_tilelang")
    fake_ops.sparse_mla_fwd_bf16 = lambda q, kv, indices, sm_scale, d_v=512, topk_length=None: (
        torch.full((q.shape[0], q.shape[1], d_v), 1.5, dtype=q.dtype, device=q.device)
    )
    monkeypatch.setitem(
        sys.modules, "vllm_musa.v1.attention.ops.sparse_mla_tilelang", fake_ops
    )

    fn = _load_isolated_function(
        SPARSE_BACKEND,
        "_musa_backend_sparse_fwd",
        {
            "torch": torch,
            "logger": SimpleNamespace(info_once=lambda *_a, **_kw: None),
            "_can_use_glm_mate_sparse_prefill": lambda *_a, **_kw: False,
            "_can_use_tilelang_sparse_prefill": lambda *_a, **_kw: True,
            "_musa_flash_mla_sparse_fwd": lambda **_kw: (_ for _ in ()).throw(
                AssertionError("unexpected fallback")
            ),
        },
    )

    q = torch.zeros((4, num_heads, 576), dtype=torch.bfloat16)
    kv = torch.zeros((8, 1, 576), dtype=torch.bfloat16)
    indices = torch.zeros((4, 1, 2048), dtype=torch.int32)
    prealloc = torch.empty((4, num_heads, 512), dtype=torch.bfloat16) if with_prealloc_out else None

    # Negative control: legacy 1D `q.new_empty(0)` crashes on 2D head slicing.
    legacy_1d_lse = q.new_empty(0)
    with pytest.raises(IndexError):
        _ = legacy_1d_lse[:, :actual_heads]

    out, max_logits, lse = fn(q, kv, indices, 0.25, d_v=512, out=prealloc)
    if with_prealloc_out:
        assert out is prealloc
    assert out.shape == (4, num_heads, 512)
    assert torch.all(out == 1.5)
    assert max_logits.shape == (0, num_heads)
    assert lse.shape == (0, num_heads)
    assert lse.dtype == q.dtype
    assert lse.device == q.device
    assert lse.numel() == 0
    # Must satisfy FlashMLASparseImpl._bf16_flash_mla_kernel head slicing.
    assert out[:, :actual_heads, :].shape == (4, actual_heads, 512)
    assert lse[:, :actual_heads].shape == (0, actual_heads)


def test_musa_backend_sparse_fwd_preserves_3tuple_and_ineligible_fallback(
    monkeypatch,
) -> None:
    import sys
    import types

    torch = pytest.importorskip("torch")
    expected_max = torch.ones((4, 32), dtype=torch.float32)
    expected_lse = torch.full((4, 32), 2.0, dtype=torch.float32)
    fake_ops = types.ModuleType("vllm_musa.v1.attention.ops.sparse_mla_tilelang")
    fake_ops.sparse_mla_fwd_bf16 = lambda q, kv, indices, sm_scale, d_v=512, topk_length=None: (
        torch.ones((q.shape[0], q.shape[1], d_v), dtype=q.dtype),
        expected_max,
        expected_lse,
    )
    monkeypatch.setitem(
        sys.modules, "vllm_musa.v1.attention.ops.sparse_mla_tilelang", fake_ops
    )

    fallback_calls: list[dict] = []

    def _fake_fallback(**kwargs):
        fallback_calls.append(kwargs)
        q_arg = kwargs["q"]
        return (
            torch.zeros((q_arg.shape[0], q_arg.shape[1], kwargs["d_v"]), dtype=q_arg.dtype),
            expected_max,
            expected_lse,
        )

    eligible = {"tilelang": True}
    fn = _load_isolated_function(
        SPARSE_BACKEND,
        "_musa_backend_sparse_fwd",
        {
            "torch": torch,
            "logger": SimpleNamespace(info_once=lambda *_a, **_kw: None),
            "_can_use_glm_mate_sparse_prefill": lambda *_a, **_kw: False,
            "_can_use_tilelang_sparse_prefill": lambda *_a, **_kw: eligible["tilelang"],
            "_musa_flash_mla_sparse_fwd": _fake_fallback,
        },
    )

    q = torch.zeros((4, 32, 576), dtype=torch.bfloat16)
    kv = torch.zeros((8, 1, 576), dtype=torch.bfloat16)
    indices = torch.zeros((4, 1, 2048), dtype=torch.int32)

    # 3-tuple return from provider must preserve real max_logits/lse tensors.
    out, max_logits, lse = fn(q, kv, indices, 0.25, d_v=512)
    assert out.shape == (4, 32, 512)
    assert max_logits is expected_max
    assert lse is expected_lse
    assert not fallback_calls

    # Negative control: when ineligible (e.g., attn_sink present), must fall back cleanly.
    eligible["tilelang"] = False
    sink = torch.zeros((32,), dtype=torch.float32)
    out_fb, max_fb, lse_fb = fn(q, kv, indices, 0.25, d_v=512, attn_sink=sink)
    assert len(fallback_calls) == 1
    assert fallback_calls[0]["attn_sink"] is sink
    assert out_fb.shape == (4, 32, 512)
    assert max_fb is expected_max
    assert lse_fb is expected_lse


def test_musa_backend_sparse_fwd_musa_end_to_end_head_slice() -> None:
    torch = pytest.importorskip("torch")
    if not (hasattr(torch, "musa") and torch.musa.is_available()):
        pytest.skip("MUSA hardware required")

    pred = _load_isolated_function(
        SPARSE_BACKEND,
        "_can_use_tilelang_sparse_prefill",
        {
            "torch": torch,
            "getenv": lambda _k, default="1": default,
            "_is_power_of_two": lambda v: v > 0 and (v & (v - 1)) == 0,
        },
    )
    fn = _load_isolated_function(
        SPARSE_BACKEND,
        "_musa_backend_sparse_fwd",
        {
            "torch": torch,
            "logger": SimpleNamespace(info_once=lambda *_a, **_kw: None),
            "_can_use_glm_mate_sparse_prefill": lambda *_a, **_kw: False,
            "_can_use_tilelang_sparse_prefill": pred,
            "_musa_flash_mla_sparse_fwd": lambda **_kw: (_ for _ in ()).throw(
                AssertionError("unexpected fallback on valid MUSA TileLang input")
            ),
        },
    )

    torch.manual_seed(7)
    device = "musa"
    seq_len, num_heads, actual_heads, kv_len, dim, d_v, topk = 4, 32, 24, 64, 576, 512, 2048
    sm_scale = dim**-0.5
    q = torch.randn((seq_len, num_heads, dim), dtype=torch.bfloat16, device=device)
    kv = torch.randn((kv_len, 1, dim), dtype=torch.bfloat16, device=device)
    indices = torch.full((seq_len, 1, topk), -1, dtype=torch.int32, device=device)
    indices[:, 0, :16] = torch.arange(16, device=device, dtype=torch.int32)
    topk_length = torch.tensor([0, 8, 16, 12], dtype=torch.int32, device=device)
    prealloc_out = torch.empty((seq_len, num_heads, d_v), dtype=torch.bfloat16, device=device)

    out, max_logits, lse = fn(
        q, kv, indices, sm_scale, d_v=d_v, topk_length=topk_length, out=prealloc_out
    )
    assert out is prealloc_out
    assert not torch.isnan(out).any()
    assert torch.equal(out[0], torch.zeros_like(out[0]))
    assert max_logits.device.type == "musa"
    assert lse.device.type == "musa"
    assert lse.shape == (0, num_heads)
    assert out[:, :actual_heads, :].shape == (seq_len, actual_heads, d_v)
    assert lse[:, :actual_heads].shape == (0, actual_heads)


@pytest.mark.parametrize(
    "num_heads,expected_padded", [(16, 64), (32, 64), (64, 64), (96, 128)]
)
def test_sparse_mla_fwd_bf16_pads_sub64_heads_and_forwards_topk_length(
    num_heads: int, expected_padded: int
) -> None:
    torch = pytest.importorskip("torch")
    seen: dict[str, object] = {}

    def fake_kernel_builder(
        padded_heads,
        d_v,
        tail_dim,
        topk,
        *,
        kv_group,
        sm_scale,
        num_stages,
        has_topk_length,
    ):
        seen["builder_args"] = (
            padded_heads,
            d_v,
            tail_dim,
            topk,
            kv_group,
            sm_scale,
            num_stages,
            has_topk_length,
        )

        def run(q_3d, kv_3d, idx_3d, topk_len_3d):
            del kv_3d
            seen["q_shape"] = tuple(q_3d.shape)
            seen["idx_data_ptr"] = idx_3d.data_ptr()
            seen["topk_len"] = topk_len_3d.clone()
            out = torch.arange(
                q_3d.shape[1] * q_3d.shape[2] * d_v, dtype=torch.float32
            ).reshape(1, q_3d.shape[1], q_3d.shape[2], d_v)
            return out.to(q_3d.dtype)

        return run

    fn = _load_isolated_function(
        TILELANG_OPS,
        "sparse_mla_fwd_bf16",
        {
            "torch": torch,
            "_dummy_topk_length": lambda dev, kvg: torch.zeros(
                (1, 1, kvg), dtype=torch.int32, device=dev
            ),
            "musa_sparse_attention_fwd_kernel_v1": fake_kernel_builder,
        },
    )

    q = torch.ones((3, num_heads, 576), dtype=torch.bfloat16)
    kv = torch.ones((8, 1, 576), dtype=torch.bfloat16)
    indices = torch.ones((3, 1, 2048), dtype=torch.int32)
    topk_length = torch.tensor([0, 5, 2048], dtype=torch.int32)

    out = fn(q, kv, indices, 0.25, d_v=512, topk_length=topk_length)
    assert out.shape == (3, num_heads, 512)
    assert out.is_contiguous()
    assert seen["builder_args"] == (expected_padded, 512, 64, 2048, 1, 0.25, 0, True)
    assert seen["q_shape"] == (1, 3, expected_padded, 576)
    # Indices must not be copied when topk_length is handled in-kernel.
    assert seen["idx_data_ptr"] == indices.data_ptr()
    assert torch.equal(
        seen["topk_len"], torch.tensor([[[0], [5], [2048]]], dtype=torch.int32)
    )

    out_no_len = fn(q, kv, indices, 0.25, d_v=512, topk_length=None)
    assert out_no_len.shape == (3, num_heads, 512)
    assert seen["builder_args"] == (expected_padded, 512, 64, 2048, 1, 0.25, 0, False)
    assert seen["topk_len"].shape == (1, 1, 1)


@pytest.mark.parametrize("num_heads", [16, 32, 64])
def test_sparse_mla_tilelang_musa_sub64_and_empty_rows(num_heads: int) -> None:
    torch = pytest.importorskip("torch")
    if not (hasattr(torch, "musa") and torch.musa.is_available()):
        pytest.skip("MUSA hardware required")

    from vllm_musa.v1.attention.ops.sparse_mla_tilelang import sparse_mla_fwd_bf16

    torch.manual_seed(0)
    device = "musa"
    seq_len = 5
    kv_len = 128
    dim = 576
    d_v = 512
    topk = 2048
    sm_scale = dim**-0.5

    q = torch.randn((seq_len, num_heads, dim), dtype=torch.bfloat16, device=device)
    kv = torch.randn((kv_len, 1, dim), dtype=torch.bfloat16, device=device)
    indices = torch.full((seq_len, 1, topk), -1, dtype=torch.int32, device=device)
    for t in range(1, seq_len):
        valid_k = min(kv_len, t * 24)
        perm = torch.randperm(kv_len, device=device, dtype=torch.int32)[:valid_k]
        indices[t, 0, :valid_k] = perm
    indices[2, 0, 10:40] = torch.arange(30, device=device, dtype=torch.int32)
    topk_length = torch.tensor([0, 24, 10, 72, 96], dtype=torch.int32, device=device)

    actual = sparse_mla_fwd_bf16(
        q, kv, indices, sm_scale, d_v=d_v, topk_length=topk_length
    )

    ref_out = torch.zeros((seq_len, num_heads, d_v), dtype=torch.float32, device=device)
    kv_squeezed = kv[:, 0, :].float()
    for t in range(seq_len):
        row_idx = indices[t, 0]
        cols = torch.arange(topk, device=device, dtype=torch.int32)
        valid = (row_idx >= 0) & (row_idx < kv_len) & (cols < topk_length[t])
        if not bool(valid.any()):
            continue
        chosen = row_idx[valid].long()
        k_tok = kv_squeezed[chosen]
        scores = (q[t].float() @ k_tok.T) * sm_scale
        probs = torch.softmax(scores, dim=-1)
        ref_out[t] = probs @ k_tok[:, :d_v]

    expected = ref_out.to(q.dtype)
    assert not torch.isnan(actual).any()
    assert torch.equal(actual[0], torch.zeros_like(actual[0]))
    torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)
