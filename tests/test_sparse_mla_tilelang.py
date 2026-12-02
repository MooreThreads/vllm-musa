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


@pytest.mark.parametrize(
    "num_heads,expected_padded", [(16, 64), (32, 64), (64, 64), (96, 128)]
)
def test_sparse_mla_fwd_bf16_pads_sub64_heads_and_masks_topk_length(
    num_heads: int, expected_padded: int
) -> None:
    torch = pytest.importorskip("torch")
    seen: dict[str, object] = {}

    def fake_kernel_builder(padded_heads, d_v, tail_dim, topk, *, sm_scale, num_stages):
        seen["builder_args"] = (padded_heads, d_v, tail_dim, topk, sm_scale, num_stages)

        def run(q_3d, kv_3d, idx_3d):
            del kv_3d
            seen["q_shape"] = tuple(q_3d.shape)
            seen["idx"] = idx_3d.clone()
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
    assert seen["builder_args"] == (expected_padded, 512, 64, 2048, 0.25, 0)
    assert seen["q_shape"] == (1, 3, expected_padded, 576)

    masked_idx = seen["idx"]
    assert torch.all(masked_idx[0, 0] == -1)
    assert torch.all(masked_idx[0, 1, 0, :5] == 1)
    assert torch.all(masked_idx[0, 1, 0, 5:] == -1)
    assert torch.all(masked_idx[0, 2, 0] == 1)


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
