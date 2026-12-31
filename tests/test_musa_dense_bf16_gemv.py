# SPDX-License-Identifier: Apache-2.0
"""Contracts and numeric tests for the dense BF16 M=1 GEMV fast path."""

from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PATCH_REL = "01-components/vllm/model_executor/layers/utils.py.patch"


def _source(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def _import_musa():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_musa")
    if not torch.musa.is_available():
        pytest.skip("requires a MUSA device")
    import vllm_musa

    vllm_musa.register_out_of_tree()
    return torch


def test_contract_dense_bf16_gemv_op_is_wired() -> None:
    gemv = _source("csrc/musa/gemv.mu")
    header = _source("csrc/musa/musa_ops.h")
    bindings = _source("csrc/musa/torch_bindings.cpp")
    module = _source("vllm_musa/model_executor/kernels/linear/bf16_gemv.py")
    patch = _source(f"vllm_musa/patches/series/{PATCH_REL}")
    series = _source("vllm_musa/patches/series/series")

    assert "void musa_dense_bf16_gemv_kernel(" in gemv
    assert "void musa_bf16_gemv(" in gemv
    assert "musa_fused_gemv(" in gemv
    assert "rows_per_block > 0 && threads > 0" in gemv
    assert "musa_bf16_gemv(A, B, C, rows_per_block, threads);" in gemv
    assert '"musa_fused_gemv(' in bindings
    assert "int rows_per_block=0, int threads=0" in bindings
    assert "musa_ops.impl(\"musa_fused_gemv\", torch::kMUSA, &musa_fused_gemv);" in bindings
    assert '"musa_bf16_gemv(' not in bindings
    assert "musa_ops.impl(\"musa_bf16_gemv\"" not in bindings
    assert "void musa_bf16_gemv(" not in header
    assert "(6144, 4096): (4, 256)" in module
    assert "(4096, 4096): (2, 512)" in module
    assert "(4096, 12288): (2, 512)" in module
    assert "VLLM_MUSA_DENSE_BF16_GEMV" in module
    assert "torch.ops._C_musa_ops.musa_fused_gemv(" in module
    assert "torch.ops.vllm.musa_dense_bf16_gemv(" in module
    assert "current_platform" not in module
    assert "getattr(current_platform, \"is_musa\", lambda: False)()" in patch
    assert "musa_unquantized_gemm" in patch
    assert PATCH_REL in series


def _mp22() -> bool:
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_musa")
    props = torch.musa.get_device_properties(0)
    return props.major * 100 + props.minor < 300


@pytest.mark.parametrize(
    ("out_size", "in_size", "rows_per_block", "threads"),
    [(6144, 4096, 4, 256), (4096, 4096, 2, 512), (4096, 12288, 2, 512)],
)
def test_musa_dense_bf16_gemv_matches_reference(
    out_size: int, in_size: int, rows_per_block: int, threads: int
) -> None:
    torch = _import_musa()
    if not _mp22():
        pytest.skip("the tuned fast path is mp_22-only")
    torch.manual_seed(7 + out_size)
    x = torch.randn((1, in_size), dtype=torch.bfloat16, device="musa")
    weight = torch.randn((out_size, in_size), dtype=torch.bfloat16, device="musa")
    out = torch.empty((1, out_size), dtype=torch.bfloat16, device="musa")

    torch.ops._C_musa_ops.musa_fused_gemv(
        x,
        weight,
        out,
        None,
        None,
        False,
        False,
        False,
        None,
        1e-6,
        rows_per_block,
        threads,
    )
    torch.musa.synchronize()

    expected = torch.mm(x.float(), weight.float().t())
    torch.testing.assert_close(out.float(), expected, rtol=2e-2, atol=2e-2)


def test_musa_unquantized_gemm_dispatch_and_fallbacks(monkeypatch) -> None:
    torch = _import_musa()
    from vllm_musa.model_executor.kernels.linear.bf16_gemv import (
        can_use_dense_bf16_gemv,
        dense_bf16_gemv_enabled,
        musa_unquantized_gemm,
    )

    monkeypatch.delenv("VLLM_MUSA_DENSE_BF16_GEMV", raising=False)
    torch.manual_seed(11)
    mp22 = _mp22()
    in_size, out_size = 4096, 4096
    x = torch.randn((1, in_size), dtype=torch.bfloat16, device="musa")
    weight = torch.randn((out_size, in_size), dtype=torch.bfloat16, device="musa")
    bias = torch.randn((out_size,), dtype=torch.bfloat16, device="musa")

    assert dense_bf16_gemv_enabled()
    assert can_use_dense_bf16_gemv(x, weight, None) is mp22
    if mp22:
        torch.testing.assert_close(
            musa_unquantized_gemm(None, x, weight, None),
            torch.nn.functional.linear(x, weight),
            rtol=2e-2,
            atol=2e-2,
        )

    for out_size, in_size in ((6144, 4096), (4096, 12288)):
        w = torch.randn((out_size, in_size), dtype=torch.bfloat16, device="musa")
        xi = torch.randn((1, in_size), dtype=torch.bfloat16, device="musa")
        assert can_use_dense_bf16_gemv(xi, w, None) is mp22
        if mp22:
            torch.testing.assert_close(
                musa_unquantized_gemm(None, xi, w, None),
                torch.nn.functional.linear(xi, w),
                rtol=2e-2,
                atol=2e-2,
            )
        del w, xi

    for out_size, in_size in ((5120, 5120), (1024, 5120), (4096, 2048)):
        w = torch.randn((out_size, in_size), dtype=torch.bfloat16, device="musa")
        xi = torch.randn((1, in_size), dtype=torch.bfloat16, device="musa")
        assert not can_use_dense_bf16_gemv(xi, w, None)
        assert torch.equal(
            musa_unquantized_gemm(None, xi, w, None),
            torch.nn.functional.linear(xi, w),
        )
        del w, xi

    x2 = torch.randn((2, in_size), dtype=torch.bfloat16, device="musa")
    assert not can_use_dense_bf16_gemv(x2, weight, None)
    assert torch.equal(
        musa_unquantized_gemm(None, x2, weight, None),
        torch.nn.functional.linear(x2, weight),
    )

    assert not can_use_dense_bf16_gemv(x, weight, bias)
    assert torch.equal(
        musa_unquantized_gemm(None, x, weight, bias),
        torch.nn.functional.linear(x, weight, bias),
    )

    monkeypatch.setenv("VLLM_MUSA_DENSE_BF16_GEMV", "0")
    assert not dense_bf16_gemv_enabled()
    assert torch.equal(
        musa_unquantized_gemm(None, x, weight, None),
        torch.nn.functional.linear(x, weight),
    )
