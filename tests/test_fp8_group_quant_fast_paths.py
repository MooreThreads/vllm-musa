# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Validate prefill FP8 group-quant fast paths for refined TP blocks."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def _has_musa() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return bool(
        getattr(torch.version, "musa", None) is not None
        and torch.musa.is_available()
    )


requires_musa = pytest.mark.skipif(not _has_musa(), reason="Requires MUSA GPU")


def _read(rel: str) -> str:
    return (REPO_ROOT / rel).read_text(encoding="utf-8")


def test_prefill_group_quant_source_contract() -> None:
    mu = _read(
        "vllm_musa/jit_kernel/csrc/quant/per_token_group_quant_8bit_v2.mu"
    )
    assert "per_token_group_quant_8bit_bf16_fp8_small_row_kernel" in mu
    assert "per_token_group_quant_8bit_bf16_fp8_small_row_tiled_kernel" in mu
    assert "group_size == 32 || group_size == 64 || group_size == 128" in mu
    assert "output_s.IsContiguous()" in mu
    assert "min_8bit == DtypeInfo<__mt_fp8_e4m3>::MIN" in mu
    assert "max_8bit == DtypeInfo<__mt_fp8_e4m3>::MAX" in mu
    assert "clamp_fp8_float4" in mu

    custom = _read("vllm_musa/patches/vllm___custom_ops.patch.py")
    assert "_make_musa_silu_and_mul_per_block_quant" in custom
    assert "VLLM_MUSA_FP8_GROUP_QUANT_FAST" in custom
    assert "input.numel() < (1 << 20)" in custom

    fp8_patch = _read(
        "vllm_musa/patches/series/01-components/vllm/model_executor/"
        "layers/quantization/utils/fp8_utils.py.patch"
    )
    assert "_musa_jit_quant" in fp8_patch
    assert "group_size in (32, 64)" in fp8_patch
    assert "x.numel() >= (1 << 20)" in fp8_patch
    assert "VLLM_MUSA_FP8_GROUP_QUANT_FAST" in fp8_patch

    triton_patch = _read(
        "vllm_musa/patches/series/01-components/vllm/model_executor/"
        "layers/fused_moe/experts/triton_moe.py.patch"
    )
    assert "intermediate_cache1.numel() >= (1 << 20)" in triton_patch
    assert "self.block_shape in ([32, 32], [64, 64])" in triton_patch
    assert "group_size=self.block_shape[1]" in triton_patch

    series = _read("vllm_musa/patches/series/series")
    entry = (
        "01-components/vllm/model_executor/layers/fused_moe/experts/"
        "triton_moe.py.patch"
    )
    assert series.splitlines().count(entry) == 1


def test_musa_silu_quant_wrapper_dispatch_and_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("vllm")
    from vllm.model_executor.layers.quantization.utils import quant_utils

    from vllm_musa.jit_kernel.csrc import quant as quant_mod

    patch_path = REPO_ROOT / "vllm_musa/patches/vllm___custom_ops.patch.py"
    spec = importlib.util.spec_from_file_location(
        "test_vllm_custom_ops_patch", patch_path
    )
    assert spec is not None and spec.loader is not None
    patch_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(patch_mod)

    calls: list[dict[str, object]] = []

    def fake_quant(
        input: torch.Tensor,
        output_q: torch.Tensor,
        output_s: torch.Tensor,
        group_size: int,
        eps: float,
        min_8bit: float,
        max_8bit: float,
        scale_ue8m0: bool = False,
        fuse_silu_and_mul: bool = False,
    ) -> None:
        calls.append(
            {
                "input_shape": tuple(input.shape),
                "q_shape": tuple(output_q.shape),
                "s_shape": tuple(output_s.shape),
                "group_size": group_size,
                "eps": eps,
                "min_8bit": min_8bit,
                "max_8bit": max_8bit,
                "scale_ue8m0": scale_ue8m0,
                "fuse_silu_and_mul": fuse_silu_and_mul,
            }
        )
        output_q.zero_()
        output_s.fill_(1.0)

    fallback_calls: list[int] = []

    def original(
        input: torch.Tensor,
        group_size: int,
        quant_dtype: torch.dtype,
        scale_ub: torch.Tensor | None = None,
        is_scale_transposed: bool = False,
    ):
        fallback_calls.append(group_size)
        return ("fallback", group_size)

    monkeypatch.setattr(quant_mod, "per_token_group_quant_8bit", fake_quant)
    monkeypatch.setattr(quant_utils, "get_fp8_min_max", lambda: (-448.0, 448.0))
    wrapped = patch_mod._make_musa_silu_and_mul_per_block_quant(original)
    monkeypatch.setenv("VLLM_MUSA_FP8_GROUP_QUANT_FAST", "1")

    x = torch.zeros((1024, 1024), dtype=torch.bfloat16)
    for group_size in (32, 64, 128):
        calls.clear()
        output, scales = wrapped(x, group_size, torch.float8_e4m3fn)
        assert output.shape == (1024, 512)
        assert scales.shape == (1024, 512 // group_size)
        assert output.dtype == torch.float8_e4m3fn
        assert scales.dtype == torch.float32
        assert fallback_calls == []
        assert len(calls) == 1
        assert calls[0]["group_size"] == group_size
        assert calls[0]["fuse_silu_and_mul"] is True
        assert calls[0]["scale_ue8m0"] is False
        assert calls[0]["min_8bit"] == -448.0
        assert calls[0]["max_8bit"] == 448.0

    monkeypatch.setenv("VLLM_MUSA_FP8_GROUP_QUANT_FAST", "0")
    calls.clear()
    assert wrapped(x, 64, torch.float8_e4m3fn) == ("fallback", 64)
    assert calls == []

    monkeypatch.setenv("VLLM_MUSA_FP8_GROUP_QUANT_FAST", "1")
    fallback_cases = [
        (x, 16, torch.float8_e4m3fn),
        (torch.zeros((64, 1024), dtype=torch.bfloat16), 64, torch.float8_e4m3fn),
        (x, 64, torch.int8),
        (x.to(torch.float32), 64, torch.float8_e4m3fn),
    ]
    for case_x, group_size, quant_dtype in fallback_cases:
        fallback_calls.clear()
        calls.clear()
        assert wrapped(case_x, group_size, quant_dtype) == ("fallback", group_size)
        assert calls == []
        assert fallback_calls == [group_size]

    fallback_calls.clear()
    calls.clear()
    assert wrapped(x, 64, torch.float8_e4m3fn, scale_ub=torch.ones(1)) == (
        "fallback",
        64,
    )
    assert calls == []
    assert fallback_calls == [64]

    fallback_calls.clear()
    calls.clear()
    assert wrapped(
        x, 64, torch.float8_e4m3fn, is_scale_transposed=True
    ) == ("fallback", 64)
    assert calls == []
    assert fallback_calls == [64]

    fallback_calls.clear()
    calls.clear()
    strided = torch.zeros((1024, 2048), dtype=torch.bfloat16)[:, ::2]
    assert wrapped(strided, 64, torch.float8_e4m3fn) == ("fallback", 64)
    assert calls == []
    assert fallback_calls == [64]


@requires_musa
def test_musa_group_quant_parity_and_nonfinite(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch
    import torch.nn.functional as F

    vllm_musa = pytest.importorskip("vllm_musa")
    from vllm import _custom_ops as vllm_ops
    from vllm_musa.jit_kernel.csrc.quant import per_token_group_quant_8bit

    torch.musa.set_device(0)
    monkeypatch.setenv("VLLM_MUSA_FP8_GROUP_QUANT_FAST", "1")
    vllm_musa.register_out_of_tree()

    for group_size in (32, 64, 128):
        torch.manual_seed(1000 + group_size)
        x = (
            torch.randn((512, 2560), device="musa", dtype=torch.bfloat16) * 0.5
        ).contiguous()
        q_c = torch.empty((512, 2560), device="musa", dtype=torch.float8_e4m3fn)
        s_c = torch.empty(
            (512, 2560 // group_size), device="musa", dtype=torch.float32
        )
        q_b = torch.empty_like(q_c)
        s_b = torch.empty_like(s_c)
        per_token_group_quant_8bit(
            x, q_c, s_c, group_size, 1e-10, -448.0, 448.0, False, False
        )
        torch.ops._C.per_token_group_fp8_quant(
            x, q_b, s_b, group_size, 1e-10, -448.0, 448.0, False, False, False
        )
        torch.musa.synchronize()
        q_mismatch = (
            q_c.view(torch.uint8) != q_b.view(torch.uint8)
        ).float().mean().item()
        assert q_mismatch <= 1e-4
        # The fast path updates the scale with reciprocal multiplication while
        # the stable kernel divides by max_8bit; allow the resulting 1-ULP
        # float32 difference but keep FP8 bytes and dequantized values aligned.
        assert torch.allclose(
            s_c.cpu(), s_b.cpu(), rtol=1e-6, atol=0.0
        )
        assert torch.isfinite(q_c.float()).all()
        assert torch.isfinite(s_c).all()

        special = torch.zeros((8, 512), device="musa", dtype=torch.bfloat16)
        special[0, 0] = float("nan")
        special[0, 1] = float("inf")
        special[0, 2] = float("-inf")
        special[1] = 1.0
        qs_c = torch.empty(
            (8, 512), device="musa", dtype=torch.float8_e4m3fn
        )
        ss_c = torch.empty(
            (8, 512 // group_size), device="musa", dtype=torch.float32
        )
        qs_b = torch.empty_like(qs_c)
        ss_b = torch.empty_like(ss_c)
        per_token_group_quant_8bit(
            special, qs_c, ss_c, group_size, 1e-10, -448.0, 448.0, False, False
        )
        torch.ops._C.per_token_group_fp8_quant(
            special,
            qs_b,
            ss_b,
            group_size,
            1e-10,
            -448.0,
            448.0,
            False,
            False,
            False,
        )
        torch.musa.synchronize()
        assert torch.equal(qs_c.view(torch.uint8), qs_b.view(torch.uint8))
        assert torch.isfinite(qs_c.float()).all()
        assert torch.isfinite(qs_b.float()).all()
        assert torch.equal(torch.isnan(ss_c), torch.isnan(ss_b))
        assert torch.equal(torch.isinf(ss_c), torch.isinf(ss_b))
        finite_scales = torch.isfinite(ss_b)
        if finite_scales.any():
            assert torch.allclose(
                ss_c[finite_scales].cpu(),
                ss_b[finite_scales].cpu(),
                rtol=1e-6,
                atol=0.0,
            )

        hidden = {32: 160, 64: 320, 128: 512}[group_size]
        rows = {32: 4096, 64: 2048, 128: 2048}[group_size]
        torch.manual_seed(2000 + group_size)
        fused_x = (
            torch.randn(
                (rows, 2 * hidden), device="musa", dtype=torch.bfloat16
            )
            * 0.5
        ).contiguous()
        q_f, s_f = vllm_ops.silu_and_mul_per_block_quant(
            fused_x, group_size=group_size, quant_dtype=torch.float8_e4m3fn
        )
        gate = fused_x[:, :hidden].float()
        up = fused_x[:, hidden:].float()
        exact = F.silu(gate) * up
        deq_f = q_f.float() * s_f.repeat_interleave(group_size, dim=1)
        candidate_rel = (
            (deq_f - exact).abs().sum() / exact.abs().sum().clamp_min(1e-12)
        ).item()

        activated = torch.empty(
            (rows, hidden), device="musa", dtype=torch.bfloat16
        )
        torch.ops._C.silu_and_mul(activated, fused_x)
        q_u = torch.empty((rows, hidden), device="musa", dtype=torch.float8_e4m3fn)
        s_u = torch.empty(
            (rows, hidden // group_size), device="musa", dtype=torch.float32
        )
        torch.ops._C.per_token_group_fp8_quant(
            activated,
            q_u,
            s_u,
            group_size,
            1e-10,
            -448.0,
            448.0,
            False,
            False,
            False,
        )
        deq_u = q_u.float() * s_u.repeat_interleave(group_size, dim=1)
        baseline_rel = (
            (deq_u - exact).abs().sum() / exact.abs().sum().clamp_min(1e-12)
        ).item()
        torch.musa.synchronize()
        assert torch.isfinite(q_f.float()).all()
        assert torch.isfinite(s_f).all()
        assert candidate_rel <= baseline_rel * 1.05 + 1e-5

        if group_size in (64, 128):
            q_af = torch.empty_like(q_f)
            s_af = torch.empty_like(s_f)
            torch.ops._C.silu_and_mul_per_block_quant(
                q_af, fused_x, s_af, group_size, None, False
            )
            deq_af = q_af.float() * s_af.repeat_interleave(group_size, dim=1)
            aot_rel = (
                (deq_af - exact).abs().sum() / exact.abs().sum().clamp_min(1e-12)
            ).item()
            assert candidate_rel <= aot_rel * 1.05 + 1e-5


@requires_musa
def test_musa_fp8_utils_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    vllm_musa = pytest.importorskip("vllm_musa")
    from vllm.model_executor.layers.quantization.utils import (
        fp8_utils as upstream_fp8_utils,
    )
    from vllm_musa.model_executor.layers.quantization.utils import (
        fp8_utils as musa_fp8_utils,
    )

    torch.musa.set_device(0)
    vllm_musa.register_out_of_tree()
    large = torch.randn((512, 2560), device="musa", dtype=torch.bfloat16)
    small = torch.randn((64, 2560), device="musa", dtype=torch.bfloat16)

    monkeypatch.setenv("VLLM_MUSA_FP8_GROUP_QUANT_FAST", "1")
    for module, attr, getter in (
        (upstream_fp8_utils, "_MUSA_JIT_QUANT", "_musa_jit_quant"),
        (musa_fp8_utils, "_MUSA_JIT_GROUP_QUANT", "_musa_jit_group_quant"),
    ):
        real = getattr(module, getter)()
        calls: list[int] = []

        def spy(*args, _real=real, _calls=calls, **kwargs):
            _calls.append(int(args[3]))
            return _real(*args, **kwargs)

        monkeypatch.setattr(module, attr, spy)
        module.per_token_group_quant_fp8(large, 64, use_ue8m0=False)
        module.per_token_group_quant_fp8(large, 32, use_ue8m0=False)
        assert calls == [64, 32]
        module.per_token_group_quant_fp8(small, 64, use_ue8m0=False)
        assert calls == [64, 32]
        module.per_token_group_quant_fp8(large, 128, use_ue8m0=False)
        assert calls == [64, 32]
        monkeypatch.setenv("VLLM_MUSA_FP8_GROUP_QUANT_FAST", "0")
        module.per_token_group_quant_fp8(large, 64, use_ue8m0=False)
        assert calls == [64, 32]
        monkeypatch.setenv("VLLM_MUSA_FP8_GROUP_QUANT_FAST", "1")


@requires_musa
def test_musa_group_quant_graph_capture(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    vllm_musa = pytest.importorskip("vllm_musa")
    from vllm import _custom_ops as vllm_ops
    from vllm.model_executor.layers.quantization.utils import (
        fp8_utils as upstream_fp8_utils,
    )

    torch.musa.set_device(0)
    monkeypatch.setenv("VLLM_MUSA_FP8_GROUP_QUANT_FAST", "1")
    vllm_musa.register_out_of_tree()

    x = torch.randn((1024, 1024), device="musa", dtype=torch.bfloat16)
    for _ in range(2):
        vllm_ops.silu_and_mul_per_block_quant(
            x, group_size=64, quant_dtype=torch.float8_e4m3fn
        )
    torch.musa.synchronize()
    graph = torch.musa.MUSAGraph()
    with torch.musa.graph(graph):
        q_graph, s_graph = vllm_ops.silu_and_mul_per_block_quant(
            x, group_size=64, quant_dtype=torch.float8_e4m3fn
        )
    torch.musa.synchronize()
    x_new = torch.randn_like(x)
    x.copy_(x_new)
    graph.replay()
    torch.musa.synchronize()
    q_eager, s_eager = vllm_ops.silu_and_mul_per_block_quant(
        x_new, group_size=64, quant_dtype=torch.float8_e4m3fn
    )
    assert torch.equal(q_graph.view(torch.uint8), q_eager.view(torch.uint8))
    assert torch.equal(s_graph.view(torch.int32), s_eager.view(torch.int32))

    y = torch.randn((512, 2560), device="musa", dtype=torch.bfloat16)
    for _ in range(2):
        upstream_fp8_utils.per_token_group_quant_fp8(y, 64, use_ue8m0=False)
    torch.musa.synchronize()
    graph2 = torch.musa.MUSAGraph()
    with torch.musa.graph(graph2):
        q2, s2 = upstream_fp8_utils.per_token_group_quant_fp8(
            y, 64, use_ue8m0=False
        )
    torch.musa.synchronize()
    y_new = torch.randn_like(y)
    y.copy_(y_new)
    graph2.replay()
    torch.musa.synchronize()
    q2_eager, s2_eager = upstream_fp8_utils.per_token_group_quant_fp8(
        y_new, 64, use_ue8m0=False
    )
    assert torch.equal(q2.view(torch.uint8), q2_eager.view(torch.uint8))
    assert torch.equal(s2.view(torch.int32), s2_eager.view(torch.int32))
