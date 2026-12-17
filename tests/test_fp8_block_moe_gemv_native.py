from __future__ import annotations

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NATIVE = ROOT / "vllm_musa/jit_kernel/csrc/fp8_block_moe_gemv_native.py"
KERNEL = ROOT / "vllm_musa/jit_kernel/csrc/gemv/fp8_block_moe_gemv_native.mu"
FUSED_MOE = ROOT / "vllm_musa/model_executor/layers/fused_moe/fused_moe.py"
GEMV = ROOT / "vllm_musa/kernels/fp8_block_gemv.py"
CUSTOM_OP_MODULES = ROOT / "vllm_musa/custom_op_modules.py"

# (experts, hidden, intermediate, top-k, scale block)
ACTUAL_SHAPES = {
    "qwen4_tp1": (256, 2048, 512, 8, 128),
    "qwen4_tp1_folded": (257, 2048, 512, 9, 128),
    "qwen38_tp8": (512, 2560, 128, 10, 128),
    "qwen38_tp4": (512, 2560, 160, 10, 32),
    "qwen38_tp2": (512, 2560, 320, 10, 64),
}
TOKENS = (1, 2, 4, 8, 16, 32, 64)
NATIVE_MAX_TOKENS = {32: 32, 64: 12, 128: 16}
DEFAULT_MAX_TOKENS = 5


def _function(path: Path, name: str) -> str:
    source = path.read_text(encoding="utf-8")
    node = next(
        n
        for n in ast.walk(ast.parse(source))
        if isinstance(n, ast.FunctionDef) and n.name == name
    )
    return ast.get_source_segment(source, node)


def test_native_block_moe_ops_are_registered_before_compile() -> None:
    modules = CUSTOM_OP_MODULES.read_text(encoding="utf-8")
    assert '"vllm_musa.jit_kernel.csrc.fp8_block_moe_gemv_native"' in modules
    native = NATIVE.read_text(encoding="utf-8")
    for op in ("musa_fp8_block_moe_w13_swiglu", "musa_fp8_block_moe_down_reduce"):
        block = native[native.index(f'op_name="{op}"') :]
        assert 'mutates_args=["out"]' in block[: block.index(")")]
    assert "SUPPORTED_BLOCK_SIZES = (16, 32, 64, 128)" in native
    assert "MAX_TOPK = 16" in native


def test_native_block_moe_kernel_covers_all_scale_blocks_and_topk() -> None:
    kernel = KERNEL.read_text(encoding="utf-8")
    for block in (16, 32, 64, 128):
        if block != 128:
            assert f"case {block}:" in kernel
        assert f"launch_w13_swiglu<{block}>" in kernel
        assert f"launch_down_reduce<{block}>" in kernel
    assert "kMaxTopK = 16" in kernel
    assert "kScaleBlock" in kernel
    assert "kClamp" in kernel
    assert "top_k == 10" in kernel
    assert "route_partial[kBlockN * kMaxTopK]" in kernel
    assert "__shfl_down_sync" in kernel
    assert "__musa_e4m32f16_rn_bst4" in kernel
    assert "e < 0 || e >= num_experts" in kernel


def test_native_gate_enables_block_128_and_dispatch() -> None:
    gate = _function(FUSED_MOE, "_can_use_musa_fp8_block_moe_gemv")
    assert "block_shape[1] not in (16, 32, 64, 128)" in gate
    assert "_native_fp8_block_scaled_moe_gemv_supported(" in gate
    assert "_FP8_BLOCK_MOE_GEMV_NATIVE_MAX_TOKENS" in gate
    assert "fp8_block_moe_gemv_measured(w1, w2)" in gate
    impl = _function(FUSED_MOE, "_musa_fp8_block_moe_gemv")
    assert "native_block.fp8_block_moe_gemv_native(" in impl
    fused_moe = FUSED_MOE.read_text(encoding="utf-8")
    assert "VLLM_MUSA_FP8_BLOCK_SCALED_MOE_GEMV_NATIVE" not in fused_moe
    assert "VLLM_MUSA_FP8_BLOCK_MOE_GEMV_MAX_TOKENS" in fused_moe
    native_gate = _function(FUSED_MOE, "_native_fp8_block_scaled_moe_gemv_supported")
    for marker in (
        "block_shape[0] != block_shape[1]",
        "block_shape[0] not in _FP8_BLOCK_SCALED_MOE_GEMV_BLOCK_SIZES",
        "matches_qwen4_fp8_block_moe_gemv_shape(",
        "num_tokens <= 0",
        "hidden_size % block != 0",
        "inter % block != 0",
        "0 < topk_ids.shape[1] <= 16",
        "gemm1_clamp_limit <= 0",
        "_tensors_share_device(",
    ):
        assert marker in native_gate


def test_native_block_moe_measured_tiles_and_thresholds_are_pinned() -> None:
    gemv = GEMV.read_text(encoding="utf-8")
    assert "(256, 2560, True): (4, 512, 4)" in gemv
    assert "(2560, 128, True): (8, 128, 4)" in gemv
    assert "def fp8_block_moe_gemv_measured(" in gemv
    assert "def fp8_block_moe_gemv_fuse_swiglu(" in gemv
    fused_moe = FUSED_MOE.read_text(encoding="utf-8")
    assert "_FP8_BLOCK_MOE_GEMV_MAX_TOKENS = _env_int(" in fused_moe
    assert '"VLLM_MUSA_FP8_BLOCK_MOE_GEMV_MAX_TOKENS", 5' in fused_moe
    assert (
        "_FP8_BLOCK_MOE_GEMV_NATIVE_MAX_TOKENS = {32: 32, 64: 12, 128: 16}" in fused_moe
    )
    assert "fp8_block_moe_gemv_fuse_swiglu(" in _function(
        FUSED_MOE, "_musa_fp8_block_moe_gemv"
    )


try:
    import torch
except ImportError:
    torch = None


def _has_mp31() -> bool:
    return (
        torch is not None
        and hasattr(torch, "musa")
        and torch.musa.is_available()
        and tuple(torch.musa.get_device_capability()) == (3, 1)
    )


requires_mp31 = pytest.mark.skipif(
    not _has_mp31(), reason="requires an mp31 MUSA device"
)


def _import_fused_moe():
    pytest.importorskip("vllm")
    from vllm_musa.model_executor.layers.fused_moe import fused_moe

    return fused_moe


def _import_native():
    pytest.importorskip("vllm")
    from vllm_musa.jit_kernel.csrc import fp8_block_moe_gemv_native as native

    return native


def _empty(shape, dtype, device: str = "meta"):
    return torch.empty(shape, dtype=dtype, device=device)


def _meta_tensors(shape: tuple[int, int, int, int, int], tokens: int) -> dict:
    experts, hidden, inter, topk, block = shape
    return {
        "hidden_states": _empty((tokens, hidden), torch.bfloat16),
        "w1": _empty((experts, 2 * inter, hidden), torch.float8_e4m3fn),
        "w2": _empty((experts, hidden, inter), torch.float8_e4m3fn),
        "topk_weights": _empty((tokens, topk), torch.float32),
        "topk_ids": _empty((tokens, topk), torch.int32),
        "w1_scale": _empty(
            (experts, (2 * inter) // block, hidden // block), torch.float32
        ),
        "w2_scale": _empty((experts, hidden // block, inter // block), torch.float32),
    }


def _native_supported(native, tensors: dict, block_shape) -> bool:
    return native.supported(
        tensors["hidden_states"],
        tensors["w1"],
        tensors["w2"],
        tensors["topk_weights"],
        tensors["topk_ids"],
        tensors["w1_scale"],
        tensors["w2_scale"],
        block_shape,
    )


def _qwen4_fp8_features() -> int:
    from vllm_musa.optimization_contract import FusedMoEOptimizationFeature

    return int(FusedMoEOptimizationFeature.QWEN4_FP8_BLOCK_MOE_GEMV)


def _scaled_supported(
    fused_moe,
    tensors: dict,
    block_shape,
    clamp_limit=None,
    musa_optimization_features: int | None = None,
) -> bool:
    if musa_optimization_features is None:
        musa_optimization_features = _qwen4_fp8_features()
    return fused_moe._native_fp8_block_scaled_moe_gemv_supported(
        tensors["hidden_states"],
        tensors["w1"],
        tensors["w2"],
        tensors["topk_weights"],
        tensors["topk_ids"],
        tensors["w1_scale"],
        tensors["w2_scale"],
        block_shape,
        clamp_limit,
        musa_optimization_features,
    )


def _can_use(fused_moe, tensors: dict, block_shape, **overrides) -> bool:
    kwargs = {
        **tensors,
        "activation": "silu",
        "apply_router_weight_on_input": False,
        "use_fp8_w8a8": True,
        "use_int8_w8a8": False,
        "use_int8_w8a16": False,
        "use_int4_w4a16": False,
        "ocp_mx_scheme": None,
        "per_channel_quant": False,
        "expert_map": None,
        "w1_zp": None,
        "w2_zp": None,
        "a1_scale": None,
        "a2_scale": None,
        "block_shape": block_shape,
        "w1_bias": None,
        "w2_bias": None,
        "gemm1_clamp_limit": None,
        "musa_optimization_features": _qwen4_fp8_features(),
    }
    kwargs.update(overrides)
    return fused_moe._can_use_musa_fp8_block_moe_gemv(**kwargs)


def _set_native_gates(monkeypatch, fused_moe) -> None:
    monkeypatch.setattr(fused_moe, "_FP8_BLOCK_MOE_GEMV_MAX_TOKENS", DEFAULT_MAX_TOKENS)
    monkeypatch.setattr(
        fused_moe,
        "_FP8_BLOCK_MOE_GEMV_NATIVE_MAX_TOKENS",
        dict(NATIVE_MAX_TOKENS),
    )
    monkeypatch.setattr(fused_moe, "_NATIVE_FP8_BLOCK_MOE_GEMV", False)


def test_native_gate_matches_actual_shapes_across_token_counts(monkeypatch) -> None:
    fused_moe = _import_fused_moe()
    native = _import_native()
    _set_native_gates(monkeypatch, fused_moe)
    for name, shape in ACTUAL_SHAPES.items():
        block = shape[-1]
        block_shape = [block, block]
        max_tokens = NATIVE_MAX_TOKENS.get(block, DEFAULT_MAX_TOKENS)
        for tokens in TOKENS:
            tensors = _meta_tensors(shape, tokens)
            assert _native_supported(native, tensors, block_shape) is True, (
                name,
                tokens,
            )
            assert _scaled_supported(fused_moe, tensors, block_shape) is True, (
                name,
                tokens,
            )
            result = _can_use(fused_moe, tensors, block_shape)
            assert type(result) is bool, (name, tokens)
            assert result is (tokens <= max_tokens), (name, tokens, max_tokens)


def test_legacy_fp8_block_gemv_max_tokens_override_remains(monkeypatch) -> None:
    fused_moe = _import_fused_moe()
    _set_native_gates(monkeypatch, fused_moe)
    monkeypatch.setattr(fused_moe, "_FP8_BLOCK_MOE_GEMV_MAX_TOKENS", 0)
    tensors = _meta_tensors(ACTUAL_SHAPES["qwen38_tp8"], 1)
    block_shape = [128, 128]
    assert not _can_use(
        fused_moe,
        tensors,
        block_shape,
        musa_optimization_features=0,
    )
    monkeypatch.setattr(fused_moe, "_FP8_BLOCK_MOE_GEMV_MAX_TOKENS", 1)
    assert _can_use(
        fused_moe,
        tensors,
        block_shape,
        musa_optimization_features=0,
    )


def test_native_scaled_gate_requires_qwen_contract_feature(monkeypatch) -> None:
    fused_moe = _import_fused_moe()
    _set_native_gates(monkeypatch, fused_moe)
    for name in ("qwen4_tp1", "qwen38_tp8"):
        tensors = _meta_tensors(ACTUAL_SHAPES[name], 1)
        block_shape = [128, 128]
        assert not _scaled_supported(
            fused_moe,
            tensors,
            block_shape,
            musa_optimization_features=0,
        ), name
        assert _scaled_supported(fused_moe, tensors, block_shape), name


def test_native_gate_unsupported_shape_keeps_measured_triton_fallback(
    monkeypatch,
) -> None:
    fused_moe = _import_fused_moe()
    native = _import_native()
    _set_native_gates(monkeypatch, fused_moe)
    monkeypatch.setattr(
        fused_moe, "_native_fp8_block_scaled_moe_gemv_supported", lambda *a, **k: False
    )
    for name, shape in ACTUAL_SHAPES.items():
        block = shape[-1]
        block_shape = [block, block]
        for tokens in TOKENS:
            tensors = _meta_tensors(shape, tokens)
            assert _native_supported(native, tensors, block_shape) is True
            assert _scaled_supported(fused_moe, tensors, block_shape) is False
            expected = name == "qwen38_tp8" and tokens <= DEFAULT_MAX_TOKENS
            if block in (32, 64):
                expected = tokens <= DEFAULT_MAX_TOKENS
            assert _can_use(fused_moe, tensors, block_shape) is expected, (
                name,
                tokens,
                expected,
            )

    shape16 = (16, 128, 64, 4, 16)
    for tokens in TOKENS:
        tensors = _meta_tensors(shape16, tokens)
        assert _can_use(fused_moe, tensors, [16, 16]) is (tokens <= DEFAULT_MAX_TOKENS)


def test_native_gate_leaves_existing_dsv4_fallback_unchanged(monkeypatch) -> None:
    fused_moe = _import_fused_moe()
    _set_native_gates(monkeypatch, fused_moe)
    tensors = _meta_tensors((64, 5120, 288, 6, 32), 5)
    assert _scaled_supported(fused_moe, tensors, [32, 32], 10.0) is False
    assert _can_use(fused_moe, tensors, [32, 32], gemm1_clamp_limit=10.0) is True


def test_native_gate_fails_closed_for_unmeasured_block_128_shape(monkeypatch) -> None:
    fused_moe = _import_fused_moe()
    _set_native_gates(monkeypatch, fused_moe)
    tensors = _meta_tensors((512, 2560, 640, 10, 128), 1)
    assert _scaled_supported(fused_moe, tensors, [128, 128]) is False
    assert _can_use(fused_moe, tensors, [128, 128]) is False


def test_native_gate_rejects_invalid_inputs(monkeypatch) -> None:
    fused_moe = _import_fused_moe()
    native = _import_native()
    _set_native_gates(monkeypatch, fused_moe)
    base = _meta_tensors(ACTUAL_SHAPES["qwen4_tp1"], 4)
    block_shape = [128, 128]

    def variant(**changes):
        tensors = dict(base)
        tensors.update(changes)
        return tensors

    def check(
        name,
        tensors,
        block=block_shape,
        clamp=None,
        *,
        native_ok=False,
        fused_ok=False,
    ):
        assert _native_supported(native, tensors, block) is native_ok, name
        assert _scaled_supported(fused_moe, tensors, block, clamp) is fused_ok, name

    check("base", base, native_ok=True, fused_ok=True)
    assert _scaled_supported(fused_moe, base, block_shape, 7.0) is True
    for clamp in (0.0, -1.0):
        assert _scaled_supported(fused_moe, base, block_shape, clamp) is False
        assert _native_supported(native, base, block_shape) is True

    check("block_none", base, block=None)
    check("block_len1", base, block=[128])
    check("block_non_square", base, block=[32, 64])
    check("block_unsupported_8", base, block=[8, 8])
    check("block_unsupported_256", base, block=[256, 256])
    check(
        "hidden_3d",
        variant(hidden_states=_empty((4, 1, 2048), torch.bfloat16)),
    )
    check("w1_2d", variant(w1=_empty((1024, 2048), torch.float8_e4m3fn)))
    check("w2_2d", variant(w2=_empty((2048, 512), torch.float8_e4m3fn)))
    check(
        "hidden_fp16",
        variant(hidden_states=_empty((4, 2048), torch.float16)),
    )
    check(
        "hidden_fp32",
        variant(hidden_states=_empty((4, 2048), torch.float32)),
    )
    check("w1_bf16", variant(w1=_empty((256, 1024, 2048), torch.bfloat16)))
    check("w2_bf16", variant(w2=_empty((256, 2048, 512), torch.bfloat16)))
    check("ids_int64", variant(topk_ids=_empty((4, 8), torch.int64)))
    check("weights_bf16", variant(topk_weights=_empty((4, 8), torch.bfloat16)))
    check(
        "w1_scale_fp16",
        variant(w1_scale=_empty((256, 8, 16), torch.float16)),
    )
    check(
        "w2_scale_fp16",
        variant(w2_scale=_empty((256, 16, 4), torch.float16)),
    )
    check(
        "hidden_non_contiguous",
        variant(hidden_states=_empty((4, 4096), torch.bfloat16)[:, ::2]),
    )
    check(
        "w1_non_contiguous",
        variant(w1=_empty((256, 1024, 4096), torch.float8_e4m3fn)[:, :, ::2]),
    )
    check(
        "w2_non_contiguous",
        variant(w2=_empty((256, 2048, 1024), torch.float8_e4m3fn)[:, :, ::2]),
    )
    check(
        "ids_non_contiguous",
        variant(topk_ids=_empty((4, 16), torch.int32)[:, ::2]),
    )
    check(
        "weights_non_contiguous",
        variant(topk_weights=_empty((4, 16), torch.float32)[:, ::2]),
    )
    check(
        "w1_scale_non_contiguous",
        variant(w1_scale=_empty((256, 8, 32), torch.float32)[:, :, ::2]),
    )
    check(
        "w2_scale_non_contiguous",
        variant(w2_scale=_empty((256, 16, 8), torch.float32)[:, :, ::2]),
    )
    check(
        "w1_out_odd",
        variant(w1=_empty((256, 1023, 2048), torch.float8_e4m3fn)),
    )
    check(
        "w1_k_mismatch",
        variant(w1=_empty((256, 1024, 2047), torch.float8_e4m3fn)),
    )
    check(
        "w2_shape_mismatch",
        variant(w2=_empty((256, 2048, 511), torch.float8_e4m3fn)),
    )
    check(
        "w1_scale_shape_mismatch",
        variant(w1_scale=_empty((256, 8, 15), torch.float32)),
    )
    check(
        "w2_scale_shape_mismatch",
        variant(w2_scale=_empty((256, 16, 3), torch.float32)),
    )
    check(
        "ids_3d",
        variant(
            topk_ids=_empty((4, 1, 8), torch.int32),
            topk_weights=_empty((4, 1, 8), torch.float32),
        ),
    )
    check(
        "ids_weights_shape_mismatch",
        variant(topk_weights=_empty((4, 7), torch.float32)),
    )
    check(
        "ids_batch_mismatch",
        variant(
            topk_ids=_empty((3, 8), torch.int32),
            topk_weights=_empty((3, 8), torch.float32),
        ),
    )
    check(
        "topk_zero",
        variant(
            topk_ids=_empty((4, 0), torch.int32),
            topk_weights=_empty((4, 0), torch.float32),
        ),
    )
    check(
        "topk_17",
        variant(
            topk_ids=_empty((4, 17), torch.int32),
            topk_weights=_empty((4, 17), torch.float32),
        ),
    )
    check(
        "empty_tokens",
        variant(
            hidden_states=_empty((0, 2048), torch.bfloat16),
            topk_ids=_empty((0, 8), torch.int32),
            topk_weights=_empty((0, 8), torch.float32),
        ),
    )
    check(
        "device_mismatch",
        variant(topk_ids=_empty((4, 8), torch.int32, device="cpu")),
    )

    hidden_bad = _meta_tensors((8, 200, 128, 4, 64), 4)
    check("hidden_not_divisible", hidden_bad, block=[64, 64])
    inter_bad = _meta_tensors((8, 128, 96, 4, 64), 4)
    check("inter_not_divisible", inter_bad, block=[64, 64])


def test_can_use_gate_feature_flags_fail_closed(monkeypatch) -> None:
    fused_moe = _import_fused_moe()
    _set_native_gates(monkeypatch, fused_moe)
    base = _meta_tensors(ACTUAL_SHAPES["qwen4_tp1"], 4)
    block_shape = [128, 128]
    assert _can_use(fused_moe, base, block_shape) is True
    assert _can_use(fused_moe, base, block_shape, gemm1_clamp_limit=7.0) is True
    dummy = _empty((1,), torch.float32)
    overrides = [
        ("activation", {"activation": "gelu"}),
        ("apply_router_weight_on_input", {"apply_router_weight_on_input": True}),
        ("use_fp8_w8a8", {"use_fp8_w8a8": False}),
        ("use_int8_w8a8", {"use_int8_w8a8": True}),
        ("use_int8_w8a16", {"use_int8_w8a16": True}),
        ("use_int4_w4a16", {"use_int4_w4a16": True}),
        ("ocp_mx_scheme", {"ocp_mx_scheme": "mxfp4"}),
        ("per_channel_quant", {"per_channel_quant": True}),
        ("expert_map", {"expert_map": dummy}),
        ("w1_zp", {"w1_zp": dummy}),
        ("w2_zp", {"w2_zp": dummy}),
        ("a1_scale", {"a1_scale": dummy}),
        ("a2_scale", {"a2_scale": dummy}),
        ("w1_bias", {"w1_bias": dummy}),
        ("w2_bias", {"w2_bias": dummy}),
        ("block_none", {"block_shape": None}),
        ("block_len1", {"block_shape": [128]}),
        ("block_unsupported", {"block_shape": [8, 8]}),
        ("clamp_zero", {"gemm1_clamp_limit": 0.0}),
        ("clamp_negative", {"gemm1_clamp_limit": -1.0}),
    ]
    for name, override in overrides:
        case_block_shape = override.get("block_shape", block_shape)
        case_overrides = {
            key: value for key, value in override.items() if key != "block_shape"
        }
        assert _can_use(fused_moe, base, case_block_shape, **case_overrides) is False, (
            name
        )


def test_measured_tables_and_fused_swiglu_predictions() -> None:
    pytest.importorskip("vllm")
    from vllm_musa.kernels.fp8_block_gemv import (
        fp8_block_moe_gemv_fuse_swiglu,
        fp8_block_moe_gemv_measured,
    )

    def weights(name):
        experts, hidden, inter, _, _ = ACTUAL_SHAPES[name]
        return (
            _empty((experts, 2 * inter, hidden), torch.float8_e4m3fn),
            _empty((experts, hidden, inter), torch.float8_e4m3fn),
        )

    qwen4 = weights("qwen4_tp1")
    tp2 = weights("qwen38_tp2")
    tp4 = weights("qwen38_tp4")
    tp8 = weights("qwen38_tp8")
    assert fp8_block_moe_gemv_measured(*tp8) is True
    assert fp8_block_moe_gemv_measured(*qwen4) is False
    assert fp8_block_moe_gemv_measured(*tp2) is False
    assert fp8_block_moe_gemv_measured(*tp4) is False
    assert fp8_block_moe_gemv_measured(tp8[0], qwen4[1]) is False
    assert fp8_block_moe_gemv_fuse_swiglu(tp8[1], 1) is True
    assert fp8_block_moe_gemv_fuse_swiglu(tp8[1], 2) is False
    assert fp8_block_moe_gemv_fuse_swiglu(tp8[1], 64) is False
    for name, pair in (("qwen4", qwen4), ("tp2", tp2), ("tp4", tp4)):
        assert fp8_block_moe_gemv_fuse_swiglu(pair[1], 1) is False, name


def _block_fp8_weight(shape: tuple[int, ...], block: int):
    weight = torch.randn(*shape, device="musa", dtype=torch.float32) * 0.05
    lead = shape[:-2]
    n, k = shape[-2:]
    blocks = weight.view(*lead, n // block, block, k // block, block)
    scale = torch.exp2(
        torch.ceil(torch.log2(blocks.abs().amax(dim=(-3, -1)).clamp_min(1e-30) / 448.0))
    )
    scale_view = scale.view(*lead, n // block, 1, k // block, 1)
    quant = (blocks / scale_view).clamp(-448, 448).to(torch.float8_e4m3fn)
    return quant.reshape(*shape).contiguous(), scale.float().contiguous()


def _dequant(weight: torch.Tensor, scale: torch.Tensor, block: int) -> torch.Tensor:
    lead = weight.shape[:-2]
    n, k = weight.shape[-2:]
    blocks = weight.float().view(*lead, n // block, block, k // block, block)
    scale_view = scale.view(*lead, n // block, 1, k // block, 1)
    return (blocks * scale_view).reshape(*weight.shape)


def _native_reference(
    hidden: torch.Tensor,
    deq1: torch.Tensor,
    deq2: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    clamp_limit: float | None,
) -> torch.Tensor:
    experts = deq1.shape[0]
    inter = deq1.shape[1] // 2
    hidden_size = hidden.shape[1]
    top_k = topk_ids.shape[1]
    out = torch.zeros_like(hidden)
    ids = topk_ids.to(torch.int64)
    weights = topk_weights.float()
    for start in range(0, hidden.shape[0], 4):
        end = min(start + 4, hidden.shape[0])
        chunk_ids = ids[start:end]
        valid = (chunk_ids >= 0) & (chunk_ids < experts)
        safe_ids = chunk_ids.clamp(0, experts - 1).reshape(-1)
        chunk_tokens = end - start
        routes = chunk_tokens * top_k
        x_r = (
            hidden[start:end]
            .float()
            .unsqueeze(1)
            .expand(-1, top_k, -1)
            .reshape(routes, hidden_size)
        )
        gate_up = torch.bmm(deq1[safe_ids], x_r.unsqueeze(-1)).squeeze(-1)
        gate = gate_up[:, :inter]
        up = gate_up[:, inter:]
        if clamp_limit is not None:
            gate = gate.clamp(max=clamp_limit)
            up = up.clamp(min=-clamp_limit, max=clamp_limit)
        act = (torch.nn.functional.silu(gate) * up).to(torch.bfloat16).float()
        down = torch.bmm(deq2[safe_ids], act.unsqueeze(-1)).squeeze(-1)
        down = down.view(chunk_tokens, top_k, hidden_size)
        down = down * weights[start:end].unsqueeze(-1) * valid.unsqueeze(-1).float()
        out[start:end] = down.sum(dim=1).to(hidden.dtype)
    return out


def _random_routing(experts: int, tokens: int, topk: int, device: str = "musa"):
    ids = torch.stack([torch.randperm(experts)[:topk] for _ in range(tokens)]).to(
        device=device, dtype=torch.int32
    )
    weights = torch.softmax(
        torch.randn(tokens, topk, device=device, dtype=torch.float32), dim=-1
    )
    return ids.contiguous(), weights.contiguous()


@requires_mp31
@pytest.mark.parametrize("name", list(ACTUAL_SHAPES))
def test_native_block_moe_matches_dequant_reference_for_actual_shape(name) -> None:
    native = _import_native()
    experts, hidden, inter, topk, block = ACTUAL_SHAPES[name]
    torch.manual_seed(20261215 + experts + hidden + inter)
    w1, w1_scale = _block_fp8_weight((experts, 2 * inter, hidden), block)
    w2, w2_scale = _block_fp8_weight((experts, hidden, inter), block)
    try:
        with torch.no_grad():
            deq1 = _dequant(w1, w1_scale, block)
            deq2 = _dequant(w2, w2_scale, block)
            for tokens in TOKENS:
                torch.manual_seed(100 + tokens)
                x = torch.randn(tokens, hidden, device="musa").to(torch.bfloat16)
                ids, weights = _random_routing(experts, tokens, topk)
                assert native.supported(
                    x, w1, w2, weights, ids, w1_scale, w2_scale, [block, block]
                )
                got = native.fp8_block_moe_gemv_native(
                    x, w1, w2, weights, ids, w1_scale, w2_scale, None
                )
                ref = _native_reference(x, deq1, deq2, ids, weights, None)
                assert got.shape == x.shape
                assert got.dtype == x.dtype
                assert torch.isfinite(got).all()
                torch.testing.assert_close(
                    got.float(), ref.float(), rtol=3e-2, atol=3e-2
                )

            if name == "qwen4_tp1":
                torch.manual_seed(100 + 4)
                x = torch.randn(4, hidden, device="musa").to(torch.bfloat16)
                ids, weights = _random_routing(experts, 4, topk)
                got = native.fp8_block_moe_gemv_native(
                    x, w1, w2, weights, ids, w1_scale, w2_scale, 1.0
                )
                ref = _native_reference(x, deq1, deq2, ids, weights, 1.0)
                torch.testing.assert_close(
                    got.float(), ref.float(), rtol=3e-2, atol=3e-2
                )
    finally:
        del w1, w2, w1_scale, w2_scale
        if hasattr(torch, "musa") and torch.musa.is_available():
            torch.musa.empty_cache()


@requires_mp31
@pytest.mark.parametrize("block", [16, 32, 64, 128])
@pytest.mark.parametrize("clamp_limit", [None, 1.0])
def test_native_block_moe_covers_scale_blocks_and_clamp(block, clamp_limit) -> None:
    native = _import_native()
    experts, topk, tokens = 12, 3, 4
    hidden = 128 if block == 16 else 256
    inter = 64 if block == 16 else 128
    torch.manual_seed(block + (7 if clamp_limit else 0))
    x = torch.randn(tokens, hidden, device="musa").to(torch.bfloat16)
    w1, w1_scale = _block_fp8_weight((experts, 2 * inter, hidden), block)
    w2, w2_scale = _block_fp8_weight((experts, hidden, inter), block)
    ids, weights = _random_routing(experts, tokens, topk)
    assert native.supported(x, w1, w2, weights, ids, w1_scale, w2_scale, [block, block])
    got = native.fp8_block_moe_gemv_native(
        x, w1, w2, weights, ids, w1_scale, w2_scale, clamp_limit
    )
    ref = _native_reference(
        x,
        _dequant(w1, w1_scale, block),
        _dequant(w2, w2_scale, block),
        ids,
        weights,
        clamp_limit,
    )
    torch.testing.assert_close(got.float(), ref.float(), rtol=2e-2, atol=2e-2)


@requires_mp31
@pytest.mark.parametrize("topk", [1, 2, 3, 8, 10, 16])
def test_native_block_moe_supports_topk_bounds(topk) -> None:
    native = _import_native()
    experts, hidden, inter, block, tokens = 24, 256, 128, 32, 3
    torch.manual_seed(300 + topk)
    x = torch.randn(tokens, hidden, device="musa").to(torch.bfloat16)
    w1, w1_scale = _block_fp8_weight((experts, 2 * inter, hidden), block)
    w2, w2_scale = _block_fp8_weight((experts, hidden, inter), block)
    ids, weights = _random_routing(experts, tokens, topk)
    assert native.supported(x, w1, w2, weights, ids, w1_scale, w2_scale, [block, block])
    got = native.fp8_block_moe_gemv_native(
        x, w1, w2, weights, ids, w1_scale, w2_scale, None
    )
    ref = _native_reference(
        x,
        _dequant(w1, w1_scale, block),
        _dequant(w2, w2_scale, block),
        ids,
        weights,
        None,
    )
    torch.testing.assert_close(got.float(), ref.float(), rtol=2e-2, atol=2e-2)


@requires_mp31
def test_native_block_moe_invalid_experts_early_exit() -> None:
    native = _import_native()
    experts, hidden, inter, topk, block, tokens = 16, 128, 64, 8, 32, 5
    torch.manual_seed(400)
    x = torch.randn(tokens, hidden, device="musa").to(torch.bfloat16)
    w1, w1_scale = _block_fp8_weight((experts, 2 * inter, hidden), block)
    w2, w2_scale = _block_fp8_weight((experts, hidden, inter), block)
    ids, weights = _random_routing(experts, tokens, topk)
    ids[0, :3] = -1
    ids[1, 2:5] = experts
    ids[2, :] = -1
    assert native.supported(x, w1, w2, weights, ids, w1_scale, w2_scale, [block, block])
    got = native.fp8_block_moe_gemv_native(
        x, w1, w2, weights, ids, w1_scale, w2_scale, None
    )
    ref = _native_reference(
        x,
        _dequant(w1, w1_scale, block),
        _dequant(w2, w2_scale, block),
        ids,
        weights,
        None,
    )
    torch.testing.assert_close(got.float(), ref.float(), rtol=2e-2, atol=2e-2)
    assert torch.equal(got[2], torch.zeros_like(got[2]))

    all_invalid = torch.full_like(ids, -1)
    got0 = native.fp8_block_moe_gemv_native(
        x, w1, w2, weights, all_invalid, w1_scale, w2_scale, None
    )
    assert torch.equal(got0, torch.zeros_like(got0))
