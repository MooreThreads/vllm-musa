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


def test_native_block_moe_kernel_covers_tp8_and_tp4_shapes() -> None:
    kernel = KERNEL.read_text(encoding="utf-8")
    for block in (16, 32, 64):
        assert f"case {block}:" in kernel
    for fn in ("launch_w13_swiglu", "launch_down_reduce"):
        assert f"{fn}<128>" in kernel
    assert "kScaleBlock" in kernel
    assert "kClamp" in kernel
    assert "kTopK" in kernel
    assert "top_k == 10" in kernel
    assert "route_partial[kBlockN * kMaxTopK]" in kernel
    assert "__shfl_down_sync" in kernel
    assert "musa_e4m32f16_rn_bst4" in kernel


def test_native_gate_enables_block_128_and_dispatch() -> None:
    gate = _function(FUSED_MOE, "_can_use_musa_fp8_block_moe_gemv")
    assert "block_shape[1] not in (16, 32, 64, 128)" in gate
    assert "_native_fp8_block_scaled_moe_gemv_supported(" in gate
    assert "_FP8_BLOCK_MOE_GEMV_NATIVE_MAX_TOKENS" in gate
    impl = _function(FUSED_MOE, "_musa_fp8_block_moe_gemv")
    assert "native_block.fp8_block_moe_gemv_native(" in impl
    fused_moe = FUSED_MOE.read_text(encoding="utf-8")
    assert (
        "_FP8_BLOCK_MOE_GEMV_NATIVE_MAX_TOKENS = {32: 32, 64: 12, 128: 16}"
        in fused_moe
    )
    assert "_FP8_BLOCK_MOE_GEMV_MAX_TOKENS = 5" in fused_moe
    assert "VLLM_MUSA_FP8_BLOCK_MOE_GEMV_MAX_TOKENS" not in fused_moe
    assert "VLLM_MUSA_FP8_BLOCK_SCALED_MOE_GEMV_NATIVE" not in fused_moe
    assert "fp8_block_moe_gemv_measured(w1, w2)" in gate
    assert "(256, 2560, True)" in GEMV.read_text(encoding="utf-8")
    assert "(2560, 128, True)" in GEMV.read_text(encoding="utf-8")


try:
    import torch
except ImportError:
    torch = None

requires_mp31 = pytest.mark.skipif(
    torch is None
    or not hasattr(torch, "musa")
    or not torch.musa.is_available()
    or tuple(torch.musa.get_device_capability()) != (3, 1),
    reason="requires an mp31 MUSA device",
)


def _block_fp8_weight(shape: tuple[int, ...], block: int):
    weight = torch.randn(*shape, device="musa") * 0.05
    lead = shape[:-2]
    blocks = weight.view(*lead, shape[-2] // block, block, shape[-1] // block, block)
    scale = torch.exp2(torch.ceil(torch.log2(blocks.abs().amax(dim=(-3, -1)) / 448.0)))
    full = scale.repeat_interleave(block, -2).repeat_interleave(block, -1)
    quant = (weight / full).clamp(-448, 448).to(torch.float8_e4m3fn)
    return quant.contiguous(), scale.float().contiguous()


def _dequant(weight: torch.Tensor, scale: torch.Tensor, block: int) -> torch.Tensor:
    return weight.float() * scale.repeat_interleave(block, -2).repeat_interleave(
        block, -1
    )


def _native_reference(
    hidden: torch.Tensor,
    w1: torch.Tensor,
    w1_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    block: int,
    clamp_limit: float | None,
) -> torch.Tensor:
    deq1 = _dequant(w1, w1_scale, block)
    deq2 = _dequant(w2, w2_scale, block)
    top_k = topk_ids.shape[1]
    inter = w1.shape[1] // 2
    out = torch.zeros_like(hidden)
    for token in range(hidden.shape[0]):
        for route in range(top_k):
            expert = int(topk_ids[token, route])
            gate_up = hidden[token].float() @ deq1[expert].T
            gate, up = gate_up[:inter], gate_up[inter:]
            if clamp_limit is not None:
                gate = torch.clamp(gate, max=clamp_limit)
                up = torch.clamp(up, min=-clamp_limit, max=clamp_limit)
            act = (torch.nn.functional.silu(gate) * up).to(torch.bfloat16)
            out[token] += (
                (act.float() @ deq2[expert].T) * topk_weights[token, route]
            ).to(hidden.dtype)
    return out


@requires_mp31
@pytest.mark.parametrize(
    ("hidden", "inter", "block", "clamp_limit"),
    [
        (2560, 128, 128, None),
        (2560, 320, 64, None),
        (2560, 160, 32, None),
    ],
)
def test_native_block_moe_matches_dequant_reference(
    hidden: int, inter: int, block: int, clamp_limit: float | None
) -> None:
    from vllm_musa.jit_kernel.csrc import fp8_block_moe_gemv_native as native

    torch.manual_seed(0)
    experts, topk, tokens = 12, 10, 1
    x = torch.randn(tokens, hidden, dtype=torch.bfloat16, device="musa")
    w1, w1_scale = _block_fp8_weight((experts, 2 * inter, hidden), block)
    w2, w2_scale = _block_fp8_weight((experts, hidden, inter), block)
    topk_ids = torch.randperm(experts, dtype=torch.int32, device="musa")[:topk]
    topk_ids = topk_ids.view(1, topk).contiguous()
    topk_weights = torch.softmax(
        torch.randn(tokens, topk, dtype=torch.float32, device="musa"), dim=-1
    ).contiguous()

    assert native.supported(
        x,
        w1,
        w2,
        topk_weights,
        topk_ids,
        w1_scale,
        w2_scale,
        [block, block],
    )
    got = native.fp8_block_moe_gemv_native(
        x,
        w1,
        w2,
        topk_weights,
        topk_ids,
        w1_scale,
        w2_scale,
        clamp_limit,
    )
    ref = _native_reference(
        x,
        w1,
        w1_scale,
        w2,
        w2_scale,
        topk_ids,
        topk_weights,
        block,
        clamp_limit,
    )
    torch.testing.assert_close(got.float(), ref.float(), rtol=2e-2, atol=2e-2)
