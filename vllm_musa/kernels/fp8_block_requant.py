from __future__ import annotations

import torch
import torch.nn.functional as F
from vllm.triton_utils import tl, triton


@triton.jit
def _coarsen_fp8_scales_kernel(
    scales,
    output,
    SCALE_ROWS: tl.constexpr,
    SCALE_COLS: tl.constexpr,
    stride_row: tl.constexpr,
    stride_col: tl.constexpr,
):
    block_row = tl.program_id(0)
    block_col = tl.program_id(1)
    source_rows = block_row * 4 + tl.arange(0, 4)
    source_cols = block_col * 4 + tl.arange(0, 4)
    values = tl.load(
        scales + source_rows[:, None] * stride_row + source_cols[None, :] * stride_col,
        mask=(source_rows[:, None] < SCALE_ROWS) & (source_cols[None, :] < SCALE_COLS),
        other=0.0,
    )
    scale = tl.max(tl.max(values, axis=1), axis=0)
    scale = tl.where(scale > 0, scale, 1.0)
    tl.store(output + block_row * tl.cdiv(SCALE_COLS, 4) + block_col, scale)


@triton.jit
def _requant_fp8_blocks_kernel(
    weight,
    source_scales,
    target_scales,
    output,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
    PADDED_COLS: tl.constexpr,
    stride_weight_row: tl.constexpr,
    stride_weight_col: tl.constexpr,
    stride_scale_row: tl.constexpr,
    stride_scale_col: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    rows = offsets // PADDED_COLS
    cols = offsets % PADDED_COLS
    valid = (rows < ROWS) & (cols < COLS)
    values = tl.load(
        weight + rows * stride_weight_row + cols * stride_weight_col,
        mask=valid,
        other=0.0,
    ).to(tl.float32)
    source_scale = tl.load(
        source_scales
        + (rows // 32) * stride_scale_row
        + (cols // 32) * stride_scale_col,
        mask=valid,
        other=0.0,
    )
    target_scale = tl.load(
        target_scales + (rows // 128) * (PADDED_COLS // 128) + cols // 128,
        mask=rows < ROWS,
        other=1.0,
    )
    values = values * (source_scale / target_scale)
    tl.store(output + offsets, values.to(output.dtype.element_ty), mask=rows < ROWS)


def requantize_fp8_block32_to_block128(
    weight: torch.Tensor, scales: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Coarsen FP8 scales once without materializing a dense dequantized weight."""
    if weight.ndim != 2 or weight.dtype != torch.float8_e4m3fn:
        raise ValueError("Expected a two-dimensional E4M3 weight")
    rows, cols = weight.shape
    if rows == 0 or cols == 0:
        raise ValueError("Expected nonempty weights")
    if scales.shape != (triton.cdiv(rows, 32), triton.cdiv(cols, 32)):
        raise ValueError("Expected 32x32 weight scales")
    if scales.dtype != torch.float32 or scales.device != weight.device:
        raise ValueError("Expected FP32 scales on the weight device")
    padded_cols = triton.cdiv(cols, 128) * 128
    target_scales = torch.empty(
        (triton.cdiv(rows, 128), padded_cols // 128),
        dtype=torch.float32,
        device=weight.device,
    )
    output = torch.empty((rows, padded_cols), dtype=weight.dtype, device=weight.device)
    _coarsen_fp8_scales_kernel[target_scales.shape](
        scales,
        target_scales,
        scales.shape[0],
        scales.shape[1],
        scales.stride(0),
        scales.stride(1),
        num_warps=4,
    )
    _requant_fp8_blocks_kernel[(triton.cdiv(rows * padded_cols, 1024),)](
        weight,
        scales,
        target_scales,
        output,
        rows,
        cols,
        padded_cols,
        weight.stride(0),
        weight.stride(1),
        scales.stride(0),
        scales.stride(1),
        BLOCK=1024,
        num_warps=4,
    )
    return output, target_scales


def fp8_block128_bf16_linear(
    inputs: torch.Tensor,
    weight: torch.Tensor,
    weight_scales: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    from mate.deep_gemm import fp8_gemm_nt

    from vllm_musa.model_executor.layers.quantization.utils.fp8_utils import (
        per_token_group_quant_fp8,
    )

    if inputs.ndim != 2 or inputs.dtype != torch.bfloat16:
        raise ValueError("Expected two-dimensional BF16 activations")
    padding = weight.shape[1] - inputs.shape[1]
    if padding < 0:
        raise ValueError("Activation K exceeds weight K")
    output = torch.empty(
        (inputs.shape[0], weight.shape[0]), dtype=out_dtype, device=inputs.device
    )
    if inputs.shape[0] == 0:
        return output
    if padding:
        inputs = F.pad(inputs, (0, padding))
    quantized, scales = per_token_group_quant_fp8(
        inputs, 128, use_ue8m0=False, column_major_scales=False
    )
    fp8_gemm_nt((quantized, scales), (weight, weight_scales), output, backend="mudnn")
    return output


@triton.jit(do_not_specialize=["rows"])
def _swiglu_clamp_pad_group128_quant_kernel(
    gate_up_ptr,
    out_q_ptr,
    out_s_ptr,
    rows,
    stride_gu_row,
    stride_q_row,
    stride_s_row,
    LOGICAL_K: tl.constexpr,
    SWIGLU_LIMIT: tl.constexpr,
    FP8_MAX: tl.constexpr,
    QUANT_EPS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    group = tl.program_id(1)
    if row >= rows:
        return
    cols = group * 128 + tl.arange(0, 128)
    valid = cols < LOGICAL_K
    gate = tl.load(gate_up_ptr + row * stride_gu_row + cols, mask=valid, other=0.0).to(
        tl.float32
    )
    up = tl.load(
        gate_up_ptr + row * stride_gu_row + LOGICAL_K + cols,
        mask=valid,
        other=0.0,
    ).to(tl.float32)
    up = tl.minimum(tl.maximum(up, -SWIGLU_LIMIT), SWIGLU_LIMIT)
    gate = tl.minimum(gate, SWIGLU_LIMIT)
    silu = (gate / (1.0 + tl.exp(-gate))).to(tl.bfloat16).to(tl.float32)
    act = (silu * up).to(tl.bfloat16).to(tl.float32)
    act = tl.where(valid, act, 0.0)
    scale = tl.maximum(tl.max(tl.abs(act), axis=0), QUANT_EPS) / FP8_MAX
    quant = tl.clamp(act / scale, -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
    # Each block writes one 128-column group (zero-filled past LOGICAL_K).
    tl.store(
        out_q_ptr + row * stride_q_row + cols,
        quant.to(out_q_ptr.dtype.element_ty, bitcast=True),
    )
    tl.store(out_s_ptr + row * stride_s_row + group, scale)


def swiglu_clamp_pad_group128_quant_fp8(
    gate_up: torch.Tensor,
    padded_k: int,
    swiglu_limit: float,
    *,
    eps: float = 1e-10,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse clamped SwiGLU, zero-padding to ``padded_k``, and group-128 FP8 quant."""
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        get_fp8_min_max,
    )

    if gate_up.ndim != 2 or gate_up.dtype != torch.bfloat16:
        raise ValueError("Expected two-dimensional BF16 gate_up activations")
    if gate_up.shape[1] % 2 != 0:
        raise ValueError("Expected even gate_up width")
    logical_k = gate_up.shape[1] // 2
    if padded_k <= 0 or padded_k % 128 != 0 or padded_k < logical_k:
        raise ValueError(
            f"Expected 128-aligned padded_k >= {logical_k}, got {padded_k}"
        )
    rows = gate_up.shape[0]
    num_groups = padded_k // 128
    quantized = torch.empty(
        (rows, padded_k), dtype=torch.float8_e4m3fn, device=gate_up.device
    )
    scales = torch.empty((rows, num_groups), dtype=torch.float32, device=gate_up.device)
    if rows == 0:
        return quantized, scales
    if gate_up.stride(1) != 1:
        gate_up = gate_up.contiguous()
    _, fp8_max = get_fp8_min_max()
    _swiglu_clamp_pad_group128_quant_kernel[(rows, num_groups)](
        gate_up,
        quantized,
        scales,
        rows,
        gate_up.stride(0),
        quantized.stride(0),
        scales.stride(0),
        LOGICAL_K=logical_k,
        SWIGLU_LIMIT=float(swiglu_limit),
        FP8_MAX=float(fp8_max),
        QUANT_EPS=float(eps),
        num_warps=4,
    )
    return quantized, scales


def fp8_block128_swiglu_clamp_linear(
    gate_up: torch.Tensor,
    weight: torch.Tensor,
    weight_scales: torch.Tensor,
    swiglu_limit: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Run fused clamped-SwiGLU + pad + group128 FP8 quant + muDNN W8A8 GEMM."""
    from mate.deep_gemm import fp8_gemm_nt

    if gate_up.ndim != 2 or gate_up.dtype != torch.bfloat16:
        raise ValueError("Expected two-dimensional BF16 gate_up activations")
    rows = gate_up.shape[0]
    output = torch.empty(
        (rows, weight.shape[0]), dtype=out_dtype, device=gate_up.device
    )
    if rows == 0:
        return output
    quantized, scales = swiglu_clamp_pad_group128_quant_fp8(
        gate_up, weight.shape[1], swiglu_limit
    )
    fp8_gemm_nt((quantized, scales), (weight, weight_scales), output, backend="mudnn")
    return output


def dequantize_fp8_block_weight_to_bf16(
    weight: torch.Tensor,
    scales: torch.Tensor,
    block_size: tuple[int, int] | list[int],
) -> torch.Tensor:
    """Dequantize a fine-block 2D FP8 weight to contiguous BF16 once at load time."""
    from vllm_musa.kernels.fp8_block_bf16 import _dequant

    if weight.ndim != 2 or weight.dtype != torch.float8_e4m3fn:
        raise ValueError("Expected a two-dimensional E4M3 weight")
    if scales.ndim != 2 or scales.dtype != torch.float32:
        raise ValueError("Expected two-dimensional FP32 block scales")
    if len(block_size) != 2:
        raise ValueError(f"Expected 2D weight_block_size, got {block_size!r}")
    group_r, group_c = int(block_size[0]), int(block_size[1])
    rows, cols = weight.shape
    if rows <= 0 or cols <= 0 or group_r <= 0 or group_c <= 0:
        raise ValueError("Expected positive weight and block dimensions")
    expected_scales = (triton.cdiv(rows, group_r), triton.cdiv(cols, group_c))
    if tuple(scales.shape) != expected_scales:
        raise ValueError(
            f"Expected scale shape {expected_scales} for weight {tuple(weight.shape)} "
            f"and block_size {(group_r, group_c)}, got {tuple(scales.shape)}"
        )
    if 256 % group_c == 0 and weight.stride(-1) == 1 and scales.stride(-1) == 1:
        return _dequant(weight, scales, group_r, group_c)
    expanded = scales.repeat_interleave(group_r, dim=0)[:rows].repeat_interleave(
        group_c, dim=1
    )[:, :cols]
    return (weight.to(torch.float32) * expanded).to(torch.bfloat16).contiguous()
