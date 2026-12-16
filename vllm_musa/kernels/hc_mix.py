# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MUSA prefill fast paths for Qwen4Exp hyper-connections.

The decode path keeps the existing launch-oriented kernels.  Large prefills
use the vendor GEMMs and small TileLang epilogues, matching SGLang qzg/qwen4-opt
at 2df3e27bf3ffe95961f35ab9eae965285ec06b92 without changing the prefill math.
"""


import functools
import os

import tilelang
import tilelang.language as T
import torch
from vllm.triton_utils import tl, triton

from vllm_musa.jit_kernel.tilelang.utils import (
    MUSA_COMMON_PASS_CONFIGS,
    MUSA_COMPILE_FLAGS,
    tilelang_dtype,
)

LOG2E = 1.4426950408889634

# Measured on S5000 for hc=4 and the Qwen4/Qwen3.8 shapes.  Below this
# boundary the existing kernels win; decode never reaches these helpers.
HC_MIX_PREFILL_MIN_ROWS = 400
HC_COMBINE_PREFILL_MIN_ROWS = 4096

_HC_PREFILL_PASS_CONFIGS = dict(MUSA_COMMON_PASS_CONFIGS)
# The SGLang audit found that disabling thread storage sync races a
# shared-to-GEMM hand-off.  These helpers currently contain no TileLang GEMM,
# but keep the safe setting for future tile experiments.
_HC_PREFILL_PASS_CONFIGS.pop(
    tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC, None
)
if hasattr(tilelang.PassConfigKey, "TL_ENABLE_FAST_MATH"):
    _HC_PREFILL_PASS_CONFIGS[tilelang.PassConfigKey.TL_ENABLE_FAST_MATH] = True
elif hasattr(tilelang.PassConfigKey, "TL_DISABLE_FAST_MATH"):
    _HC_PREFILL_PASS_CONFIGS.pop(tilelang.PassConfigKey.TL_DISABLE_FAST_MATH, None)


def hc_prefill_enabled() -> bool:
    """Return whether the measured prefill fast paths are enabled."""
    return os.environ.get("VLLM_MUSA_HC_PREFILL", "1") != "0"


def _eager_launch_allowed() -> bool:
    if torch.compiler.is_compiling():
        return False
    is_capturing = getattr(torch.musa, "is_current_stream_capturing", None)
    if is_capturing is None:
        return True
    try:
        return not bool(is_capturing())
    except RuntimeError:
        return True


def supports_hc_mix_prefill(
    x: torch.Tensor,
    down_weight: torch.Tensor,
    up_weight: torch.Tensor,
    rank: int,
    hc_count: int,
) -> bool:
    if (
        not hc_prefill_enabled()
        or not _eager_launch_allowed()
        or torch.is_grad_enabled()
    ):
        return False
    if (
        x.ndim != 2
        or down_weight.ndim != 2
        or up_weight.ndim != 2
        or x.dtype != torch.bfloat16
        or down_weight.dtype != torch.bfloat16
        or up_weight.dtype != torch.bfloat16
    ):
        return False
    if (
        not x.is_contiguous()
        or not down_weight.is_contiguous()
        or not up_weight.is_contiguous()
    ):
        return False

    rows, hidden_all = x.shape
    if rows < HC_MIX_PREFILL_MIN_ROWS or hc_count <= 0 or rank <= 0:
        return False
    if hidden_all % hc_count != 0:
        return False
    hidden_size = hidden_all // hc_count
    if hidden_size % 8 != 0 or rank % 8 != 0:
        return False
    if down_weight.shape[1] != hidden_all:
        return False
    if down_weight.shape[0] < rank + hc_count:
        return False
    return up_weight.shape == (hidden_all, rank)


def supports_hc_combine_prefill(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor | None,
    hc_count: int,
) -> bool:
    if (
        not hc_prefill_enabled()
        or not _eager_launch_allowed()
        or torch.is_grad_enabled()
    ):
        return False
    if (
        residual.ndim != 2
        or block_output.ndim != 2
        or residual.dtype != torch.bfloat16
        or block_output.dtype != torch.bfloat16
        or hc_count <= 0
    ):
        return False
    if not residual.is_contiguous() or not block_output.is_contiguous():
        return False

    rows, hidden_all = residual.shape
    if rows < HC_COMBINE_PREFILL_MIN_ROWS:
        return False
    if hidden_all % hc_count != 0:
        return False
    hidden_size = hidden_all // hc_count
    if hidden_size % 8 != 0 or hidden_size < 2560:
        return False
    if block_output.shape != (rows, hidden_size):
        return False
    if injection_logits is not None:
        if (
            injection_logits.shape != (rows, hc_count)
            or injection_logits.dtype != torch.bfloat16
            or injection_logits.stride(1) != 1
        ):
            return False
    return True


@functools.lru_cache(maxsize=32)
@tilelang.jit(
    target="musa",
    pass_configs=_HC_PREFILL_PASS_CONFIGS,
    compile_flags=MUSA_COMPILE_FLAGS,
)
def _hc_prefill_silu_kernel(
    lowrank: int,
    down_width: int,
    hc_count: int,
    dtype: str,
    bm: int = 128,
    bn: int = 32,
    threads: int = 256,
):
    rows = T.dynamic("rows")

    @T.prim_func
    def hc_prefill_silu(
        down: T.Tensor((rows, down_width), dtype),
        out: T.Tensor((rows, lowrank), dtype),
    ):
        with T.Kernel(
            T.ceildiv(lowrank, bn), T.ceildiv(rows, bm), threads=threads
        ) as (bx, by):
            for i, j in T.Parallel(bm, bn):
                row = by * bm + i
                col = bx * bn + j
                if row < rows and col < lowrank:
                    value = T.cast(down[row, col], "float32") / hc_count
                    out[row, col] = T.cast(
                        value / (1.0 + T.exp2(-value * LOG2E)), dtype
                    )

    return hc_prefill_silu


@functools.lru_cache(maxsize=32)
@tilelang.jit(
    target="musa",
    pass_configs=_HC_PREFILL_PASS_CONFIGS,
    compile_flags=MUSA_COMPILE_FLAGS,
)
def _hc_prefill_mix_epilogue_kernel(
    hidden_size: int,
    hc_count: int,
    dtype: str,
    bm: int = 8,
    bn: int = 32,
    threads: int = 128,
):
    rows = T.dynamic("rows")
    groups = tuple(range(hc_count))

    @T.prim_func
    def hc_prefill_mix_epilogue(
        up: T.Tensor((rows, hc_count * hidden_size), dtype),
        x: T.Tensor((rows, hc_count * hidden_size), dtype),
        out: T.Tensor((rows, hidden_size), dtype),
    ):
        with T.Kernel(
            T.ceildiv(hidden_size, bn), T.ceildiv(rows, bm), threads=threads
        ) as (bx, by):
            for i, j in T.Parallel(bm, bn):
                row = by * bm + i
                col = bx * bn + j
                if row < rows and col < hidden_size:
                    out[row, col] = T.cast(
                        sum(
                            [
                                1.0
                                / (
                                    1.0
                                    + T.exp2(
                                        -T.cast(
                                            up[row, group * hidden_size + col],
                                            "float32",
                                        )
                                        * LOG2E
                                    )
                                )
                                * T.cast(
                                    x[row, group * hidden_size + col], "float32"
                                )
                                for group in groups
                            ]
                        )
                        / hc_count,
                        dtype,
                    )

    return hc_prefill_mix_epilogue


_HC_PREFILL_GATE_ROWS = 64


@triton.jit
def _hc_prefill_gate_kernel(
    injection_ptr,
    gate_ptr,
    rows,
    injection_stride,
    HC_COUNT: tl.constexpr,
    HC_PAD: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
):
    row_offsets = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    group_offsets = tl.arange(0, HC_PAD)
    mask = (row_offsets[:, None] < rows) & (group_offsets[None, :] < HC_COUNT)
    injection = tl.load(
        injection_ptr
        + row_offsets[:, None] * injection_stride
        + group_offsets[None, :],
        mask,
        other=0.0,
    )
    gate = 2.0 * tl.sigmoid(injection.to(tl.float32) / HC_COUNT)
    tl.store(
        gate_ptr
        + row_offsets[:, None] * HC_COUNT
        + group_offsets[None, :],
        gate,
        mask,
    )


@functools.lru_cache(maxsize=32)
@tilelang.jit(
    target="musa",
    pass_configs=_HC_PREFILL_PASS_CONFIGS,
    compile_flags=MUSA_COMPILE_FLAGS,
)
def _hc_prefill_combine_apply_gated_kernel(
    hidden_size: int,
    hc_count: int,
    dtype: str,
    threads: int = 512,
):
    rows = T.dynamic("rows")
    width = hc_count * hidden_size

    @T.prim_func
    def hc_prefill_combine_apply_gated(
        gate: T.Tensor((rows, hc_count), "float32"),
        residual: T.Tensor((rows, width), dtype),
        block: T.Tensor((rows, hidden_size), dtype),
        out: T.Tensor((rows, width), dtype),
    ):
        with T.Kernel(rows, threads=threads) as row:
            for col in T.Parallel(width):
                group = col // hidden_size
                out[row, col] = T.cast(
                    T.cast(residual[row, col], "float32")
                    + gate[row, group]
                    * T.cast(block[row, col % hidden_size], "float32"),
                    dtype,
                )

    return hc_prefill_combine_apply_gated


@functools.lru_cache(maxsize=32)
@tilelang.jit(
    target="musa",
    pass_configs=_HC_PREFILL_PASS_CONFIGS,
    compile_flags=MUSA_COMPILE_FLAGS,
)
def _hc_prefill_combine_apply_unit_kernel(
    hidden_size: int,
    hc_count: int,
    dtype: str,
    threads: int = 512,
):
    rows = T.dynamic("rows")
    width = hc_count * hidden_size

    @T.prim_func
    def hc_prefill_combine_apply_unit(
        residual: T.Tensor((rows, width), dtype),
        block: T.Tensor((rows, hidden_size), dtype),
        out: T.Tensor((rows, width), dtype),
    ):
        with T.Kernel(rows, threads=threads) as row:
            for col in T.Parallel(width):
                out[row, col] = T.cast(
                    T.cast(residual[row, col], "float32")
                    + T.cast(block[row, col % hidden_size], "float32"),
                    dtype,
                )

    return hc_prefill_combine_apply_unit


def hc_mix_prefill(
    x: torch.Tensor,
    down_weight: torch.Tensor,
    up_weight: torch.Tensor,
    rank: int,
    hc_count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the merged down+inject, SiLU, up, and gate-mean prefill path."""
    rows, hidden_all = x.shape
    hidden_size = hidden_all // hc_count
    dtype = tilelang_dtype(x.dtype)

    down = torch.mm(x, down_weight.t())
    lowrank_act = torch.empty(
        (rows, rank), dtype=x.dtype, device=x.device
    )
    _hc_prefill_silu_kernel(rank, down.shape[1], hc_count, dtype)(
        down, lowrank_act
    )
    up = torch.mm(lowrank_act, up_weight.t())
    mixed = torch.empty(
        (rows, hidden_size), dtype=x.dtype, device=x.device
    )
    _hc_prefill_mix_epilogue_kernel(hidden_size, hc_count, dtype)(
        up, x, mixed
    )
    return mixed, down[:, rank : rank + hc_count]


def hc_combine_prefill(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor | None,
    hc_count: int,
) -> torch.Tensor:
    """Run a reduction-free prefill combine before the separate RMSNorm."""
    rows, hidden_all = residual.shape
    hidden_size = hidden_all // hc_count
    dtype = tilelang_dtype(residual.dtype)
    out = torch.empty_like(residual)

    if injection_logits is None:
        _hc_prefill_combine_apply_unit_kernel(
            hidden_size, hc_count, dtype
        )(residual, block_output, out)
        return out

    gate = torch.empty(
        (rows, hc_count), dtype=torch.float32, device=residual.device
    )
    _hc_prefill_gate_kernel[(triton.cdiv(rows, _HC_PREFILL_GATE_ROWS),)](
        injection_logits,
        gate,
        rows,
        injection_logits.stride(0),
        HC_COUNT=hc_count,
        HC_PAD=triton.next_power_of_2(hc_count),
        BLOCK_ROWS=_HC_PREFILL_GATE_ROWS,
        num_warps=4,
    )
    _hc_prefill_combine_apply_gated_kernel(
        hidden_size, hc_count, dtype
    )(gate, residual, block_output, out)
    return out


__all__ = [
    "HC_COMBINE_PREFILL_MIN_ROWS",
    "HC_MIX_PREFILL_MIN_ROWS",
    "hc_combine_prefill",
    "hc_mix_prefill",
    "hc_prefill_enabled",
    "supports_hc_combine_prefill",
    "supports_hc_mix_prefill",
]
