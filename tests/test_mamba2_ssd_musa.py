# SPDX-License-Identifier: Apache-2.0
"""MUSA regression for the Mamba2 SSD Triton reference path."""

from __future__ import annotations

import pytest
import torch
import torchada  # noqa: F401
from vllm.model_executor.layers.mamba.ops.ssd_combined import (
    mamba_chunk_scan_combined_varlen,
)


def _require_musa() -> None:
    if not (hasattr(torch.version, "musa") and torch.version.musa is not None):
        pytest.skip("MUSA-only regression")
    if not (hasattr(torch, "musa") and torch.musa.is_available()):
        pytest.skip("MUSA device is unavailable")


def _ssd_inputs(
    *,
    heads: int,
    head_dim: int,
    groups: int = 8,
    dstate: int = 128,
    chunk_size: int = 128,
) -> dict:
    _require_musa()
    torch.manual_seed(0)
    device = torch.device("musa")
    tokens = chunk_size
    nchunks = 1
    state_dtype = torch.float32

    x = torch.randn(tokens, heads, head_dim, device=device, dtype=torch.bfloat16)
    B = torch.randn(tokens, groups, dstate, device=device, dtype=torch.bfloat16)
    final_states = torch.empty(
        1, heads, head_dim, dstate, device=device, dtype=state_dtype
    )
    return {
        "x": x,
        "dt": torch.randn(tokens, heads, device=device, dtype=torch.bfloat16),
        "A": torch.full((heads,), -0.5, device=device, dtype=torch.float32),
        "B": B,
        "C": torch.randn_like(B),
        "chunk_size": chunk_size,
        "cu_seqlens": torch.tensor([0, tokens], device=device, dtype=torch.int32),
        "cu_chunk_seqlens": torch.tensor([0, tokens], device=device, dtype=torch.int32),
        "last_chunk_indices": torch.tensor(
            [nchunks - 1], device=device, dtype=torch.int32
        ),
        "seq_idx": torch.zeros(nchunks, device=device, dtype=torch.int32),
        "out": torch.empty_like(x),
        "D": torch.ones(heads, head_dim, device=device, dtype=torch.float32),
        "dt_bias": torch.zeros(heads, device=device, dtype=torch.float32),
        "dt_softplus": True,
        "dt_limit": (0.0, float("inf")),
        "state_dtype": state_dtype,
        "final_states_out": final_states,
        "final_state_indices": torch.zeros(1, device=device, dtype=torch.int32),
    }


def _run_reference_ssd(inputs: dict) -> torch.Tensor:
    result = mamba_chunk_scan_combined_varlen(**inputs, backend="triton")
    torch.accelerator.synchronize()
    if result is None:
        result = inputs["final_states_out"]
    assert torch.isfinite(result).all().item()
    return result


def test_mamba2_reference_ssd_works_on_musa_triton32() -> None:
    inputs = _ssd_inputs(heads=128, head_dim=80)
    states = _run_reference_ssd(inputs)
    assert tuple(states.shape) == (1, 128, 80, 128)
