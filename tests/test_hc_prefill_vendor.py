# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Parity and guard tests for the MUSA Qwen4Exp HC prefill fast paths."""

import os
import types

import pytest
import torch
import torch.nn.functional as F

from vllm_musa.kernels.hc_mix import (
    HC_COMBINE_PREFILL_MIN_ROWS,
    HC_MIX_PREFILL_MIN_ROWS,
    hc_combine_prefill,
    hc_mix_prefill,
    supports_hc_combine_prefill,
    supports_hc_mix_prefill,
)

pytestmark = pytest.mark.skipif(
    not hasattr(torch, "musa") or not torch.musa.is_available(),
    reason="requires MUSA",
)


def _merged_linear(weight: torch.Tensor):
    from vllm.model_executor.layers.linear import MergedColumnParallelLinear

    class DummyMergedColumnParallelLinear(MergedColumnParallelLinear):
        def __init__(self, weight: torch.Tensor) -> None:
            torch.nn.Module.__init__(self)
            self.weight = weight

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.linear(x, self.weight)

    return DummyMergedColumnParallelLinear(weight)


def _replicated_linear(weight: torch.Tensor):
    from vllm.model_executor.layers.linear import ReplicatedLinear

    class DummyReplicatedLinear(ReplicatedLinear):
        def __init__(self, weight: torch.Tensor) -> None:
            torch.nn.Module.__init__(self)
            self.weight = weight

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.linear(x, self.weight)

    return DummyReplicatedLinear(weight)


MODEL_SHAPES = [
    pytest.param(2048, 256, 4, 12, id="qwen4-2048-r256"),
    pytest.param(2560, 320, 4, 12, id="qwen38-2560-r320"),
]
ROW_COUNTS = [384, 400, 1024, 4096, 8192]


def _reference_mix(
    x: torch.Tensor,
    down_weight: torch.Tensor,
    up_weight: torch.Tensor,
    rank: int,
    hc_count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    from vllm.models.qwen4_exp.nvidia.ops.hc import hc_gate_mix, hc_silu

    down = F.linear(x, down_weight).to(torch.bfloat16)
    pad = down.shape[1] - rank - hc_count
    lora, injection, _ = down.split([rank, hc_count, pad], dim=-1)
    lora = hc_silu(lora, hc_count)
    gate = F.linear(lora, up_weight).to(torch.bfloat16)
    return hc_gate_mix(x, gate, hc_count), injection


def _reference_combine(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor | None,
    hc_count: int,
) -> torch.Tensor:
    from vllm.models.qwen4_exp.nvidia.ops.hc import hc_combine

    return hc_combine(residual, block_output, injection_logits, hc_count)


def _assert_bit_equal(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert actual.view(torch.int16).equal(expected.view(torch.int16))


@pytest.mark.parametrize("hidden_size,rank,hc_count,pad", MODEL_SHAPES)
@pytest.mark.parametrize("rows", ROW_COUNTS)
def test_hc_mix_prefill_parity(
    hidden_size: int,
    rank: int,
    hc_count: int,
    pad: int,
    rows: int,
) -> None:
    torch.manual_seed(rows + hidden_size)
    width = hidden_size * hc_count
    with torch.no_grad():
        x = torch.randn(rows, width, dtype=torch.bfloat16, device="musa")
        down_weight = torch.randn(
            rank + hc_count + pad,
            width,
            dtype=torch.bfloat16,
            device="musa",
        )
        up_weight = torch.randn(width, rank, dtype=torch.bfloat16, device="musa")
        actual_mixed, actual_injection = hc_mix_prefill(
            x, down_weight, up_weight, rank, hc_count
        )
        expected_mixed, expected_injection = _reference_mix(
            x, down_weight, up_weight, rank, hc_count
        )
    _assert_bit_equal(actual_mixed, expected_mixed)
    _assert_bit_equal(actual_injection, expected_injection)


@pytest.mark.parametrize("hidden_size,rank,hc_count,pad", MODEL_SHAPES)
@pytest.mark.parametrize("rows", ROW_COUNTS)
def test_hc_combine_prefill_parity(
    hidden_size: int,
    rank: int,
    hc_count: int,
    pad: int,
    rows: int,
) -> None:
    del rank, pad
    torch.manual_seed(rows + hidden_size + 1)
    width = hidden_size * hc_count
    with torch.no_grad():
        residual = torch.randn(rows, width, dtype=torch.bfloat16, device="musa")
        block = torch.randn(rows, hidden_size, dtype=torch.bfloat16, device="musa")
        injection = torch.randn(rows, hc_count, dtype=torch.bfloat16, device="musa")
        actual = hc_combine_prefill(residual, block, injection, hc_count)
        expected = _reference_combine(residual, block, injection, hc_count)
    _assert_bit_equal(actual, expected)


def test_hc_combine_prefill_unit_parity() -> None:
    rows, hidden_size, hc_count = 400, 2048, 4
    width = hidden_size * hc_count
    torch.manual_seed(rows + hidden_size + 3)
    with torch.no_grad():
        residual = torch.randn(rows, width, dtype=torch.bfloat16, device="musa")
        block = torch.randn(rows, hidden_size, dtype=torch.bfloat16, device="musa")
        actual = hc_combine_prefill(residual, block, None, hc_count)
        expected = _reference_combine(residual, block, None, hc_count)
    _assert_bit_equal(actual, expected)


def test_hc_combine_prefill_rounding_boundaries() -> None:
    hidden_size, hc_count = 2048, 4
    rows = HC_COMBINE_PREFILL_MIN_ROWS
    width = hidden_size * hc_count
    residual_values = [1.0, 1.0 + 1.0 / 128.0]
    block_value = 1.0 / 256.0
    with torch.no_grad():
        for residual_value in residual_values:
            residual = torch.full(
                (rows, width),
                residual_value,
                dtype=torch.bfloat16,
                device="musa",
            )
            block = torch.full(
                (rows, hidden_size),
                block_value,
                dtype=torch.bfloat16,
                device="musa",
            )
            injection = torch.zeros(
                (rows, hc_count), dtype=torch.bfloat16, device="musa"
            )
            actual = hc_combine_prefill(residual, block, injection, hc_count)
            expected = (
                (
                    residual.float().unflatten(-1, (hc_count, -1))
                    + block.float().unsqueeze(-2)
                )
                .flatten(-2)
                .to(torch.bfloat16)
            )
            _assert_bit_equal(actual, expected)


def test_hc_prefill_propagates_nan_and_inf() -> None:
    rows, hidden_size, rank, hc_count = 400, 2048, 256, 4
    width = hidden_size * hc_count
    with torch.no_grad():
        x = torch.randn(rows, width, dtype=torch.bfloat16, device="musa")
        down_weight = torch.randn(
            rank + hc_count,
            width,
            dtype=torch.bfloat16,
            device="musa",
        )
        up_weight = torch.randn(width, rank, dtype=torch.bfloat16, device="musa")
        x[0, 0] = float("nan")
        x[1, 0] = float("inf")

        actual_mixed, actual_injection = hc_mix_prefill(
            x, down_weight, up_weight, rank, hc_count
        )
        expected_mixed, expected_injection = _reference_mix(
            x, down_weight, up_weight, rank, hc_count
        )
        assert torch.equal(torch.isnan(actual_mixed), torch.isnan(expected_mixed))
        assert torch.equal(torch.isinf(actual_mixed), torch.isinf(expected_mixed))
        assert torch.equal(
            torch.isnan(actual_injection), torch.isnan(expected_injection)
        )
        assert torch.equal(
            torch.isinf(actual_injection), torch.isinf(expected_injection)
        )

        residual = torch.randn(rows, width, dtype=torch.bfloat16, device="musa")
        block = torch.randn(rows, hidden_size, dtype=torch.bfloat16, device="musa")
        injection = torch.randn(rows, hc_count, dtype=torch.bfloat16, device="musa")
        residual[0, 0] = float("nan")
        block[1, 0] = float("inf")
        actual = hc_combine_prefill(residual, block, injection, hc_count)
        expected = _reference_combine(residual, block, injection, hc_count)
        assert torch.equal(torch.isnan(actual), torch.isnan(expected))
        assert torch.equal(torch.isinf(actual), torch.isinf(expected))


def test_hc_prefill_is_deterministic() -> None:
    rows, hidden_size, rank, hc_count = 1024, 2048, 256, 4
    width = hidden_size * hc_count
    with torch.no_grad():
        x = torch.randn(rows, width, dtype=torch.bfloat16, device="musa")
        down_weight = torch.randn(
            rank + hc_count, width, dtype=torch.bfloat16, device="musa"
        )
        up_weight = torch.randn(width, rank, dtype=torch.bfloat16, device="musa")
        first_mixed, first_injection = hc_mix_prefill(
            x, down_weight, up_weight, rank, hc_count
        )
        second_mixed, second_injection = hc_mix_prefill(
            x, down_weight, up_weight, rank, hc_count
        )
        _assert_bit_equal(first_mixed, second_mixed)
        _assert_bit_equal(first_injection, second_injection)

        block = torch.randn(rows, hidden_size, dtype=torch.bfloat16, device="musa")
        first = hc_combine_prefill(x, block, first_injection, hc_count)
        second = hc_combine_prefill(x, block, second_injection, hc_count)
        _assert_bit_equal(first, second)


def test_gated_residual_prefill_dispatch_matches_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm.models.qwen4_exp.nvidia.hyperconnection import GatedResidual

    rows, hidden_size, rank, hc_count, pad = 400, 2048, 256, 4, 12
    width = hidden_size * hc_count
    down = torch.nn.Linear(
        width,
        rank + hc_count + pad,
        bias=False,
        dtype=torch.bfloat16,
        device="musa",
    )
    up = torch.nn.Linear(
        rank,
        width,
        bias=False,
        dtype=torch.bfloat16,
        device="musa",
    )
    residual = types.SimpleNamespace(
        use_combine=True,
        _use_hc_down_silu=False,
        _use_musa_hc_down_silu=False,
        input_mix_weight_down_block_inject=_merged_linear(down.weight),
        input_mix_weight_up=_replicated_linear(up.weight),
        lora_rank=rank,
        hc_lowrank=rank,
        hc_count=hc_count,
        pad_size=pad,
    )
    residual._down_and_inject = types.MethodType(
        GatedResidual._down_and_inject, residual
    )

    torch.manual_seed(100082)
    with torch.no_grad():
        x = torch.randn(rows, width, dtype=torch.bfloat16, device="musa")
        monkeypatch.setenv("VLLM_MUSA_HC_PREFILL", "1")
        fast_mixed, fast_injection = GatedResidual._mix_projection(residual, x)
        monkeypatch.setenv("VLLM_MUSA_HC_PREFILL", "0")
        fallback_mixed, fallback_injection = GatedResidual._mix_projection(residual, x)
    _assert_bit_equal(fast_mixed, fallback_mixed)
    _assert_bit_equal(fast_injection, fallback_injection)


def test_hc_prefill_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    hidden_size, rank, hc_count = 2048, 256, 4
    width = hidden_size * hc_count
    with torch.no_grad():
        x = torch.empty(
            (HC_MIX_PREFILL_MIN_ROWS, width),
            dtype=torch.bfloat16,
            device="musa",
        )
        down_weight = torch.empty(
            (rank + hc_count, width),
            dtype=torch.bfloat16,
            device="musa",
        )
        up_weight = torch.empty((width, rank), dtype=torch.bfloat16, device="musa")
        assert supports_hc_mix_prefill(x, down_weight, up_weight, rank, hc_count)
        assert not supports_hc_mix_prefill(
            x[: HC_MIX_PREFILL_MIN_ROWS - 1],
            down_weight,
            up_weight,
            rank,
            hc_count,
        )
        assert not supports_hc_mix_prefill(
            x.float(), down_weight, up_weight, rank, hc_count
        )

        combine_hidden = 2560
        combine_width = combine_hidden * hc_count
        residual = torch.empty(
            (HC_COMBINE_PREFILL_MIN_ROWS, combine_width),
            dtype=torch.bfloat16,
            device="musa",
        )
        block = torch.empty(
            (HC_COMBINE_PREFILL_MIN_ROWS, combine_hidden),
            dtype=torch.bfloat16,
            device="musa",
        )
        injection = torch.empty(
            (HC_COMBINE_PREFILL_MIN_ROWS, hc_count),
            dtype=torch.bfloat16,
            device="musa",
        )
        assert supports_hc_combine_prefill(residual, block, injection, hc_count)
        assert not supports_hc_combine_prefill(
            residual[: HC_COMBINE_PREFILL_MIN_ROWS - 1],
            block[: HC_COMBINE_PREFILL_MIN_ROWS - 1],
            injection[: HC_COMBINE_PREFILL_MIN_ROWS - 1],
            hc_count,
        )
        qwen4_residual = torch.empty(
            (HC_COMBINE_PREFILL_MIN_ROWS, hidden_size * hc_count),
            dtype=torch.bfloat16,
            device="musa",
        )
        qwen4_block = torch.empty(
            (HC_COMBINE_PREFILL_MIN_ROWS, hidden_size),
            dtype=torch.bfloat16,
            device="musa",
        )
        assert not supports_hc_combine_prefill(
            qwen4_residual,
            qwen4_block,
            injection,
            hc_count,
        )

        monkeypatch.setenv("VLLM_MUSA_HC_PREFILL", "0")
        assert not supports_hc_mix_prefill(x, down_weight, up_weight, rank, hc_count)
        assert not supports_hc_combine_prefill(residual, block, injection, hc_count)
        assert os.environ["VLLM_MUSA_HC_PREFILL"] == "0"
