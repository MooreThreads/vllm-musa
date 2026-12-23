# SPDX-License-Identifier: Apache-2.0
"""Check aligned expert spans and DeepEP low-latency FP8 row splitting."""

from importlib import import_module

import pytest

pytest.importorskip("torchada")
torch = pytest.importorskip("torch")
if getattr(torch.version, "musa", None) is None:
    pytest.skip("Requires MUSA", allow_module_level=True)

native = import_module(
    "vllm.model_executor.layers.fused_moe.experts.batched_deep_gemm_moe"
)
split = import_module("vllm_musa.model_executor.layers.fused_moe.masked_quant")


@pytest.mark.parametrize("capacity", [64, 1024])
@pytest.mark.parametrize("clamp_limit", [None, 0.75])
def test_masked_silu_row_split(capacity, clamp_limit):
    rows = [0, 1, 2, 3, 4, 5, 7, 8, 13, 16, 24, 31, 39, 47, 48, capacity]
    counts = torch.tensor(rows, dtype=torch.int32, device="musa")
    x = torch.randn((len(rows), capacity, 4096), dtype=torch.bfloat16, device="musa")
    fmt = native.DeepGemmQuantScaleFMT.FLOAT32
    expected, scales = native.persistent_masked_m_silu_mul_quant(
        x, counts, quant_scale_fmt=fmt, clamp_limit=clamp_limit
    )
    actual, actual_scales = split.row_split_masked_silu_mul_quant(
        x, counts, quant_scale_fmt=fmt, clamp_limit=clamp_limit
    )

    assert actual.dtype == expected.dtype
    assert actual.stride() == expected.stride()
    assert actual_scales.stride() == scales.stride()
    assert torch.equal(actual_scales.view(torch.int32), scales.view(torch.int32))
    # The native launcher leaves FP8 data outside the valid expert rows uninitialized.
    for expert, count in enumerate(rows):
        assert torch.equal(
            actual[expert, :count].view(torch.uint8),
            expected[expert, :count].view(torch.uint8),
        )


@pytest.mark.parametrize("counts", [(0, 0, 0), (128, 0, 256), (128, 128, 256)])
def test_expert_quantization_skips_only_unused_capacity(counts):
    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        silu_mul_per_token_group_quant_fp8_colmajor as quantize,
    )

    x = torch.randn(512, 4096, dtype=torch.bfloat16, device="musa")
    lengths = torch.tensor(counts, dtype=torch.int32, device=x.device)
    dense, scales = quantize(x, use_ue8m0=False)
    out = torch.empty_like(dense)
    out.view(torch.uint8).fill_(255)
    actual, actual_scales = quantize(
        x,
        output=out,
        use_ue8m0=False,
        expert_ends=lengths.sum(dim=0, keepdim=True, dtype=torch.int32),
        expert_alignment=128,
    )
    end = sum(counts)
    assert torch.equal(actual[:end].view(torch.uint8), dense[:end].view(torch.uint8))
    assert actual_scales.stride() == scales.stride()
    assert torch.equal(
        actual_scales[:end].view(torch.int32), scales[:end].view(torch.int32)
    )
    assert (actual[end:].view(torch.uint8) == 255).all()
