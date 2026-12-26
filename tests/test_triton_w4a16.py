import pytest

pytest.importorskip("torchada")

import torch


def _pack_nibbles(values: torch.Tensor) -> torch.Tensor:
    shifts = torch.arange(0, 32, 4, dtype=torch.int32)
    return (values.unflatten(-1, (-1, 8)) << shifts).sum(-1, dtype=torch.int32)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "rows,group_size,explicit_zeros",
    [
        (1, 32, False),
        (33, 64, True),
        (64, 128, False),
        (65, 128, False),
        (128, 128, False),
        (16384, 128, False),
        (16384, 128, True),
    ],
)
def test_w4a16_decode_and_prefill_match_reference(
    rows: int, group_size: int, explicit_zeros: bool, dtype: torch.dtype
) -> None:
    """Check MUSA split-K decode, its 64-row boundary and full warmup tiles."""
    if not getattr(torch.version, "musa", None) or not torch.musa.is_available():
        pytest.skip("requires a MUSA device")

    from vllm.model_executor.kernels.linear.mixed_precision.triton_w4a16 import (
        triton_w4a16_gemm,
    )

    generator = torch.Generator().manual_seed(0)
    inputs = (0.25 * torch.randn(rows, 256, generator=generator)).to(dtype)
    codes = torch.randint(16, (256, 256), dtype=torch.int32, generator=generator)
    shape = (256 // group_size, 256)
    scales = (0.05 * torch.rand(shape, generator=generator)).to(dtype)
    zeros = torch.full(shape, 8, dtype=torch.int32)
    if explicit_zeros:
        zeros = torch.randint(16, shape, dtype=torch.int32, generator=generator)

    output = triton_w4a16_gemm(
        a=inputs.to("musa"),
        b_q=_pack_nibbles(codes).to("musa"),
        scales=scales.to("musa"),
        qzeros=_pack_nibbles(zeros).to("musa") if explicit_zeros else None,
        group_size=group_size,
        zp_bias=8,
        bits=4,
    )
    centered = codes - zeros.repeat_interleave(group_size, dim=0)
    weights = centered.to(dtype) * scales.repeat_interleave(group_size, dim=0)
    expected = (inputs.float() @ weights.float()).to(dtype)
    torch.testing.assert_close(output.cpu(), expected, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("groups,expected_splits", [(1, 1), (4, 4), (8, 8), (9, 5)])
def test_w4a16_decode_skips_empty_splits(monkeypatch, groups, expected_splits):
    """N=1024 requests eight splits before accounting for group alignment."""
    if not getattr(torch.version, "musa", None) or not torch.musa.is_available():
        pytest.skip("requires a MUSA device")

    from vllm.model_executor.kernels.linear.mixed_precision import triton_w4a16 as w4

    launches = []
    kernel = w4.triton_w4a16_gemm_split_kernel
    run = kernel.run

    def record_launch(*args, **kwargs):
        launches.append(kwargs["grid"][2])
        return run(*args, **kwargs)

    monkeypatch.setattr(kernel, "run", record_launch)
    k, n = groups * 128, 1024
    x = torch.ones((1, k), device="musa", dtype=torch.float16)
    codes = torch.full((k, n), 9, dtype=torch.int32)
    scales = torch.ones((groups, n), device="musa", dtype=x.dtype)
    out = w4.triton_w4a16_gemm(x, _pack_nibbles(codes).to("musa"), scales, None, 128)
    assert launches == [expected_splits]
    torch.testing.assert_close(out.cpu(), torch.full((1, n), k, dtype=x.dtype))
