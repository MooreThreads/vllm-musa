# SPDX-License-Identifier: Apache-2.0
"""Regression checks for the standard paged Triton cache writer."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.mark.parametrize(
    "is_musa, capability, warps",
    [(True, (2, 2), 8), (True, (3, 1), 16), (False, (8, 0), 16)],
)
def test_kv_launch(monkeypatch, is_musa, capability, warps):
    from vllm.v1.attention.ops import triton_reshape_and_cache_flash as ops

    key = SimpleNamespace(
        is_musa=is_musa,
        device=SimpleNamespace(index=0),
        shape=(5, 8, 128),
        stride=lambda: (6144, 128, 1),
    )
    cache = SimpleNamespace(
        ndim=4,
        shape=(3, 32, 8, 128),
        dtype="bf16",
        stride=lambda: (32768, 1024, 128, 1),
    )
    musa_cap = Mock(return_value=capability)
    monkeypatch.setattr(
        ops,
        "torch",
        SimpleNamespace(
            musa=SimpleNamespace(get_device_capability=musa_cap),
            cuda=SimpleNamespace(get_device_capability=lambda _: capability),
        ),
    )
    monkeypatch.setattr(
        ops,
        "current_platform",
        SimpleNamespace(
            is_rocm=lambda: False,
            is_xpu=lambda: False,
        ),
    )

    calls = []

    class Launch:
        def __getitem__(self, grid):
            def record(**kw):
                calls.append(
                    (grid(kw), kw["TILE_SIZE"], kw["num_warps"], kw["num_stages"])
                )

            return record

    monkeypatch.setattr(ops, "reshape_and_cache_kernel_flash", Launch())
    ops.triton_reshape_and_cache_flash(
        key, key, cache, cache, SimpleNamespace(shape=(5,)), "auto", None, None
    )
    assert calls == [((5, 2), 512, warps, 10)]
    if is_musa:
        musa_cap.assert_called_once_with(0)
    else:
        musa_cap.assert_not_called()


def test_mp22_cache_contents():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_musa")
    from vllm.v1.attention.ops import triton_reshape_and_cache_flash as ops

    import vllm_musa  # noqa: F401

    if not torch.musa.is_available() or torch.musa.get_device_capability() != (2, 2):
        pytest.skip("Requires MP22")
    slots = [32, 95, -1, 31, 0]
    qkv = torch.randn(len(slots), 48, 128, device="musa", dtype=torch.bfloat16)
    key, value = qkv[:, 32:40], qkv[:, 40:]
    cache = torch.full((2, 3, 32, 8, 128), -77, dtype=key.dtype, device="musa")
    expected = cache.clone()
    for i, slot in enumerate(slots):
        if slot >= 0:
            expected[0, slot // 32, slot % 32].copy_(key[i])
            expected[1, slot // 32, slot % 32].copy_(value[i])
    scale = torch.ones(1, device="musa")
    ops.triton_reshape_and_cache_flash(
        key,
        value,
        cache[0],
        cache[1],
        torch.tensor(slots, device="musa"),
        "auto",
        scale,
        scale,
    )
    torch.musa.synchronize()
    torch.testing.assert_close(cache, expected, atol=0, rtol=0)
