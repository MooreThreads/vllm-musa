from __future__ import annotations

import pytest
import torch


class _FakeTensor:
    def __init__(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        *,
        device: str = "musa:0",
        contiguous: bool = True,
        strides: tuple[int, ...] | None = None,
    ) -> None:
        self.shape = shape
        self.ndim = len(shape)
        self.dtype = dtype
        self.device = torch.device(device)
        self._contiguous = contiguous
        if strides is None:
            strides = tuple(torch.empty(shape, device="meta").stride() if shape else ())
        self._strides = strides

    def is_contiguous(self) -> bool:
        return self._contiguous

    def stride(self, dim: int | None = None):
        if dim is None:
            return self._strides
        return self._strides[dim]

    def __getitem__(self, item):
        if item == (slice(None), slice(None), 0, slice(None)):
            return _FakeTensor(
                (self.shape[0], self.shape[1], self.shape[3]),
                self.dtype,
                device=str(self.device),
                contiguous=self._contiguous,
                strides=(self._strides[0], self._strides[1], self._strides[3]),
            )
        raise AssertionError(f"unexpected fake slice: {item!r}")


def _decode_inputs():
    q = _FakeTensor((8, 4, 128), torch.bfloat16)
    k_cache = _FakeTensor(
        (32, 64, 1, 128),
        torch.bfloat16,
        strides=(8192, 128, 128, 1),
    )
    page_table = _FakeTensor((4, 8), torch.int32)
    visible = _FakeTensor((8,), torch.int32)
    logits = _FakeTensor((8, 512), torch.float32)
    return q, k_cache, page_table, visible, logits


def _prefill_inputs():
    q = _FakeTensor((256, 4, 128), torch.bfloat16)
    k_cache = _FakeTensor(
        (32, 64, 1, 128),
        torch.bfloat16,
        strides=(8192, 128, 128, 1),
    )
    page_table = _FakeTensor((2, 16), torch.int32)
    query_start_loc = _FakeTensor((3,), torch.int32)
    visible = _FakeTensor((256,), torch.int32)
    logits = _FakeTensor((256, 1024), torch.float32)
    return q, k_cache, page_table, query_start_loc, visible, logits


def test_decode_guard_accepts_only_the_native_contract(monkeypatch):
    from vllm_musa.jit_kernel.csrc import qsa_mqa_decode

    monkeypatch.setattr(qsa_mqa_decode, "_NATIVE_ENABLED", True)
    q, k_cache, page_table, visible, logits = _decode_inputs()
    check = qsa_mqa_decode.qsa_mqa_decode_supported

    assert check(q, k_cache, page_table, visible, logits, 2)
    assert not check(q, k_cache, page_table, visible, logits, 3)

    bad_dtype = _FakeTensor((8, 4, 128), torch.float16)
    assert not check(bad_dtype, k_cache, page_table, visible, logits, 2)

    bad_page_size = _FakeTensor(
        (32, 128, 1, 128),
        torch.bfloat16,
        strides=(16384, 128, 128, 1),
    )
    assert not check(q, bad_page_size, page_table, visible, logits, 2)

    noncontiguous = _FakeTensor((8, 512), torch.float32, contiguous=False)
    assert not check(q, k_cache, page_table, visible, noncontiguous, 2)

    monkeypatch.setattr(qsa_mqa_decode, "_NATIVE_ENABLED", False)
    assert not check(q, k_cache, page_table, visible, logits, 2)


def test_decode_guard_checks_fp8_mp31(monkeypatch):
    from vllm_musa.jit_kernel.csrc import qsa_mqa_decode

    monkeypatch.setattr(qsa_mqa_decode, "_NATIVE_ENABLED", True)
    q, k_cache, page_table, visible, logits = _decode_inputs()
    q.dtype = k_cache.dtype = torch.float8_e4m3fn
    check = qsa_mqa_decode.qsa_mqa_decode_supported

    monkeypatch.setattr(torch.musa, "get_device_capability", lambda _: (3, 1))
    assert check(q, k_cache, page_table, visible, logits, 2)
    page4 = _FakeTensor(
        (32, 4, 1, 128),
        torch.float8_e4m3fn,
        strides=(512, 128, 128, 1),
    )
    assert not check(q, page4, page_table, visible, logits, 2)

    monkeypatch.setattr(torch.musa, "get_device_capability", lambda _: (2, 8))
    assert not check(q, k_cache, page_table, visible, logits, 2)


def test_prefill_guard_checks_shape_layout_and_fp8_capability(monkeypatch):
    from vllm_musa.jit_kernel.tilelang import qsa_mqa_prefill

    monkeypatch.setattr(qsa_mqa_prefill, "_NATIVE_ENABLED", True)
    q, k_cache, table, starts, visible, logits = _prefill_inputs()
    check = qsa_mqa_prefill.qsa_mqa_prefill_supported

    assert check(q, k_cache, table, starts, visible, logits, 128, 0, 256)
    assert not check(q, k_cache, table, starts, visible, logits, 128, 1, 255)
    assert not check(
        q,
        k_cache,
        table,
        starts,
        visible,
        _FakeTensor((256, 1024), torch.float16),
        128,
        0,
        256,
    )

    q.dtype = k_cache.dtype = torch.float8_e4m3fn
    monkeypatch.setattr(torch.musa, "get_device_capability", lambda _: (3, 1))
    assert check(q, k_cache, table, starts, visible, logits, 128, 0, 256)
    narrow = _FakeTensor((256, 512), torch.float32)
    assert not check(q, k_cache, table, starts, visible, narrow, 128, 0, 256)
    monkeypatch.setattr(torch.musa, "get_device_capability", lambda _: (2, 8))
    assert not check(q, k_cache, table, starts, visible, logits, 128, 0, 256)

    monkeypatch.setattr(qsa_mqa_prefill, "_NATIVE_ENABLED", False)
    assert not check(q, k_cache, table, starts, visible, logits, 128, 0, 256)


def test_prefill_wrapper_passes_3d_cache_view_after_guard(monkeypatch):
    from vllm_musa.jit_kernel.tilelang import qsa_mqa_prefill

    monkeypatch.setattr(qsa_mqa_prefill, "_NATIVE_ENABLED", True)
    q, k_cache, table, starts, visible, logits = _prefill_inputs()
    seen = {}

    def kernel_factory(**kwargs):
        seen["kwargs"] = kwargs

        def launch(*args):
            seen["cache"] = args[1]

        return launch

    monkeypatch.setattr(qsa_mqa_prefill, "_paged_prefill_kernel", kernel_factory)
    assert qsa_mqa_prefill.qsa_mqa_prefill(
        q, k_cache, table, starts, visible, logits, 128, 0, 256
    )
    assert seen["cache"].ndim == 3
    assert seen["kwargs"]["page_size"] == 64


@pytest.mark.parametrize("page_size", [4, 8, 16, 32, 64, 264, 320])
def test_decode_supported_page_sizes(page_size: int, monkeypatch):
    from vllm_musa.jit_kernel.csrc import qsa_mqa_decode

    monkeypatch.setattr(qsa_mqa_decode, "_NATIVE_ENABLED", True)
    q, _, page_table, visible, logits = _decode_inputs()
    k_cache = _FakeTensor(
        (32, page_size, 1, 128),
        torch.bfloat16,
        strides=(page_size * 128, 128, 128, 1),
    )
    assert qsa_mqa_decode.qsa_mqa_decode_supported(
        q, k_cache, page_table, visible, logits, 2
    )
