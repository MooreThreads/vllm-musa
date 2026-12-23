# SPDX-License-Identifier: Apache-2.0
"""Offline and MUSA hardware tests for MATE ``mega_mhc`` routing on DeepSeek-V4.1."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from typing import Any

import pytest

from vllm_musa.optimization_contract import mega, policy

from .test_deepseek_v41_optimization_contract import (
    _v41_flash_config,
    _v41_mxfp4_config,
    _v41_w4afp8_config,
)


@pytest.mark.parametrize("backend", ["auto", "packed_fp8_moe", "deep_gemm_mega_moe"])
@pytest.mark.parametrize("speculative_method", [None, "dspark"])
def test_mega_mhc_enabled_by_default(backend, speculative_method):
    config = _v41_mxfp4_config(speculative_method=speculative_method)
    config.kernel_config = SimpleNamespace(moe_backend=backend)
    config.additional_config = {}
    assert policy.musa_forward_context(config, 256) == {}
    assert policy.musa_forward_context(config, 257) == {mega.MEGA_MHC_CONFIG_KEY: True}
    config.additional_config = {"musa_enable_mega_mhc": False}
    assert policy.musa_forward_context(config, 4096) == {}


def test_mega_mhc_requires_supported_v41_mxfp4() -> None:
    for unsupported in (
        _v41_flash_config(),
        _v41_w4afp8_config(),
        _v41_mxfp4_config(tp=4),
        _v41_mxfp4_config(model_type="deepseek_v4"),
    ):
        unsupported.additional_config = {mega.MEGA_MHC_CONFIG_KEY: True}
        assert policy.musa_forward_context(unsupported, 512) == {}


def test_mega_mhc_skips_contract_for_other_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected_resolve(*args, **kwargs):
        pytest.fail("non-V4.1 models should not resolve the MegaMHC contract")

    monkeypatch.setattr(policy, "resolve_optimization_contract", unexpected_resolve)
    config = _v41_mxfp4_config(model_type="deepseek_v4")
    assert policy.musa_forward_context(config, 512) == {}
    assert policy.musa_forward_context(config, None) == {}


def test_mega_mhc_accepts_nested_v41_text_config() -> None:
    config = _v41_mxfp4_config(model_type="deepseek_v41_text")
    model = config.model_config
    model.hf_config = SimpleNamespace(text_config=model.hf_text_config)
    model.hf_text_config = None
    assert policy.musa_forward_context(config, 512) == {mega.MEGA_MHC_CONFIG_KEY: True}


def test_mega_mhc_disabled_or_invalid_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected_resolve(*args, **kwargs):
        pytest.fail("disabled MegaMHC should not resolve the model contract")

    monkeypatch.setattr(policy, "resolve_optimization_contract", unexpected_resolve)
    config = _v41_mxfp4_config()
    for value in (False, "true", 1, None):
        config.additional_config = {mega.MEGA_MHC_CONFIG_KEY: value}
        assert policy.musa_forward_context(config, 512) == {}


def test_mega_mhc_token_limits() -> None:
    assert not mega.mega_mhc_supports_tokens(256)
    assert mega.mega_mhc_supports_tokens(257)
    assert not mega.mega_mhc_supports_tokens((1 << 20) + 1)


def _set_mega_mhc_context(monkeypatch: pytest.MonkeyPatch, *, enabled: bool) -> None:
    config = _v41_mxfp4_config()
    config.additional_config = {mega.MEGA_MHC_CONFIG_KEY: enabled}
    context = SimpleNamespace(
        additional_kwargs=policy.musa_forward_context(config, 512)
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.forward_context",
        SimpleNamespace(
            is_forward_context_available=lambda: True,
            get_forward_context=lambda: context,
        ),
    )


class _FakeMusaDevice:
    def __init__(self, dev_type: str = "musa", index: int = 0) -> None:
        self.type = dev_type
        self.index = index

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, _FakeMusaDevice)
            and self.type == other.type
            and self.index == other.index
        )


class _FakeTensor:
    def __init__(
        self,
        shape: tuple[int, ...],
        dtype: Any,
        device: _FakeMusaDevice | None = None,
        *,
        ptr: int = 0x1000,
    ) -> None:
        self.shape = shape
        self.dtype = dtype
        self.device = _FakeMusaDevice() if device is None else device
        self._ptr = ptr

    def data_ptr(self) -> int:
        return self._ptr

    @property
    def ndim(self) -> int:
        return len(self.shape)

    def dim(self) -> int:
        return len(self.shape)

    def is_contiguous(self) -> bool:
        return True

    def numel(self) -> int:
        prod = 1
        for s in self.shape:
            prod *= s
        return prod

    def unsqueeze(self, axis: int) -> _FakeTensor:
        idx = len(self.shape) + 1 + axis if axis < 0 else axis
        return _FakeTensor(
            self.shape[:idx] + (1,) + self.shape[idx:],
            self.dtype,
            self.device,
        )

    def squeeze(self, axis: int) -> _FakeTensor:
        idx = len(self.shape) + axis if axis < 0 else axis
        assert self.shape[idx] == 1
        return _FakeTensor(
            self.shape[:idx] + self.shape[idx + 1 :],
            self.dtype,
            self.device,
        )

    def view(self, *shape: int) -> _FakeTensor:
        return _FakeTensor(shape, self.dtype, self.device)

    def new_empty(
        self,
        shape: tuple[int, ...],
        *,
        dtype: Any = None,
    ) -> _FakeTensor:
        return _FakeTensor(
            tuple(shape),
            self.dtype if dtype is None else dtype,
            self.device,
        )


def _make_fake_seam(tokens: int = 32, hidden: int = 5120):
    torch = pytest.importorskip("torch")
    dev = _FakeMusaDevice("musa", 0)
    x = _FakeTensor((tokens, hidden), torch.bfloat16, dev)
    residual = _FakeTensor((tokens, 4, hidden), torch.bfloat16, dev)
    post = _FakeTensor((tokens, 4, 1), torch.float32, dev)
    comb = _FakeTensor((tokens, 4, 4), torch.float32, dev)
    fn = _FakeTensor((24, 4 * hidden), torch.float32, dev)
    scales = _FakeTensor((3,), torch.float32, dev)
    bases = _FakeTensor((24,), torch.float32, dev)
    pre_mix = _FakeTensor((tokens, 4), torch.float32, dev)
    norm_w = _FakeTensor((hidden,), torch.bfloat16, dev)
    return x, residual, post, comb, fn, scales, bases, pre_mix, norm_w


def test_mate_mega_mhc_eligibility_gates() -> None:
    torch = pytest.importorskip("torch")
    import vllm_musa.deepseek_v4_mhc as mhc

    x, residual, post, comb, fn, scales, bases, pre_mix, norm_w = _make_fake_seam(512)
    assert mhc._can_use_mate_mega_mhc_delayed(
        x, residual, post, comb, fn, scales, bases, pre_mix, norm_w, False
    )

    # DSpark aux-capture layers must bypass mega_mhc so stream-mean aux is computed.
    assert not mhc._can_use_mate_mega_mhc_delayed(
        x, residual, post, comb, fn, scales, bases, pre_mix, norm_w, True
    )
    # Missing pre_mix or norm_weight must bypass mega_mhc.
    assert not mhc._can_use_mate_mega_mhc_delayed(
        x, residual, post, comb, fn, scales, bases, None, norm_w, False
    )
    assert not mhc._can_use_mate_mega_mhc_delayed(
        x, residual, post, comb, fn, scales, bases, pre_mix, None, False
    )
    # Below default threshold (T <= 256) keeps the decomposed decode-norm fuse path.
    small_seam = _make_fake_seam(256)
    assert not mhc._can_use_mate_mega_mhc_delayed(*small_seam, False)

    # Non-128-aligned hidden size is rejected.
    unaligned_seam = _make_fake_seam(512, hidden=5056)
    assert not mhc._can_use_mate_mega_mhc_delayed(*unaligned_seam, False)
    unsupported = _make_fake_seam(512, hidden=6144)
    assert not mhc._can_use_mate_mega_mhc_delayed(*unsupported, False)

    # Non-MUSA tensor is rejected.
    cpu_x = _FakeTensor((512, 5120), torch.bfloat16, _FakeMusaDevice("cpu", 0))
    assert not mhc._can_use_mate_mega_mhc_delayed(
        cpu_x, residual, post, comb, fn, scales, bases, pre_mix, norm_w, False
    )
    other_fn = _FakeTensor(fn.shape, fn.dtype, _FakeMusaDevice("musa", 1))
    assert not mhc._can_use_mate_mega_mhc_delayed(
        x, residual, post, comb, other_fn, scales, bases, pre_mix, norm_w, False
    )
    # Misaligned 16-byte fn pointer is rejected cleanly instead of crashing MATE.
    misaligned_fn = _FakeTensor((24, 4 * 5120), torch.float32, fn.device, ptr=0x1004)
    assert not mhc._can_use_mate_mega_mhc_delayed(
        x, residual, post, comb, misaligned_fn, scales, bases, pre_mix, norm_w, False
    )


def test_mhc_fused_post_pre_delayed_dispatches_to_mate_mega_mhc(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    import vllm_musa.deepseek_v4_mhc as mhc

    _set_mega_mhc_context(monkeypatch, enabled=True)

    x, residual, post, comb, fn, scales, bases, pre_mix, norm_w = _make_fake_seam(512)
    recorded: dict[str, Any] = {}

    def fake_empty_like(tensor: _FakeTensor) -> _FakeTensor:
        return _FakeTensor(tensor.shape, tensor.dtype, tensor.device)

    def fake_mega_mhc(**kwargs: Any) -> None:
        recorded.update(kwargs)

    def forbid_post(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("mhc_post_musa should not run when mega_mhc succeeds")

    monkeypatch.setattr(torch, "empty_like", fake_empty_like)
    monkeypatch.setitem(sys.modules, "mate", SimpleNamespace(mega_mhc=fake_mega_mhc))
    monkeypatch.setattr(mhc, "mhc_post_musa", forbid_post)

    out_res, out_post, out_comb, out_y, out_next_pre, out_aux = (
        mhc.mhc_fused_post_pre_delayed_musa(
            x,
            residual,
            post,
            comb,
            fn,
            scales,
            bases,
            1e-5,
            2e-5,
            3e-5,
            2.0,
            20,
            pre_mix=pre_mix,
            norm_weight=norm_w,
            norm_eps=4e-5,
            capture_aux=False,
        )
    )

    assert recorded["hc_mult"] == 4
    assert recorded["hc_norm_eps"] == 1e-5
    assert recorded["hc_pre_eps"] == 2e-5
    assert recorded["sinkhorn_eps"] == 3e-5
    assert recorded["hc_post_scale"] == 2.0
    assert recorded["num_sinkhorn_iters"] == 20
    assert recorded["rmsnorm_eps"] == 4e-5
    assert recorded["shifted_prev_mix"].shape == (512, 4, 1)
    assert recorded["post_mix"].shape == (512, 4, 1)
    assert out_res.shape == (512, 4, 5120)
    assert out_post.shape == (512, 4, 1)
    assert out_comb.shape == (512, 4, 4)
    assert out_y.shape == (512, 5120)
    assert out_next_pre.shape == (512, 4)
    assert out_aux.shape == (0, 5120)


@pytest.mark.parametrize("error", [RuntimeError, ValueError])
def test_mhc_fused_post_pre_delayed_falls_back_when_disabled_or_kernel_fails(
    monkeypatch: pytest.MonkeyPatch,
    error: type[Exception],
) -> None:
    torch = pytest.importorskip("torch")
    import vllm_musa.deepseek_v4_mhc as mhc

    x, residual, post, comb, fn, scales, bases, pre_mix, norm_w = _make_fake_seam(512)
    fallback_calls: list[str] = []

    def fake_post(*args: Any) -> _FakeTensor:
        fallback_calls.append("post")
        return residual

    def fake_pre(*args: Any, **kwargs: Any):
        fallback_calls.append("pre")
        return post, comb, x, pre_mix

    monkeypatch.setattr(mhc, "mhc_post_musa", fake_post)
    monkeypatch.setattr(mhc, "mhc_pre_delayed_musa", fake_pre)
    _set_mega_mhc_context(monkeypatch, enabled=False)

    mhc.mhc_fused_post_pre_delayed_musa(
        x,
        residual,
        post,
        comb,
        fn,
        scales,
        bases,
        1e-6,
        1e-6,
        1e-6,
        2.0,
        20,
        pre_mix=pre_mix,
        norm_weight=norm_w,
        norm_eps=1e-6,
        capture_aux=False,
    )
    assert fallback_calls == ["post", "pre"]

    fallback_calls.clear()
    if error is ValueError:
        scales = _FakeTensor((2,), scales.dtype, scales.device)

    def broken_mega_mhc(**kwargs: Any) -> None:
        fallback_calls.append("mega")
        raise error("synthetic MATE failure")

    _set_mega_mhc_context(monkeypatch, enabled=True)
    monkeypatch.setitem(sys.modules, "mate", SimpleNamespace(mega_mhc=broken_mega_mhc))
    monkeypatch.setattr(
        torch,
        "empty_like",
        lambda t: _FakeTensor(t.shape, t.dtype, t.device),
    )
    mhc.mhc_fused_post_pre_delayed_musa(
        x,
        residual,
        post,
        comb,
        fn,
        scales,
        bases,
        1e-6,
        1e-6,
        1e-6,
        2.0,
        20,
        pre_mix=pre_mix,
        norm_weight=norm_w,
        norm_eps=1e-6,
        capture_aux=False,
    )
    assert fallback_calls == ["mega", "post", "pre"]


def test_warmup_mate_mega_mhc_for_model_selects_eligible_buckets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    import vllm_musa.deepseek_v4_mhc as mhc

    dev = _FakeMusaDevice("musa", 0)
    real_fn = torch.empty((24, 20480), dtype=torch.float32, device="cpu")

    class _FnProxy(torch.Tensor):
        @property
        def device(self):  # type: ignore[override]
            return dev

    fake_layer = SimpleNamespace(
        hc_attn_fn=_FnProxy._make_subclass(_FnProxy, real_fn),
        hc_attn_scale=_FakeTensor((3,), torch.float32, dev),
        hc_attn_base=_FakeTensor((24,), torch.float32, dev),
        attn_norm=SimpleNamespace(weight=_FakeTensor((5120,), torch.bfloat16, dev)),
        hc_mult=4,
        hidden_size=5120,
        rms_norm_eps=1e-6,
        hc_eps=1e-6,
        hc_post_alpha=2.0,
        hc_sinkhorn_iters=20,
    )

    class _SliceableFakeTensor(_FakeTensor):
        def __getitem__(self, item: slice) -> _SliceableFakeTensor:
            stop = int(item.stop)
            return _SliceableFakeTensor(
                (stop, *self.shape[1:]), self.dtype, self.device
            )

    class _FakeModel:
        def modules(self):
            return [self, fake_layer]

    warmed: list[int] = []

    def fake_mega_mhc(**kwargs: Any) -> None:
        warmed.append(kwargs["x"].shape[0])

    monkeypatch.setitem(sys.modules, "mate", SimpleNamespace(mega_mhc=fake_mega_mhc))
    monkeypatch.setattr(
        torch,
        "zeros",
        lambda shape, dtype=None, device=None: _SliceableFakeTensor(
            tuple(shape), dtype, device
        ),
    )
    monkeypatch.setattr(
        torch,
        "ones",
        lambda shape, dtype=None, device=None: _SliceableFakeTensor(
            tuple(shape), dtype, device
        ),
    )
    monkeypatch.setattr(
        torch,
        "full",
        lambda shape, val, dtype=None, device=None: _SliceableFakeTensor(
            tuple(shape), dtype, device
        ),
    )
    monkeypatch.setattr(
        torch,
        "empty_like",
        lambda t: _SliceableFakeTensor(t.shape, t.dtype, t.device),
    )

    worker = SimpleNamespace(
        vllm_config=_v41_mxfp4_config(),
        get_model=_FakeModel,
        scheduler_config=SimpleNamespace(max_num_batched_tokens=1024),
    )
    worker.vllm_config.additional_config = {mega.MEGA_MHC_CONFIG_KEY: False}
    policy.run_musa_pre_input_prep_warmup(worker, [320])
    assert warmed == []
    worker.vllm_config.additional_config = {}
    policy.run_musa_pre_input_prep_warmup(worker, [4, 5, 10, 20, 40, 80, 160, 320])
    # Capture sizes <= 256 are excluded by default; >= 257 and <= 1024 are warmed.
    assert warmed == [257, 320, 512, 1024]

    warmed.clear()
    fake_layer.use_sequence_parallel = True
    fake_layer.ffn = SimpleNamespace(tp_size=8)
    mhc.warmup_mate_mega_mhc_for_model(
        _FakeModel(), max_tokens=3071, cudagraph_capture_sizes=[320, 2400]
    )
    assert warmed == [257, 300, 384]

    monkeypatch.setitem(
        sys.modules,
        "vllm.platforms",
        SimpleNamespace(current_platform=SimpleNamespace(is_musa=lambda: True)),
    )
    fake_layer.hc_attn_fn = real_fn
    warmed.clear()
    mhc.warmup_mate_mega_mhc_for_model(_FakeModel(), max_tokens=4096)
    assert warmed == []


@pytest.mark.parametrize("tokens", [1, 5, 16, 64, 257, 1024])
def test_mate_mega_mhc_hardware_parity_and_graph_replay(
    tokens: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    if not (hasattr(torch, "musa") and torch.musa.is_available()):
        pytest.skip("requires a MUSA device")
    import torchada  # noqa: F401

    import vllm_musa.deepseek_v4_mhc as mhc

    gen = torch.Generator().manual_seed(100 + tokens)
    hidden = 5120
    x = (torch.randn(tokens, hidden, generator=gen) * 0.2).to("musa", torch.bfloat16)
    residual = (torch.randn(tokens, 4, hidden, generator=gen) * 0.2).to(
        "musa", torch.bfloat16
    )
    post = (torch.sigmoid(torch.randn(tokens, 4, 1, generator=gen)) * 2.0).to("musa")
    comb = torch.softmax(torch.randn(tokens, 4, 4, generator=gen), dim=-1).to("musa")
    fn = (torch.randn(24, 4 * hidden, generator=gen) * 0.01).to("musa")
    scales = torch.tensor([0.25, 0.5, 0.75], device="musa", dtype=torch.float32)
    bases = (torch.randn(24, generator=gen) * 0.1).to("musa")
    pre_mix = torch.sigmoid(torch.randn(tokens, 4, generator=gen)).to("musa")
    norm_w = (torch.rand(hidden, generator=gen) + 0.5).to("musa", torch.bfloat16)

    args = (
        x,
        residual,
        post,
        comb,
        fn,
        scales,
        bases,
        1e-6,
        1e-5,
        1e-6,
        2.0,
        20,
    )
    kwargs = dict(
        pre_mix=pre_mix,
        norm_weight=norm_w,
        norm_eps=1e-6,
        capture_aux=False,
    )

    ref_outputs = mhc.mhc_fused_post_pre_delayed_musa(*args, **kwargs)

    _set_mega_mhc_context(monkeypatch, enabled=True)
    monkeypatch.setattr(mega, "MEGA_MHC_MIN_TOKENS", 1)

    def forbid_post(*_a: Any, **_kw: Any) -> None:
        raise AssertionError("expected MATE mega_mhc path")

    monkeypatch.setattr(mhc, "mhc_post_musa", forbid_post)
    got_outputs = mhc.mhc_fused_post_pre_delayed_musa(*args, **kwargs)

    torch.testing.assert_close(got_outputs[0], ref_outputs[0], rtol=1.6e-2, atol=1e-3)
    torch.testing.assert_close(got_outputs[1], ref_outputs[1], rtol=2e-3, atol=1e-4)
    torch.testing.assert_close(got_outputs[2], ref_outputs[2], rtol=2e-3, atol=1e-4)
    torch.testing.assert_close(got_outputs[3], ref_outputs[3], rtol=1.6e-2, atol=2e-3)
    torch.testing.assert_close(got_outputs[4], ref_outputs[4], rtol=2e-3, atol=1e-4)
    assert got_outputs[5].shape == (0, hidden)

    if tokens <= 64:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = mhc.mhc_fused_post_pre_delayed_musa(*args, **kwargs)
        x.mul_(0.5)
        graph.replay()
        eager = mhc.mhc_fused_post_pre_delayed_musa(*args, **kwargs)
        for cap_t, eag_t in zip(captured[:5], eager[:5], strict=True):
            assert torch.equal(cap_t, eag_t)
