# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: I001
"""CPU-state contracts for MUSA sampling fast paths."""

from types import SimpleNamespace

import numpy as np
import pytest

# isort: off
import torchada  # noqa: F401
import torch

# isort: on

from tests.qwen_contract_test_utils import qwen_sampler
from vllm_musa.v1.sample import topk_topp_sampler as sampler

requires_musa = pytest.mark.skipif(
    not hasattr(torch, "musa") or not torch.musa.is_available(),
    reason="requires a MUSA device",
)


def test_worker_verify_and_decode_use_musa_filter() -> None:
    sampler.install_hooks()
    assert sampler.vllm_worker_states.apply_top_k_top_p is sampler._apply_top_k_top_p
    assert sampler.vllm_worker_sampler.apply_top_k_top_p is sampler._apply_top_k_top_p


@requires_musa
def test_worker_verify_top_p_excludes_tokens_below_nucleus() -> None:
    sampler.install_hooks()
    logits = torch.full((6, 154880), -30.0, device="musa")
    logits[:, 276] = 0.0
    logits[:, 38402] = -5.0
    top_p = torch.full((6,), 0.95, device="musa")
    keep = sampler.vllm_worker_states.apply_top_k_top_p(logits, None, top_p).isfinite()
    assert keep[:, 276].all()
    assert keep.sum().item() == 6


def test_temperature_gate_checks_active_worker_rows(monkeypatch) -> None:
    module = sampler.vllm_worker_states
    calls = []
    monkeypatch.setattr(module, "apply_temperature", lambda *args: calls.append(args))
    state = SimpleNamespace(
        temperature=SimpleNamespace(np=np.array([0.0, 0.7, 1.0]), gpu=object())
    )
    logits = torch.empty(2, 4)
    mapping = torch.tensor([2, 0])
    module.SamplingStates.apply_temperature(state, logits, mapping, mapping.numpy())
    assert not calls
    mapping[1] = 1
    module.SamplingStates.apply_temperature(state, logits, mapping, mapping.numpy())
    assert calls == [(logits, mapping, state.temperature.gpu)]


def _state_array(
    values: list[int] | list[float], dtype: torch.dtype
) -> SimpleNamespace:
    numpy_dtype = np.int32 if dtype == torch.int32 else np.float32
    return SimpleNamespace(
        np=np.asarray(values, dtype=numpy_dtype),
        gpu=torch.tensor(values, dtype=dtype),
    )


def _gumbel_gate_sampler(
    rows: int,
    *,
    temperature: float = 1.0,
    top_k: int = 50,
    top_p: float = 1.0,
    min_p: float = 0.05,
    all_seeded: bool = True,
    num_speculative_tokens: int = 1,
    use_fp64_gumbel: bool = False,
    logprobs_mode: str = "raw_logprobs",
    is_qwen_family: bool = True,
) -> SimpleNamespace:
    states = SimpleNamespace(
        temperature=_state_array([temperature] * rows, torch.float32),
        top_k=_state_array([top_k] * rows, torch.int32),
        top_p=_state_array([top_p] * rows, torch.float32),
        min_p=_state_array([min_p] * rows, torch.float32),
        has_user_seed=np.full(rows, all_seeded, dtype=np.bool_),
    )
    return SimpleNamespace(
        sampling_states=states,
        num_speculative_tokens=num_speculative_tokens,
        use_fp64_gumbel=use_fp64_gumbel,
        logprobs_mode=logprobs_mode,
        _musa_optimization_contract=qwen_sampler(
            enabled=is_qwen_family
        )._musa_optimization_contract,
    )


def _unfiltered_gumbel_gate_sampler(
    rows: int, vocab_size: int = 151936, *, is_qwen_family: bool = True
):
    states = SimpleNamespace(
        temperature=_state_array([1.0] * rows, torch.float32),
        top_k=_state_array([vocab_size] * rows, torch.int32),
        top_p=_state_array([1.0] * rows, torch.float32),
        min_p=_state_array([0.0] * rows, torch.float32),
        seeds=SimpleNamespace(gpu=object()),
        has_user_seed=np.zeros(rows, dtype=np.bool_),
    )
    return SimpleNamespace(
        sampling_states=states,
        num_speculative_tokens=1,
        use_fp64_gumbel=False,
        logprobs_mode="raw_logprobs",
        _musa_optimization_contract=qwen_sampler(
            enabled=is_qwen_family
        )._musa_optimization_contract,
        needs_logits_processing=np.zeros(rows, dtype=np.bool_),
    )


def test_qwen_v2_gumbel_gate_accepts_only_exact_contract(monkeypatch) -> None:
    monkeypatch.setattr(sampler.current_platform, "is_musa", lambda: True)
    monkeypatch.setattr(sampler, "is_musa_tensor", lambda _tensor: True)
    rows = 4
    logits = torch.randn((rows, 151936))
    mapping = torch.arange(rows, dtype=torch.int64)
    mapping_np = np.arange(rows, dtype=np.int64)
    pos = mapping.clone()

    assert not sampler.can_use_qwen_v2_gumbel(
        _gumbel_gate_sampler(rows, is_qwen_family=False),
        logits,
        mapping,
        mapping_np,
        pos,
        False,
    )
    assert sampler.can_use_qwen_v2_gumbel(
        _gumbel_gate_sampler(rows), logits, mapping, mapping_np, pos, False
    )
    assert not sampler.can_use_qwen_v2_gumbel(
        _gumbel_gate_sampler(rows, top_p=0.9),
        logits,
        mapping,
        mapping_np,
        pos,
        False,
    )
    assert not sampler.can_use_qwen_v2_gumbel(
        _gumbel_gate_sampler(rows, all_seeded=False),
        logits,
        mapping,
        mapping_np,
        pos,
        False,
    )
    assert not sampler.can_use_qwen_v2_gumbel(
        _gumbel_gate_sampler(rows, num_speculative_tokens=2),
        logits,
        mapping,
        mapping_np,
        pos,
        False,
    )
    assert not sampler.can_use_qwen_v2_gumbel(
        _gumbel_gate_sampler(rows), logits, mapping, mapping_np, pos, True
    )


def test_qwen_v2_gumbel_gate_rejects_non_qwen_vocab(monkeypatch) -> None:
    monkeypatch.setattr(sampler.current_platform, "is_musa", lambda: True)
    monkeypatch.setattr(sampler, "is_musa_tensor", lambda _tensor: True)
    rows = 4
    mapping = torch.arange(rows, dtype=torch.int64)

    assert not sampler.can_use_qwen_v2_gumbel(
        _gumbel_gate_sampler(rows),
        torch.randn((rows, 131072)),
        mapping,
        np.arange(rows, dtype=np.int64),
        mapping,
        False,
    )


@pytest.mark.parametrize("vocab_size", [151936, 248320])
def test_qwen_v2_unfiltered_gumbel_gate_accepts_exact_contract(
    monkeypatch, vocab_size: int
) -> None:
    monkeypatch.setattr(sampler.current_platform, "is_musa", lambda: True)
    monkeypatch.setattr(sampler, "is_musa_tensor", lambda _tensor: True)
    rows = 2
    mapping = torch.arange(rows, dtype=torch.int64)

    assert sampler.can_use_qwen_v2_unfiltered_gumbel(
        _unfiltered_gumbel_gate_sampler(rows, vocab_size),
        torch.empty((rows, vocab_size), dtype=torch.bfloat16),
        mapping,
        np.arange(rows, dtype=np.int64),
        mapping,
        False,
    )


def test_qwen_v2_unfiltered_gumbel_gate_rejects_noncontract(monkeypatch) -> None:
    monkeypatch.setattr(sampler.current_platform, "is_musa", lambda: True)
    monkeypatch.setattr(sampler, "is_musa_tensor", lambda _tensor: True)
    rows = 2
    mapping = torch.arange(rows, dtype=torch.int64)
    mapping_np = np.arange(rows, dtype=np.int64)
    logits = torch.empty((rows, 151936), dtype=torch.bfloat16)

    rejected = []

    value = _unfiltered_gumbel_gate_sampler(rows)
    value.sampling_states.temperature.np[0] = 0.8
    rejected.append((value, False))

    value = _unfiltered_gumbel_gate_sampler(rows)
    value.sampling_states.top_k.np[0] = 50
    rejected.append((value, False))

    value = _unfiltered_gumbel_gate_sampler(rows)
    value.sampling_states.top_p.np[0] = 0.9
    rejected.append((value, False))

    value = _unfiltered_gumbel_gate_sampler(rows)
    value.sampling_states.min_p.np[0] = 0.05
    rejected.append((value, False))

    # Logit bias, penalties and bad words all set needs_logits_processing.
    value = _unfiltered_gumbel_gate_sampler(rows)
    value.needs_logits_processing[0] = True
    rejected.append((value, False))

    value = _unfiltered_gumbel_gate_sampler(rows)
    value.num_speculative_tokens = 2
    rejected.append((value, False))

    value = _unfiltered_gumbel_gate_sampler(rows)
    value.sampling_states.has_user_seed[0] = True
    rejected.append((value, False))

    value = _unfiltered_gumbel_gate_sampler(rows)
    del value.sampling_states.has_user_seed
    rejected.append((value, False))

    value = _unfiltered_gumbel_gate_sampler(rows)
    rejected.append((value, True))

    for candidate, return_logprobs in rejected:
        assert not sampler.can_use_qwen_v2_unfiltered_gumbel(
            candidate,
            logits,
            mapping,
            mapping_np,
            mapping,
            return_logprobs,
        )


def test_qwen_v2_unfiltered_gumbel_gate_rejects_non_qwen_trait(monkeypatch) -> None:
    monkeypatch.setattr(sampler.current_platform, "is_musa", lambda: True)
    monkeypatch.setattr(sampler, "is_musa_tensor", lambda _tensor: True)
    rows = 1
    mapping = torch.zeros(rows, dtype=torch.int64)

    assert not sampler.can_use_qwen_v2_unfiltered_gumbel(
        _unfiltered_gumbel_gate_sampler(rows, is_qwen_family=False),
        torch.empty((rows, 151936), dtype=torch.bfloat16),
        mapping,
        np.zeros(rows, dtype=np.int64),
        mapping,
        False,
    )


def test_qwen_v2_unfiltered_gumbel_uses_existing_seed_state(monkeypatch) -> None:
    sentinel = torch.tensor([7, 11])
    temperature = object()
    seeds = object()
    worker = SimpleNamespace(
        sampling_states=SimpleNamespace(
            temperature=SimpleNamespace(gpu=temperature),
            seeds=SimpleNamespace(gpu=seeds),
        )
    )
    logits = torch.empty((2, 151936), dtype=torch.bfloat16)
    idx_mapping = torch.arange(2)
    positions = torch.arange(2)
    captured = {}

    def fake_gumbel(*args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        return sentinel

    monkeypatch.setattr(sampler.vllm_worker_sampler, "gumbel_sample", fake_gumbel)
    sampled, processed_logits = sampler.sample_worker_logits_qwen_v2_unfiltered_gumbel(
        worker, logits, idx_mapping, positions
    )

    assert sampled is sentinel
    assert processed_logits is logits
    assert captured["args"] == (
        logits,
        idx_mapping,
        temperature,
        seeds,
        positions,
    )
    assert captured["kwargs"] == {
        "apply_temperature": False,
        "is_drafting": False,
        "use_fp64": False,
    }


def test_uniform_active_min_p_uses_cpu_state() -> None:
    assert sampler._uniform_active_min_p(
        np.asarray([0.05], dtype=np.float32)
    ) == pytest.approx(0.05)
    assert sampler._uniform_active_min_p(
        np.asarray([0.05, 0.05], dtype=np.float32)
    ) == pytest.approx(0.05)
    assert sampler._uniform_active_min_p(np.asarray([], dtype=np.float32)) is None
    assert (
        sampler._uniform_active_min_p(np.asarray([0.0, 0.0], dtype=np.float32)) is None
    )
    assert (
        sampler._uniform_active_min_p(np.asarray([0.05, 0.1], dtype=np.float32)) is None
    )


def test_uniform_top_k_threshold_preserves_ties() -> None:
    logits = torch.arange(64, dtype=torch.float32).repeat(2, 1)
    logits[:, 12:17] = 14.0
    expected = sampler.vllm_topk_topp_sampler.apply_top_k_only(
        logits.clone(), torch.full((2,), 50, dtype=torch.int32)
    )

    actual = sampler._apply_top_k_top_p(logits.clone(), 50, None)

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert torch.equal(actual.isfinite(), expected.isfinite())
    assert actual.isfinite().sum(dim=1).tolist() == [52, 52]


def test_tensor_top_k_top_p_prefilter_matches_upstream() -> None:
    torch.manual_seed(60046)
    logits = torch.randn((4, 256), dtype=torch.float32)
    top_k = torch.tensor([20, 50, 7, 49], dtype=torch.int32)
    top_p = torch.tensor([0.75, 0.8, 0.9, 0.95], dtype=torch.float32)
    expected = sampler.vllm_topk_topp_sampler.apply_top_k_top_p_pytorch(
        logits.clone(), top_k, top_p
    )

    actual_input = logits.clone()
    actual = sampler._apply_top_k_top_p_musa_topk_prefilter(actual_input, top_k, top_p)

    assert actual.data_ptr() == actual_input.data_ptr()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert torch.equal(actual.isfinite(), expected.isfinite())


def test_seeded_filters_reuse_processed_logits_only_when_allowed() -> None:
    sampling_states = SimpleNamespace(
        vocab_size=64,
        top_k=_state_array([50, 50], torch.int32),
        top_p=_state_array([1.0, 1.0], torch.float32),
        min_p=_state_array([0.0, 0.0], torch.float32),
        apply_min_p=lambda *_args: None,
    )
    fake_sampler = SimpleNamespace(sampling_states=sampling_states)
    mapping = torch.tensor([0, 1], dtype=torch.int64)
    mapping_np = np.asarray([0, 1], dtype=np.int64)
    processed = torch.randn((2, 64), dtype=torch.float32)
    original = processed.clone()

    reused = sampler._apply_worker_sampling_filters_for_seeded_multinomial(
        fake_sampler,
        processed,
        mapping,
        mapping_np,
        preserve_processed_logits=False,
    )
    assert reused.data_ptr() == processed.data_ptr()
    assert not torch.equal(processed, original)

    preserved_input = original.clone()
    copied = sampler._apply_worker_sampling_filters_for_seeded_multinomial(
        fake_sampler,
        preserved_input,
        mapping,
        mapping_np,
        preserve_processed_logits=True,
    )
    assert copied.data_ptr() != preserved_input.data_ptr()
    torch.testing.assert_close(preserved_input, original, rtol=0, atol=0)
    torch.testing.assert_close(copied, reused, rtol=0, atol=0)


def test_seeded_top_p_keeps_tensor_top_k_fallback(monkeypatch) -> None:
    captured = {}

    def fake_apply_top_k_top_p(logits, top_k, top_p):
        captured.update(top_k=top_k, top_p=top_p)
        return logits

    monkeypatch.setattr(sampler, "_apply_top_k_top_p", fake_apply_top_k_top_p)
    sampling_states = SimpleNamespace(
        vocab_size=64,
        top_k=_state_array([50, 50], torch.int32),
        top_p=_state_array([0.9, 0.9], torch.float32),
        min_p=_state_array([0.0, 0.0], torch.float32),
        apply_min_p=lambda *_args: None,
    )
    fake_sampler = SimpleNamespace(sampling_states=sampling_states)
    mapping = torch.tensor([0, 1], dtype=torch.int64)
    mapping_np = np.asarray([0, 1], dtype=np.int64)

    sampler._apply_worker_sampling_filters_for_seeded_multinomial(
        fake_sampler,
        torch.randn((2, 64)),
        mapping,
        mapping_np,
        preserve_processed_logits=False,
    )

    assert isinstance(captured["top_k"], torch.Tensor)
    assert isinstance(captured["top_p"], torch.Tensor)


def test_seeded_large_uniform_top_k_top_p_uses_cpu_scalar(monkeypatch) -> None:
    captured = {}

    def fake_apply_top_k_top_p(logits, top_k, top_p):
        captured.update(top_k=top_k, top_p=top_p)
        return logits

    monkeypatch.setattr(sampler, "_apply_top_k_top_p", fake_apply_top_k_top_p)
    rows = 16
    vocab_size = 248320
    sampling_states = SimpleNamespace(
        vocab_size=vocab_size,
        top_k=_state_array([50] * rows, torch.int32),
        top_p=_state_array([0.9] * rows, torch.float32),
        min_p=_state_array([0.0] * rows, torch.float32),
        apply_min_p=lambda *_args: None,
    )
    fake_sampler = SimpleNamespace(
        sampling_states=sampling_states,
        _musa_optimization_contract=qwen_sampler()._musa_optimization_contract,
    )
    mapping = torch.arange(rows, dtype=torch.int64)
    mapping_np = np.arange(rows, dtype=np.int64)

    sampler._apply_worker_sampling_filters_for_seeded_multinomial(
        fake_sampler,
        torch.randn((rows, vocab_size)),
        mapping,
        mapping_np,
        preserve_processed_logits=False,
    )

    assert captured["top_k"] == 50
    assert isinstance(captured["top_p"], torch.Tensor)


def test_seeded_small_batch_qwen_vocab_uses_cpu_scalar(monkeypatch) -> None:
    captured = {}

    def fake_apply_top_k_top_p(logits, top_k, top_p):
        captured.update(top_k=top_k, top_p=top_p)
        return logits

    monkeypatch.setattr(sampler, "_apply_top_k_top_p", fake_apply_top_k_top_p)
    rows = 4
    vocab_size = 151936
    sampling_states = SimpleNamespace(
        vocab_size=vocab_size,
        top_k=_state_array([50] * rows, torch.int32),
        top_p=_state_array([1.0] * rows, torch.float32),
        min_p=_state_array([0.0] * rows, torch.float32),
        apply_min_p=lambda *_args: None,
    )
    fake_sampler = SimpleNamespace(
        sampling_states=sampling_states,
        _musa_optimization_contract=qwen_sampler()._musa_optimization_contract,
    )
    mapping = torch.arange(rows, dtype=torch.int64)
    mapping_np = np.arange(rows, dtype=np.int64)

    sampler._apply_worker_sampling_filters_for_seeded_multinomial(
        fake_sampler,
        torch.randn((rows, vocab_size)),
        mapping,
        mapping_np,
        preserve_processed_logits=False,
    )

    assert captured == {"top_k": 50, "top_p": None}


def test_qwen_vocab_without_model_trait_keeps_tensor_top_k(monkeypatch) -> None:
    captured = {}

    def fake_apply_top_k_top_p(logits, top_k, top_p):
        captured.update(top_k=top_k, top_p=top_p)
        return logits

    monkeypatch.setattr(sampler, "_apply_top_k_top_p", fake_apply_top_k_top_p)
    rows = 4
    vocab_size = 151936
    sampling_states = SimpleNamespace(
        vocab_size=vocab_size,
        top_k=_state_array([50] * rows, torch.int32),
        top_p=_state_array([1.0] * rows, torch.float32),
        min_p=_state_array([0.0] * rows, torch.float32),
        apply_min_p=lambda *_args: None,
    )
    fake_sampler = SimpleNamespace(sampling_states=sampling_states)
    mapping = torch.arange(rows, dtype=torch.int64)
    mapping_np = np.arange(rows, dtype=np.int64)

    sampler._apply_worker_sampling_filters_for_seeded_multinomial(
        fake_sampler,
        torch.randn((rows, vocab_size)),
        mapping,
        mapping_np,
        preserve_processed_logits=False,
    )

    assert isinstance(captured["top_k"], torch.Tensor)
    assert captured["top_p"] is None


def test_non_qwen_vocab_keeps_tensor_top_k_path(monkeypatch) -> None:
    captured = {}

    def fake_apply_top_k_top_p(logits, top_k, top_p):
        captured.update(top_k=top_k, top_p=top_p)
        return logits

    monkeypatch.setattr(sampler, "_apply_top_k_top_p", fake_apply_top_k_top_p)
    rows = 4
    vocab_size = 131072
    sampling_states = SimpleNamespace(
        vocab_size=vocab_size,
        top_k=_state_array([50] * rows, torch.int32),
        top_p=_state_array([1.0] * rows, torch.float32),
        min_p=_state_array([0.0] * rows, torch.float32),
        apply_min_p=lambda *_args: None,
    )
    fake_sampler = SimpleNamespace(
        sampling_states=sampling_states,
        _musa_optimization_contract=qwen_sampler()._musa_optimization_contract,
    )
    mapping = torch.arange(rows, dtype=torch.int64)
    mapping_np = np.arange(rows, dtype=np.int64)

    sampler._apply_worker_sampling_filters_for_seeded_multinomial(
        fake_sampler,
        torch.randn((rows, vocab_size)),
        mapping,
        mapping_np,
        preserve_processed_logits=False,
    )

    assert isinstance(captured["top_k"], torch.Tensor)


def test_seeded_bs1_active_top_p_keeps_tensor_path(monkeypatch) -> None:
    captured = {}

    def fake_apply_top_k_top_p(logits, top_k, top_p):
        captured.update(top_k=top_k, top_p=top_p)
        return logits

    monkeypatch.setattr(sampler, "_apply_top_k_top_p", fake_apply_top_k_top_p)
    vocab_size = 151936
    sampling_states = SimpleNamespace(
        vocab_size=vocab_size,
        top_k=_state_array([50], torch.int32),
        top_p=_state_array([0.9], torch.float32),
        min_p=_state_array([0.0], torch.float32),
        apply_min_p=lambda *_args: None,
    )
    fake_sampler = SimpleNamespace(sampling_states=sampling_states)
    mapping = torch.zeros(1, dtype=torch.int64)
    mapping_np = np.zeros(1, dtype=np.int64)

    sampler._apply_worker_sampling_filters_for_seeded_multinomial(
        fake_sampler,
        torch.randn((1, vocab_size)),
        mapping,
        mapping_np,
        preserve_processed_logits=False,
    )

    assert isinstance(captured["top_k"], torch.Tensor)
    assert isinstance(captured["top_p"], torch.Tensor)


def test_uniform_top_k_top_p_prefilter_matches_upstream() -> None:
    torch.manual_seed(60043)
    logits = torch.randn((4, 256), dtype=torch.float32)
    top_p = torch.tensor([0.75, 0.8, 0.9, 0.95], dtype=torch.float32)
    expected = sampler.vllm_topk_topp_sampler.apply_top_k_top_p_pytorch(
        logits.clone(), torch.full((4,), 50, dtype=torch.int32), top_p
    )

    actual_input = logits.clone()
    actual = sampler._apply_top_k_top_p_musa_uniform_k_prefilter(
        actual_input, 50, top_p
    )

    assert actual.data_ptr() == actual_input.data_ptr()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert torch.equal(actual.isfinite(), expected.isfinite())


def test_uniform_top_k_top_p_prefilter_falls_back_for_boundary_ties() -> None:
    logits = torch.arange(64, dtype=torch.float32).repeat(2, 1)
    logits[:, 12:17] = 14.0
    top_p = torch.tensor([0.9, 0.95], dtype=torch.float32)
    expected = sampler.vllm_topk_topp_sampler.apply_top_k_top_p_pytorch(
        logits.clone(), torch.full((2,), 50, dtype=torch.int32), top_p
    )

    actual = sampler._apply_top_k_top_p_musa_uniform_k_prefilter(
        logits.clone(), 50, top_p
    )

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert torch.equal(actual.isfinite(), expected.isfinite())


def test_unseeded_uniform_min_p_reaches_sampler_as_scalar(monkeypatch) -> None:
    captured = {}

    def fake_sample_from_logits(logits, top_k, top_p, min_p):
        captured.update(top_k=top_k, top_p=top_p, min_p=min_p)
        return torch.zeros(logits.shape[0], dtype=torch.int64)

    monkeypatch.setattr(sampler, "sample_from_logits", fake_sample_from_logits)
    sampling_states = SimpleNamespace(
        vocab_size=128,
        top_k=_state_array([128, 128], torch.int32),
        top_p=_state_array([1.0, 1.0], torch.float32),
        min_p=_state_array([0.05, 0.05], torch.float32),
    )
    mapping = torch.tensor([0, 1], dtype=torch.int64)
    mapping_np = np.asarray([0, 1], dtype=np.int64)

    sampler.sample_worker_logits(
        torch.randn((2, 128)), sampling_states, mapping, mapping_np, False
    )

    assert captured == {"top_k": None, "top_p": None, "min_p": pytest.approx(0.05)}


def test_unseeded_mixed_min_p_keeps_tensor_fallback(monkeypatch) -> None:
    captured = {}

    def fake_sample_from_logits(logits, top_k, top_p, min_p):
        captured["min_p"] = min_p
        return torch.zeros(logits.shape[0], dtype=torch.int64)

    monkeypatch.setattr(sampler, "sample_from_logits", fake_sample_from_logits)
    sampling_states = SimpleNamespace(
        vocab_size=128,
        top_k=_state_array([128, 128], torch.int32),
        top_p=_state_array([1.0, 1.0], torch.float32),
        min_p=_state_array([0.05, 0.1], torch.float32),
    )
    mapping = torch.tensor([0, 1], dtype=torch.int64)
    mapping_np = np.asarray([0, 1], dtype=np.int64)

    sampler.sample_worker_logits(
        torch.randn((2, 128)), sampling_states, mapping, mapping_np, False
    )

    assert isinstance(captured["min_p"], torch.Tensor)
    torch.testing.assert_close(
        captured["min_p"], torch.tensor([0.05, 0.1]), rtol=0, atol=0
    )


@requires_musa
@pytest.mark.parametrize("vocab_size", [151936, 248320])
@pytest.mark.parametrize("rows", [1, 4, 16, 64])
def test_uniform_min_p_scalar_preserves_tokens_and_generator_state(
    vocab_size: int, rows: int
) -> None:
    torch.manual_seed(60043 + rows)
    probs = torch.softmax(
        torch.randn((rows, vocab_size), device="musa", dtype=torch.float32), dim=-1
    )
    probs = sampler._ops.top_k_renorm_probs(probs, 50)
    scalar_generator = torch.Generator(device="musa").manual_seed(5678)
    tensor_generator = torch.Generator(device="musa").manual_seed(5678)

    scalar_tokens = sampler._ops.min_p_sampling_from_probs(
        probs, 0.05, generator=scalar_generator
    )
    tensor_tokens = sampler._ops.min_p_sampling_from_probs(
        probs,
        torch.full((rows,), 0.05, device="musa", dtype=torch.float32),
        generator=tensor_generator,
    )
    torch.musa.synchronize()

    assert torch.equal(scalar_tokens, tensor_tokens)
    assert torch.equal(scalar_generator.get_state(), tensor_generator.get_state())
