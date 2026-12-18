# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Source contracts for MUSA sampled speculative rejection support."""

from pathlib import Path

from tests._series_test_utils import series_patch_files

ROOT = Path(__file__).resolve().parents[1]
SERIES = ROOT / "vllm_musa" / "patches" / "series"
MODEL_RUNNER_PATCH = SERIES / "00-foundation/vllm/v1/worker/gpu/model_runner.py.patch"
MRV2_REJECTION_PATCH = (
    SERIES
    / "01-components/vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py.patch"
)
FINAL_REJECTION = (
    ROOT
    / "third_party"
    / "vllm"
    / "vllm"
    / "v1"
    / "worker"
    / "gpu"
    / "spec_decode"
    / "rejection_sampler_utils.py"
)


def test_sampled_spec_decode_has_no_environment_guard() -> None:
    patch_sources = "\n".join(path.read_text() for path in series_patch_files(SERIES))

    assert "VLLM_MUSA_SPEC_DECODE_RANDOM_FALLBACK" not in patch_sources
    assert "_musa_sample_first_target_token" not in patch_sources


def test_musa_placeholder_tensors_do_not_enable_optional_features() -> None:
    source = FINAL_REJECTION.read_text().split("def rejection_sample(", 1)[1]
    draft_flag = source.index("has_draft_logits := draft_logits is not None")
    draft_placeholder = source.index(
        "draft_logits = target_logits.new_empty((1, 1, 1))"
    )
    assert (
        draft_flag
        < draft_placeholder
        < source.index("HAS_DRAFT_LOGITS=has_draft_logits")
    )
    synthetic_flag = source.index(
        "synthetic_mode = synthetic_conditional_rates is not None"
    )
    rates_placeholder = source.index(
        "synthetic_conditional_rates = target_logits.new_empty"
    )
    assert (
        synthetic_flag
        < rates_placeholder
        < source.index("SYNTHETIC_MODE=synthetic_mode")
    )


def test_rejection_sampler_uses_correct_top_p_mask_on_musa() -> None:
    rejection = FINAL_REJECTION.with_name("rejection_sampler.py").read_text()
    worker = (FINAL_REJECTION.parents[1] / "sample/sampler.py").read_text()
    hooks = (ROOT / "vllm_musa/v1/sample/topk_topp_sampler.py").read_text()
    assert "processed_logits = self.sampler.apply_sampling_params(" in rejection
    assert "return self.sampling_states.apply_top_k_top_p(" in worker
    assert "vllm_worker_states.apply_top_k_top_p = _apply_top_k_top_p" in hooks
    assert (
        "return vllm_topk_topp_sampler.apply_top_k_top_p_pytorch(logits, k, p)" in hooks
    )


def test_model_runner_does_not_skip_non_greedy_drafter() -> None:
    source = MODEL_RUNNER_PATCH.read_text()

    assert "not self.input_batch.sampling_metadata.all_greedy" not in source
    assert "input_fits_in_drafter = False" not in source


def test_final_rejection_kernel_scalarizes_each_predicate() -> None:
    source = FINAL_REJECTION.read_text()
    start = source.index("def _rejection_kernel(")
    end = source.index("@triton.jit", start + 1)
    kernel = source[start:end]

    scalarize = (
        "                accepted |= tl.zeros((1,), tl.int1)\n"
        "                accepted = tl.sum(accepted.to(tl.int32), axis=0) != 0"
    )
    assert kernel.count(scalarize) == 3
    assert "                accepted &= is_valid_draft\n" + scalarize in kernel
    assert "                accepted = u <= h\n" + scalarize in kernel
    assert (
        "                accepted = target_logprob > tl.log(u) + draft_logprob\n"
        + scalarize
    ) in kernel
    assert (
        "if USE_BLOCK_VERIFICATION and ((not is_greedy) & "
        "(accepted_length < num_draft_tokens)):"
    ) in kernel


def test_mrv2_rejection_avoids_chained_runtime_predicates() -> None:
    source = MRV2_REJECTION_PATCH.read_text()

    assert (
        "+    if USE_BLOCK_VERIFICATION and ((not is_greedy) & "
        "(accepted_length < num_draft_tokens)):" in source
    )
    assert (
        "if FLY_WINDOW_SIZE > 0 and (is_greedy & (accepted_length < num_draft_tokens))"
        in source
    )


def test_mrv2_rejection_resampler_uses_musa_gumbel_signature() -> None:
    source = MRV2_REJECTION_PATCH.read_text()

    assert "residual_logits,\n         block,\n+        block," in source
