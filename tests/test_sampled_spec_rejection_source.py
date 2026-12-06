# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Source contracts for MUSA sampled speculative rejection support."""

from pathlib import Path

from tests._series_test_utils import patch_section, series_patch_files

ROOT = Path(__file__).resolve().parents[1]
SERIES = ROOT / "vllm_musa" / "patches" / "series"
REJECTION_PATCH = SERIES / "01-components/vllm/v1/sample/rejection_sampler.py.patch"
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


def _series_patch(_number: int) -> str:
    return MRV2_REJECTION_PATCH.read_text()


def test_sampled_spec_decode_has_no_environment_guard() -> None:
    patch_sources = "\n".join(path.read_text() for path in series_patch_files(SERIES))

    assert "VLLM_MUSA_SPEC_DECODE_RANDOM_FALLBACK" not in patch_sources
    assert "_musa_sample_first_target_token" not in patch_sources


def test_rejection_sampler_keeps_musa_random_kernel_compatibility() -> None:
    source = patch_section(
        REJECTION_PATCH.read_text(), "vllm/v1/sample/rejection_sampler.py"
    )

    assert ").to(torch.int32)" in source
    assert "if synthetic_conditional_rates is None:" not in source
    assert "if is_greedy == 0:" in source
    assert "if is_greedy != 0:" in source
    assert "rejection_random_sample_kernel" in source


def test_rejection_sampler_uses_correct_top_p_mask_on_musa() -> None:
    source = REJECTION_PATCH.read_text()

    assert "if current_platform.is_musa():" in source
    assert "return apply_top_k_top_p_pytorch(logits, top_k, top_p)" in source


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

    greedy = _series_patch(108)
    block_verification = _series_patch(108)

    for source, count in ((greedy, 3), (block_verification, 3)):
        assert (
            source.count("+                accepted |= tl.zeros((1,), tl.int1)")
            == count
        )
        assert (
            source.count(
                "+                accepted = tl.sum(accepted.to(tl.int32), axis=0) != 0"
            )
            == count
        )


def test_mrv2_rejection_avoids_chained_runtime_predicates() -> None:
    source = _series_patch(108)

    assert (
        "+    if USE_BLOCK_VERIFICATION and ((not is_greedy) & "
        "(accepted_length < num_draft_tokens)):" in source
    )


def test_mrv2_rejection_resampler_uses_v028_gumbel_signature() -> None:
    source = _series_patch(108)

    assert "residual_logits,\n         block,\n+        block," in source
