# SPDX-License-Identifier: Apache-2.0
"""Source contract for the Qwen unit-temperature divide skip."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATES = ROOT / "third_party/vllm/vllm/v1/worker/gpu/sample/states.py"
SAMPLER = ROOT / "vllm_musa" / "v1" / "sample" / "topk_topp_sampler.py"


def test_worker_skips_temperature_only_for_greedy_or_unit_rows() -> None:
    source = (
        STATES.read_text()
        .split("    def apply_temperature(", 1)[1]
        .split("    def ", 1)[0]
    )
    assert "temp_np = self.temperature.np[idx_mapping_np]" in source
    assert "if np.all((temp_np == 0.0) | (temp_np == 1.0)):" in source
    assert source.index("return") < source.index(
        "apply_temperature(logits, expanded_idx_mapping"
    )


def test_qwen_unit_temperature_sampler_keeps_original_fallback() -> None:
    source = SAMPLER.read_text()

    assert "def _can_skip_legacy_qwen_unit_temperature" in source
    assert "prefers_optimization" in source
    assert "QWEN_LEGACY_SAMPLING" in source
    assert 'getattr(sampling_metadata, "all_random", False)' in source
    assert "_is_qwen_sampler_vocab(logits)" in source
    assert 'sampling_metadata, "uniform_temperature", None' in source
    assert "if not _can_skip_legacy_qwen_unit_temperature" in source
    assert "logits = self.apply_temperature(" in source
