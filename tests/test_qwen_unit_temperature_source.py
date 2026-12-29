# SPDX-License-Identifier: Apache-2.0
"""Source contract for the Qwen unit-temperature divide skip."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATES = ROOT / "third_party/vllm/vllm/v1/worker/gpu/sample/states.py"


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
