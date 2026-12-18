# SPDX-License-Identifier: Apache-2.0
"""Source contract for asynchronous MUSA MRoPE position uploads."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_musa_mrope_copy_uses_contiguous_rows_without_a_gate() -> None:
    source = (ROOT / "third_party/vllm/vllm/v1/worker/gpu/mm/rope.py").read_text(
        encoding="utf-8"
    )

    assert "if not model_config.uses_mrope:" in source
    assert "for i in range(self.num_dims):" in source
    assert "pos = prefill_positions[i].numpy()" in source
    assert (
        "self.prefill_positions.stage_write(self.num_dims * req_idx + i, 0, pos)"
        in source
    )
    assert "self.prefill_positions.apply_write()" in source
    assert "self.prefill_delta.copy_to_uva()" in source
    assert "VLLM_MUSA_MROPE_ROW_COPY" not in source
