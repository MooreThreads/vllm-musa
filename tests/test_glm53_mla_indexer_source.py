# SPDX-License-Identifier: Apache-2.0
"""Source contracts for the MLA and indexer MUSA patch entries."""

from pathlib import Path

SERIES = Path(__file__).resolve().parents[1] / "vllm_musa/patches/series"


def _patch(rel_path: str) -> str:
    return (SERIES / rel_path).read_text(encoding="utf-8")


def test_mla_projection_norm_fusion_requires_query_lora() -> None:
    patch = _patch("02-models/vllm/model_executor/models/deepseek_v2.py.patch")
    assert "vllm/model_executor/models/deepseek_v2.py" in patch
    assert "fuse_qkv_rmsnorm=self.q_lora_rank is not None" in patch


def test_indexer_query_fusion_is_default_on_for_eligible_musa_inputs() -> None:
    patch = (
        _patch("02-models/vllm/model_executor/models/deepseek_v2.py.patch")
        + "\n"
        + _patch(
            "01-components/vllm/model_executor/layers/sparse_attn_indexer.py.patch"
        )
    )
    assert (
        "+    assert current_platform.is_cuda() or current_platform.is_musa()" in patch
    )
    assert (
        "+            (current_platform.is_cuda() or current_platform.is_musa())"
        in patch
    )
    assert "and self.quant_block_size == self.head_dim" in patch
    assert "and self.head_dim == 128" in patch
    assert "and self.rope_dim == 64" in patch
    assert "assert q.dtype == torch.bfloat16" in patch
