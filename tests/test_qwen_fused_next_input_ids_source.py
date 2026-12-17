# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from pathlib import Path

SERIES_DIR = Path(__file__).parents[1] / "vllm_musa/patches/series"


def test_qwen_fused_next_input_ids_patch_wires_both_boundaries() -> None:
    source = (
        (
            SERIES_DIR / "00-foundation/vllm/v1/worker/gpu/model_runner.py.patch"
        ).read_text()
        + "\n"
        + (
            SERIES_DIR / "00-foundation/vllm/v1/worker/gpu/async_utils.py.patch"
        ).read_text()
        + "\n"
        + (
            SERIES_DIR / "00-foundation/vllm/v1/worker/gpu/input_batch.py.patch"
        ).read_text()
    )
    assert 'getattr(self, "_musa_select_uniform_decode_model_inputs", None)' in source
    assert 'getattr(self, "_musa_select_next_input_ids_buffer", None)' in source
    assert "next_input_ids=next_input_ids" in source
    assert "WRITE_NEXT_INPUT_IDS=next_input_ids is not None" in source
    assert "tl.store(next_input_ids_ptr + req_id, token_id)" in source
    assert "input_ids=input_ids" in source
    assert "idx_mapping_np," not in source


def test_qwen_fused_next_input_ids_hooks_guard_dummy_run_and_make_dummy() -> None:
    worker_source = (
        Path(__file__).parents[1] / "vllm_musa/v1/worker/qwen_fused_next_input_ids.py"
    ).read_text()
    assert "def invalidate_qwen_fused_decode_inputs(" in worker_source
    assert "_musa_qwen_dummy_invalidated" in worker_source
    assert "GPUModelRunner.execute_model" in worker_source
    assert "InputBatch.make_dummy" in worker_source
