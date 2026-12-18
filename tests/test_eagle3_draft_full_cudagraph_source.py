# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Offline source contracts for Eagle/Eagle3/DFlash FULL draft CUDAGraphs."""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SERIES_DIR = REPO_ROOT / "vllm_musa" / "patches" / "series"
GPU = REPO_ROOT / "third_party/vllm/vllm/v1/worker/gpu"
DEFAULT_STATE = (
    SERIES_DIR / "00-foundation/vllm/v1/worker/gpu/model_states/default.py.patch"
)


def test_eagle3_draft_full_cudagraph_patch_contracts() -> None:
    directory = GPU / "spec_decode/autoregressive"
    speculator = (directory / "speculator.py").read_text()
    assert "if cudagraph_mode.decode_mode() == CUDAGraphMode.FULL" in speculator
    assert "self.decode_cudagraph_manager.capture(" in speculator
    assert "self.decode_cudagraph_manager.run_fullgraph(batch_desc)" in speculator
    manager = (directory / "cudagraph_utils.py").read_text()
    assert "attn_metadata, slot_mappings = prepare_inputs_to_capture(" in manager
    assert "full_cudagraph=desc.cg_mode == CUDAGraphMode.FULL" in manager
    assert "super().capture(create_forward_fn, progress_bar_desc)" in manager


def test_spec_decode_oot_padding_and_warmup_hook_contracts() -> None:
    flash_attn_src = (
        REPO_ROOT / "vllm_musa" / "v1" / "attention" / "backends" / "flash_attn.py"
    ).read_text(encoding="utf-8")
    state = DEFAULT_STATE.read_text()
    assert "input_batch.prefill_runs_as_decode_np is not None" in state
    assert "input_batch.num_reqs < num_reqs" in state
    assert (
        "is_prefilling[: input_batch.num_reqs] = torch.from_numpy(is_prefilling_np)"
        in state
    )
    assert "padded_is_prefilling = torch.zeros(" in flash_attn_src
    assert "kernel_warmup(self)" in (GPU.parent / "gpu_worker.py").read_text()
