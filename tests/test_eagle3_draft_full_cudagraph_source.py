# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Offline source contracts for Eagle/Eagle3/DFlash FULL draft CUDAGraphs."""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SERIES_DIR = REPO_ROOT / "vllm_musa" / "patches" / "series"
PATCH_0026 = SERIES_DIR / "0026-MUSA-vllm.v1.cudagraph_dispatcher.patch"
PATCH_0028 = SERIES_DIR / "0028-MUSA-apply-rejection-sampling-constraints.patch"
PATCH_0030 = SERIES_DIR / "0030-MUSA-vllm.v1.spec_decode.llm_base_proposer.patch"
PATCH_0035 = (
    SERIES_DIR / "0035-MUSA-support-full-graph-drafts-and-pinned-metadata.patch"
)


def test_eagle3_draft_full_cudagraph_patch_contracts() -> None:
    p26 = PATCH_0026.read_text(encoding="utf-8")
    assert "if self.for_draft_model and cudagraph_mode.has_full_cudagraphs():" in p26
    assert "for key_set in self.cudagraph_keys.values():" in p26

    p28 = PATCH_0028.read_text(encoding="utf-8")
    assert "if synthetic_conditional_rates is None:" not in p28

    p30 = PATCH_0030.read_text(encoding="utf-8")
    assert "VLLM_MUSA_DRAFT_FULL_WRAP" in p30
    assert "self.model.concrete_cudagraph_entries.get(batch_desc)" in p30
    assert "existing_entry is not None and existing_entry.cudagraph is not None" in p30

    p35 = PATCH_0035.read_text(encoding="utf-8")
    assert "vllm/v1/worker/gpu/model_states/default.py" in p35
    assert "input_batch.prefill_runs_as_decode_np is not None" in p35
    assert "input_batch.num_reqs < num_reqs" in p35


def test_spec_decode_oot_padding_and_warmup_hook_contracts() -> None:
    flash_attn_src = (
        REPO_ROOT / "vllm_musa" / "v1" / "attention" / "backends" / "flash_attn.py"
    ).read_text(encoding="utf-8")
    tree_attn_src = (
        REPO_ROOT / "vllm_musa" / "v1" / "attention" / "backends" / "tree_attn.py"
    ).read_text(encoding="utf-8")
    utils_src = (REPO_ROOT / "vllm_musa" / "v1" / "spec_decode" / "utils.py").read_text(
        encoding="utf-8"
    )
    assert "padded_is_prefilling = torch.zeros(" in flash_attn_src
    assert "padded_is_prefilling = torch.zeros(" in tree_attn_src
    assert "dispatcher.kernel = eagle_prepare_next_token_padded_kernel" in utils_src
