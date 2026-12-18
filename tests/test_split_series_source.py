# SPDX-License-Identifier: Apache-2.0
"""Offline contracts for the split build-time patch series."""

from pathlib import Path

SERIES = Path(__file__).resolve().parents[1] / "vllm_musa/patches/series"


def _patch_section(text: str, path: str) -> str:
    start = text.find("diff --git a/" + path)
    assert start >= 0, f"{path} not found in patch"
    end = text.find("\ndiff --git ", start + 10)
    return text[start:] if end < 0 else text[start:end]


def _read_patch(path: Path) -> str:
    return path.read_bytes().decode("utf-8", errors="surrogateescape")


def test_mooncake_ep_native_probe_only_runs_for_selected_backend() -> None:
    target = "vllm/model_executor/layers/fused_moe/all2all_utils.py"
    section = _patch_section(
        _read_patch(SERIES / f"01-components/{target}.patch"), target
    )
    assert "-    if has_mooncake_ep():" in section
    branch = section.split("elif moe.use_mooncake_ep_kernels:", 1)[1]
    assert branch.index("+        if not has_mooncake_ep():") < branch.index(
        "+        from .prepare_finalize.mooncake_ep import"
    )


def test_modelopt_fp8_uses_musa_capability_floor() -> None:
    patch_path = (
        SERIES
        / "01-components/vllm/model_executor/layers/quantization/modelopt.py.patch"
    )
    section = _patch_section(
        patch_path.read_text(),
        "vllm/model_executor/layers/quantization/modelopt.py",
    )

    assert "-        return 80" in section
    assert "+        return 31" in section


def test_gemma_norm_series_patch_uses_generic_inplace_ir_contract() -> None:
    series = _patch_section(
        _read_patch(
            SERIES / "01-components/vllm/model_executor/layers/layernorm.py.patch"
        ),
        "vllm/model_executor/layers/layernorm.py",
    )

    assert "fused_add_rms_norm.maybe_inplace" in series
    assert "allow_inplace" not in series


def test_gated_qkv_series_patch_uses_generic_ir_contract() -> None:
    base = _read_patch(SERIES / "01-components/vllm/ir/ops/gated_qkv.py.patch")
    op = _patch_section(base, "vllm/ir/ops/gated_qkv.py")
    caller = _read_patch(
        SERIES / "02-models/vllm/model_executor/models/qwen3_next.py.patch"
    )
    section = _patch_section(caller, "vllm/model_executor/models/qwen3_next.py")

    assert '@register_op(activations=["packed_qkv"])' in op
    assert "def gated_qkv_rms_norm_rope(" in op
    assert "ir.ops.gated_qkv_rms_norm_rope(" in section
    assert "q, k = ir.ops.gated_qkv_rms_norm_rope(" in section
    assert "q, k, gate = ir.ops.gated_qkv_rms_norm_rope(" not in section
    assert "return q, k, v, gate.reshape(*orig_shape, -1), None" in section
    assert section.index("attn_output = attn_output.view_as(gate)") < section.index(
        "attn_output = attn_output * torch.sigmoid(gate)"
    )
    assert "VLLM_MUSA_EXPERIMENTAL_GATED_QKV_MROPE" not in base
    assert "VLLM_MUSA_EXPERIMENTAL_GATED_QKV_MROPE" not in caller


def test_spec_decode_preserves_device_logits_indices_in_v2_runner() -> None:
    series = _patch_section(
        _read_patch(SERIES / "00-foundation/vllm/v1/worker/gpu/model_runner.py.patch"),
        "vllm/v1/worker/gpu/model_runner.py",
    )
    added = "\n".join(line[1:] for line in series.splitlines() if line.startswith("+"))
    selector, fallback = added.split("if model_inputs is None:", 1)
    assert "total_num_draft_tokens," in selector
    assert "logits_indices = combine_sampled_and_draft_tokens(" in fallback
    assert "self.req_states.draft_tokens," in fallback
    assert "cu_num_logits," in fallback
    assert "self.model_state.num_new_sampled_tokens_per_step," in fallback
    assert "torch.from_numpy" not in fallback
    worker = SERIES.parents[1] / "v1/worker/qwen_fused_next_input_ids.py"
    assert "or total_num_draft_tokens != 0" in worker.read_text()


def test_deepseek_v4_materialized_indexer_series_patch_present() -> None:
    series = _patch_section(
        _read_patch(
            SERIES
            / "01-components/vllm/model_executor/layers/sparse_attn_indexer.py.patch"
        ),
        "vllm/model_executor/layers/sparse_attn_indexer.py",
    )
    oot_indexer = (
        Path(__file__).resolve().parents[1] / "vllm_musa/kernels/sparse_attn_indexer.py"
    ).read_text(encoding="utf-8")

    assert "_musa_fill_exact_sparse_indexer_indices(" in series
    assert "VLLM_MUSA_DEEPSEEK_V4_INDEXER_TOPK_PREFILL" not in series
    assert "VLLM_MUSA_DEEPSEEK_V4_INDEXER_TOPK_PREFILL" not in oot_indexer
    assert "return True" in oot_indexer
    assert "chunk_rows = 512" in oot_indexer
    assert "ExactIndexerMaterializationMode.DEEPSEEK_V4" in oot_indexer
    assert "_musa_select_indexer_topk_windows(" in oot_indexer
    assert "deepseek_v4_indexer_rerank_prefill" not in oot_indexer
    assert "Paged-MQA logits use absolute prefix coordinates" in oot_indexer
    assert "context_lens = row_ends.reshape(rows, 1).contiguous()" in oot_indexer
    assert "_musa_try_fill_prefill_topk_from_materialized_logits" in oot_indexer
