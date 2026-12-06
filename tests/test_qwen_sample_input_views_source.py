from pathlib import Path


def test_sample_input_view_patch_has_fallback_and_gate():
    root = Path(__file__).parents[1]
    source = (
        root / "vllm_musa/patches/series/00-foundation/v2-worker-sampler-hooks.patch"
    ).read_text()
    helper = (root / "vllm_musa/v1/sample/qwen_sample_input_views.py").read_text()
    assert "_musa_select_sample_input_views" in source
    assert "_musa_select_sample_input_views" in helper
    assert "input_batch.positions[input_batch.logits_indices]" in source
    assert "input_batch.input_ids[input_batch.logits_indices]" in source
    assert "sample_inputs is None" in source
    assert "logprobs_dims is not None" in source
