from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SAMPLER = ROOT / "vllm_musa/v1/sample/topk_topp_sampler.py"


SERIES = ROOT / "vllm_musa/patches/series"


def test_sharded_gumbel_patch_keeps_the_upstream_default_contract() -> None:
    source = (
        SERIES / "00-foundation/vllm/v1/worker/gpu/sample/gumbel.py.patch"
    ).read_text()
    assert "vocab_start_index: int = 0" in source
    assert "return_values: bool = False" in source
    tp_gather_patch = (
        SERIES / "01-components/vllm/model_executor/layers/logits_processor.py.patch"
    ).read_text()
    assert 'getattr(self, "_musa_skip_tp_gather", False)' in tp_gather_patch
    runner = (
        SERIES / "00-foundation/vllm/v1/worker/gpu/model_runner.py.patch"
    ).read_text()
    assert "musa_compute_logits_if_eligible(" not in runner
    assert "self.model_state.compute_sample_logits(sample_hidden_states)" in runner


def test_sharded_gumbel_is_narrowly_gated_and_uses_ipc_pair_gather() -> None:
    source = SAMPLER.read_text()
    assert "_MUSA_QWEN_SHARDED_MIN_BATCH = 32" in source
    assert "VLLM_MUSA_SHARDED_QWEN_GUMBEL" not in source
    assert "tp_size == 4" in source
    assert "tp_size != 4" in source
    assert "get_pp_group().world_size != 1" in source
    assert "maybe_musa_jit_logits_all_gather(pair, dim=-1)" in source
    assert "scores = gathered[:, :, 0].contiguous()" in source
    assert "token_ids = gathered[:, :, 1].contiguous()" in source
    assert "_musa_qwen_shard_start_index" in source
