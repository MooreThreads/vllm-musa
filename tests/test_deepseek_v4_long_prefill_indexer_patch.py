from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATCH = (
    ROOT
    / "vllm_musa"
    / "patches"
    / "series"
    / "01-components/vllm/model_executor/layers/sparse_attn_indexer.py.patch"
)
OOT_INDEXER = (
    ROOT / "vllm_musa" / "model_executor" / "layers" / "musa_sparse_attn_indexer.py"
)
POLICY = ROOT / "vllm_musa" / "optimization_contract" / "policy.py"
INIT = ROOT / "vllm_musa" / "optimization_contract" / "__init__.py"


def _text() -> str:
    return PATCH.read_text(encoding="utf-8")


def _oot_text() -> str:
    return OOT_INDEXER.read_text(encoding="utf-8")


def _changed_files(text: str) -> set[str]:
    return {
        line[len("+++ b/") :].split("\t", 1)[0]
        for line in text.splitlines()
        if line.startswith("+++ b/")
    }


def test_long_prefill_uses_bounded_materialized_logits() -> None:
    oot = _oot_text()

    assert "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB" in oot
    assert "rows_for_budget" in oot
    assert (
        "is_deepseek_v4_mode = mode is ExactIndexerMaterializationMode.DEEPSEEK_V4"
        in oot
    )
    assert "use_bounded_long_prefill" not in oot
    assert "_musa_custom_ops.sparse_indexer_topk(" in oot
    assert "pages_per_block" not in oot
    assert "kv_cache.view(-1, 64" not in oot
    assert "needed_src_pages" in oot
    assert "chunk.block_table[:1, : max(1, needed_src_pages)]" in oot
    assert "if block_size != 64:\n        return False" in oot
    assert "or int(kv_cache.shape[1]) != 64" in oot
    assert "deepseek_v4_long_prefill_tp_partition_min_seq_len()" in oot
    assert "tp_partition_rows = (" in oot
    assert "and not row_sharded" in oot
    assert "tp_group.cpu_group" in oot
    assert "torch.distributed.all_gather(" in oot
    assert "gathered_parts" in oot
    assert "Using bounded MUSA DeepSeek-V4 materialized indexer prefill" in oot


def test_long_prefill_routes_before_the_4k_native_kernel_gate() -> None:
    router = _oot_text().split(
        "def _musa_try_fill_prefill_topk_from_indexer_cache_native("
    )[1]
    route = router.index("ExactIndexerMaterializationMode.DEEPSEEK_V4")
    gate = router.index("not _musa_sparse_indexer_native_decode_enabled()", route)
    assert "_musa_try_fill_prefill_topk_from_materialized_logits(" in router[route:gate]
    assert router.count("_musa_try_fill_prefill_topk_from_materialized_logits(") == 1


def test_materialized_prefill_rejects_non_block64_before_schedule() -> None:
    oot = _oot_text()
    guard = oot.index("if block_size != 64:\n        return False")
    used_meta = oot.index("context_chunk, block_size", guard)
    assert guard < used_meta


def test_long_prefill_patch_only_changes_sparse_indexer() -> None:
    assert _changed_files(_text()) == {
        "vllm/model_executor/layers/sparse_attn_indexer.py"
    }


def test_long_prefill_logits_budget_is_exported() -> None:
    policy = POLICY.read_text(encoding="utf-8")
    init = INIT.read_text(encoding="utf-8")
    assert "_DEEPSEEK_V4_LONG_PREFILL_LOGITS_MB = 512" in policy
    assert "def deepseek_v4_long_prefill_logits_budget_mb() -> int:" in policy
    assert "_DEEPSEEK_V4_LONG_PREFILL_TP_PARTITION_MIN_SEQ_LEN = 65536" in policy
    assert "def deepseek_v4_long_prefill_tp_partition_min_seq_len() -> int:" in policy
    assert "deepseek_v4_long_prefill_logits_budget_mb" in init
    assert "deepseek_v4_long_prefill_tp_partition_min_seq_len" in init
