from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SERIES = ROOT / "vllm_musa" / "patches" / "series"
INDEXER_PATCH = (
    SERIES / "01-components/vllm/model_executor/layers/sparse_attn_indexer.py.patch"
)
OOT_INDEXER = ROOT / "vllm_musa/model_executor/layers/musa_sparse_attn_indexer.py"
ATTENTION_PATCH = SERIES / "02-models/vllm/models/deepseek_v4/attention.py.patch"


def test_dsv4_native_indexer_does_not_select_metadata_only_recent_path() -> None:
    """No-MTP DSV4 must retain learned-indexer semantics during graph capture."""
    patch = INDEXER_PATCH.read_text()
    oot = OOT_INDEXER.read_text()
    assert "uses_musa_recent_indices" not in patch
    assert "forward_musa_recent" not in patch
    assert "_musa_fill_recent_sparse_indexer_indices" not in patch
    assert "_musa_fill_recent_sparse_indexer_indices" not in oot
    assert "def _musa_fill_exact_sparse_indexer_indices_capture(" in oot


def test_dsv4_attention_and_graph_decode_are_learned_only() -> None:
    dispatch = ATTENTION_PATCH.read_text()
    indexer = INDEXER_PATCH.read_text()
    dispatch_additions = "\n".join(
        line[1:]
        for line in dispatch.splitlines()
        if line.startswith("+") and not line.startswith("+++")
    )
    indexer_additions = "\n".join(
        line[1:]
        for line in indexer.splitlines()
        if line.startswith("+") and not line.startswith("+++")
    )

    assert "_musa_deepseek_v4_aux_overlap()" in dispatch_additions
    assert "_musa_deepseek_v4_serialize_long_prefill" not in dispatch_additions
    assert "use_stream_waits=current_platform.is_musa()" in dispatch_additions
    assert "_wq_b_proj" not in dispatch_additions
    applied_attn = ROOT / "third_party/vllm/vllm/models/deepseek_v4/attention.py"
    if applied_attn.is_file():
        assert "self._wq_b_proj(qr, qr_scale).view(" in applied_attn.read_text()
    assert "self.use_musa_native_indexer" in indexer_additions
    assert "uses_musa_recent_indices" not in indexer_additions
    assert "forward_musa_recent" not in indexer_additions
