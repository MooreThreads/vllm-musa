from __future__ import annotations

import ast
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

from tests.test_sparse_mqa_candidates import _FakeTensor, _searchsorted
from vllm_musa.optimization_contract.policy import ExactIndexerMaterializationMode

ROOT = Path(__file__).resolve().parents[1]
PATCH = (
    ROOT
    / "vllm_musa"
    / "patches"
    / "series"
    / "01-components/vllm/model_executor/layers/sparse_attn_indexer.py.patch"
)
OOT_INDEXER = ROOT / "vllm_musa" / "kernels" / "sparse_attn_indexer.py"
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
    assert ":1, : max(1, needed_src_pages)" in oot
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


@pytest.fixture
def materialized_prefill(monkeypatch):
    tree = ast.parse(_oot_text())
    functions = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name
        in {
            "_musa_try_fill_prefill_topk_from_materialized_logits",
            "_musa_indexer_windows_start_at_zero",
        }
    ]
    module_ast = ast.Module(body=functions, type_ignores=[])

    captured: dict[str, object] = {}

    def fake_paged_mqa_logits(
        q,
        kv_paged,
        weights,
        context_chunk,
        block_table_tile,
        schedule_meta,
        max_seq_len,
        clean_logits,
        *,
        logits_dtype,
    ):
        captured["context_chunk"] = context_chunk.tolist()
        # FakeTensor.expand only tracks the shape of broadcast block tables.
        if block_table_tile.shape[1] == 1:
            captured["block_table_tile"] = block_table_tile.tolist()
        captured["max_seq_len"] = max_seq_len
        return _FakeTensor((q.shape[0], max_seq_len), logits_dtype)

    def fake_select_windows(
        logits, starts, ends, out, topk, windows_start_at_zero
    ) -> None:
        captured["starts"] = starts.tolist()
        captured["ends"] = ends.tolist()
        captured["prefix"] = windows_start_at_zero

    mate_mod = ModuleType("mate")
    deep_gemm_mod = ModuleType("mate.deep_gemm")
    deep_gemm_mod.__name__ = "mate.deep_gemm"
    deep_gemm_mod.get_num_mps = lambda: 32
    deep_gemm_mod.get_paged_mqa_logits_metadata = lambda ctx, bs, mps: "sched"
    deep_gemm_mod.fp8_paged_mqa_logits = fake_paged_mqa_logits
    mate_mod.deep_gemm = deep_gemm_mod
    monkeypatch.setitem(sys.modules, "mate", mate_mod)
    monkeypatch.setitem(sys.modules, "mate.deep_gemm", deep_gemm_mod)

    sentinel_cudagraph_none = object()
    namespace = {
        "torch": SimpleNamespace(
            int32="int32",
            float32="fp32",
            bfloat16="bf16",
            searchsorted=_searchsorted,
            musa=SimpleNamespace(
                current_stream=lambda dev: SimpleNamespace(musa_stream=7)
            ),
        ),
        "ExactIndexerMaterializationMode": ExactIndexerMaterializationMode,
        "CUDAGraphMode": SimpleNamespace(NONE=sentinel_cudagraph_none),
        "_MUSA_INDEXER_LOGITS_DTYPE": "bf16",
        "get_tp_group": lambda: SimpleNamespace(world_size=1, rank_in_group=0),
        "get_forward_context": lambda: SimpleNamespace(
            attn_metadata={}, cudagraph_runtime_mode=sentinel_cudagraph_none
        ),
        "deepseek_v4_long_prefill_tp_partition_min_seq_len": lambda: 65536,
        "_musa_sparse_indexer_materialized_prefill_chunk_rows": (
            lambda rows, seq_len, *, mode, logits_dtype=None: 512
        ),
        "_musa_sparse_indexer_is_current_stream_capturing": lambda: False,
        "_musa_select_indexer_topk": lambda *a, **k: None,
        "_musa_select_indexer_topk_windows": fake_select_windows,
        "logger": SimpleNamespace(
            info_once=lambda *a, **k: None, warning_once=lambda *a, **k: None
        ),
    }
    exec(compile(module_ast, str(OOT_INDEXER), "exec"), namespace)
    run = namespace["_musa_try_fill_prefill_topk_from_materialized_logits"]
    # An eager row_starts.any() reads a device scalar back to the host.
    readback = Mock(side_effect=lambda x: any(x.tolist()))
    monkeypatch.setattr(_FakeTensor, "any", lambda x: readback(x), raising=False)
    return run, captured, readback


@pytest.mark.parametrize(
    "sharded, local, start, reads",
    [(True, False, 0, 0), (False, False, 0, 1), (True, True, 2, 1)],
)
def test_sharded_prefix_keeps_position_dependent_ends(
    materialized_prefill, sharded, local, start, reads
):
    run, captured, readback = materialized_prefill
    cu = _FakeTensor((2,), values=(0, 67584))
    ends = (65536, 65537, 67583, 67584)
    chunk = SimpleNamespace(
        num_reqs=1,
        block_table=_FakeTensor((1, 1056), values=tuple(range(1056))),
        cu_seq_lens=cu,
        local_cu_seq_lens=_FakeTensor((2,), values=(0, 33792)) if local else cu,
        cu_seqlen_ks=_FakeTensor((4,), values=(start,) * 4),
        cu_seqlen_ke=_FakeTensor((4,), values=ends),
        total_seq_lens=67584,
        contiguous_tile_rows=0,
    )
    assert run(
        _FakeTensor((4, 64, 128), "fp8"),
        _FakeTensor((1056, 64, 132), "uint8"),
        _FakeTensor((4, 64), "fp32"),
        chunk,
        _FakeTensor((4, 512), "int32"),
        512,
        ExactIndexerMaterializationMode.DEEPSEEK_V4,
        row_sharded=sharded,
    )
    assert readback.call_count == reads
    assert captured["prefix"] == (start == 0)
    assert captured["starts"] == [start] * 4
    assert captured["ends"] == list(ends)
    assert captured["context_chunk"] == [[end] for end in ends]


@pytest.mark.parametrize("row_sharded", [False, True])
def test_materialized_prefill_multi_request_boundary_rebases_to_next_request(
    materialized_prefill, row_sharded
) -> None:
    run, captured, readback = materialized_prefill

    cu_seq_lens = _FakeTensor((3,), values=(0, 7, 13))
    # Request 0 has 2 rows starting at 0; Request 1 starts exactly on boundary 7.
    chunk = SimpleNamespace(
        num_reqs=2,
        block_table=_FakeTensor((2, 2), values=(10, 11, 20, 21)),
        cu_seq_lens=cu_seq_lens,
        local_cu_seq_lens=cu_seq_lens,
        cu_seqlen_ks=_FakeTensor((4,), values=(0, 0, 7, 7)),
        cu_seqlen_ke=_FakeTensor((4,), values=(6, 7, 12, 13)),
        total_seq_lens=13,
        token_start=0,
        contiguous_tile_rows=0,
        paged_mqa_schedules={},
    )
    ok = run(
        _FakeTensor((4, 64, 128), "fp8"),
        _FakeTensor((32, 64, 132), "uint8"),
        _FakeTensor((4, 64), "fp32"),
        chunk,
        _FakeTensor((4, 4), "int32"),
        4,
        ExactIndexerMaterializationMode.DEEPSEEK_V4,
        row_sharded=row_sharded,
    )
    assert ok is True
    assert readback.call_count == 1
    # Boundary row raw_start=7 == cumulative[1] must select request 1's block-table
    # row [20] (first page, needed_src_pages=1) and rebase to request-local [0, 5/6).
    assert captured["block_table_tile"] == [[10], [10], [20], [20]]
    assert captured["starts"] == [0, 0, 0, 0]
    assert captured["ends"] == [6, 7, 5, 6]
    assert captured["context_chunk"] == [[6], [7], [5], [6]]
    assert captured["max_seq_len"] == 13
