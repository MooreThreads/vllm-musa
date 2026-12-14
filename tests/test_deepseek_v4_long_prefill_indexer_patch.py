from __future__ import annotations

import ast
import sys
from bisect import bisect_left, bisect_right
from math import prod
from pathlib import Path
from types import ModuleType, SimpleNamespace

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


class _FakeTensor:
    def __init__(
        self,
        shape: tuple[int, ...],
        dtype: str = "int32",
        *,
        values: tuple[int, ...] | None = None,
        device: str = "musa",
    ) -> None:
        self.shape = shape
        self.ndim = len(shape)
        self.dtype = dtype
        self.device = device
        self._values = values

    def numel(self) -> int:
        return prod(self.shape)

    def contiguous(self) -> _FakeTensor:
        return self

    def to(self, dtype: str) -> _FakeTensor:
        if dtype == self.dtype:
            return self
        return _FakeTensor(self.shape, dtype, values=self._values, device=self.device)

    def reshape(self, *shape: int) -> _FakeTensor:
        if -1 in shape:
            known = prod(d for d in shape if d != -1)
            shape = tuple(self.numel() // known if d == -1 else d for d in shape)
        return _FakeTensor(shape, self.dtype, values=self._values, device=self.device)

    def unsqueeze(self, axis: int) -> _FakeTensor:
        if axis < 0:
            axis += self.ndim + 1
        shape = (*self.shape[:axis], 1, *self.shape[axis:])
        return _FakeTensor(shape, self.dtype, values=self._values, device=self.device)

    def expand(self, *sizes: int) -> _FakeTensor:
        resolved = tuple(
            cur if size == -1 else size for cur, size in zip(self.shape, sizes)
        )
        return _FakeTensor(resolved, self.dtype, device=self.device)

    def clamp(self, *, min: int | None = None, max: int | None = None) -> _FakeTensor:
        assert self._values is not None
        clamped = []
        for value in self._values:
            if min is not None and value < min:
                value = min
            if max is not None and value > max:
                value = max
            clamped.append(value)
        return _FakeTensor(
            self.shape, self.dtype, values=tuple(clamped), device=self.device
        )

    def tolist(self) -> list[int]:
        assert self._values is not None
        if self.ndim == 1:
            return list(self._values)
        assert self.ndim == 2
        cols = self.shape[1]
        return [
            list(self._values[r * cols : (r + 1) * cols]) for r in range(self.shape[0])
        ]

    def __sub__(self, other: _FakeTensor) -> _FakeTensor:
        assert self.shape == other.shape and self._values is not None
        assert other._values is not None
        return _FakeTensor(
            self.shape,
            self.dtype,
            values=tuple(a - b for a, b in zip(self._values, other._values)),
            device=self.device,
        )

    def index_select(self, dim: int, index: _FakeTensor) -> _FakeTensor:
        assert dim == 0 and index.ndim == 1 and index._values is not None
        assert self._values is not None
        width = prod(self.shape[1:])
        values = tuple(
            v
            for row in index._values
            for v in self._values[row * width : (row + 1) * width]
        )
        return _FakeTensor(
            (len(index._values), *self.shape[1:]),
            self.dtype,
            values=values,
            device=self.device,
        )

    def __getitem__(self, index: slice | tuple[slice, slice]) -> _FakeTensor:
        if isinstance(index, tuple):
            rows, cols = index
            assert self.ndim == 2
            r_start, r_stop, r_step = rows.indices(self.shape[0])
            c_start, c_stop, c_step = cols.indices(self.shape[1])
            assert (r_step, c_step) == (1, 1)
            values = (
                None
                if self._values is None
                else tuple(
                    self._values[r * self.shape[1] + c]
                    for r in range(r_start, r_stop)
                    for c in range(c_start, c_stop)
                )
            )
            return _FakeTensor(
                (r_stop - r_start, c_stop - c_start),
                self.dtype,
                values=values,
                device=self.device,
            )
        assert isinstance(index, slice)
        start, stop, step = index.indices(self.shape[0])
        assert step == 1
        width = prod(self.shape[1:])
        values = (
            None
            if self._values is None
            else tuple(self._values[start * width : stop * width])
        )
        return _FakeTensor(
            (stop - start, *self.shape[1:]),
            self.dtype,
            values=values,
            device=self.device,
        )


def _searchsorted(
    boundaries: _FakeTensor, values: _FakeTensor, *, right: bool = False
) -> _FakeTensor:
    assert boundaries._values is not None and values._values is not None
    search = bisect_right if right else bisect_left
    return _FakeTensor(
        values.shape,
        "int64",
        values=tuple(search(boundaries._values, v) for v in values._values),
        device=values.device,
    )


def test_materialized_prefill_multi_request_boundary_rebases_to_next_request(
    monkeypatch,
) -> None:
    tree = ast.parse(_oot_text())
    fn_node = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "_musa_try_fill_prefill_topk_from_materialized_logits"
    )
    module_ast = ast.Module(body=[fn_node], type_ignores=[])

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
        captured["block_table_tile"] = block_table_tile.tolist()
        captured["max_seq_len"] = max_seq_len
        return _FakeTensor((q.shape[0], max_seq_len), logits_dtype)

    def fake_select_windows(
        logits, starts, ends, out, topk, windows_start_at_zero
    ) -> None:
        captured["starts"] = starts.tolist()
        captured["ends"] = ends.tolist()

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
        "_musa_indexer_windows_start_at_zero": lambda starts, topk: True,
        "_musa_select_indexer_topk": lambda *a, **k: None,
        "_musa_select_indexer_topk_windows": fake_select_windows,
        "logger": SimpleNamespace(
            info_once=lambda *a, **k: None, warning_once=lambda *a, **k: None
        ),
    }
    exec(compile(module_ast, str(OOT_INDEXER), "exec"), namespace)
    run = namespace["_musa_try_fill_prefill_topk_from_materialized_logits"]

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
    )
    assert ok is True
    # Boundary row raw_start=7 == cumulative[1] must select request 1's block-table
    # row [20] (first page, needed_src_pages=1) and rebase to request-local [0, 5/6).
    assert captured["block_table_tile"] == [[10], [10], [20], [20]]
    assert captured["starts"] == [0, 0, 0, 0]
    assert captured["ends"] == [6, 7, 5, 6]
    assert captured["context_chunk"] == [[6], [7], [5], [6]]
    assert captured["max_seq_len"] == 13
