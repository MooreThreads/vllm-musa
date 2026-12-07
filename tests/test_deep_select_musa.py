"""DeepSelect on MUSA: build wiring, backend resolution, and selection."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SERIES = ROOT / "vllm_musa/patches/series"
VLLM = ROOT / "third_party/vllm"
DEEPSELECT = ROOT / "third_party/deepselect"
# DeepSelect leaves this index in slot 0 of a row whose logits hold a NaN.
NAN_ROW_INDEX = 0x3F3F3F3F


def _added_lines(*rel_paths: str) -> list[str]:
    out: list[str] = []
    for rel in rel_paths:
        patch = SERIES / rel
        out.extend(
            line[1:]
            for line in patch.read_text().splitlines()
            if line.startswith("+") and not line.startswith("+++")
        )
    return out


def test_setup_builds_the_extension_vllm_imports() -> None:
    setup = (ROOT / "setup.py").read_text()
    extension = setup.split('name="vllm._deepselect_C"', 1)[1].split(")", 1)[0]
    assert "sources=DEEPSELECT_CSRC_SOURCES" in extension
    assert "extra_compile_args=DEEPSELECT_COMPILE_ARGS" in extension
    assert '_DEEPSELECT_REPO.source_dir / "csrc/musa_api.mu"' in setup
    assert '_MUTLASS_SUBMODULE / "include"' in setup
    # The target arch follows the build's MUSA arch selection.
    flags = setup.split("DEEPSELECT_COMPILE_ARGS = {", 1)[1].split("}", 1)[0]
    assert '"-mtgpu-opt-level=1"' in flags and "--offload-arch" not in flags


def test_series_resolves_deep_select_on_s5000() -> None:
    added = "\n".join(
        _added_lines(
            "01-components/vllm/config/kernel.py.patch",
            "01-components/vllm/model_executor/layers/indexer_topk.py.patch",
        )
    )
    assert "current_platform.is_out_of_tree() and current_platform.is_musa()" in added
    assert "self._is_musa and current_platform.is_device_capability(31)" in added
    assert "if not (self._is_cuda or self._is_musa):" in added
    assert 'input.device.type != "musa"' in added and "storage_offset()" in added


def test_series_selects_materialized_decode_logits_with_the_backend() -> None:
    added = _added_lines(
        "01-components/vllm/model_executor/layers/sparse_attn_indexer.py.patch",
        "01-components/vllm/v1/attention/backends/mla/indexer.py.patch",
        "01-components/vllm/model_executor/kernels/attention/dsa/candidate_blocks.py.patch",
        "01-components/vllm/model_executor/layers/indexer_topk.py.patch",
    )
    text = "\n".join(added)
    assert text.count("logits_dtype=_MUSA_INDEXER_LOGITS_DTYPE,") == 3
    assert "get_indexer_topk(topk_backend)(" in text
    # Both the row-length selector and the decode route past the fused
    # score-and-select kernels are gated on the same predicate.
    assert text.count("if use_deep_select(") == 2
    assert 'topk_backend == "deep_select"' not in text
    # The candidate indexer receives the backend from the registered op.
    assert added.count("            topk_backend,") >= 1


def _topk_schema_arguments() -> list[str]:
    adapter = (DEEPSELECT / "csrc/musa_api.mu").read_text()
    schema = "".join(
        re.findall(r'"([^"]*)"', adapter.split("m.def(", 1)[1].split(");")[0])
    )
    assert schema.startswith("topk(") and schema.endswith("-> ()")
    return [argument.split()[-1] for argument in schema[5:-7].split(", ")]


def test_adapter_schema_matches_the_upstream_call() -> None:
    upstream = VLLM / "vllm/model_executor/layers/indexer_topk.py"
    if not (DEEPSELECT / "csrc/musa_api.mu").is_file() or not upstream.is_file():
        pytest.skip("needs the pinned DeepSelect and vLLM checkouts")
    arguments = _topk_schema_arguments()
    assert arguments[:4] == ["input", "topk", "begin", "end"]
    assert arguments[7] == "output_index" and arguments[-1] == "abort_when_nan_found"
    call = next(
        node
        for node in ast.walk(ast.parse(upstream.read_text()))
        if isinstance(node, ast.Call)
        and ast.unparse(node.func) == "torch.ops.deep_select.topk"
    )
    assert len(call.args) == len(arguments) == 13 and not call.keywords


@pytest.fixture
def musa():
    pytest.importorskip("torchada")
    torch = pytest.importorskip("torch")
    if not hasattr(torch, "musa") or not torch.musa.is_available():
        pytest.skip("requires a MUSA device")
    from vllm.model_executor.layers import indexer_topk

    if not indexer_topk._HAS_DEEP_SELECT_C:
        pytest.fail("vllm._deepselect_C is not importable")
    return torch, indexer_topk


def _distinct_logits(torch, rows: int, width: int, dtype):
    """Rows of distinct values, so every top-k set is unique."""
    if dtype == torch.bfloat16:
        # Consecutive BF16 bit patterns from 1.0 up are distinct and increasing.
        assert width <= 16384
        values = (torch.arange(width, dtype=torch.int16) + 0x3F80).view(torch.bfloat16)
    else:
        values = torch.arange(width, dtype=torch.float32)
    generator = torch.Generator().manual_seed(width)
    order = torch.stack(
        [torch.randperm(width, generator=generator) for _ in range(rows)]
    )
    return values[order].contiguous()


def _reference_sets(torch, logits, ends, topk: int) -> list[set[int]]:
    sets = []
    for row, end in zip(logits.float(), ends):
        if end <= topk:
            sets.append(set(range(end)))
        else:
            sets.append(set(torch.topk(row[:end], topk).indices.tolist()))
    return sets


def _selected_sets(output, ends, topk: int) -> list[set[int]]:
    sets = []
    for row, end in zip(output.cpu().tolist(), ends):
        count = min(end, topk)
        if end <= topk:
            assert row[:count] == list(range(count)), "short rows keep token order"
        assert row[count:topk] == [-1] * (topk - count)
        assert len(set(row[:count])) == count
        sets.append(set(row[:count]))
    return sets


def test_extension_registers_the_ops_vllm_calls(musa) -> None:
    torch, indexer_topk = musa
    assert indexer_topk.get_deep_select_stride_requirement() == (32, 32)
    schema = torch.ops.deep_select.topk.default._schema
    assert [argument.name for argument in schema.arguments] == _topk_schema_arguments()


def test_pinned_compact12_dispatch_excludes_block_top2048() -> None:
    if not DEEPSELECT.is_dir():
        pytest.skip("requires the pinned DeepSelect checkout")
    source = " ".join((DEEPSELECT / "csrc/musa_kernels/topk.mu").read_text().split())
    assert (
        "compact12_topk_ok(int topk) { return topk <= 1024 || topk >= 4096; }" in source
    )
    assert (
        "const bool use_compact12 = (rows > 8 && width >= 65536 && "
        "compact12_topk_ok(topk)) || (rows == 6 && width == 16384 && topk == 512 && "
        "end_ptr == nullptr && input_stride == width);"
    ) in source


@pytest.mark.parametrize(("width", "k"), [(65536, 2048), (1048576, 512)])
def test_wide_producer_topk_matches_cpu(musa, width: int, k: int, monkeypatch) -> None:
    torch, indexer_topk = musa
    from vllm_musa.kernels import sparse_mqa

    def unexpected_backend(*args):
        pytest.fail(f"wrong backend for wide producer top-{k}")

    if k == 2048:
        monkeypatch.setattr(
            sparse_mqa.musa_ops,
            "deepseek_v4_sparse_indexer_topk_decode",
            unexpected_backend,
        )
    else:
        monkeypatch.setattr(indexer_topk, "get_indexer_topk", unexpected_backend)
    rows = 9
    cpu_logits = torch.randn(
        (rows, width), generator=torch.Generator().manual_seed(393)
    ).bfloat16()
    ends = torch.tensor([width - i * 17 for i in range(rows)], dtype=torch.int32)
    output = torch.full((rows, k), -1, dtype=torch.int32, device="musa")
    sparse_mqa._topk(
        cpu_logits.to("musa"),
        ends.to("musa"),
        output,
        k,
        "deep_select",
        allow_wide=k == 2048,
    )
    for scores, indices, end in zip(cpu_logits, output.cpu().long(), ends.tolist()):
        assert ((indices >= 0) & (indices < end)).all()
        assert indices.unique().numel() == k
        # Ties at the BF16 cutoff can select different valid indices.
        torch.testing.assert_close(
            scores[indices].sort(descending=True).values,
            scores[:end].topk(k).values,
            rtol=0,
            atol=0,
        )


@pytest.mark.parametrize("dtype_name", ["bfloat16", "float32"])
@pytest.mark.parametrize("topk", [512, 2048])
@pytest.mark.parametrize("rows,width", [(1, 2048), (4, 8192), (33, 16384)])
def test_deep_select_matches_the_reference_set(
    musa, dtype_name, topk, rows, width
) -> None:
    torch, indexer_topk = musa
    dtype = getattr(torch, dtype_name)
    logits = _distinct_logits(torch, rows, width, dtype)
    ends = [(0, 1, topk - 1, topk, topk + 1, width)[row % 6] for row in range(rows)]
    ends[-1] = width
    device_ends = torch.tensor(ends, dtype=torch.int32, device="musa")
    output = torch.full((rows, topk), -7, dtype=torch.int32, device="musa")
    selector = indexer_topk.get_indexer_topk("deep_select")
    assert selector.resolve_backend(logits.to("musa"), topk, rows) == "deep_select"
    selector(logits.to("musa"), device_ends, 1, output, topk, width)
    assert _selected_sets(output, ends, topk) == _reference_sets(
        torch, logits, ends, topk
    )


def test_misaligned_logits_are_rejected_before_the_kernel(musa) -> None:
    from vllm_musa.kernels.sparse_mqa_dispatch import can_select_into

    torch, indexer_topk = musa
    selector = indexer_topk.get_indexer_topk("deep_select")
    # 2050 BF16 logits per row put the second row off the 32-byte boundary.
    logits = torch.zeros((2, 2050), dtype=torch.bfloat16, device="musa")
    output = torch.empty((2, 512), dtype=torch.int32, device="musa")
    assert not can_select_into(logits, output, 512)
    with pytest.raises(RuntimeError, match="violate DeepSelect's constraints"):
        selector.resolve_backend(logits, 512, 2)
    aligned = torch.zeros((3, 2048), dtype=torch.bfloat16, device="musa")
    assert can_select_into(aligned[:2], output, 512)
    assert not can_select_into(aligned[:2, ::2], output, 512)
    assert selector.resolve_backend(aligned, 512, 3) == "deep_select"
    with pytest.raises(RuntimeError, match="violate DeepSelect's constraints"):
        selector.resolve_backend(aligned.view(-1)[8:][: 2 * 2048].view(2, 2048), 512, 2)


def test_nan_rows_carry_an_out_of_range_first_index(musa) -> None:
    """The sparse MLA index conversion drops indices past the block table."""
    torch, indexer_topk = musa
    logits = _distinct_logits(torch, 3, 4096, torch.bfloat16)
    logits[1, 17] = float("nan")
    ends = torch.full((3,), 4096, dtype=torch.int32, device="musa")
    output = torch.full((3, 512), -7, dtype=torch.int32, device="musa")
    indexer_topk.get_indexer_topk("deep_select")(
        logits.to("musa"), ends, 1, output, 512, 4096
    )
    rows = output.cpu()
    assert rows[1, 0] == NAN_ROW_INDEX
    assert ((rows[[0, 2]] >= 0) & (rows[[0, 2]] < 4096)).all()


@pytest.mark.parametrize("topk", [512, 2048])
def test_decode_selector_matches_the_native_set(musa, topk) -> None:
    torch, _ = musa
    from vllm.model_executor.layers import sparse_attn_indexer as indexer

    rows, width = 9, 16384
    assert indexer._musa_indexer_logits_width(width - 5) == width
    logits = _distinct_logits(torch, rows, width, indexer._MUSA_INDEXER_LOGITS_DTYPE)
    ends = [width, 1, topk, topk + 1, 4097, 8191, 0, 12345, width]
    device_logits = logits.to("musa")
    device_ends = torch.tensor(ends, dtype=torch.int32, device="musa")
    native = torch.full((rows, topk), -7, dtype=torch.int32, device="musa")
    selected = torch.full((rows, topk), -7, dtype=torch.int32, device="musa")
    indexer._musa_select_indexer_topk(device_logits, device_ends, native, topk)
    indexer._musa_select_indexer_topk(
        device_logits, device_ends, selected, topk, "deep_select"
    )
    reference = _reference_sets(torch, logits, ends, topk)
    assert _selected_sets(native, ends, topk) == reference
    assert _selected_sets(selected, ends, topk) == reference


def test_rows_at_the_width_limit_keep_the_musa_selector(musa) -> None:
    torch, _ = musa
    from vllm.model_executor.layers import sparse_attn_indexer as indexer

    from vllm_musa.kernels.sparse_mqa_dispatch import DEEP_SELECT_WIDTH_LIMIT

    rows, width, topk = 12, DEEP_SELECT_WIDTH_LIMIT, 512
    generator = torch.Generator(device="musa").manual_seed(7)
    logits = torch.randn(rows, width, generator=generator, device="musa")
    logits = logits.to(indexer._MUSA_INDEXER_LOGITS_DTYPE)
    ends = torch.full((rows,), width, dtype=torch.int32, device="musa")
    native = torch.full((rows, topk), -7, dtype=torch.int32, device="musa")
    selected = torch.full((rows, topk), -7, dtype=torch.int32, device="musa")
    indexer._musa_select_indexer_topk(logits, ends, native, topk)
    indexer._musa_select_indexer_topk(logits, ends, selected, topk, "deep_select")
    assert torch.equal(native, selected)


def test_deep_select_replays_updated_lengths_in_a_graph(musa) -> None:
    torch, indexer_topk = musa
    rows, width, topk = 4, 8192, 512
    logits = _distinct_logits(torch, rows, width, torch.bfloat16)
    device_logits = logits.to("musa")
    ends = torch.full((rows,), width, dtype=torch.int32, device="musa")
    output = torch.full((rows, topk), -7, dtype=torch.int32, device="musa")
    selector = indexer_topk.get_indexer_topk("deep_select")
    selector(device_logits, ends, 1, output, topk, width)
    torch.musa.synchronize()
    graph = torch.musa.MUSAGraph()
    with torch.musa.graph(graph):
        selector(device_logits, ends, 1, output, topk, width)
    for updated in ([width, 3, topk + 1, 4000], [0, width, 513, 7777]):
        ends.copy_(torch.tensor(updated, dtype=torch.int32))
        output.fill_(-7)
        graph.replay()
        assert _selected_sets(output, updated, topk) == _reference_sets(
            torch, logits, updated, topk
        )


def _indexer_inputs(torch, rows: int, heads: int, block_size: int, table_width: int):
    """An FP8 indexer cache, queries, weights and the FP32 reference scores."""
    generator = torch.Generator().manual_seed(heads * 1000 + block_size)
    pages = rows * table_width
    keys = torch.randn((pages, block_size, 128), generator=generator).to(
        torch.float8_e4m3fn
    )
    scales = torch.rand((pages, block_size), generator=generator) + 0.25
    cache = torch.zeros((pages, block_size, 132), dtype=torch.uint8)
    for page in range(pages):
        raw = cache[page].view(-1)
        raw[: block_size * 128] = keys[page].view(torch.uint8).reshape(-1)
        raw[block_size * 128 :] = scales[page].view(torch.uint8).reshape(-1)
    query = torch.randn((rows, heads, 128), generator=generator).to(torch.float8_e4m3fn)
    weights = torch.rand((rows, heads), generator=generator)
    table = torch.randperm(pages, generator=generator).to(torch.int32)
    table = table.reshape(rows, table_width)
    scores = []
    for row in range(rows):
        cached = keys[table[row].long()].float().reshape(-1, 128)
        cached = cached * scales[table[row].long()].reshape(-1, 1)
        per_head = (query[row].float() @ cached.T).clamp_min(0)
        scores.append((per_head * weights[row, :, None]).sum(0))
    return query, cache, weights, table, torch.stack(scores)


def _assert_bf16_topk(torch, output, scores, lengths, topk: int) -> None:
    """Each row holds a top-k of its scores up to BF16 rounding at the cut."""
    for selected, row_scores, length in zip(output.cpu().tolist(), scores, lengths):
        count = min(length, topk)
        assert selected[count:] == [-1] * (topk - count)
        chosen = selected[:count]
        assert len(set(chosen)) == count and all(
            0 <= index < length for index in chosen
        )
        dropped = sorted(set(range(length)) - set(chosen))
        if dropped:
            weakest, strongest = row_scores[chosen].min(), row_scores[dropped].max()
            assert weakest >= strongest - 2**-7 * strongest.abs()


@pytest.mark.parametrize("topk_backend", ["auto", "deep_select"])
@pytest.mark.parametrize("heads,block_size", [(64, 64), (32, 64), (8, 16)])
def test_paged_decode_selects_a_bf16_topk(
    musa, topk_backend, heads, block_size
) -> None:
    torch, _ = musa
    from types import SimpleNamespace

    from vllm.model_executor.layers import sparse_attn_indexer as indexer

    rows, table_width, topk = 5, 6, 64
    width = block_size * table_width
    query, cache, weights, table, scores = _indexer_inputs(
        torch, rows, heads, block_size, table_width
    )
    lengths = [width, 1, topk, topk + 1, 0]
    metadata = SimpleNamespace(
        seq_lens=torch.tensor(lengths, dtype=torch.int32, device="musa"),
        block_table=table.to("musa"),
    )
    output = torch.full((rows, topk), -7, dtype=torch.int32, device="musa")
    assert indexer._musa_try_fill_decode_topk_from_paged_logits(
        query.to("musa"),
        cache.to("musa"),
        weights.to("musa"),
        metadata,
        output,
        topk,
        128,
        topk_backend,
    )
    _assert_bf16_topk(torch, output, scores, lengths, topk)


@pytest.mark.parametrize("topk_backend", ["auto", "deep_select"])
@pytest.mark.parametrize("heads,topk", [(64, 512), (32, 2048)])
def test_materialized_decode_selects_a_bf16_topk(
    musa, topk_backend, heads, topk
) -> None:
    torch, _ = musa
    from types import SimpleNamespace

    from mate import deep_gemm
    from vllm.model_executor.layers import sparse_attn_indexer as indexer

    rows, block_size, table_width = 4, 64, 80
    width = block_size * table_width
    query, cache, weights, table, scores = _indexer_inputs(
        torch, rows, heads, block_size, table_width
    )
    lengths = [width - 5, topk + 1, 3000, 1]
    seq_lens = torch.tensor(lengths, dtype=torch.int32, device="musa")
    metadata = SimpleNamespace(
        seq_lens=seq_lens,
        block_table=table.to("musa"),
        schedule_metadata=deep_gemm.get_paged_mqa_logits_metadata(
            seq_lens.reshape(-1, 1), block_size, deep_gemm.get_num_mps()
        ),
    )
    output = torch.full((rows, topk), -7, dtype=torch.int32, device="musa")
    # A model length off the 16-logit boundary still yields aligned logits rows.
    assert indexer._musa_try_fill_decode_topk_from_materialized_logits(
        query.to("musa"),
        cache.to("musa"),
        weights.to("musa"),
        metadata,
        output,
        topk,
        128,
        width - 5,
        topk_backend,
    )
    _assert_bf16_topk(torch, output, scores, lengths, topk)
