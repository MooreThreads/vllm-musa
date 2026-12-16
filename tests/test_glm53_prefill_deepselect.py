import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest

from vllm_musa.optimization_contract.policy import ExactIndexerMaterializationMode

NAN_ROW_INDEX = 0x3F3F3F3F


@pytest.fixture
def musa_torch():
    pytest.importorskip("torchada")
    torch = pytest.importorskip("torch")
    if not hasattr(torch, "musa") or not torch.musa.is_available():
        pytest.skip("requires MUSA")
    return torch


@pytest.mark.parametrize("decode_rows", [0, 2])
def test_prefill_and_mixed_forward_backend_to_correct_rows(decode_rows):
    import numpy as np

    root = Path(__file__).resolve().parents[1]
    source = root / "vllm_musa/kernels/sparse_attn_indexer.py"
    node = next(
        item
        for item in ast.parse(source.read_text()).body
        if getattr(item, "name", None) == "_musa_fill_exact_sparse_indexer_indices"
    )
    rows = np.arange(decode_rows + 3)[:, None]
    chunk = SimpleNamespace(token_start=decode_rows, token_end=len(rows))
    metadata = SimpleNamespace(
        num_prefills=1,
        prefill=SimpleNamespace(chunks=[chunk], shardq_gather_indices=None),
        num_decodes=decode_rows,
        num_decode_tokens=decode_rows,
        decode=object(),
    )
    prefill, decode = Mock(return_value=True), Mock(return_value=True)
    namespace = dict(
        torch=SimpleNamespace(Tensor=np.ndarray),
        LayerNameType=str,
        ExactIndexerMaterializationMode=ExactIndexerMaterializationMode,
        DeepseekV32IndexerMetadata=SimpleNamespace,
        PrefillRowShard=SimpleNamespace(from_metadata=lambda *_: None),
        get_forward_context=lambda: SimpleNamespace(attn_metadata={"layer": metadata}),
        _resolve_layer_name=str,
        _musa_try_fill_all_sparse_indexer_indices=lambda *_: False,
        _musa_sparse_indexer_is_current_stream_capturing=lambda: False,
        _musa_try_fill_prefill_topk_from_indexer_cache_native=prefill,
        _musa_try_fill_decode_topk_from_indexer_cache_native=decode,
    )
    exec(compile(ast.Module([node], []), str(source), "exec"), namespace)
    namespace[node.name](
        rows,
        "layer",
        None,
        rows,
        rows,
        1,
        128,
        64,
        rows.copy(),
        False,
        ExactIndexerMaterializationMode.STANDARD,
        topk_backend="deep_select",
    )
    prefill.assert_called_once()
    assert prefill.call_args.args[-1] is ExactIndexerMaterializationMode.STANDARD
    assert prefill.call_args.kwargs == {"topk_backend": "deep_select"}
    np.testing.assert_array_equal(prefill.call_args.args[0], rows[decode_rows:])
    if decode_rows:
        decode.assert_called_once()
        assert decode.call_args.args[-1] is ExactIndexerMaterializationMode.STANDARD
        assert decode.call_args.kwargs == prefill.call_args.kwargs
        np.testing.assert_array_equal(decode.call_args.args[0], rows[:decode_rows])
    else:
        decode.assert_not_called()


@pytest.mark.parametrize(
    ("mode", "backend", "start", "leaf"),
    [
        (ExactIndexerMaterializationMode.STANDARD, "auto", 0, "radix"),
        (ExactIndexerMaterializationMode.STANDARD, "deep_select", 0, "deep_select"),
        (ExactIndexerMaterializationMode.DEEPSEEK_V4, "auto", 0, "radix"),
        (ExactIndexerMaterializationMode.DEEPSEEK_V4, "deep_select", 0, "radix"),
        (ExactIndexerMaterializationMode.DEEPSEEK_V4, "deep_select", 1, "window"),
    ],
)
def test_prefill_routes_current_tile(mode, backend, start, leaf):
    import numpy as np

    from vllm_musa.kernels.sparse_mqa_dispatch import use_deep_select

    root = Path(__file__).resolve().parents[1]
    source = root / "vllm_musa/kernels/sparse_attn_indexer.py"
    helpers = {
        "_musa_fill_chunk_from_logits",
        "_musa_select_indexer_topk",
        "_musa_select_indexer_topk_windows",
        "_musa_indexer_windows_start_at_zero",
    }
    nodes = [
        item
        for item in ast.walk(ast.parse(source.read_text()))
        if isinstance(item, ast.FunctionDef) and item.name in helpers
    ]
    ops = Mock()
    ends = np.array([2, 5, 8], dtype=np.int32)
    output = np.full((3, 2), -1, dtype=np.int32)
    namespace = dict(
        torch=SimpleNamespace(Tensor=np.ndarray, int32=np.int32),
        mode=mode,
        ExactIndexerMaterializationMode=ExactIndexerMaterializationMode,
        total_seq_lens=8,
        topk=2,
        topk_backend=backend,
        work_starts=np.full_like(ends, start),
        work_ends=ends,
        work_context_lens=ends[:, None],
        work_output=output,
        use_deep_select=use_deep_select,
        can_select_into=lambda *_: True,
        get_indexer_topk=lambda _: ops.deep_select,
        _musa_custom_ops=ops,
        _musa_sparse_indexer_is_current_stream_capturing=lambda: False,
    )
    exec(compile(ast.Module(nodes, []), str(source), "exec"), namespace)
    namespace["windows_start_at_zero"] = namespace[
        "_musa_indexer_windows_start_at_zero"
    ](namespace["work_starts"], 2)
    assert namespace["_musa_fill_chunk_from_logits"](np.zeros((2, 8)), 1, 3)
    (call,) = ops.method_calls
    name, args, _ = call
    if leaf == "deep_select":
        assert name == "deep_select"
        _, lengths, _, result, topk, _ = args
    elif leaf == "radix":
        assert name == "deepseek_v4_sparse_indexer_topk_decode"
        _, lengths, result, topk = args
    else:
        assert name == "sparse_indexer_topk"
        _, starts, lengths, result, topk = args
        np.testing.assert_array_equal(starts, [start, start])
    assert topk == 2
    np.testing.assert_array_equal(lengths, ends[1:])
    result[:] = 7
    np.testing.assert_array_equal(output, [[-1, -1], [7, 7], [7, 7]])


@pytest.mark.parametrize("block_size", [32, 128, 256])
def test_materialized_prefill_and_decode_reject_non_block64_cache(block_size):
    import numpy as np

    source = Path(__file__).resolve().parents[1] / (
        "vllm_musa/kernels/sparse_attn_indexer.py"
    )
    helpers = {
        "_musa_try_fill_prefill_topk_from_materialized_logits",
        "_musa_try_fill_decode_topk_from_materialized_logits",
    }
    nodes = [
        node
        for node in ast.parse(source.read_text()).body
        if getattr(node, "name", None) in helpers
    ]
    namespace = dict(
        torch=SimpleNamespace(
            Tensor=np.ndarray,
            int32=np.int32,
            bfloat16=np.float16,
        ),
        ExactIndexerMaterializationMode=ExactIndexerMaterializationMode,
        _musa_indexer_logits_width=lambda w: w,
    )
    exec(compile(ast.Module(nodes, []), str(source), "exec"), namespace)
    offsets = MagicMock()
    offsets.numel.return_value = 2
    chunk = SimpleNamespace(
        num_reqs=1,
        total_seq_lens=128,
        cu_seqlen_ks=offsets,
        cu_seqlen_ke=offsets,
    )
    q = np.empty((2, 32, 128), dtype=np.int8)
    kv = np.empty((4, block_size, 132), dtype=np.uint8)
    w = np.empty((2, 32), dtype=np.float32)
    out = np.empty((2, 64), dtype=np.int32)
    decode_meta = SimpleNamespace(
        schedule_metadata=object(),
        seq_lens=np.array([[10], [20]], dtype=np.int32),
        block_table=np.zeros((2, 4), dtype=np.int32),
    )
    assert not namespace["_musa_try_fill_prefill_topk_from_materialized_logits"](
        q, kv, w, chunk, out, 64, ExactIndexerMaterializationMode.STANDARD
    )
    assert not namespace["_musa_try_fill_decode_topk_from_materialized_logits"](
        q,
        kv,
        w,
        decode_meta,
        out,
        64,
        256,
        ExactIndexerMaterializationMode.STANDARD,
    )


def test_block128_prefill_fp8_mqa_topk_matches_torch(musa_torch):
    from vllm_musa.kernels import sparse_attn_indexer as indexer

    torch = musa_torch
    block_size, head_dim, heads, topk = 128, 128, 32, 8
    # Physical pages store all K bytes followed by all FP32 scales.
    pos = torch.arange(2 * block_size)
    gain = (1 << (pos // 64)).float()
    keys = torch.zeros(2 * block_size, head_dim)
    keys[:, 0] = gain
    # The dequantized scores are a permutation of 1..256, all exact in BF16.
    scales = ((67 * pos) % 256 + 1) / gain
    pages = torch.cat(
        (
            keys.to(torch.float8_e4m3fn).view(torch.uint8).reshape(2, -1),
            scales.view(torch.uint8).reshape(2, -1),
        ),
        dim=1,
    )
    cache = pages.reshape(2, block_size, head_dim + 4).to("musa")
    block_table = torch.tensor([[1, 0]], dtype=torch.int32, device="musa")
    starts = block_table.new_tensor([0, 60, 125])
    ends = block_table.new_tensor([120, 230, 130])
    cu_lens = block_table.new_tensor([0, 230])
    chunk = SimpleNamespace(
        block_table=block_table,
        cu_seq_lens=cu_lens,
        cu_seqlen_ks=starts,
        cu_seqlen_ke=ends,
    )
    rows = starts.numel()
    q = torch.ones(rows, heads, head_dim, dtype=torch.float8_e4m3fn, device="cpu").to(
        "musa"
    )
    weights = torch.full((rows, heads), 1 / heads, dtype=torch.float32, device="musa")
    actual = starts.new_full((rows, topk), -2)
    expected = starts.new_full((rows, topk), -1)

    assert indexer._musa_try_fill_prefill_topk_from_fp8_mqa_logits(
        q, cache, weights, chunk, actual, topk, head_dim
    )
    k = indexer._musa_gather_indexer_fp8_cache(cache, block_table, cu_lens, head_dim)
    indexer._musa_fill_topk_rows_from_indexer_logits(
        q.float(), k, weights, starts, ends, expected, topk
    )
    # The top-k contract is a set of window-local indices with -1 padding.
    assert torch.equal(
        actual.cpu().sort(dim=1).values, expected.cpu().sort(dim=1).values
    )


def test_contiguous_prefill_keeps_causal_bounds_across_tiles(musa_torch, monkeypatch):
    from vllm_musa.kernels import sparse_attn_indexer as indexer

    monkeypatch.setattr(indexer, "get_tp_group", lambda: SimpleNamespace(world_size=1))
    monkeypatch.setattr(
        indexer, "get_forward_context", lambda: SimpleNamespace(attn_metadata={})
    )
    torch = musa_torch
    rows, heads, width, topk = 513, 32, 128, 8
    pages = torch.zeros(3, 64, width, dtype=torch.float32)
    pages[:, :, 0] = 1
    scales = (1 + torch.arange(192) * 67 % 192).float().reshape(3, 64)
    keys = pages.to(torch.float8_e4m3fn).view(torch.uint8).reshape(3, -1)
    cache = torch.cat((keys, scales.view(torch.uint8)), dim=1)
    cache = cache.reshape(3, 64, width + 4).to("musa")
    table = torch.tensor([[2, 0, 1]], dtype=torch.int32, device="musa")
    ends = 32 + torch.arange(rows, dtype=torch.int32) % 140
    chunk = SimpleNamespace(
        num_reqs=1,
        total_seq_lens=171,
        block_table=table,
        cu_seq_lens=table.new_tensor([0, 171]),
        cu_seqlen_ks=table.new_zeros(rows),
        cu_seqlen_ke=ends.to("musa"),
        contiguous_tile_rows=512,
    )
    query = torch.ones(rows, heads, width).to(torch.float8_e4m3fn).to("musa")
    weights = torch.full((rows, heads), 1 / heads, device="musa")
    actual = table.new_full((rows, topk), -1)
    assert indexer._musa_try_fill_prefill_topk_from_materialized_logits(
        query,
        cache,
        weights,
        chunk,
        actual,
        topk,
        ExactIndexerMaterializationMode.STANDARD,
    )
    values = scales[[2, 0, 1]].flatten()[:171].expand(rows, -1)
    masked = values.masked_fill(torch.arange(171) >= ends[:, None], -torch.inf)
    expected = masked.topk(topk).indices
    assert torch.equal(actual.cpu().sort().values, expected.sort().values)


def test_decode_only_short_prefill_falls_back_to_native():
    import numpy as np

    source = Path(__file__).resolve().parents[1] / (
        "vllm_musa/kernels/sparse_attn_indexer.py"
    )
    helpers = {
        "_musa_try_fill_prefill_topk_from_indexer_cache_native",
        "_musa_try_fill_prefill_topk_from_materialized_logits",
    }
    nodes = [
        node
        for node in ast.parse(source.read_text()).body
        if getattr(node, "name", None) in helpers
    ]
    native = Mock()
    namespace = dict(
        torch=SimpleNamespace(
            Tensor=np.ndarray, float8_e4m3fn=np.int8, uint8=np.uint8, float32=np.float32
        ),
        ExactIndexerMaterializationMode=ExactIndexerMaterializationMode,
        _musa_sparse_indexer_glm52_fused_enabled=lambda: False,
        _musa_sparse_indexer_native_decode_enabled=lambda: True,
        _musa_custom_ops=SimpleNamespace(deepseek_v4_indexer_topk_prefill=native),
    )
    exec(compile(ast.Module(nodes, []), str(source), "exec"), namespace)
    offsets = MagicMock()
    offsets.numel.return_value = 1
    chunk = SimpleNamespace(
        total_seq_lens=4096,
        cu_seqlen_ks=offsets,
        cu_seqlen_ke=offsets,
        block_table=None,
        cu_seq_lens=None,
        token_to_seq=None,
    )
    route = namespace["_musa_try_fill_prefill_topk_from_indexer_cache_native"]
    args = (
        np.empty((1, 64, 128), dtype=np.int8),
        np.empty((1, 64, 132), dtype=np.uint8),
        np.empty((1, 64), dtype=np.float32),
        chunk,
        np.empty((1, 512), dtype=np.int32),
        512,
        128,
        ExactIndexerMaterializationMode.DECODE_ONLY,
    )
    assert route(*args)
    native.assert_called_once()
    chunk.total_seq_lens = 4097
    assert not route(*args)
    native.assert_called_once()


@pytest.mark.parametrize("seq_len", [1024, 4096, 8192])
@pytest.mark.parametrize("backend", ["auto", "deep_select"])
def test_deepseek_v4_prefill_unifies_on_materialized_path(seq_len, backend):
    import numpy as np

    source = Path(__file__).resolve().parents[1] / (
        "vllm_musa/kernels/sparse_attn_indexer.py"
    )
    node = next(
        item
        for item in ast.parse(source.read_text()).body
        if getattr(item, "name", None)
        == "_musa_try_fill_prefill_topk_from_indexer_cache_native"
    )
    materialized, native = Mock(return_value=True), Mock()
    namespace = dict(
        torch=SimpleNamespace(
            Tensor=np.ndarray, float8_e4m3fn=np.int8, uint8=np.uint8, float32=np.float32
        ),
        ExactIndexerMaterializationMode=ExactIndexerMaterializationMode,
        _musa_try_fill_prefill_topk_from_materialized_logits=materialized,
        _musa_sparse_indexer_glm52_fused_enabled=lambda: False,
        _musa_sparse_indexer_native_decode_enabled=lambda: True,
        _musa_custom_ops=SimpleNamespace(deepseek_v4_indexer_topk_prefill=native),
    )
    exec(compile(ast.Module([node], []), str(source), "exec"), namespace)
    offsets = MagicMock()
    offsets.numel.return_value = 1
    chunk = SimpleNamespace(
        total_seq_lens=seq_len,
        cu_seqlen_ks=offsets,
        cu_seqlen_ke=offsets,
        block_table=None,
        cu_seq_lens=None,
        token_to_seq=None,
    )
    route = namespace[node.name]
    assert route(
        np.empty((1, 64, 128), dtype=np.int8),
        np.empty((1, 64, 132), dtype=np.uint8),
        np.empty((1, 64), dtype=np.float32),
        chunk,
        np.empty((1, 512), dtype=np.int32),
        512,
        128,
        ExactIndexerMaterializationMode.DEEPSEEK_V4,
        topk_backend=backend,
    )
    materialized.assert_called_once()
    native.assert_not_called()


@pytest.mark.parametrize(
    ("backend", "output_offset", "split_request", "route", "width"),
    [
        ("auto", 0, False, "window", 12285),
        ("deep_select", 1, False, "native_prefix", 12285),
        ("deep_select", 0, False, "deep_select", 12285),
        ("deep_select", 0, True, "deep_select", 12285),
        ("deep_select", 0, False, "deep_select", 131072),
    ],
)
def test_glm_materialized_prefill_selector(
    monkeypatch, musa_torch, backend, output_offset, split_request, route, width
):
    from mate import deep_gemm
    from vllm.v1.attention.backends.mla.indexer import (
        DeepseekV32IndexerPrefillChunkMetadata,
    )

    from vllm_musa.kernels import sparse_attn_indexer as indexer

    torch = musa_torch
    if torch.musa.get_device_capability() != (3, 1):
        pytest.skip("requires an S5000")

    topk = 2048
    ends = torch.tensor(
        [0, 17, 2047, 2048, 2049, width, width], dtype=torch.int32, device="musa"
    )
    rows = ends.numel()
    stride = (width + 15) // 16 * 16
    scores = (
        -torch.arange(1, stride + 1, dtype=torch.float32).bfloat16().repeat(rows, 1)
    )
    shuffled = torch.randperm(width, generator=torch.Generator().manual_seed(42))
    scores[-2, :width] = shuffled.bfloat16()
    scores[-2, width - 1] = 2 * width
    scores[-1, 0] = float("nan")
    logits = scores.to("musa")[:, :width]
    starts = torch.zeros_like(ends)
    chunk = SimpleNamespace(
        num_reqs=1,
        total_seq_lens=width,
        contiguous_tile_rows=0,
        cu_seqlen_ks=starts,
        cu_seqlen_ke=ends,
        block_table=ends.new_zeros((1, (width + 63) // 64)),
    )
    if split_request:
        first = ends.new_tensor([11])
        packed = DeepseekV32IndexerPrefillChunkMetadata(
            block_table=chunk.block_table.repeat(2, 1),
            cu_seqlen_ks=torch.cat((torch.zeros_like(first), starts + first)),
            cu_seqlen_ke=torch.cat((first, ends + first)),
            cu_seq_lens=ends.new_tensor([0, 11, 11 + width]),
            token_to_seq=torch.cat((ends.new_zeros(11), ends.new_ones(width))),
            total_seq_lens=11 + width,
            max_seqlen_k=max(11, width),
            token_start=1,
            token_end=2 + rows,
            num_reqs=2,
        )
        _, chunk = indexer._musa_split_prefill_chunk_per_request(packed)
        assert torch.equal(chunk.cu_seqlen_ks, starts)
        assert torch.equal(chunk.cu_seqlen_ke, ends)
    storage = ends.new_full((rows + 2, topk + 8), -55)
    output = storage[1:-1, output_offset : output_offset + topk]
    monkeypatch.setattr(indexer, "get_tp_group", lambda: SimpleNamespace(world_size=1))
    monkeypatch.setattr(
        indexer, "get_forward_context", lambda: SimpleNamespace(attn_metadata={})
    )
    monkeypatch.setattr(deep_gemm, "get_paged_mqa_logits_metadata", lambda *args: None)
    monkeypatch.setattr(
        deep_gemm, "fp8_paged_mqa_logits", lambda *args, **kwargs: logits
    )
    dispatch = Mock(wraps=indexer.get_indexer_topk)
    window = Mock(wraps=indexer._musa_custom_ops.sparse_indexer_topk)
    prefix = Mock(wraps=indexer._musa_custom_ops.sparse_indexer_topk_decode)
    monkeypatch.setattr(indexer, "get_indexer_topk", dispatch)
    monkeypatch.setattr(indexer._musa_custom_ops, "sparse_indexer_topk", window)
    monkeypatch.setattr(indexer._musa_custom_ops, "sparse_indexer_topk_decode", prefix)

    assert indexer._musa_try_fill_prefill_topk_from_indexer_cache_native(
        torch.empty((rows, 32, 128), dtype=torch.float8_e4m3fn, device="musa"),
        torch.empty((1, 64, 132), dtype=torch.uint8, device="musa"),
        torch.empty((rows, 32), device="musa"),
        chunk,
        output,
        topk,
        128,
        ExactIndexerMaterializationMode.STANDARD,
        topk_backend=backend,
    )
    assert (storage[[0, -1]] == -55).all() and (
        storage[1:-1, output_offset + topk :] == -55
    ).all()
    if output_offset:
        assert (storage[1:-1, :output_offset] == -55).all()
    assert torch.equal(
        logits.cpu().view(torch.int16), scores[:, :width].view(torch.int16)
    )
    assert (dispatch.call_count, window.call_count, prefix.call_count) == (
        int(route == "deep_select"),
        int(route == "window"),
        int(route == "native_prefix"),
    )
    if route == "deep_select":
        dispatch.assert_called_once_with(backend)
        assert output[-1, 0].item() == NAN_ROW_INDEX
    reference = scores[:, :width].float()
    for row, end in enumerate(ends[:-1].tolist()):
        begin = starts[row].item()
        count = min(end - begin, topk)
        ids = output[row].cpu().long()
        valid = ids[:count]
        assert (ids[count:] == -1).all() and valid.unique().numel() == count
        assert ((valid >= 0) & (valid < end - begin)).all()
        assert torch.equal(
            reference[row, valid + begin].sort(descending=True).values,
            reference[row, begin:end].topk(count).values,
        )


@pytest.mark.parametrize("output_offset", [0, 1])
def test_window_returns_relative_indices(musa_torch, output_offset):
    from vllm_musa.kernels import sparse_attn_indexer as indexer

    torch = musa_torch
    scores = torch.tensor([[99, 88, 2, 8, 3, 77]], device="musa", dtype=torch.float32)
    starts = torch.tensor([2], device="musa", dtype=torch.int32)
    storage = starts.new_full((1, 8), -55)
    output = storage[:, output_offset : output_offset + 2]
    indexer._musa_select_indexer_topk_windows(
        scores, starts, starts + 3, output, 2, False
    )
    assert sorted(output[0].tolist()) == [1, 2]
    assert (storage[:, :output_offset] == -55).all()
    assert (storage[:, output_offset + 2 :] == -55).all()
