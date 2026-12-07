"""DeepSeek-V4 decode indexer top-k: dedicated radix op, GLM-5.2 on the shared op."""

from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ATTENTION = ROOT / "csrc/musa/attention"
DSV4_TOPK = "csrc/musa/attention/deepseek_v4_sparse_indexer_topk.mu"
BINDINGS = ROOT / "csrc/musa/torch_bindings.cpp"
SERIES_PATCH = (
    ROOT
    / "vllm_musa/patches/series"
    / "01-components/vllm/model_executor/layers/sparse_attn_indexer.py.patch"
)


def test_radix_topk_lives_in_its_own_dsv4_kernel_file() -> None:
    for shared in ("glm52_indexer_topk.mu", "deepseek_v4_indexer_topk.mu"):
        source = (ATTENTION / shared).read_text()
        assert "sparse_indexer_topk_radix_kernel" not in source
        assert "radix_topk_supported" not in source
    dsv4 = (ROOT / DSV4_TOPK).read_text()
    assert "sparse_indexer_topk_radix_kernel" in dsv4
    assert "void deepseek_v4_sparse_indexer_topk_decode(" in dsv4
    assert f'"{DSV4_TOPK}"' in (ROOT / "setup.py").read_text()
    assert (
        '"deepseek_v4_sparse_indexer_topk_decode(Tensor logits' in BINDINGS.read_text()
    )
    assert "bool deepseek_v4_sparse_indexer_topk_remap_decode(" in dsv4
    assert (
        '"deepseek_v4_sparse_indexer_topk_remap_decode(Tensor logits'
        in BINDINGS.read_text()
    )


def test_series_routes_small_topk_to_the_staged_radix_op() -> None:
    text = SERIES_PATCH.read_text()
    added_block = "\n".join(
        line[1:]
        for line in text.splitlines()
        if line.startswith("+") and not line.startswith("+++")
    )
    select = added_block[added_block.index("def _musa_select_indexer_topk(") :]
    select = select[: select.index("\ndef ", 1)]
    assert "if topk <= 512:" in select
    assert "_musa_custom_ops.deepseek_v4_sparse_indexer_topk_decode(" in select
    radix_ret = select.index(
        "return",
        select.index("_musa_custom_ops.deepseek_v4_sparse_indexer_topk_decode("),
    )
    fallback_pos = select.index("_musa_custom_ops.sparse_indexer_topk_decode(")
    assert radix_ret < fallback_pos


def test_radix_topk_short_rows_preserve_token_order() -> None:
    source = (ROOT / DSV4_TOPK).read_text()
    short_row = source.split("if (row_len <= topk) {", 1)[1].split("\n  }", 1)[0]
    assert "fill_all_indices(" in short_row
    assert "return;" in short_row
    fill = source.split("void fill_all_indices(", 1)[1].split("\n}", 1)[0]
    assert "rank < row_len ? rank : -1" in fill


def _scores(torch, kind: str, rows: int, width: int, gen):
    if kind == "normal":
        return torch.randn(rows, width, generator=gen, device="musa")
    if kind == "relu_sum":
        x = torch.relu(torch.randn(rows, width, 16, generator=gen, device="musa"))
        w = torch.rand(16, generator=gen, device="musa")
        return (x * w).sum(-1)
    if kind == "ties":
        return (
            torch.round(torch.randn(rows, width, generator=gen, device="musa") * 4) / 4
        )
    if kind == "constant":
        return torch.full((rows, width), 3.0, device="musa")
    if kind == "narrow":  # one fp16 bin holds the whole row: stage overflow
        return 5.0 + torch.rand(rows, width, generator=gen, device="musa") * 0.5
    scores = torch.randn(rows, width, generator=gen, device="musa")
    scores[:, ::7] = 0.0
    scores[:, 3::7] = -0.0
    return scores


def _selected_sets(out, seq_lens, topk: int) -> list[list[int]]:
    sets = []
    for row in range(out.shape[0]):
        n = min(int(seq_lens[row]), topk)
        values = out[row, :topk].cpu().tolist()
        assert all(v == -1 for v in values[n:]), "padding must be -1"
        if int(seq_lens[row]) <= topk:
            assert values[:n] == list(range(n)), "short rows must stay in token order"
        sets.append(sorted(values[:n]))
    return sets


def _reference_sets(torch, scores, seq_lens, topk: int) -> list[list[int]]:
    sets = []
    for row in range(scores.shape[0]):
        n = int(seq_lens[row])
        if n <= topk:
            sets.append(list(range(n)))
            continue
        order = torch.sort(-scores[row, :n].float().cpu(), stable=True).indices[:topk]
        sets.append(sorted(order.tolist()))
    return sets


def _musa_torch():
    torch = pytest.importorskip("torch")
    if not (hasattr(torch, "musa") and torch.musa.is_available()):
        pytest.skip("MUSA-only test")
    return torch


@pytest.mark.parametrize("logits_dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize("index_dtype", ["int32", "int64"])
@pytest.mark.parametrize("topk", [512, 2048])
@pytest.mark.parametrize(
    "kind", ["normal", "relu_sum", "ties", "constant", "narrow", "neg_zero"]
)
def test_dsv4_topk_matches_the_shared_kernel(
    kind: str, index_dtype: str, topk: int, logits_dtype: str
) -> None:
    torch = _musa_torch()
    from vllm_musa import _custom_ops as musa_ops

    dtype = getattr(torch, index_dtype)
    gen = torch.Generator(device="musa").manual_seed(0)
    for rows, width, lens in (
        (25, 8192, lambda r: 8000 - r % 5),
        (5, 32768, lambda r: 32000 - r),
        (
            7,
            8192,
            lambda row: (0, 1, topk - 1, topk, topk + 1, 4097, 8192)[row],
        ),
    ):
        # BF16 rounding makes exact ties at the threshold the common case.
        scores = _scores(torch, kind, rows, width, gen).to(getattr(torch, logits_dtype))
        seq_lens = torch.tensor(
            [lens(r) for r in range(rows)], dtype=torch.int32, device="musa"
        )
        shared = torch.full((rows, topk), -7, dtype=dtype, device="musa")
        dsv4 = torch.full((rows, topk), -7, dtype=dtype, device="musa")
        musa_ops.sparse_indexer_topk_decode(scores, seq_lens, shared, topk)
        musa_ops.deepseek_v4_sparse_indexer_topk_decode(scores, seq_lens, dsv4, topk)

        assert _selected_sets(dsv4, seq_lens, topk) == _reference_sets(
            torch, scores, seq_lens, topk
        )
        if kind in ("normal", "relu_sum", "constant", "narrow"):
            # Without signed zeros the output matches the shared kernel bit for bit.
            assert torch.equal(dsv4, shared)


@pytest.mark.parametrize("logits_dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize("topk", [512, 2048])
@pytest.mark.parametrize("kind", ["normal", "relu_sum", "constant", "narrow"])
def test_windowed_topk_keeps_the_lowest_tied_positions(
    kind: str, topk: int, logits_dtype: str
) -> None:
    torch = _musa_torch()
    from vllm_musa import _custom_ops as musa_ops

    gen = torch.Generator(device="musa").manual_seed(1)
    rows, width = 9, 16384
    scores = _scores(torch, kind, rows, width, gen).to(getattr(torch, logits_dtype))
    starts = [0, 1, 37, 4096, 0, 8000, 100, 0, 5]
    ends = [width, width - 3, 37 + topk, 4096 + topk + 1, 0, 16000, 9000, topk, 16001]
    row_starts = torch.tensor(starts, dtype=torch.int32, device="musa")
    row_ends = torch.tensor(ends, dtype=torch.int32, device="musa")
    out = torch.full((rows, topk), -7, dtype=torch.int32, device="musa")
    musa_ops.sparse_indexer_topk(scores, row_starts, row_ends, out, topk)

    for row, (start, end) in enumerate(zip(starts, ends)):
        length = end - start
        values = out[row].cpu().tolist()
        if length <= topk:
            assert values == list(range(length)) + [-1] * (topk - length)
            continue
        window = scores[row, start:end].float().cpu()
        expected = torch.sort(-window, stable=True).indices[:topk]
        assert sorted(values) == sorted(expected.tolist())


@pytest.mark.parametrize(
    ("block_size", "topk", "index_dtype"), [(8, 512, "int32"), (16, 2048, "int64")]
)
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_fused_remap_preserves_selected_order_and_padding(
    block_size, topk, index_dtype, dtype
):
    torch = pytest.importorskip("torch")
    if not (hasattr(torch, "musa") and torch.musa.is_available()):
        pytest.skip("MUSA-only test")
    from vllm_musa import _custom_ops as musa_ops

    rows, width = 5, 16384
    cols = torch.arange(width, device="musa", dtype=torch.int32)
    logits = (cols % 17).to(getattr(torch, dtype)).repeat(rows, 1)
    # A full row of tied winners overflows the radix candidate stage.
    logits[-1] = 1
    logits[:, ::3] = -float("inf")
    lens = torch.tensor(
        [0, 15, topk + 9, width, width], dtype=torch.int32, device="musa"
    )
    blocks = torch.arange(width // block_size, dtype=torch.int32, device="musa")
    blocks = blocks.flip([0]).repeat(rows, 1)
    blocks[:, ::5] = -1
    plain = torch.empty((rows, topk), dtype=getattr(torch, index_dtype), device="musa")
    fused = torch.empty_like(plain)
    musa_ops.deepseek_v4_sparse_indexer_topk_decode(logits, lens, plain, topk)
    if not musa_ops.deepseek_v4_sparse_indexer_topk_remap_decode(
        logits, lens, blocks, block_size, fused, topk
    ):
        pytest.skip("32-lane radix top-k required")
    for scores, indices, block_ids, actual in zip(
        logits.cpu(), plain.cpu(), blocks.cpu(), fused.cpu()
    ):
        expected = []
        for col in indices.tolist():
            if col >= 0 and scores[col] != -float("inf"):
                block = block_ids[col // block_size].item()
                if block >= 0:
                    expected.append(block * block_size + col % block_size)
        assert actual.tolist() == expected + [-1] * (topk - len(expected))
