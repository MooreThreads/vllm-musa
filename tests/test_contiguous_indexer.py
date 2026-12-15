import pytest

from vllm_musa.kernels.sparse_mqa_dispatch import contiguous_tile_rows


@pytest.mark.parametrize("rows,expected", [(0, 0), (511, 0), (512, 512), (1301, 512)])
def test_tile_size(rows, expected):
    assert contiguous_tile_rows(rows, 131071, 1024**3) == expected


@pytest.mark.parametrize("budget", [-(1024**2), 0])
def test_nonpositive_budget_keeps_paged_scoring(budget):
    assert contiguous_tile_rows(1200, 131072, budget) == 0


@pytest.mark.parametrize("keys", [4096, 4097, 131071, 131073])
def test_budget_includes_partial_pages_and_logits_padding(keys):
    row_bytes = ((keys + 63) // 64 * 64 + 128) * 2
    assert contiguous_tile_rows(1024, keys, row_bytes * 4 - 1) == 0
    assert contiguous_tile_rows(1024, keys, row_bytes * 8 - 1) == 4
