import pytest

from vllm_musa.kernels.sparse_mqa_dispatch import contiguous_tile_rows


@pytest.mark.parametrize(
    "rows,keys,adaptive,expected",
    [
        (0, 131072, True, 0),
        (127, 131072, True, 0),
        (128, 4096, True, 0),
        (128, 32768, False, 0),
        (128, 32768, True, 128),
        (512, 4097, False, 512),
        (1301, 131071, False, 512),
        (1301, 131071, True, 1301),
        (2600, 131072, True, 2048),
    ],
)
def test_tile_size(rows, keys, adaptive, expected):
    assert contiguous_tile_rows(rows, keys, 1024**3, adaptive) == expected


@pytest.mark.parametrize("budget", [-(1024**2), 0])
def test_nonpositive_budget_keeps_paged_scoring(budget):
    assert contiguous_tile_rows(1200, 131072, budget, True) == 0


@pytest.mark.parametrize("keys", [4096, 4097, 131071, 131073])
def test_budget_includes_partial_pages_and_logits_padding(keys):
    row_bytes = ((keys + 63) // 64 * 64 + 128) * 2
    assert contiguous_tile_rows(1024, keys, row_bytes * 4 - 1, True) == 0
    assert contiguous_tile_rows(1024, keys, row_bytes * 8 - 1, True) == 4
