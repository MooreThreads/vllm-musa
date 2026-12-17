# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-MUSA project
"""IndexCache layer selection for the MUSA DeepSeek-V4 attention path.

``_resolve_skip_topk`` and ``_validate_index_cache_ubatching`` are pure Python:
they decide whether a C4A layer reuses the preceding full C4A layer's top-k
buffer, and fall back to the full indexer under DBO/ubatching. Only the forward
skip needs hardware, so this module runs on CPU against the applied
``third_party/vllm`` tree that the patch series produces.

These cases are written for the MUSA series and live in the vLLM-MUSA
repository; run them with ``tools/run_applied_tests.py`` and
``PYTHONPATH=third_party/vllm`` after replaying the series.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import vllm.models.deepseek_v4.attention as attention_module
from vllm.models.deepseek_v4.attention import (
    _resolve_skip_topk,
    _validate_index_cache_ubatching,
)

# DeepSeek-V4-Flash runs C4A (compress ratio 4) on every second layer, with
# C128A (ratio 128) layers in between and trailing SWA-only slots. The ids
# below mirror that layout: C4A on 0/2/4, C128A on 1/3/5.
COMPRESS_RATIOS = [4, 128, 4, 128, 4, 128]
C4A_LAYERS = [0, 2, 4]


def build_config(**overrides):
    values = {
        "use_index_cache": True,
        "compress_ratios": list(COMPRESS_RATIOS),
        "num_hidden_layers": len(COMPRESS_RATIOS),
        "index_topk_freq": 1,
        "index_topk_pattern": None,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def resolve(config, layer_id, start=0, end=None):
    return _resolve_skip_topk(config, layer_id, start, end)


def test_index_cache_off_never_skips():
    config = build_config(use_index_cache=False, index_topk_freq=3)
    assert [resolve(config, layer) for layer in C4A_LAYERS] == [False] * 3


def test_missing_compress_ratios_never_skips():
    config = build_config(compress_ratios=None, index_topk_freq=3)
    assert [resolve(config, layer) for layer in C4A_LAYERS] == [False] * 3


def test_default_frequency_is_a_noop():
    config = build_config()
    assert [resolve(config, layer) for layer in range(len(COMPRESS_RATIOS))] == [
        False
    ] * len(COMPRESS_RATIOS)


def test_frequency_skips_every_other_c4a_layer():
    config = build_config(index_topk_freq=2)
    # c4a indexes are 0/1/2: the first layer on the rank cannot reuse a buffer
    # that nothing filled yet, so only c4a index 1 skips.
    assert resolve(config, 0) is False
    assert resolve(config, 2) is True
    assert resolve(config, 4) is False


def test_frequency_three_skips_both_later_c4a_layers():
    config = build_config(index_topk_freq=3)
    assert [resolve(config, layer) for layer in C4A_LAYERS] == [False, True, True]


def test_non_c4a_layer_never_skips_its_indexer():
    config = build_config(index_topk_freq=2, index_topk_pattern="SFS")
    for layer in (1, 3, 5):
        assert resolve(config, layer) is False


def test_first_c4a_layer_of_a_rank_stays_full_under_frequency():
    config = build_config(index_topk_freq=3)
    # Rank window covers layers 2..5, so layer 2 is the first C4A layer there
    # and must compute its own top-k even though c4a index 1 is not divisible.
    assert resolve(config, 2, start=2, end=6) is False
    assert resolve(config, 4, start=2, end=6) is True


def test_pattern_selects_shared_layers():
    config = build_config(index_topk_pattern="SFS")
    assert resolve(config, 0) is False  # first on the rank, forced full
    assert resolve(config, 2) is False
    assert resolve(config, 4) is True


def test_pattern_forces_first_c4a_layer_of_a_rank_full():
    config = build_config(index_topk_pattern="SSS")
    assert resolve(config, 2, start=2, end=6) is False
    assert resolve(config, 4, start=2, end=6) is True


def test_pattern_rejects_unknown_characters():
    config = build_config(index_topk_pattern="SXF")
    with pytest.raises(ValueError, match="only accepts 'F' .* and 'S'"):
        resolve(config, 0)


def test_pattern_length_must_match_c4a_layer_count():
    config = build_config(index_topk_pattern="SS")
    with pytest.raises(ValueError, match="has 2 entries but this model has 3"):
        resolve(config, 0)


def test_pattern_ignores_trailing_layers_beyond_num_hidden_layers():
    # Speculative-decoding slots append ratios past num_hidden_layers; they are
    # not C4A layers of the model and the pattern only counts the real ones.
    config = build_config(num_hidden_layers=4, index_topk_pattern="SS")
    assert resolve(config, 0) is False
    assert resolve(config, 2) is True
    assert resolve(config, 4) is False


def test_ubatching_falls_back_to_full_indexer():
    assert _validate_index_cache_ubatching(True, True) is False


def test_ubatching_allows_full_layers_and_plain_runs():
    assert _validate_index_cache_ubatching(False, True) is False
    assert _validate_index_cache_ubatching(True, False) is True


def test_forward_skip_call_sites_survive_in_the_applied_module():
    # The helpers above can stay correct while the wiring that calls them
    # disappears in a rebase; pin every call site by count, so deleting the
    # guard call or one of the two forward gates fails this case.
    source = Path(attention_module.__file__).read_text()
    # One resolve assignment and one fallback assignment in __init__, one
    # DBO-guard definition plus one call, the logging branch plus the eager
    # forward gate, and the parallel-input gate.
    assert source.count("self.skip_topk = _resolve_skip_topk(") == 1
    assert source.count("self.skip_topk = _validate_index_cache_ubatching(") == 1
    assert source.count("_validate_index_cache_ubatching(") == 2
    assert source.count("if self.skip_topk:") == 2
    assert source.count("if self.indexer is not None and not self.skip_topk:") == 1
