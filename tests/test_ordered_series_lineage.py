# SPDX-License-Identifier: Apache-2.0
"""Contracts for the ordered v0.32 source-patch series."""

import re
from pathlib import Path

from tests._series_test_utils import combined_target_diff

SERIES = Path(__file__).resolve().parents[1] / "vllm_musa" / "patches" / "series"
SERIES_LENGTH = 227


def test_series_numbers_are_contiguous_and_lineage_is_complete() -> None:
    readme = (SERIES / "README.md").read_text(encoding="utf-8")
    if (SERIES / "series").is_file():
        rel_paths = [
            line.strip()
            for line in (SERIES / "series").read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        musa_count = sum(1 for r in rel_paths if not r.startswith("99-upstream/"))
        mapped = re.findall(
            r"^\| `((?:00-foundation|01-components|02-models|99-upstream)"
            r"/[^`]+\.patch)` \|",
            readme,
            re.M,
        )
        assert mapped == rel_paths
        assert f"Currently **{musa_count} patches**" in readme
    else:
        patches = sorted(SERIES.glob("[0-9][0-9][0-9][0-9]-*.patch"))
        assert len(patches) == SERIES_LENGTH
        numbers = [int(path.name[:4]) for path in patches]
        assert numbers == sorted(numbers)
        assert numbers == list(range(1, SERIES_LENGTH + 1))
        mapped = re.findall(r"^\| `(\d{4}-[^`]+\.patch)` \|", readme, re.M)
        assert mapped == [patch.name for patch in patches]
        assert f"Currently **{SERIES_LENGTH} patches**" in readme


def test_superseded_changes_are_applied_directly() -> None:
    compiler_source = combined_target_diff(
        "vllm/v1/attention/ops/triton_attention_helpers.py",
        contains="USE_MM_PREFIX",
    )
    topk_hook = combined_target_diff(
        "vllm/model_executor/layers/sparse_attn_indexer.py",
        contains="_musa_fill_exact_sparse_indexer_indices",
    )
    oot_indexer = (
        SERIES.parents[2]
        / "vllm_musa/model_executor/layers/musa_sparse_attn_indexer.py"
    ).read_text(encoding="utf-8")

    assert "-    if USE_MM_PREFIX or USE_R_SWA or USE_PER_SEQ_CAUSAL" in compiler_source
    assert "+    if USE_MM_PREFIX or (USE_R_SWA or" in compiler_source
    assert "_musa_fill_exact_sparse_indexer_indices(" in topk_hook
    assert "_musa_select_indexer_topk(" in oot_indexer
