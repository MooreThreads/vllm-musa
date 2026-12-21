# SPDX-License-Identifier: Apache-2.0
"""Source contract for sync-free FULL-graph GDN decode padding."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PATCH = (
    ROOT
    / "vllm_musa"
    / "patches"
    / "series"
    / "01-components/vllm/v1/attention/backends/gdn_attn.py.patch"
)


def test_full_occupancy_skips_empty_gdn_query_padding_fill():
    source = PATCH.read_text()

    assert (
        "diff --git a/vllm/v1/attention/backends/gdn_attn.py "
        "b/vllm/v1/attention/backends/gdn_attn.py"
    ) in source
    assert "+                if num_decodes < batch_size:" in source
    assert (
        "-            non_spec_query_start_loc[num_decodes + 1 :].fill_("
        "non_spec_num_query_tokens)"
    ) in source


def test_partial_bucket_uses_existing_cpu_terminal_token_count():
    source = PATCH.read_text()

    assert (
        "+                    assert non_spec_query_start_loc_cpu is not None" in source
    )
    assert "+                        non_spec_query_start_loc_cpu[-1].item()" in source
    assert source.count("non_spec_query_start_loc_cpu[-1].item()") == 1


def test_musa_mixed_batch_partitions_without_mudnn_argsort():
    source = PATCH.read_text()

    musa_marker = '+                if query_start_loc.device.type == "musa":'
    musa_branch = source.index(musa_marker)
    arange_path = source.index(
        "+                        token_indices = torch.arange(", musa_branch
    )
    where_fallback = source.index(
        (
            "+                        non_spec_token_indx = torch.where("
            "~spec_token_masks)[0]"
        ),
        arange_path,
    )
    non_musa_argsort = source.index(
        "+                    index = torch.argsort(spec_token_masks, stable=True)",
        where_fallback,
    )

    assert musa_branch < arange_path < where_fallback < non_musa_argsort
    spec_where_marker = (
        "+                        spec_token_indx = torch.where(spec_token_masks)[0]"
    )
    assert spec_where_marker in source
    assert "sort_key =" not in source
