# SPDX-License-Identifier: Apache-2.0
"""MUSA full-CUDAGraph regular-decode buffer reuse test for GDN metadata builder."""

import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadataBuilder
from vllm.v1.kv_cache_interface import MambaSpec


@pytest.mark.parametrize("enable_prefix_caching", [False, True])
def test_full_cudagraph_regular_decode_buffers(enable_prefix_caching: bool) -> None:
    """Only unaligned uniform decode can reuse the runner's block table."""
    block_size = 16
    device = torch.device("cpu")
    vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(
            enable_prefix_caching=enable_prefix_caching,
            use_replayssm=False,
        ),
        compilation_config=SimpleNamespace(
            static_forward_context={},
            cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
            max_cudagraph_capture_size=64,
        ),
        model_config=SimpleNamespace(
            max_model_len=256,
            hf_text_config=SimpleNamespace(),
        ),
        scheduler_config=SimpleNamespace(
            max_num_seqs=8,
            max_num_batched_tokens=256,
        ),
        speculative_config=None,
        num_spec_tokens_for_verification=0,
        additional_config={},
        use_v2_model_runner=True,
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=1,
            dcp_kv_cache_interleave_size=1,
        ),
    )
    mamba_spec = MambaSpec(
        block_size=block_size,
        shapes=((16, 64),),
        dtypes=(torch.float16,),
    )
    backend = SimpleNamespace(
        _resolve_gdn_prefill_backend=lambda config: (None, "triton")
    )
    with patch.dict(
        sys.modules,
        {"vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn": backend},
    ):
        builder = GDNAttentionMetadataBuilder(
            kv_cache_spec=mamba_spec,
            layer_names=["layer.0"],
            vllm_config=vllm_config,
            device=device,
        )

    seq_lens = [40, 30, 20]
    query_lens = [1, 1, 1]
    query_start_loc = torch.tensor([0, 1, 2, 3], dtype=torch.int32, device=device)
    seq_lens_t = torch.tensor(seq_lens, dtype=torch.int32, device=device)
    max_blocks = (
        (max(seq_lens) + block_size - 1) // block_size if enable_prefix_caching else 1
    )
    block_table_tensor = torch.arange(
        len(seq_lens) * max_blocks, dtype=torch.int32, device=device
    ).view(len(seq_lens), max_blocks)
    slot_mapping = torch.arange(sum(query_lens), dtype=torch.int64, device=device)
    common = CommonAttentionMetadata(
        query_start_loc=query_start_loc,
        query_start_loc_cpu=query_start_loc.clone(),
        seq_lens=seq_lens_t,
        seq_lens_cpu_upper_bound=seq_lens_t.clone(),
        num_reqs=len(seq_lens),
        num_actual_tokens=sum(query_lens),
        max_query_len=1,
        max_seq_len=max(seq_lens),
        block_table_tensor=block_table_tensor,
        slot_mapping=slot_mapping,
        causal=True,
    )

    meta = builder.build(common_prefix_len=0, common_attn_metadata=common)

    assert meta.non_spec_query_start_loc is not None
    assert meta.non_spec_query_start_loc_cpu is not None
    assert meta.non_spec_state_indices_tensor is not None
    expected_query = (
        builder.non_spec_query_start_loc
        if enable_prefix_caching
        else common.query_start_loc
    )
    expected_state = (
        builder.non_spec_state_indices_tensor
        if enable_prefix_caching
        else common.block_table_tensor
    )
    assert meta.non_spec_query_start_loc.data_ptr() == expected_query.data_ptr()
    assert meta.non_spec_state_indices_tensor.data_ptr() == expected_state.data_ptr()
    assert meta.non_spec_state_indices_tensor.tolist() == (
        [2, 4, 7] if enable_prefix_caching else [0, 1, 2]
    )
    assert torch.equal(meta.non_spec_query_start_loc, common.query_start_loc)
    assert common._num_computed_tokens_cache is None
