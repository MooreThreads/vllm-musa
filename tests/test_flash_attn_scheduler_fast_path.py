# SPDX-License-Identifier: Apache-2.0
"""MUSA FA3 scheduler metadata and Qwen direct decode gates."""

import inspect
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    SlidingWindowSpec,
    get_kv_quant_mode,
)

import vllm_musa.v1.attention.backends.flash_attn as flash_attn
from tests.qwen_contract_test_utils import qwen_sampler
from vllm_musa.v1.attention.backends.flash_attn import (
    FlashAttentionMetadataBuilder,
    _get_musa_fa3_scheduler_metadata_size,
    _is_musa_qwen_text_generation_architecture,
    _use_musa_qwen_direct_decode_schedule,
)


@pytest.mark.parametrize(
    ("architectures", "expected"),
    [
        (["Qwen2ForCausalLM"], True),
        (["Qwen2MoeForCausalLM"], True),
        (["Qwen3ForCausalLM"], True),
        (["Qwen3MoeForCausalLM"], True),
        (["Qwen3_5ForConditionalGeneration"], True),
        (["Qwen3_5MoeForConditionalGeneration"], True),
        (["CosyVoice3Model"], True),
        (["Qwen2AudioForConditionalGeneration"], False),
        (["Qwen2VLForConditionalGeneration"], False),
        (["Qwen2_5OmniForConditionalGeneration"], False),
        (["Qwen3ASRForConditionalGeneration"], False),
        (["Qwen3OmniMoeForConditionalGeneration"], False),
        (["Qwen3VLForConditionalGeneration"], False),
        (["Qwen3ForSequenceClassification"], False),
        (["Qwen3NextMTP"], False),
        (["LlamaForCausalLM"], False),
        (None, False),
    ],
)
def test_musa_qwen_family_gate(architectures, expected: bool) -> None:
    model_config = SimpleNamespace(architectures=architectures)
    assert _is_musa_qwen_text_generation_architecture(model_config) is expected


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({}, True),
        ({"aot_schedule": False}, False),
        ({"causal": False}, False),
        ({"is_bfloat16": False}, False),
        ({"is_qwen_family": False}, False),
        ({"use_full_cuda_graph": False}, False),
        ({"common_prefix_len": 1}, False),
        ({"dcp_world_size": 2}, False),
        ({"graph_num_reqs": 63, "graph_num_decodes": 63}, False),
        ({"graph_num_decodes": 63}, False),
        ({"graph_num_tokens": 63, "graph_num_decode_tokens": 63}, False),
        ({"graph_num_decode_tokens": 63}, False),
        ({"max_query_len": 2}, False),
        ({"max_num_splits": 2}, False),
    ],
)
def test_qwen_direct_decode_schedule_gate(kwargs, expected: bool) -> None:
    values = {
        "aot_schedule": True,
        "causal": True,
        "is_bfloat16": True,
        "is_qwen_family": True,
        "use_full_cuda_graph": True,
        "common_prefix_len": 0,
        "dcp_world_size": 1,
        "graph_num_reqs": 64,
        "graph_num_decodes": 64,
        "graph_num_tokens": 64,
        "graph_num_decode_tokens": 64,
        "max_query_len": 1,
        "max_num_splits": 1,
    }
    values.update(kwargs)
    assert _use_musa_qwen_direct_decode_schedule(**values) is expected


@pytest.mark.parametrize(
    ("max_batch_size", "expected"),
    [(1, 21), (8, 41), (64, 321)],
)
def test_musa_fa3_scheduler_metadata_size_matches_mate_029(
    max_batch_size: int, expected: int
) -> None:
    assert _get_musa_fa3_scheduler_metadata_size(max_batch_size) == expected


def test_dflash_disables_aot_only_for_windowed_draft_groups(monkeypatch):
    from vllm.v1.worker.gpu.spec_decode.dflash.speculator import (
        DFlashSpeculator,
        DraftModelSpeculator,
    )

    # MLA can force full cache allocation even for a windowed draft layer.
    kv = dict(block_size=64, num_kv_heads=1, head_size=128, dtype=torch.bfloat16)
    specs = [
        FullAttentionSpec(**kv),
        FullAttentionSpec(**kv, sliding_window=2048),
        SlidingWindowSpec(**kv, sliding_window=2048),
    ]
    builders = [SimpleNamespace(kv_cache_spec=s, aot_schedule=True) for s in specs]
    monkeypatch.setattr(DraftModelSpeculator, "set_attn", lambda *args: None)
    draft = object.__new__(DFlashSpeculator)
    draft.max_num_tokens = 8
    draft.device = torch.device("cpu")
    draft.requires_non_causal = True
    draft.model = SimpleNamespace()
    draft.attn_groups = [
        [SimpleNamespace(get_metadata_builder=Mock(return_value=b))] for b in builders
    ]

    draft.set_attn(None, None, None, None, [])

    assert [b.aot_schedule for b in builders] == [True, False, False]


def test_mtp_decode_threshold_includes_speculative_tokens() -> None:
    source = " ".join(
        inspect.getsource(flash_attn.FlashAttentionMetadataBuilder.__init__).split()
    )

    assert (
        "self.decode_threshold = ( self.reorder_batch_threshold "
        "+ self.num_speculative_tokens )" in source
    )


def test_mtp_verify_uses_graph_safe_kvcache_kernel() -> None:
    source = inspect.getsource(flash_attn.FlashAttentionImpl.forward)
    branch = source[source.index("if use_fused_kv_verify:") :]

    assert "num_decode_tokens > num_decodes" in source
    assert "max_seqlen_q > 1" in source
    assert branch.index("flash_attn_with_kvcache(") < branch.index("else:")


def _make_graph_size_64_builder(*, is_qwen_family: bool):
    builder = object.__new__(FlashAttentionMetadataBuilder)
    builder.aot_schedule = True
    builder.aot_sliding_window = (-1, -1)
    builder.use_full_cuda_graph = True
    builder.max_cudagraph_size = 64
    builder.max_num_splits = 32
    builder._sm_count = 60
    builder.num_heads_q = 32
    builder.num_heads_kv = 8
    builder.headdim = 128
    builder.block_size = 32
    builder.dcp_world_size = 1
    builder.dcp_rank = 0
    builder.cp_kv_cache_interleave_size = 1
    builder.reorder_batch_threshold = 1
    builder.num_speculative_tokens = 0
    builder.decode_threshold = 1
    builder.kv_cache_dtype = torch.bfloat16
    builder.kv_cache_dtype_str = "auto"
    builder.model_config = SimpleNamespace(dtype=torch.bfloat16)
    builder.cache_config = SimpleNamespace(cache_dtype="auto")
    builder._musa_optimization_contract = qwen_sampler(
        enabled=is_qwen_family
    )._musa_optimization_contract
    builder._use_qwen_single_request_scheduler_lookup = True
    builder._sm_count_query_succeeded = True
    builder._cu_seqlens_k_buffer = torch.empty(65, dtype=torch.int32)
    builder.scheduler_metadata = torch.zeros(321, dtype=torch.int32)
    return builder


def _make_graph_size_64_metadata():
    return SimpleNamespace(
        num_reqs=64,
        num_actual_tokens=64,
        max_query_len=1,
        max_seq_len=4159,
        query_start_loc=torch.arange(65, dtype=torch.int32),
        seq_lens=torch.arange(4096, 4160, dtype=torch.int32),
        block_table_tensor=torch.zeros((64, 1), dtype=torch.int32),
        slot_mapping=torch.zeros(64, dtype=torch.int64),
        causal=True,
        is_prefilling=torch.zeros(64, dtype=torch.bool),
    )


def test_builder_skips_aot_metadata_for_qwen_graph_size_64(monkeypatch) -> None:
    from vllm_musa.jit_kernel import fa3_metadata

    monkeypatch.setattr(
        flash_attn,
        "split_decodes_and_prefills",
        lambda *_args, **_kwargs: (64, 0, 64, 0),
    )

    def unexpected_scheduler_call(**_kwargs):
        pytest.fail("direct graph-size-64 path called the AOT scheduler")

    monkeypatch.setattr(flash_attn, "get_scheduler_metadata", unexpected_scheduler_call)
    monkeypatch.setattr(
        fa3_metadata,
        "try_build_qwen_single_request_fa3_metadata",
        lambda *_args, **_kwargs: pytest.fail(
            "graph-size-64 path called the batch-one metadata lookup"
        ),
    )
    metadata = _make_graph_size_64_builder(is_qwen_family=True).build(
        common_prefix_len=0,
        common_attn_metadata=_make_graph_size_64_metadata(),
    )

    assert metadata.max_num_splits == 1
    assert metadata.scheduler_metadata is None


def test_builder_keeps_aot_metadata_outside_qwen_allowlist(monkeypatch) -> None:
    monkeypatch.setattr(
        flash_attn,
        "split_decodes_and_prefills",
        lambda *_args, **_kwargs: (64, 0, 64, 0),
    )
    calls = 0

    def scheduler_metadata(**_kwargs):
        nonlocal calls
        calls += 1
        return torch.ones(1, dtype=torch.int32)

    monkeypatch.setattr(flash_attn, "get_scheduler_metadata", scheduler_metadata)
    metadata = _make_graph_size_64_builder(is_qwen_family=False).build(
        common_prefix_len=0,
        common_attn_metadata=_make_graph_size_64_metadata(),
    )

    assert calls == 1
    assert metadata.scheduler_metadata is not None


@pytest.mark.parametrize(
    ("target_dtype", "layer_dtype", "storage", "expected"),
    [
        ("auto", "auto", torch.bfloat16, torch.bfloat16),
        ("float16", "float16", torch.float16, torch.float16),
        ("fp8", "fp8", torch.uint8, torch.float8_e4m3fn),
        ("auto", "fp8_e4m3", torch.uint8, torch.float8_e4m3fn),
        ("fp8_ds_mla", "auto", torch.bfloat16, torch.bfloat16),
        ("fp8_ds_mla", "fp8", torch.uint8, torch.float8_e4m3fn),
        ("fp8", "auto", torch.float16, torch.float16),
        ("fp8", "fp8_e5m2", torch.uint8, None),
        ("fp8_ds_mla", "fp8_ds_mla", torch.uint8, None),
    ],
)
def test_aot_scheduler_qkv_dtype(
    monkeypatch, target_dtype, layer_dtype, storage, expected
):
    config = Mock(speculative_config=None, scheduler_config=None)
    config.cache_config.cache_dtype = target_dtype
    config.compilation_config.cudagraph_mode.has_full_cudagraphs.return_value = False
    config.compilation_config.static_forward_context = {
        "target": Mock(spec=flash_attn.Attention, kv_cache_dtype=target_dtype),
        "draft": Mock(
            spec=flash_attn.Attention,
            kv_cache_dtype=layer_dtype,
            impl=SimpleNamespace(num_heads=8),
        ),
    }
    spec = FullAttentionSpec(
        block_size=64,
        num_kv_heads=1,
        head_size=128,
        dtype=storage,
        kv_quant_mode=get_kv_quant_mode(layer_dtype),
    )
    monkeypatch.setattr(flash_attn, "get_flash_attn_version", lambda: 3)
    monkeypatch.setattr(flash_attn, "get_dcp_world_size_and_rank", lambda _: (1, 0))
    monkeypatch.setattr(flash_attn, "resolve_optimization_contract", Mock())
    builder = FlashAttentionMetadataBuilder(
        spec, ["draft"], config, torch.device("cpu")
    )
    builder.scheduler_metadata = torch.zeros(1, dtype=torch.int32)
    builder.aot_sliding_window = (2047, 0)
    schedule = Mock(return_value=torch.zeros(1, dtype=torch.int32))
    monkeypatch.setattr(flash_attn, "get_scheduler_metadata", schedule)
    monkeypatch.setattr(
        flash_attn,
        "split_decodes_and_prefills",
        lambda *_args, **_kwargs: (64, 0, 64, 0),
    )
    metadata = _make_graph_size_64_metadata()
    if expected is None:
        with pytest.raises(NotImplementedError, match=layer_dtype):
            builder.build(0, metadata)
        schedule.assert_not_called()
        return
    draft = builder.build(0, metadata)
    assert schedule.call_args.kwargs["qkv_dtype"] == expected
    assert schedule.call_args.kwargs["window_size"] == (2047, 0)
    schedule.reset_mock()
    builder.update_draft_decode_metadata(draft)
    schedule.assert_called_once()
    assert schedule.call_args.kwargs["qkv_dtype"] == expected
    assert schedule.call_args.kwargs["window_size"] == (2047, 0)
