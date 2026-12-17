import ast
import os
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
import torch.distributed as dist


@contextmanager
def _offline_shardq_imports():
    """Load the pinned batch splitter without starting the serving runtime."""
    if not os.environ.get("SHARDQ_OFFLINE_CPU"):
        yield
        return
    from vllm.platforms.interface import Platform

    # Restoring all of sys.modules after importing vLLM would register its
    # torch.library operators twice when the next test imports them again.
    with (
        patch.object(Platform, "is_musa", lambda self: False, create=True),
        patch("vllm.utils.torch_utils.is_pin_memory_available", return_value=False),
    ):
        yield


@pytest.fixture(scope="module", autouse=True)
def _shardq_runtime():
    with _offline_shardq_imports():
        yield


def _plan(
    lengths, decodes, rank, world, device="cpu", context=8192, minimum=1, extra_tokens=0
):
    from vllm.v1.attention.ops import shardq as common

    queries = [1] * decodes + list(lengths)
    meta = SimpleNamespace(
        num_reqs=len(queries),
        num_actual_tokens=sum(queries) + extra_tokens,
        max_query_len=max(queries),
        query_start_loc_cpu=torch.tensor([0, *queries]).cumsum(0),
        seq_lens_cpu_upper_bound=torch.tensor([context] * len(queries)),
    )
    config = SimpleNamespace(
        speculative_config=None,
        attention_config=SimpleNamespace(sparse_mla_shard_q_min_tokens=minimum),
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(index_topk=2048)),
    )
    with patch.object(
        common,
        "get_tp_group",
        return_value=SimpleNamespace(rank_in_group=rank, world_size=world),
    ):
        split = common.build_shardq_split(meta, config)
        if split is None:
            return None
        plan = common.ShardQMetadata(
            decodes,
            split.num_tokens_per_rank.tolist(),
            torch.as_tensor(split.token_ids, device=device),
            torch.tensor([0, *split.num_tokens_per_rank.cumsum()], device=device),
        )
        return plan, (split.local_token_ids + decodes).tolist()


@pytest.mark.parametrize("decodes", [0, 2, 6, 7])
def test_sharded_deepselect_matches_replicated_by_token(decodes):
    if not hasattr(torch, "musa"):
        pytest.importorskip("torchada")
    if not hasattr(torch, "musa") or not torch.musa.is_available():
        pytest.skip("requires a MUSA device")
    from vllm.model_executor.layers.indexer_topk import (
        _HAS_DEEP_SELECT_C,
        get_indexer_topk,
    )

    if not _HAS_DEEP_SELECT_C or not torch.musa.is_available():
        pytest.skip("requires MUSA DeepSelect")
    if torch.musa.get_device_capability() != (3, 1):
        pytest.skip("requires an S5000")

    rows, width, topk, world = 2048 - decodes, 8192, 2048, 8
    tokens = torch.arange(rows, dtype=torch.int32)
    cols = torch.arange(width, dtype=torch.int32)
    scores = ((cols * 13 + tokens[:, None] * 31) % width).float().to("musa")
    ends = (width - tokens % 512).to("musa")

    def select(logits, lengths):
        output = torch.full((len(lengths), topk), -7, dtype=torch.int32, device="musa")
        get_indexer_topk("deep_select")(logits, lengths, 1, output, topk, width)
        return output.cpu().sort(dim=1).values

    expected = select(scores, ends)
    assert (expected >= 0).all() and not torch.equal(expected[0], expected[1])
    restored = torch.full_like(expected, -7)
    for rank in range(world):
        _, positions = _plan((rows,), decodes, rank, world, "musa")
        relative = torch.tensor(positions, device="musa") - decodes
        selected = select(
            scores.index_select(0, relative), ends.index_select(0, relative)
        )
        relative = relative.cpu()
        assert torch.equal(selected, expected[relative])
        live = relative.unique_consecutive()
        assert torch.equal(relative[: len(live)], live) and (restored[live] == -7).all()
        restored[live] = selected[: len(live)]
    assert torch.equal(restored, expected)


@_offline_shardq_imports()
def _check_gloo_exchange(rank, rendezvous):
    from vllm.v1.attention.ops import shardq as common

    world = 2
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world)
    try:
        group = SimpleNamespace(
            world_size=world, rank_in_group=rank, device_group=dist.group.WORLD
        )
        common.get_tp_group = lambda: group
        for decodes in (0, 2, 3, 4, 5, 7):
            lengths = (10, 15)
            plan, _ = _plan(lengths, decodes, rank, world)
            tokens = torch.arange(sum(lengths) + decodes).view(-1, 1, 1) * 10
            query = tokens + rank
            decode_q, packed = common.shard_q(query, plan)
            assert torch.equal(
                packed,
                tokens[plan.local_token_ids + decodes]
                + torch.arange(world).view(1, -1, 1),
            )
            restored = common.unshard_out(packed + 1, plan, decode_q + 1)
            assert torch.equal(restored, query + 1)
    finally:
        dist.destroy_process_group()


def test_variable_owner_exchange_and_inverse(tmp_path):
    torch.multiprocessing.start_processes(
        _check_gloo_exchange,
        args=((tmp_path / "rendezvous").as_uri(),),
        nprocs=2,
        start_method="spawn",
    )


@pytest.mark.parametrize(
    "owner,workspace",
    [
        (SimpleNamespace(), None),
        (SimpleNamespace(head_major_output=False), None),
        (SimpleNamespace(head_major_output=True), object()),
    ],
)
def test_unshard_delegates_to_upstream(owner, workspace, monkeypatch):
    from vllm.v1.attention.ops import shardq

    from vllm_musa.v1.attention.ops.shardq import unshard_out

    original = Mock()
    monkeypatch.setattr(shardq, "_workspace", workspace)
    monkeypatch.setattr(shardq, "unshard_out", original)
    args = (object(), SimpleNamespace(attn_metadata=owner), object())
    assert unshard_out(*args) is original.return_value
    original.assert_called_once_with(*args)


@pytest.mark.parametrize(
    "enabled,shardq,lora,preferred,expected",
    [
        (None, True, None, True, True),
        (True, True, None, True, True),
        (False, True, None, True, False),
        (True, False, None, True, False),
        (True, True, object(), True, False),
        (True, True, None, False, False),
    ],
)
def test_projection_group_binding(
    monkeypatch, enabled, shardq, lora, preferred, expected
):
    from vllm.config.attention import AttentionConfig

    from vllm_musa import optimization_contract

    monkeypatch.setattr(optimization_contract, "prefers_feature", lambda *_: preferred)
    options = {} if enabled is None else {"sparse_mla_qkv_a_row_split": enabled}
    config = SimpleNamespace(
        attention_config=AttentionConfig(**options),
        lora_config=lora,
    )
    get_group = Mock()
    init = _applied_function(
        "model_executor/layers/mla.py",
        "__init__",
        owner="MultiHeadLatentAttentionWrapper",
        super=object,
        MLAAttention=Mock(return_value=SimpleNamespace(use_shardq=shardq)),
        current_platform=SimpleNamespace(device_type="musa"),
        get_current_vllm_config=lambda: config,
        get_tp_group=get_group,
    )
    layer = SimpleNamespace()
    init(layer, 6144, 8, 1.0, 128, 64, 128, 2048, 512, Mock(indexer=None))
    assert layer.projection_group is (get_group.return_value if expected else None)
    assert get_group.call_count == int(expected)


@pytest.fixture
def projection_setup():
    context = SimpleNamespace(attn_metadata={})
    project = _applied_function(
        "model_executor/layers/mla.py",
        "_project_prefill_rows",
        owner="MultiHeadLatentAttentionWrapper",
        get_forward_context=lambda: context,
    )
    layer = SimpleNamespace(
        mla_attn=SimpleNamespace(layer_name="layer"),
        projection_group=SimpleNamespace(
            world_size=8, rank_in_group=0, all_gather=Mock()
        ),
        fused_qkv_a_proj=lambda data: (data,),
    )
    return project, layer, context


@pytest.mark.parametrize("rows", [4096, 8192, 13120, 16384])
def test_prefill_projection_restores_rank_order(projection_setup, rows):
    project, layer, context = projection_setup
    group = layer.projection_group
    layer.fused_qkv_a_proj = lambda data: (data + 1,)
    hidden = torch.arange(rows).view(-1, 1)
    plan = SimpleNamespace(num_decode_tokens=0, token_ids=torch.arange(rows).flip(0))
    context.attn_metadata["layer"] = SimpleNamespace(shardq=plan)
    expected = hidden + 1
    group.all_gather.return_value = expected
    for rank in range(group.world_size):
        group.rank_in_group = rank
        assert project(layer, hidden) is expected
    parts = [call.args[0] for call in group.all_gather.call_args_list]
    assert torch.equal(torch.cat(parts), expected)
    assert all(part.size(0) == rows // group.world_size for part in parts)


@pytest.mark.parametrize(
    "rows,decodes,covered",
    [
        (4088, 0, 4088),
        (4097, 0, 4097),
        (16392, 0, 16392),
        (4096, 6, 4090),
        (4096, 4096, 0),
        (8192, 1, 8192),
        (8192, 0, 8191),
        (8192, 0, None),
    ],
)
def test_prefill_projection_falls_back_to_full_rows(
    projection_setup, rows, decodes, covered
):
    project, layer, context = projection_setup
    if covered is not None:
        plan = SimpleNamespace(
            num_decode_tokens=decodes, token_ids=torch.arange(covered)
        )
        context.attn_metadata["layer"] = SimpleNamespace(shardq=plan)
    hidden = torch.arange(rows).view(-1, 1)
    assert project(layer, hidden) is hidden
    layer.projection_group.all_gather.assert_not_called()


@pytest.mark.parametrize("decodes", range(9))
def test_zigzag_rows_restore_upstream_chunk_boundaries(decodes):
    lengths = (509, 518)
    for rank in range(8):
        plan, positions = _plan(lengths, decodes, rank, 8)
        expected = [
            base + row
            for base, count in ((0, lengths[0]), (lengths[0], lengths[1]))
            for chunk in (rank, 15 - rank)
            for row in range(chunk * count // 16, (chunk + 1) * count // 16)
        ]
        assert positions == [row + decodes for row in expected]
        assert torch.equal(plan.token_ids.sort().values, torch.arange(sum(lengths)))


@pytest.mark.parametrize(
    "count,context,minimum,expected",
    [
        (1023, 8192, 1024, False),
        (1024, 2048, 1024, False),
        (1024, 2049, 1024, True),
        (1500, 4096, 1024, True),
        (512, 4096, 512, True),
        (1500, 32768, 1501, False),
    ],
)
def test_prefill_admission(count, context, minimum, expected):
    lengths = [count // 2, count - count // 2]
    assert bool(_plan(lengths, 3, 0, 8, context=context, minimum=minimum)) is expected
    assert not _plan(lengths, 3, 0, 8, context=context, minimum=minimum, extra_tokens=1)
    assert _plan((2, 2), 3, 0, 8) is None


def _applied_function(
    file, name, *, owner=None, package="third_party/vllm/vllm", **bindings
):
    source = Path(__file__).resolve().parents[1] / package / file
    tree = ast.parse(source.read_text())
    if owner is not None:
        tree = next(
            n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == owner
        )
    node = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == name
    )
    node.decorator_list = []
    module = ast.parse("from __future__ import annotations")
    module.body.append(node)
    exec(compile(module, str(source), "exec"), bindings)
    return bindings[name]


def test_shardq_mixed_prefill_routes_through_owner_mqa():
    source = "model_executor/layers/attention/mla_attention.py"
    use_sparse_mha = _applied_function(source, "_use_sparse_mha", owner="MLAAttention")
    layer = SimpleNamespace(
        hisparse_cache=None,
        prefill_backend=None,
        _vllm_config=SimpleNamespace(
            attention_config=SimpleNamespace(sparse_mla_force_mqa=False)
        ),
        num_heads=1,
        qk_nope_head_dim=1,
        qk_rope_head_dim=1,
        v_head_dim=1,
        kv_cache_dtype="fp8_ds_mla",
        use_pcp=False,
        q_pad_num_heads=None,
        is_aiter_triton_fp4_bmm_enabled=False,
        is_aiter_triton_fp8_bmm_enabled=False,
        is_amx_bmm_enabled=False,
        W_UK_T=torch.ones(1, 1, 1),
        impl=SimpleNamespace(
            is_sparse=True, dcp_world_size=1, supports_quant_query_input=False
        ),
        _v_up_proj=lambda values, out: out.copy_(values.flatten(1)),
    )
    layer._use_sparse_mha = use_sparse_mha.__get__(layer)
    metadata = SimpleNamespace(
        prefill=SimpleNamespace(use_dense_mha=True),
        num_actual_tokens=3,
        num_decodes=1,
        num_decode_tokens=1,
        num_prefills=1,
    )
    assert layer._use_sparse_mha(metadata)
    plan = metadata.shardq = SimpleNamespace(attn_metadata=object())
    assert not layer._use_sparse_mha(metadata)

    query = torch.arange(6, dtype=torch.float32).view(3, 1, 2)
    decode_q, owner_q = query[:1], query[2:]
    shard = Mock(return_value=(decode_q, owner_q))
    decode_out, owner_out = decode_q[..., :1], owner_q[..., :1]
    layer.impl.forward_mqa = Mock(side_effect=[(decode_out, None), (owner_out, None)])
    restored = query[..., :1] + 10
    unshard = Mock(return_value=restored)
    forward = _applied_function(
        source,
        "forward_impl",
        owner="MLAAttention",
        torch=torch,
        _detect_output_quant_key=lambda *_: None,
        is_quantized_kv_cache=lambda _: True,
        shard_q=shard,
        unshard_out=unshard,
    )
    cache = torch.empty(0)
    output = torch.empty(3, 1)
    assert forward(layer, query, query, query, cache, metadata, output) is output
    shard.assert_called_once()
    projected, passed_plan = shard.call_args.args
    torch.testing.assert_close(torch.cat(projected, dim=-1), query)
    assert passed_plan is plan
    assert [entry.args for entry in layer.impl.forward_mqa.call_args_list] == [
        (decode_q, cache, metadata, layer),
        (owner_q, cache, plan.attn_metadata, layer),
    ]
    unshard.assert_called_once_with(owner_out, plan, decode_out)
    torch.testing.assert_close(output, restored.flatten(1))


@pytest.mark.parametrize("enabled,minimum", [(False, 1024), (True, 1024), (True, 4096)])
@pytest.mark.parametrize("rank", [0, 7])
@pytest.mark.parametrize("reuse_schedule", [False, True])
def test_indexer_build_passes_original_causal_positions(
    enabled, minimum, rank, reuse_schedule, monkeypatch
):
    import numpy as np
    from vllm.utils.torch_utils import async_tensor_h2d
    from vllm.v1.attention.backends.utils import split_decodes_and_prefills
    from vllm.v1.attention.ops import shardq

    file = "v1/attention/backends/mla/indexer.py"
    name = "DeepseekV32IndexerMetadataBuilder"
    lengths = torch.tensor([2, 137, 1909], dtype=torch.int32)
    seq_lens = torch.tensor([3020, 4021, 5112], dtype=torch.int32)
    starts = torch.cat((lengths.new_zeros(1), lengths.cumsum(0, dtype=torch.int32)))
    pages = torch.arange(3 * 88).reshape(3, 88).flip([1])
    common = SimpleNamespace(
        num_reqs=3,
        max_query_len=1909,
        num_actual_tokens=2048,
        max_seq_len=5112,
        query_start_loc=starts,
        query_start_loc_cpu=starts,
        seq_lens=seq_lens,
        seq_lens_cpu_upper_bound=seq_lens,
        slot_mapping=torch.arange(2048),
        block_table_tensor=pages,
        dcp_local_seq_lens=None,
    )
    config = SimpleNamespace(
        speculative_config=None,
        attention_config=SimpleNamespace(sparse_mla_shard_q_min_tokens=minimum),
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(index_topk=2048)),
    )
    monkeypatch.setattr(
        shardq,
        "get_tp_group",
        lambda: SimpleNamespace(world_size=8, rank_in_group=rank),
    )

    builder = SimpleNamespace(
        vllm_config=config,
        compress_ratio=1,
        use_pcp=False,
        decode_threshold=1,
        use_flattening=False,
        supports_varlen=False,
        use_shardq=enabled,
        reuse_prefill_schedule=reuse_schedule,
        contiguous_prefill=False,
        adaptive_tiling=False,
        device="cpu",
        dcp_rank=0,
        dcp_world_size=1,
        tp_size=8,
        compressed_cp_interleave_size=1,
        max_prefill_buffer_size=8192,
        _prefill_split_seq_lens=lambda tensor: tensor,
        _split_indexer_prefill_chunks=_applied_function(
            file, "_split_indexer_prefill_chunks"
        ),
    )
    launch = Mock()
    upload = _applied_function(
        file,
        "upload_shardq_indices",
        np=np,
        torch=torch,
        async_tensor_h2d=async_tensor_h2d,
    )
    chunk = _applied_function(
        file,
        "build_prefill_chunk_metadata",
        torch=torch,
        DeepseekV32IndexerPrefillChunkMetadata=SimpleNamespace,
        _BUILD_PREFILL_CHUNK_METADATA_KERNEL=launch,
    )
    old_row_policy = Mock(return_value=None)
    envs = SimpleNamespace(VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=1)
    build = _applied_function(
        file,
        "build",
        owner=name,
        np=np,
        torch=torch,
        split_decodes_and_prefills=split_decodes_and_prefills,
        build_shardq_split=shardq.build_shardq_split,
        upload_shardq_indices=upload,
        async_tensor_h2d=async_tensor_h2d,
        build_prefill_chunk_metadata=chunk,
        DeepseekV32IndexerPrefillMetadata=lambda chunks, **kw: SimpleNamespace(
            chunks=chunks, **kw
        ),
        DeepseekV32IndexerMetadata=SimpleNamespace,
        tp_prefill_row_sharding_supported=lambda *_: True,
        _is_musa_platform=lambda: True,
        MUSA_LONG_PREFILL_MIN_TP_SHARD_ROWS_PER_RANK=256,
        MIN_TP_SHARD_ROWS_PER_RANK=16_384,
        balanced_prefill_row_shard=old_row_policy,
        envs=envs,
    )
    prefill = build(builder, 0, common).prefill
    sharded = enabled and minimum <= sum(lengths)
    assert old_row_policy.call_count == int(not sharded)
    rows = torch.arange(2048)
    if sharded:
        rows = torch.tensor(shardq.build_shardq_split(common, config).local_token_ids)
        assert torch.equal(prefill.shardq_gather_indices, rows)
        assert torch.equal(torch.as_tensor(prefill.shardq_split.local_token_ids), rows)
        next_indices, offsets = upload(prefill.shardq_split, starts, "cpu")
        assert next_indices.data_ptr() != prefill.shardq_gather_indices.data_ptr()
        assert torch.equal(offsets, torch.searchsorted(rows, starts))
    else:
        assert prefill.shardq_gather_indices is None
        assert prefill.shardq_split is None
    requests = torch.searchsorted(starts[1:], rows, right=True)
    positions = rows + seq_lens[requests] - starts[requests + 1]
    chunks = prefill.chunks
    assert len(chunks) == launch.call_count > 1
    schedules = [getattr(chunk, "paged_mqa_schedules", None) for chunk in chunks]
    if reuse_schedule:
        assert all(schedule == {} for schedule in schedules)
        assert len({id(schedule) for schedule in schedules}) == len(chunks)
    else:
        assert all(schedule is None for schedule in schedules)
    assert chunks[0].token_start == 0 and chunks[-1].token_end == len(rows)
    assert all(
        left.token_end == right.token_start for left, right in zip(chunks, chunks[1:])
    )
    for call, chunk in zip(launch.call_args_list, chunks):
        actual = call.kwargs["positions"]
        if sharded:
            lo, hi = call.args[7:9]
            assert torch.equal(
                actual[lo:hi], positions[chunk.token_start : chunk.token_end]
            )
        else:
            assert actual is None

    if sharded:
        builder.contiguous_prefill = builder.adaptive_tiling = True
        builder.max_prefill_buffer_size = 65536
        envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB = 512
        (grouped,) = build(builder, 0, common).prefill.chunks
        assert grouped.num_reqs == 3
        assert grouped.token_end == len(rows)

        common.max_seq_len = 32768
        seq_lens[-1] = common.max_seq_len
        common.block_table_tensor = torch.arange(3 * 512).reshape(3, 512)
        split = build(builder, 0, common).prefill.chunks
        assert [chunk.num_reqs for chunk in split] == [2, 1]
        assert split[0].token_end == split[1].token_start == int((requests < 2).sum())
        assert split[-1].contiguous_tile_rows == int((requests == 2).sum())


@pytest.mark.parametrize("enabled", [False, True])
def test_owner_has_independent_flashmla_scheduler(enabled):
    owner = SimpleNamespace()
    parent = SimpleNamespace(
        shardq=SimpleNamespace(attn_metadata=owner) if enabled else None
    )
    build = _applied_function(
        "v1/attention/backends/mla/flashmla_sparse.py",
        "build",
        owner="FlashMLASparseMetadataBuilder",
        FlashMLASparseMetadata=SimpleNamespace,
        super=lambda: SimpleNamespace(build=lambda *_: parent),
    )
    schedule = Mock(side_effect=object)
    builder = SimpleNamespace(
        fp8_use_mixed_batch=True,
        use_fp8_kv_cache=True,
        _build_fp8_mixed_decode_prefill=schedule,
    )
    assert build(builder, 0, object()) is parent
    assert schedule.call_count == 1 + enabled
    if enabled:
        assert owner.fp8_use_mixed_batch
        assert owner.fp8_extra_metadata is not parent.fp8_extra_metadata


@pytest.mark.parametrize("decodes", [0, 1, 2, 6])
@pytest.mark.parametrize("rank", [0, 3, 7])
def test_owner_positions_and_compact_topk(decodes, rank, monkeypatch):
    from dataclasses import replace

    import numpy as np
    from vllm.v1.attention.ops import shardq as common

    lengths = [1] * decodes + [509, 1539]
    starts = torch.tensor([0, *lengths], dtype=torch.int32).cumsum(0, dtype=torch.int32)
    ends = torch.arange(len(lengths), dtype=torch.int32) * 13 + 2500
    pages = torch.arange(len(lengths) * 48).reshape(-1, 48).flip([1])
    metadata = SimpleNamespace(
        num_reqs=len(lengths),
        num_actual_tokens=sum(lengths),
        max_query_len=max(lengths),
        query_start_loc_cpu=starts,
        query_start_loc=starts,
        seq_lens=ends,
        seq_lens_cpu_upper_bound=ends,
        block_table_tensor=pages,
    )
    config = SimpleNamespace(
        speculative_config=None,
        attention_config=SimpleNamespace(sparse_mla_shard_q_min_tokens=1024),
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(index_topk=2048)),
    )
    monkeypatch.setattr(
        common,
        "get_tp_group",
        lambda: SimpleNamespace(world_size=8, rank_in_group=rank),
    )
    split = common.build_shardq_split(metadata, config)

    rows = torch.tensor(split.local_token_ids + decodes)
    reqs = torch.searchsorted(starts[1:], rows, right=True)

    @dataclass
    class Batch:
        req_id_per_token: torch.Tensor
        num_decodes: int = decodes
        num_decode_tokens: int = decodes
        topk_start: int = 0

    batch = Batch(
        torch.repeat_interleave(torch.arange(len(lengths)), torch.tensor(lengths))
    )
    make_plan = _applied_function(
        "model_executor/layers/attention/sparse_mla_attention.py",
        "build_shardq_metadata",
        np=np,
        replace=replace,
        ShardQMetadata=common.ShardQMetadata,
        build_shardq_split=common.build_shardq_split,
        async_tensor_h2d=torch.as_tensor,
    )
    plan = make_plan(metadata, config, batch, "cpu")
    owner = plan.attn_metadata
    assert owner.num_decode_tokens == 0 and owner.topk_start == decodes
    assert torch.equal(owner.req_id_per_token, reqs)
    full = torch.arange(sum(lengths)) % 2500
    packed = torch.cat((full[:decodes], full[rows]))
    logical = packed[owner.topk_start :]
    actual = pages[owner.req_id_per_token, logical // 64] * 64 + logical % 64
    expected = pages[reqs, full[rows] // 64] * 64 + full[rows] % 64
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("backend", ["auto", "deep_select"])
@pytest.mark.parametrize("decodes", [0, 1, 6])
def test_scorer_consumes_builder_indices(backend, decodes):
    from vllm_musa.optimization_contract.policy import ExactIndexerMaterializationMode

    total, width = decodes + 16, 128
    tokens = torch.arange(total)
    query = (
        tokens.to(torch.uint8)[:, None, None]
        .expand(total, 32, 128)
        .contiguous()
        .view(torch.float8_e4m3fn)
    )
    weights = tokens.to(torch.float32)[:, None].expand(total, 32)
    pages = torch.empty((1, 64, 128), dtype=torch.uint8)
    output = torch.empty((total, width), dtype=torch.int32)
    local = torch.tensor([*range(decodes), decodes + 1, total - 2])

    def chunk(end):
        return SimpleNamespace(token_start=decodes, token_end=end)

    owner = SimpleNamespace(chunks=[chunk(len(local))], shardq_gather_indices=local)
    metadata = SimpleNamespace(
        num_prefills=1,
        num_decodes=decodes,
        num_decode_tokens=decodes,
        decode=object(),
        prefill=None,
    )
    writer = "model.layers.0.self_attn.indexer.k_cache"
    ctx = SimpleNamespace(attn_metadata={writer: metadata})

    def score(q, pages, w, chunk, out, *args, **kwargs):
        assert args[-1] is ExactIndexerMaterializationMode.STANDARD
        assert kwargs["topk_backend"] == backend
        if chunk is not metadata.decode:
            # The next replicated batch must not inherit the previous split.
            assert kwargs["row_sharded"] == (layout != "replicated")
        values = q.view(torch.uint8)[:, 0, 0]
        assert torch.equal(w[:, 0], values.float())
        out.copy_(values[:, None])
        return True

    func = _applied_function(
        "kernels/sparse_attn_indexer.py",
        "_musa_fill_exact_sparse_indexer_indices",
        package="vllm_musa",
        torch=torch,
        DeepseekV32IndexerMetadata=SimpleNamespace,
        PrefillRowShard=SimpleNamespace(from_metadata=lambda *_: None),
        get_forward_context=lambda: ctx,
        _resolve_layer_name=str,
        _musa_try_fill_all_sparse_indexer_indices=lambda *_: False,
        _musa_sparse_indexer_is_current_stream_capturing=lambda: False,
        _musa_try_fill_prefill_topk_from_indexer_cache_native=score,
        _musa_try_fill_decode_topk_from_indexer_cache_native=score,
    )
    for layout in ("replicated", "full", "compact", "replicated"):
        expected = tokens if layout == "replicated" else local
        metadata.prefill = (
            owner
            if layout != "replicated"
            else SimpleNamespace(chunks=[chunk(total)], shardq_gather_indices=None)
        )
        compact = layout == "compact"
        func(
            query,
            writer,
            pages,
            query.view(torch.uint8)[local].view(query.dtype) if compact else query,
            weights[local] if compact else weights,
            width,
            128,
            8192,
            output,
            False,
            ExactIndexerMaterializationMode.STANDARD,
            topk_backend=backend,
        )
        assert torch.equal(output[: len(expected), 0], expected)
        assert (output[len(expected) :] == -1).all()


@pytest.mark.parametrize(
    "cut,readers,producer",
    [
        ((0, 2), set(), 1),
        ((2, 3), {2}, None),
        ((2, 5), {2, 3}, 4),
        ((5, 6), {5}, None),
        ((0, 6), set(), None),
    ],
)
@pytest.mark.parametrize("enabled", [True, False])
def test_pp_shared_cut_roles(cut, readers, producer, enabled):
    from vllm.sequence import IntermediateTensors

    model_file = "model_executor/models/deepseek_v2.py"
    names = [f"layer.{index}" for index in range(6)]
    layers = [
        SimpleNamespace(
            layer_name=name,
            use_shardq=enabled,
            impl=SimpleNamespace(reads_full_topk=False),
        )
        for name in names
    ]
    backbone = SimpleNamespace(
        start_layer=cut[0],
        end_layer=cut[1],
        config=SimpleNamespace(
            num_hidden_layers=6,
            index_topk=2048,
            indexer_types=["full", "full", "shared", "shared", "full", "shared"],
        ),
        layers=[
            SimpleNamespace(
                self_attn=SimpleNamespace(mla_attn=SimpleNamespace(mla_attn=mla))
            )
            for mla in layers
        ],
        _pp_buffers={"topk_indices": torch.empty(0, 2048, dtype=torch.int32)},
    )
    model = SimpleNamespace(model=backbone)
    export = Mock()
    platform = SimpleNamespace(device_type="musa")
    configure = _applied_function(
        model_file,
        "_configure_pp_topk_sharing",
        owner="GlmMoeDsaForCausalLM",
        current_platform=platform,
        compute_skip_topk_layers=_applied_function(
            "model_executor/models/utils.py", "compute_skip_topk_layers"
        ),
    )
    model._configure_pp_topk_sharing = configure.__get__(model)
    initialize = _applied_function(
        model_file,
        "__init__",
        owner="GlmMoeDsaForCausalLM",
        super=lambda: Mock(),
    )
    for obj, field, value in [
        (backbone, "_pp_buffers", {}),
        (platform, "device_type", "cuda"),
    ]:
        with patch.object(obj, field, value):
            initialize(model, vllm_config=None)
            assert model._pp_topk_producer is None
            assert not any(mla.impl.reads_full_topk for mla in layers)
    initialize(model, vllm_config=None)
    if not enabled:
        readers, producer = set(), None
    assert {
        index for index, mla in enumerate(layers) if mla.impl.reads_full_topk
    } == readers
    compact = object()
    result = IntermediateTensors({"topk_indices": compact, "hidden_states": object()})
    forward = _applied_function(
        model_file,
        "forward",
        owner="GlmMoeDsaForCausalLM",
        IntermediateTensors=IntermediateTensors,
        super=lambda: SimpleNamespace(forward=lambda *_: result),
    )
    assert model._pp_topk_producer == (None if producer is None else names[producer])
    model._export_pp_topk = export
    assert forward(model, None, None) is result
    if producer is None:
        export.assert_not_called()
        assert result["topk_indices"] is compact
    else:
        export.assert_called_once_with(compact)
        assert result["topk_indices"] is export.return_value


@pytest.mark.parametrize(
    "enabled,layer_names,reads_full_topk",
    [
        (False, ["incoming"], False),
        (True, ["local"], False),
        (True, ["local", "incoming"], True),
    ],
)
@pytest.mark.parametrize("head_major", [True, False])
def test_pp_topk_metadata_only_for_receiving_group(
    enabled, layer_names, reads_full_topk, head_major
):
    layers = {
        "local": SimpleNamespace(impl=SimpleNamespace()),
        "incoming": SimpleNamespace(impl=SimpleNamespace(reads_full_topk=True)),
    }
    builder = SimpleNamespace(
        use_shardq=enabled,
        layer_names=layer_names,
        vllm_config=SimpleNamespace(
            compilation_config=SimpleNamespace(static_forward_context=layers),
            attention_config=SimpleNamespace(sparse_mla_head_major_output=head_major),
        ),
    )
    backend = "v1/attention/backends/mla/flashmla_sparse.py"
    owner = "MUSAFlashMLASparseMetadataBuilder"
    parent = SimpleNamespace(__init__=Mock(), build=Mock())
    bindings = dict(owner=owner, package="vllm_musa", super=lambda: parent)
    _applied_function(backend, "__init__", **bindings)(builder)
    assert builder.reads_full_topk is reads_full_topk

    build = _applied_function(backend, "build", **bindings)
    owner_metadata = SimpleNamespace(pp_topk_rows=None)
    plan = SimpleNamespace(
        num_decode_tokens=2,
        local_token_ids=torch.tensor([3, 0]),
        attn_metadata=owner_metadata,
    )
    for step_plan in (None, plan):
        metadata = SimpleNamespace(shardq=step_plan)
        parent.build.return_value = metadata
        assert build(builder, 0, object()) is metadata
    assert owner_metadata.head_major_output is (enabled and head_major)
    if reads_full_topk:
        assert owner_metadata.pp_topk_rows.tolist() == [5, 2]
    else:
        assert owner_metadata.pp_topk_rows is None


@pytest.mark.parametrize(
    "device,is_v32,is_mtp,preferred,expected",
    [
        ("musa", True, False, True, True),
        ("musa", True, False, False, False),
        ("musa", True, True, True, False),
        ("musa", False, False, True, False),
        ("cuda", True, False, False, True),
    ],
)
def test_shardq_model_eligibility(device, is_v32, is_mtp, preferred, expected):
    from vllm_musa.optimization_contract import OptimizationFeature

    config = SimpleNamespace(
        rms_norm_eps=1e-6, rope_parameters={"rope_type": "default"}, num_hidden_layers=1
    )
    if is_v32:
        config.index_topk = 2048
    engine = SimpleNamespace(parallel_config=SimpleNamespace(dcp_q_replicate=False))
    wrapper = Mock()
    initialize = _applied_function(
        "model_executor/models/deepseek_v2.py",
        "__init__",
        owner="DeepseekV2MLAAttention",
        current_platform=SimpleNamespace(device_type=device),
        get_tensor_model_parallel_world_size=lambda: 1,
        compute_skip_topk_layers=lambda _: set(),
        extract_layer_index=lambda _: int(is_mtp),
        envs=SimpleNamespace(is_set=lambda _: False),
        super=lambda: Mock(),
        DeepSeekV2FusedQkvAProjLinear=Mock(),
        ColumnParallelLinear=Mock(),
        RowParallelLinear=Mock(),
        RMSNorm=Mock(),
        get_rope=Mock(),
        Indexer=Mock(),
        MLAModules=Mock(),
        MultiHeadLatentAttentionWrapper=wrapper,
    )
    with patch(
        "vllm_musa.optimization_contract.prefers_feature", return_value=preferred
    ) as prefer:
        initialize(
            SimpleNamespace(),
            engine,
            config,
            16,
            1,
            8,
            8,
            8,
            8,
            8,
            cache_config=object(),
        )
    assert wrapper.call_args.kwargs["shardq_eligible"] is expected
    if device == "musa" and is_v32 and not is_mtp:
        prefer.assert_called_once_with(engine, OptimizationFeature.SPARSE_MLA_SHARD_Q)
    else:
        prefer.assert_not_called()


@pytest.mark.parametrize("requested", [False, True])
def test_shardq_respects_attention_config(requested):
    config = SimpleNamespace(
        attention_config=SimpleNamespace(
            sparse_mla_shard_q=requested, hisparse_config=None
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=8,
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
        ),
        compilation_config=SimpleNamespace(
            cudagraph_mode=SimpleNamespace(mixed_mode=lambda: "none")
        ),
    )
    initialize = _applied_function(
        "model_executor/layers/attention/sparse_mla_attention.py",
        "__init__",
        owner="SparseMLACommonImpl",
        get_current_vllm_config=lambda: config,
        get_tensor_model_parallel_world_size=lambda: 8,
        has_flashinfer=lambda: False,
        _is_masked_mha_available=Mock(),
        CUDAGraphMode=SimpleNamespace(FULL="full"),
        super=lambda: SimpleNamespace(__init__=Mock()),
    )
    impl = SimpleNamespace(
        supports_shardq=True, topk_indices_buffer=None, init_topk_indices_buffer=Mock()
    )
    initialize(
        impl,
        num_heads=8,
        head_size=576,
        scale=1,
        num_kv_heads=1,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="fp8_ds_mla",
        logits_soft_cap=None,
        attn_type="decoder",
        kv_sharing_target_layer_name=None,
        q_lora_rank=None,
        kv_lora_rank=512,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        qk_head_dim=192,
        v_head_dim=128,
        kv_b_proj=None,
    )
    assert impl.use_shardq is requested


def _init_musa_sparse_impl(impl, tp_size, attention_config):
    from vllm_musa.optimization_contract import OptimizationFeature

    config = SimpleNamespace(attention_config=attention_config)
    initialize = _applied_function(
        "v1/attention/backends/mla/flashmla_sparse.py",
        "__init__",
        owner="MUSAFlashMLASparseImpl",
        package="vllm_musa",
        get_current_vllm_config=lambda: config,
        OptimizationFeature=OptimizationFeature,
        super=lambda: Mock(),
    )
    with patch(
        "vllm.distributed.get_tensor_model_parallel_world_size", return_value=tp_size
    ):
        initialize(impl)


@pytest.mark.parametrize(
    "upstream_enabled,kv_format,local_heads,tp_size,q_width,expected",
    [
        (True, "fp8_ds_mla", 8, 4, 576, True),
        (True, "fp8_ds_mla", 16, 4, 576, True),
        (True, "fp8_ds_mla", 16, 8, 576, True),
        (True, "fp8_ds_mla", 24, 8, 576, False),
        (True, "nvfp4_ds_mla", 16, 4, 576, False),
        (True, "fp8_ds_mla", 16, 4, 512, False),
        (False, "fp8_ds_mla", 16, 4, 576, False),
    ],
)
def test_musa_shardq_backend_shape(
    upstream_enabled, kv_format, local_heads, tp_size, q_width, expected
):
    impl = SimpleNamespace(
        _musa_optimization_contract=Mock(prefers=lambda _: False),
        use_shardq=upstream_enabled,
        kv_cache_dtype=kv_format,
        num_heads=local_heads,
        q_head_size=q_width,
    )
    _init_musa_sparse_impl(impl, tp_size, Mock())
    assert impl.use_shardq is expected


@pytest.mark.parametrize(
    "supported,disabled,kv_format,rope_dim,expected",
    [
        (True, None, "fp8_ds_mla", 64, (True, True, True)),
        (True, "pack_weights", "fp8_ds_mla", 64, (False, True, True)),
        (True, "direct_v_up", "fp8_ds_mla", 64, (True, False, True)),
        (True, "pack_decode_query", "fp8_ds_mla", 64, (True, True, False)),
        (True, None, "nvfp4_ds_mla", 64, (True, True, False)),
        (True, None, "fp8_ds_mla", 0, (True, True, False)),
        (False, None, "fp8_ds_mla", 64, (False, False, False)),
    ],
)
def test_musa_sparse_layout_options(supported, disabled, kv_format, rope_dim, expected):
    impl = SimpleNamespace(
        _musa_optimization_contract=SimpleNamespace(prefers=lambda _: supported),
        use_shardq=False,
        kv_cache_dtype=kv_format,
        qk_rope_head_dim=rope_dim,
    )
    config = SimpleNamespace(
        sparse_mla_pack_weights=disabled != "pack_weights",
        sparse_mla_direct_v_up=disabled != "direct_v_up",
        sparse_mla_pack_decode_query=disabled != "pack_decode_query",
    )
    _init_musa_sparse_impl(impl, 8, config)
    assert (impl.pack_mla_weights, impl.direct_v_up, impl.pack_decode_query) == expected


class _GlooTP:
    def __init__(self, ranks, tp_rank, process_group):
        self.ranks = ranks
        self.world_size = len(ranks)
        self.rank_in_group = tp_rank
        self.device_group = process_group

    def broadcast(self, tensor, src=0):
        dist.broadcast(tensor, src=self.ranks[src], group=self.device_group)
        return tensor

    def all_gather(self, tensor, dim=0):
        pieces = [torch.empty_like(tensor) for _ in self.ranks]
        dist.all_gather(pieces, tensor, group=self.device_group)
        return torch.cat(pieces, dim=dim)


def _mrv2_receive_block():
    path = (
        Path(__file__).resolve().parents[1]
        / "third_party/vllm/vllm/v1/worker/gpu/model_runner.py"
    )
    runner = next(
        node
        for node in ast.parse(path.read_text()).body
        if isinstance(node, ast.ClassDef) and node.name == "GPUModelRunner"
    )
    execute = next(
        node
        for node in runner.body
        if isinstance(node, ast.FunctionDef) and node.name == "execute_model"
    )
    (block,) = [
        node
        for node in execute.body
        if isinstance(node, ast.If)
        and ast.unparse(node.test) == "not self.is_first_pp_rank"
    ]
    return compile(ast.Module([block], type_ignores=[]), str(path), "exec")


def _pp_rank_transfer(rank, rendezvous, tp_size):
    from vllm.distributed.parallel_state import GroupCoordinator
    from vllm.sequence import IntermediateTensors
    from vllm.v1.attention.ops import shardq

    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=2 * tp_size
    )
    try:
        stage, tp_rank = divmod(rank, tp_size)
        stages = [list(range(tp_size)), list(range(tp_size, 2 * tp_size))]
        lanes = list(zip(*stages))
        groups = [dist.new_group(ranks) for ranks in [*stages, *lanes]]
        pp = object.__new__(GroupCoordinator)
        pp.world_size = 2
        pp.rank_in_group = stage
        pp.ranks = lanes[tp_rank]
        pp.device_group = pp.cpu_group = groups[2 + tp_rank]
        pp.use_cpu_custom_send_recv = False
        tp = _GlooTP(stages[stage], tp_rank, groups[stage])
        shardq.get_tp_group = lambda: tp
        backend = "v1/attention/backends/mla/flashmla_sparse.py"
        context = SimpleNamespace(attn_metadata=None)
        model = SimpleNamespace(_pp_topk_producer="producer")
        export = _applied_function(
            "model_executor/models/deepseek_v2.py",
            "_export_pp_topk",
            owner="GlmMoeDsaForCausalLM",
            torch=torch,
            get_tp_group=lambda: tp,
            get_forward_context=lambda: context,
        )
        copy = _applied_function("model_executor/models/utils.py", "copy_pp_buffers")
        receive_block = _mrv2_receive_block()
        balanced = tuple((owner, 2 * tp_size - 1 - owner) for owner in range(tp_size))
        ragged = (*balanced[:-1], (*balanced[-1], 2 * tp_size))
        for decodes, owners, padding in [
            (1, (), 0),
            (1, (), 2),
            (tp_size, (), 0),
            (0, balanced, 0),
            (0, ragged, 0),
            (2, ragged, tp_size - 2),
        ]:
            live = decodes + sum(map(len, owners))
            rows = live + padding
            width = 2048
            columns = torch.arange(width, dtype=torch.int32)
            base = torch.arange(rows, dtype=torch.int32)[:, None] * width
            sources = [base + columns.roll(owner) for owner in range(tp_size)]
            wire_rows = rows + (-rows % tp_size) if owners else rows
            expected = torch.full((wire_rows, width), -1, dtype=torch.int32)
            expected[:rows] = sources[0]
            plan = None
            compact = sources[tp_rank].clone()
            if owners:
                expected[live:] = -1
                counts = list(map(len, owners))
                plan = shardq.ShardQMetadata(
                    decodes,
                    counts,
                    torch.tensor(
                        [token for positions in owners for token in positions]
                    ),
                    torch.tensor([0, *counts]).cumsum(0),
                )
                for owner, positions in enumerate(owners):
                    indices = torch.tensor(positions) + decodes
                    expected[indices] = sources[owner][indices]
                local = torch.tensor(owners[tp_rank]) + decodes
                compact.fill_(-77)
                compact[:decodes] = sources[tp_rank][:decodes]
                compact[decodes : decodes + len(local)] = sources[tp_rank][local]
            if stage == 0:
                metadata = {
                    "unrelated": object(),
                    "producer": SimpleNamespace(shardq=plan),
                }
                if rows == 1:
                    metadata = None
                context.attn_metadata = [metadata] if padding else metadata
                exported = export(model, compact)
                assert torch.equal(exported, expected)
                with patch.object(dist, "isend", wraps=dist.isend) as posted:
                    pp.send_tensor_dict(
                        {"topk_indices": exported, "hidden_states": base.float()},
                        all_gather_group=tp,
                    )
                chunks = [
                    call.args[0]
                    for call in posted.call_args_list
                    if call.args[0].dtype == torch.int32
                ]
                assert len(chunks) == 1
                assert chunks[0].nbytes * tp.world_size == expected.nbytes
                if plan is not None:
                    lane_rows = wire_rows // tp_size
                    assert chunks[0].numel() == lane_rows * width
                    assert torch.equal(
                        chunks[0].reshape(lane_rows, width),
                        expected.narrow(0, tp_rank * lane_rows, lane_rows),
                    )
                else:
                    assert torch.equal(
                        chunks[0], expected.flatten().chunk(tp_size)[tp_rank]
                    )
                continue
            received, handles, finish = pp.irecv_tensor_dict(all_gather_group=tp)
            for handle in handles:
                handle.wait()
            for callback in finish:
                callback()
            assert torch.equal(received["hidden_states"], base)
            assert torch.equal(received["topk_indices"], expected)
            staging = torch.full((wire_rows + 1, width), -77, dtype=torch.int32)
            model_inputs = {}
            exec(
                receive_block,
                {
                    "self": SimpleNamespace(
                        is_first_pp_rank=False,
                        intermediate_tensors=IntermediateTensors(
                            {
                                "topk_indices": staging,
                                "hidden_states": torch.empty_like(base.float()),
                            }
                        ),
                    ),
                    "input_batch": SimpleNamespace(num_tokens_after_padding=rows),
                    "model_inputs": model_inputs,
                    "dummy_run": False,
                    "intermediate_tensors": IntermediateTensors(received),
                    "IntermediateTensors": IntermediateTensors,
                },
            )
            trimmed = model_inputs["intermediate_tensors"]
            assert torch.equal(trimmed["topk_indices"], expected[:rows])
            assert torch.all(staging[rows:] == -77)
            buffer = torch.empty((rows, width), dtype=torch.int32)
            copy(trimmed, {"topk_indices": buffer})
            assert torch.equal(buffer, expected[:rows])
            if plan is not None:
                owner_meta = SimpleNamespace(pp_topk_rows=None)
                plan.attn_metadata = owner_meta
                parent = SimpleNamespace(shardq=plan)
                build = _applied_function(
                    backend,
                    "build",
                    owner="MUSAFlashMLASparseMetadataBuilder",
                    package="vllm_musa",
                    super=lambda parent=parent: SimpleNamespace(
                        build=lambda *_: parent
                    ),
                )
                build(
                    SimpleNamespace(reads_full_topk=True, head_major_output=False),
                    0,
                    object(),
                )
                reader = _applied_function(
                    backend,
                    "_forward_fp8_kv_mixed_batch",
                    owner="MUSAFlashMLASparseImpl",
                    package="vllm_musa",
                    super=lambda: SimpleNamespace(
                        _forward_fp8_kv_mixed_batch=lambda *args: args[2]
                    ),
                )
                impl = SimpleNamespace(topk_indices_buffer=buffer, reads_full_topk=True)
                selected = reader(impl, None, None, buffer[: len(local)], owner_meta)
                assert torch.equal(selected, expected[local])
                impl.reads_full_topk = False
                compact = buffer[: len(local)]
                assert reader(impl, None, None, compact, owner_meta) is compact
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("tp_size", [2, 4, 8])
def test_canonical_topk_over_stock_pp_wire(tmp_path, tp_size):
    torch.multiprocessing.start_processes(
        _pp_rank_transfer,
        args=((tmp_path / "pp").as_uri(), tp_size),
        nprocs=2 * tp_size,
        start_method="fork",
    )


@pytest.fixture
def dsv4():
    from vllm.config import AttentionConfig, CUDAGraphMode

    return SimpleNamespace(
        attention_config=AttentionConfig(sparse_mla_shard_q=True),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=8,
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
        ),
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=1),
        kernel_config=SimpleNamespace(enable_jit_warmup=False),
        model_config=SimpleNamespace(max_model_len=8192),
    )


def _dsv4_method(name, owner="DeepseekV4Indexer", **bindings):
    return _applied_function(
        "models/deepseek_v4/attention.py",
        name,
        owner=owner,
        current_platform=SimpleNamespace(is_musa=lambda: True),
        **bindings,
    )


def test_dsv4_indexer_admission(dsv4, monkeypatch):
    from vllm.v1.attention.backends.mla import indexer

    from vllm_musa.kernels.deepseek_v4_shardq import configure_shardq

    monkeypatch.setattr(indexer, "_is_musa_platform", lambda: True)
    dsv4.model_config.hf_text_config = SimpleNamespace(model_type="deepseek_v4")
    allowed = indexer.tp_prefill_row_sharding_supported
    dsv4.attention_config.sparse_mla_shard_q = False
    assert not allowed(dsv4, 1, False, 8)
    dsv4.attention_config.sparse_mla_shard_q = True
    assert not allowed(dsv4, 1, False, 8)
    idx = SimpleNamespace(vllm_config=dsv4, k_cache=SimpleNamespace())
    configure_shardq(idx)
    assert idx.shardq_compact_query and idx.k_cache.gather_shardq_topk
    dsv4.attention_config.hisparse_config = object()
    disabled = SimpleNamespace(
        vllm_config=dsv4, k_cache=SimpleNamespace(), shardq_compact_query=False
    )
    configure_shardq(disabled)
    assert not disabled.shardq_compact_query
    dsv4.model_config.hf_text_config = SimpleNamespace(
        model_type="deepseek_mtp", architectures=["DeepSeekV4MTPModel"]
    )
    assert not allowed(dsv4, 1, False, 8)
    dsv4.model_config.hf_text_config = SimpleNamespace(model_type="glm_moe_dsa")
    assert allowed(dsv4, 1, False, 8)


def _dsv4_indexer(config, native=True, fp4=False):
    from vllm_musa import optimization_contract as contract

    model = SimpleNamespace(
        index_topk=512, index_n_heads=2, index_head_dim=128, qk_rope_head_dim=64
    )
    init = _dsv4_method(
        "__init__",
        super=Mock(),
        torch=Mock(),
        logger=Mock(),
        MXFP4_BLOCK_SIZE=32,
        dsa_indexer_uses_fp4=lambda _: fp4,
        get_max_prefill_buffer_size=lambda _: 8192,
        ReplicatedLinear=Mock(),
        DeepseekV4IndexerCache=SimpleNamespace,
        DeepseekCompressor=Mock(),
        SparseAttnIndexer=Mock(),
    )
    idx = SimpleNamespace()
    with (
        patch.object(contract, "resolve_optimization_contract") as resolve,
        patch.object(contract.policy, "exact_indexer_materialization_mode"),
    ):
        resolve.return_value.prefers.return_value = native
        init(idx, config, model, 4096, 1536, None, object(), None, compress_ratio=4)
    return idx


@pytest.mark.parametrize("native,fp4", [(True, False), (False, False), (True, True)])
def test_dsv4_constructor_wires_only_native_fp8(dsv4, native, fp4):
    assert _dsv4_indexer(dsv4, native, fp4).shardq_compact_query is (native and not fp4)


def test_dsv4_shardq_compacts_only_index_query(monkeypatch):
    from typing import Any, cast

    from vllm.config import CUDAGraphMode as Mode

    rows = torch.tensor([0, 2, 5])
    meta = SimpleNamespace(
        prefill=SimpleNamespace(shardq_gather_indices=rows), decode=None
    )
    ctx = SimpleNamespace(attn_metadata={"k": meta}, cudagraph_runtime_mode=Mode.NONE)
    select = _dsv4_method(
        "_shardq_query_rows",
        torch=torch,
        CUDAGraphMode=Mode,
        Any=Any,
        cast=cast,
        get_forward_context=lambda: ctx,
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    idx = SimpleNamespace(
        k_cache=SimpleNamespace(prefix="k"), shardq_compact_query=True
    )
    assert select(idx) is rows
    ctx.cudagraph_runtime_mode = Mode.FULL
    assert select(idx) is None


def test_dsv4_exchange_skips_unsharded_steps_and_profiles_workspace(dsv4, monkeypatch):
    from vllm_musa.kernels import deepseek_v4_shardq as impl

    idx = SimpleNamespace(
        vllm_config=dsv4,
        k_cache=SimpleNamespace(prefix="k", gather_shardq_topk=True),
        topk_indices_buffer=torch.empty(4096, 512, device="meta"),
        topk_tokens=512,
    )
    ctx = SimpleNamespace(attn_metadata={"k": SimpleNamespace(prefill=None)})
    monkeypatch.setattr(impl, "get_forward_context", lambda: ctx)
    with patch.object(torch.Tensor, "new_empty") as allocate:
        impl.exchange_shardq_topk(idx)
        allocate.assert_not_called()
        ctx.attn_metadata = None
        impl.exchange_shardq_topk(idx)
        allocate.assert_called_once_with((4096, 512))


def test_dsv4_exchange_restores_ragged_topk_across_layers(monkeypatch):
    import numpy as np
    from vllm.v1.attention.ops.shardq import ShardQSplit

    from vllm_musa.kernels import deepseek_v4_shardq as impl

    split = ShardQSplit(1, np.array([0, 2, 1]), np.array([2, 1]))
    prefill = SimpleNamespace(shardq_split=split, shardq_rows=None)
    ctx = SimpleNamespace(attn_metadata={"k": SimpleNamespace(prefill=prefill)})
    buf = torch.full((4, 3), -1, dtype=torch.int32)
    idx = SimpleNamespace(
        k_cache=SimpleNamespace(prefix="k", gather_shardq_topk=True),
        topk_indices_buffer=buf,
        topk_tokens=2,
        indexer_op=Mock(),
    )

    def gather(local, dim, sizes):
        assert local.is_contiguous() and dim == 0 and sizes == [2, 1]
        return torch.cat((local, other))

    group = SimpleNamespace(rank_in_group=0, all_gatherv=gather)
    monkeypatch.setattr(impl, "get_tp_group", lambda: group)
    monkeypatch.setattr(impl, "get_forward_context", lambda: ctx)
    run = _dsv4_method("_sparse_indexer_and_attn", "DeepseekV4Attention")
    seen = []
    model = SimpleNamespace(
        indexer=idx, forward_mqa=lambda *args: seen.append(buf.clone())
    )
    for layer in range(2):
        buf[1:3, :2] = torch.tensor([[0, 1], [4, 5]]) + layer
        other = torch.tensor([[2, 3]], dtype=buf.dtype) + layer
        run(model, None, object(), None, object(), None, None, None, None)
        assert torch.equal(seen[layer][1:, :2], torch.arange(6).view(3, 2) + layer)
        assert (buf[0] == -1).all() and (buf[:, 2] == -1).all()


@pytest.mark.parametrize(
    "keys,sharded,rows", [(65536, False, 4), (65537, False, 2), (65537, True, 4)]
)
def test_dsv4_long_prefill_does_not_repartition_shardq(
    keys, sharded, rows, monkeypatch
):
    from vllm_musa.kernels import sparse_attn_indexer as ops

    chunk = SimpleNamespace(
        num_reqs=1,
        total_seq_lens=keys,
        block_table=torch.arange(1025).view(1, -1),
        cu_seqlen_ks=torch.zeros(4, dtype=torch.int32),
        cu_seqlen_ke=torch.arange(keys - 3, keys + 1),
    )
    plan = Mock(side_effect=StopIteration)
    monkeypatch.setattr(
        ops, "get_tp_group", lambda: SimpleNamespace(world_size=2, rank_in_group=0)
    )
    monkeypatch.setattr(
        ops, "_musa_sparse_indexer_materialized_prefill_chunk_rows", plan
    )
    mode = ops.ExactIndexerMaterializationMode.DEEPSEEK_V4
    materialize = ops._musa_try_fill_prefill_topk_from_materialized_logits
    q, kv, w = torch.empty(4, 2, 128), torch.empty(1025, 64, 1), torch.empty(4, 2)
    out = torch.empty(4, 2, dtype=torch.int32)
    with pytest.raises(StopIteration):
        materialize(q, kv, w, chunk, out, 2, mode, row_sharded=sharded)
    plan.assert_called_once_with(rows, keys, mode=mode)


@pytest.mark.parametrize("limit", [4096, 8192])
@pytest.mark.parametrize("capture", [False, True])
def test_indexer_native_limit_checks_capacity_before_live_lengths(
    limit, capture, monkeypatch
):
    from vllm_musa.kernels import sparse_attn_indexer as ops

    monkeypatch.setattr(
        ops, "_musa_sparse_indexer_is_current_stream_capturing", lambda: capture
    )
    fits = ops._musa_decode_seq_len_fits_native_contract
    cache = torch.empty(1, 64)
    decode = SimpleNamespace(
        block_table=torch.empty(1, limit // 64 + 1), seq_lens=torch.tensor([1])
    )
    if capture:
        decode.seq_lens = Mock(reshape=Mock(side_effect=AssertionError("host sync")))
    assert not fits(decode, cache, limit)
    decode.block_table = decode.block_table[:, :-1]
    assert fits(decode, cache, limit)
