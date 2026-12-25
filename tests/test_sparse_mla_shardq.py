import ast
import os
import sys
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
    import vllm

    path = Path(vllm.__file__).parent / "v1/attention/backends/utils.py"
    split = next(
        node
        for node in ast.parse(path.read_text()).body
        if isinstance(node, ast.FunctionDef)
        and node.name == "split_decodes_and_prefills"
    )
    scope = {"torch": torch, "CommonAttentionMetadata": object}
    exec(compile(ast.Module([split], type_ignores=[]), str(path), "exec"), scope)
    with (
        patch.dict(
            sys.modules,
            {
                "vllm.v1.attention.backends.utils": SimpleNamespace(
                    split_decodes_and_prefills=scope[split.name]
                ),
                "vllm.v1.worker.ubatching": SimpleNamespace(
                    dbo_current_ubatch_id=Mock(
                        side_effect=AssertionError("unexpected DBO call")
                    )
                ),
            },
        ),
        patch(
            "vllm.platforms.interface.Platform.is_musa", create=True, return_value=False
        ),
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
    if enabled:
        copy_to_gpu = _applied_function(
            "v1/utils.py", "copy_to_gpu", owner="CpuGpuBuffer", PIN_MEMORY=False
        )

        def cpu_buffer(size):
            host = torch.empty(size, dtype=torch.int32)
            buffer = SimpleNamespace(cpu=host, gpu=torch.empty_like(host))
            buffer.copy_to_gpu = copy_to_gpu.__get__(buffer)
            return buffer

        builder.shardq_gather_indices = cpu_buffer(common.num_actual_tokens)
        builder.shardq_query_start_loc = cpu_buffer(common.num_reqs + 1)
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
    else:
        assert prefill.shardq_gather_indices is None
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
    for enabled, expected in ((False, tokens), (True, local), (False, tokens)):
        metadata.prefill = (
            owner
            if enabled
            else SimpleNamespace(chunks=[chunk(total)], shardq_gather_indices=None)
        )
        func(
            query,
            writer,
            pages,
            query,
            weights,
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


@pytest.mark.parametrize(
    "disabled_by",
    [None, "non_native", "fp4", "pynccl", "policy", "platform", "no_indexer"],
)
def test_v4_indexer_enables_shardq_on_both_query_and_cache(disabled_by):
    from vllm import envs

    from vllm_musa import optimization_contract as contract

    init = _applied_function(
        "models/deepseek_v4/attention.py",
        "__init__",
        owner="DeepseekV4Indexer",
        current_platform=SimpleNamespace(is_musa=lambda: True),
        super=Mock(),
        torch=Mock(),
        logger=Mock(),
        MXFP4_BLOCK_SIZE=32,
        dsa_indexer_uses_fp4=lambda _: disabled_by == "fp4",
        get_max_prefill_buffer_size=lambda _: 8192,
        ReplicatedLinear=Mock(),
        DeepseekV4IndexerCache=SimpleNamespace,
        DeepseekCompressor=Mock(),
        SparseAttnIndexer=lambda *a, **kw: SimpleNamespace(**kw),
    )
    config = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=8192),
        kernel_config=SimpleNamespace(enable_jit_warmup=False),
        scheduler_config=SimpleNamespace(max_num_seqs=8),
    )
    model = SimpleNamespace(
        index_topk=512, index_n_heads=2, index_head_dim=128, qk_rope_head_dim=64
    )
    indexer = SimpleNamespace()
    attn = SimpleNamespace(padded_heads=64, PREFILL_CHUNK_SIZE=8192)

    def init_base(config):
        init(indexer, config, model, 4096, 1536, None, object(), None, compress_ratio=4)
        assert not indexer.shardq_compact_query
        attn.indexer = None if disabled_by == "no_indexer" else indexer

    init_flashmla = _applied_function(
        "models/deepseek_v4/nvidia/flashmla.py",
        "__init__",
        owner="DeepseekV4FlashMLAAttention",
        super=lambda: SimpleNamespace(__init__=init_base),
        current_platform=SimpleNamespace(is_musa=lambda: disabled_by != "platform"),
        compute_fp8_einsum_recipe=lambda: (None, None),
    )
    with (
        patch.object(envs, "VLLM_DISABLE_PYNCCL", disabled_by == "pynccl"),
        patch.object(contract, "resolve_optimization_contract") as resolve,
        patch.object(
            contract.policy,
            "deepseek_v4_indexer_shardq_enabled",
            return_value=disabled_by != "policy",
        ),
    ):
        resolve.return_value.prefers.return_value = disabled_by != "non_native"
        init_flashmla(attn, config)
    assert indexer.shardq_compact_query is (disabled_by is None)
    assert getattr(indexer.k_cache, "use_shardq", False) is (disabled_by is None)


@pytest.mark.parametrize(
    "step", ["prefill", "disabled", "full_graph", "capturing", "padded", "decode"]
)
def test_v4_indexer_projects_only_eligible_rows_but_compresses_all(step, monkeypatch):
    from functools import partial
    from typing import Any, cast

    from vllm.config import CUDAGraphMode

    rows = torch.tensor([0, 1, 4])
    meta = SimpleNamespace(
        max_seq_len=8192,
        prefill=None
        if step == "decode"
        else SimpleNamespace(shardq_gather_indices=rows),
        decode=SimpleNamespace(requires_padding=step == "padded"),
    )
    ctx = SimpleNamespace(
        attn_metadata={"k": meta},
        cudagraph_runtime_mode=(
            CUDAGraphMode.FULL if step == "full_graph" else CUDAGraphMode.NONE
        ),
    )
    monkeypatch.setattr(
        torch.cuda, "is_current_stream_capturing", lambda: step == "capturing"
    )
    bindings = dict(
        owner="DeepseekV4Indexer",
        get_forward_context=lambda: ctx,
        cast=cast,
        Any=Any,
        torch=torch,
        CUDAGraphMode=CUDAGraphMode,
    )
    source = "models/deepseek_v4/attention.py"
    select = _applied_function(source, "_shardq_query_rows", **bindings)
    positions = torch.arange(5)
    qr = positions[:, None].float()
    weights = qr + 10
    compressor = Mock()
    indexer = SimpleNamespace(
        compressor=compressor,
        k_cache=SimpleNamespace(prefix="k"),
        shardq_compact_query=step != "disabled",
        compress_ratio=4,
        topk_tokens=512,
        _wq_b_proj=lambda q, scale: q * scale,
        n_head=1,
        head_dim=1,
        softmax_scale=1.0,
        use_fp4_kv=False,
        ln_events=[0, 1],
    )
    indexer._shardq_query_rows = partial(select, indexer)
    forward = _applied_function(
        source,
        "forward",
        **bindings,
        _musa_deepseek_v4_aux_overlap=lambda: False,
        current_platform=SimpleNamespace(is_musa=lambda: True),
        maybe_execute_in_parallel=lambda q, k, *a, **kw: (q(), k()),
        fused_indexer_q_rope_quant=lambda p, q, cache, w, *a, **kw: (q, w + p[:, None]),
    )
    rotary = SimpleNamespace(cos_sin_cache=None)
    q, _, w = forward(indexer, qr, qr, qr, weights, positions, rotary, qr + 1)
    expected = rows if step == "prefill" else positions
    assert torch.equal(q.flatten(), (qr * (qr + 1))[expected].flatten())
    assert torch.equal(w, (weights + positions[:, None])[expected])
    compressor.assert_called_once_with(qr, positions, rotary)


def test_v4_indexer_skips_exchange_without_split():
    from vllm_musa.v1.attention.ops import shardq

    out = torch.arange(6).view(3, 2)
    with patch.object(shardq, "get_tp_group") as group:
        shardq.exchange_shardq_topk(SimpleNamespace(shardq_split=None), out, 2)
    group.assert_not_called()
    assert torch.equal(out.flatten(), torch.arange(6))


@pytest.mark.parametrize("sharded, expected_rows", [(False, 2), (True, 4)])
def test_v4_long_prefill_does_not_repartition_shardq(sharded, expected_rows):
    from vllm_musa.optimization_contract import (
        deepseek_v4_long_prefill_tp_partition_min_seq_len as threshold,
    )
    from vllm_musa.optimization_contract.policy import ExactIndexerMaterializationMode

    keys = threshold() + 1
    prefill = SimpleNamespace(
        shardq_gather_indices=torch.arange(4) if sharded else None
    )
    ctx = SimpleNamespace(attn_metadata={"k": SimpleNamespace(prefill=prefill)})
    chunk = SimpleNamespace(
        num_reqs=1,
        total_seq_lens=keys,
        block_table=torch.arange((keys + 63) // 64).view(1, -1),
        cu_seqlen_ks=torch.zeros(4, dtype=torch.int32),
        cu_seqlen_ke=torch.arange(keys - 3, keys + 1),
    )
    # Stop at tile planning, before the device kernels or the TP gather.
    plan = Mock(side_effect=StopIteration)
    materialize = _applied_function(
        "kernels/sparse_attn_indexer.py",
        "_musa_try_fill_prefill_topk_from_materialized_logits",
        package="vllm_musa",
        torch=torch,
        ExactIndexerMaterializationMode=ExactIndexerMaterializationMode,
        get_tp_group=lambda: SimpleNamespace(world_size=2, rank_in_group=0),
        get_forward_context=lambda: ctx,
        deepseek_v4_long_prefill_tp_partition_min_seq_len=threshold,
        _musa_sparse_indexer_materialized_prefill_chunk_rows=plan,
    )
    mode = ExactIndexerMaterializationMode.DEEPSEEK_V4
    q, kv, w = torch.empty(4, 2, 128), torch.empty(1, 64, 1), torch.empty(4, 2)
    with pytest.raises(StopIteration):
        materialize(q, kv, w, chunk, torch.empty(4, 2, dtype=torch.int32), 2, mode)
    plan.assert_called_once_with(expected_rows, keys, mode=mode)


@pytest.mark.parametrize("compact", [True, False])
def test_v4_indexer_restores_topk_in_token_order(compact, monkeypatch):
    import numpy as np
    from vllm.v1.attention.ops.shardq import ShardQSplit

    from vllm_musa.optimization_contract.policy import ExactIndexerMaterializationMode
    from vllm_musa.v1.attention.ops import shardq

    split = ShardQSplit(1, np.array([0, 3, 4, 1, 2]), np.array([3, 2]))
    rows = torch.tensor([0, 1, 4, 5])
    prefill = SimpleNamespace(
        shardq_gather_indices=rows,
        shardq_split=split,
        shardq_rows=None,
        chunks=[SimpleNamespace(token_start=1, token_end=4)],
    )
    meta = SimpleNamespace(
        prefill=prefill,
        num_prefills=1,
        num_decode_tokens=1,
        num_decodes=0,
    )
    ctx = SimpleNamespace(attn_metadata={"k": meta})
    expected = torch.arange(12, dtype=torch.int32).reshape(6, 2)

    def gather(local, dim, sizes):
        assert sizes == [3, 2] and torch.equal(local, expected[rows[1:]])
        return torch.cat((local, expected[2:4]), dim=dim)

    monkeypatch.setattr(
        shardq,
        "get_tp_group",
        lambda: SimpleNamespace(rank_in_group=0, all_gatherv=gather),
    )

    def score(q, pages, weights, chunk, out, *args, **kw):
        assert torch.equal(q, weights)
        out.copy_(q)
        return True

    run = _applied_function(
        "kernels/sparse_attn_indexer.py",
        "_musa_fill_exact_sparse_indexer_indices",
        package="vllm_musa",
        torch=torch,
        ExactIndexerMaterializationMode=ExactIndexerMaterializationMode,
        DeepseekV32IndexerMetadata=SimpleNamespace,
        _resolve_layer_name=str,
        PrefillRowShard=SimpleNamespace(from_metadata=lambda *_: None),
        get_forward_context=lambda: ctx,
        _musa_try_fill_all_sparse_indexer_indices=lambda *_: False,
        _musa_sparse_indexer_is_current_stream_capturing=lambda: False,
        _musa_try_fill_prefill_topk_from_indexer_cache_native=score,
    )
    q = expected[rows] if compact else expected
    out = torch.empty_like(expected)
    run(
        expected,
        "k",
        None,
        q,
        q,
        2,
        128,
        8192,
        out,
        False,
        ExactIndexerMaterializationMode.DEEPSEEK_V4,
    )
    assert (out[0] == -1).all()
    assert torch.equal(out[1:], expected[1:])
