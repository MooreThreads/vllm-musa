import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("requested", [None, False, True], ids=["default", "off", "on"])
@pytest.mark.parametrize("supported", [False, True])
def test_builder_respects_schedule_default_and_contract(requested, supported):
    source = ROOT / "third_party/vllm/vllm/v1/attention/backends/mla/indexer.py"
    tree = ast.parse(source.read_text())
    (expression,) = [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(
            isinstance(t, ast.Attribute) and t.attr == "reuse_prefill_schedule"
            for t in node.targets
        )
        and isinstance(node.value, ast.BoolOp)
    ]
    if requested is None:
        config_source = ROOT / "third_party/vllm/vllm/config/attention.py"
        (default,) = (
            field.value
            for cls in ast.parse(config_source.read_text()).body
            if isinstance(cls, ast.ClassDef) and cls.name == "AttentionConfig"
            for field in cls.body
            if isinstance(field, ast.AnnAssign)
            and isinstance(field.target, ast.Name)
            and field.target.id == "sparse_indexer_reuse_prefill_schedule"
        )
        requested = ast.literal_eval(default)
        assert requested is True
    config = SimpleNamespace(
        attention_config=SimpleNamespace(
            sparse_indexer_reuse_prefill_schedule=requested
        )
    )
    namespace = dict(
        self=SimpleNamespace(vllm_config=config),
        contract=SimpleNamespace(prefers=lambda _: supported),
        OptimizationFeature=SimpleNamespace(SPARSE_INDEXER_PREFILL_SCHEDULE=1),
    )
    assert eval(
        compile(ast.Expression(expression), str(source), "eval"), namespace
    ) is (requested and supported)


@pytest.mark.parametrize(
    "enabled,rows,limit,mode,name,builds",
    [
        (True, 512, 8192, 0, "mate.deep_gemm", 1),
        (False, 512, 8192, 0, "mate.deep_gemm", 2),
        (True, 256, 8192, 0, "mate.deep_gemm", 1),
        (True, 511, 8192, 0, "mate.deep_gemm", 1),
        (True, 513, 8192, 0, "mate.deep_gemm", 2),
        (True, 512, 8191, 0, "mate.deep_gemm", 1),
        (True, 512, 8192, 1, "mate.deep_gemm", 2),
        (True, 512, 8192, 0, "deep_gemm", 2),
    ],
)
def test_provider_builds_metadata_but_always_scores(
    enabled, rows, limit, mode, name, builds
):
    source = ROOT / "vllm_musa/kernels/sparse_attn_indexer.py"
    node = next(
        item
        for item in ast.walk(ast.parse(source.read_text()))
        if getattr(item, "name", None) == "_musa_fill_with_deep_gemm_provider"
    )
    tensor = MagicMock()
    context = SimpleNamespace(cudagraph_runtime_mode=mode)
    musa = MagicMock()
    provider = MagicMock(__name__=name)
    schedules = [object() for _ in range(builds)]
    provider.get_paged_mqa_logits_metadata.side_effect = schedules
    namespace = dict(
        get_forward_context=lambda: context,
        CUDAGraphMode=SimpleNamespace(NONE=0),
        torch=SimpleNamespace(musa=musa),
        tp_partition_rows=False,
        work_rows=rows,
        total_seq_lens=limit,
        _MUSA_INDEXER_LOGITS_DTYPE="bf16-sentinel",
        materialized_chunk_rows=512,
        block_size=64,
        work_context_lens=tensor,
        work_q=tensor,
        work_weights=tensor,
        kv_paged=tensor,
        paged_block_table=tensor,
        q_quant=tensor,
        chunk=SimpleNamespace(
            token_start=5, paged_mqa_schedules={} if enabled else None
        ),
        _musa_fill_chunk_from_logits=lambda *args: True,
    )
    exec(
        compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"),
        namespace,
    )
    for _ in range(2):
        assert namespace[node.name](provider)
    assert provider.get_paged_mqa_logits_metadata.call_count == builds
    tiles = (rows + 511) // 512
    consumed = [call.args[5] for call in provider.fp8_paged_mqa_logits.call_args_list]
    assert consumed == (schedules * 2 if builds == tiles else schedules)
    assert all(
        call.kwargs["logits_dtype"] == "bf16-sentinel"
        for call in provider.fp8_paged_mqa_logits.call_args_list
    )
    if enabled and rows == 513:
        start = namespace["chunk"].token_start
        stream = musa.current_stream.return_value.musa_stream
        num_mps = int(provider.get_num_mps.return_value)
        assert namespace["chunk"].paged_mqa_schedules == {
            (start, start + 512, limit, 64, num_mps, stream): schedules[0],
            (start + 512, start + 513, limit, 64, num_mps, stream): schedules[1],
        }
    if enabled and builds == 1:
        stream = musa.current_stream.return_value
        stream.musa_stream = 123
        chunk = namespace["chunk"]
        original_start = chunk.token_start
        new_stream, new_rows = object(), object()
        provider.get_paged_mqa_logits_metadata.side_effect = [new_stream, new_rows]
        for start, expected in (
            (original_start, new_stream),
            (original_start + 1, new_rows),
            (original_start, new_stream),
        ):
            chunk.token_start = start
            assert namespace[node.name](provider)
            assert provider.fp8_paged_mqa_logits.call_args.args[5] is expected
        assert provider.get_paged_mqa_logits_metadata.call_count == builds + 2

        # TP slicing changes the query rows even when the schedule key matches.
        cached = chunk.paged_mqa_schedules.copy()
        namespace["tp_partition_rows"] = True
        fresh = [object(), object()]
        provider.get_paged_mqa_logits_metadata.side_effect = fresh
        for expected in fresh:
            assert namespace[node.name](provider)
            assert provider.fp8_paged_mqa_logits.call_args.args[5] is expected
        assert provider.get_paged_mqa_logits_metadata.call_count == builds + 4
        assert chunk.paged_mqa_schedules == cached


def test_split_requests_share_parent_schedule_cache():
    import dataclasses

    import torch

    source = ROOT / "third_party/vllm/vllm/v1/attention/backends/mla/indexer.py"
    node = next(
        n
        for n in ast.parse(source.read_text()).body
        if getattr(n, "name", None) == "DeepseekV32IndexerPrefillChunkMetadata"
    )
    scope = dict(torch=torch, dataclass=dataclasses.dataclass, field=dataclasses.field)
    exec(compile(ast.Module([node], []), str(source), "exec"), scope)
    chunk = scope[node.name](
        block_table=torch.tensor([[0], [1]]),
        cu_seqlen_ks=torch.tensor([0, 0, 3]),
        cu_seqlen_ke=torch.tensor([2, 3, 6]),
        cu_seq_lens=torch.tensor([0, 3, 6]),
        token_to_seq=torch.tensor([0, 0, 0, 1, 1, 1]),
        total_seq_lens=6,
        token_start=7,
        token_end=10,
        num_reqs=2,
        paged_mqa_schedules={},
    )
    source = ROOT / "vllm_musa/kernels/sparse_attn_indexer.py"
    split = next(
        n
        for n in ast.parse(source.read_text()).body
        if getattr(n, "name", None) == "_musa_split_prefill_chunk_per_request"
    )
    scope["dataclasses"] = dataclasses
    exec(compile(ast.Module([split], []), str(source), "exec"), scope)
    children = scope[split.name](chunk)
    assert [(c.token_start, c.token_end) for c in children] == [(7, 9), (9, 10)]
    assert all(c.paged_mqa_schedules is chunk.paged_mqa_schedules for c in children)
