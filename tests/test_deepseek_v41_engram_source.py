from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

ENGRAM = (
    Path(__file__).resolve().parents[1]
    / "third_party/vllm/vllm/models/deepseek_v41/common/engram.py"
)


@pytest.mark.parametrize(
    "musa,tp,dp,sequence_parallel,local_heads,row_parallel",
    [
        (True, 2, 1, False, 4, True),
        (True, 1, 1, False, 8, False),
        (True, 2, 2, False, 4, False),
        (True, 2, 1, True, 4, False),
        (True, 3, 1, False, 3, False),
        (False, 2, 1, False, 4, False),
    ],
)
def test_engram_projection_matches_staged_heads(
    musa, tp, dp, sequence_parallel, local_heads, row_parallel
):
    tree = ast.parse(ENGRAM.read_text())
    layer = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "Engram"
    )
    layer.body = [
        method
        for method in layer.body
        if isinstance(method, ast.FunctionDef)
        and method.name in {"__init__", "_create_wkv", "embed"}
    ]
    config = SimpleNamespace(hidden_size=128, hc_mult=4, rms_norm_eps=1e-6)
    layout = SimpleNamespace(max_ngram_size=3, n_heads=4, head_dim=32)
    table = SimpleNamespace(
        tp_size=tp, dp_size=dp, n_hash_cols=8, part_n_hash_cols=local_heads
    )
    columns, rows = Mock(), Mock()
    gather = Mock(return_value=np.empty((2, tp * local_heads, 32)))
    namespace = {
        "nn": SimpleNamespace(Module=object, Parameter=Mock()),
        "torch": SimpleNamespace(empty=Mock(), bfloat16=object()),
        "current_platform": SimpleNamespace(is_musa=lambda: musa),
        "get_current_vllm_config": Mock(),
        "ColumnParallelLinear": columns,
        "RowParallelLinear": rows,
        "tensor_model_parallel_all_gather": gather,
    }
    exec(compile(ast.Module([layer], []), str(ENGRAM), "exec"), namespace)
    cls = namespace["Engram"]
    cls._create_embedding = Mock(return_value=table)
    cls._init_staging = Mock()
    instance = cls(config, None, layout, 0, sequence_parallel, "layer.engram")
    assert instance.wkv_row_parallel is row_parallel
    assert columns.call_count + rows.call_count == 1
    projection = rows if row_parallel else columns
    assert instance.wkv is projection.return_value
    assert projection.call_args.args == (256, 640)
    assert projection.call_args.kwargs["prefix"] == "layer.engram.wkv"
    if row_parallel:
        assert projection.call_args.kwargs["input_is_parallel"]
    else:
        assert projection.call_args.kwargs["disable_tp"] is sequence_parallel
    if sequence_parallel:
        return
    staged = np.empty((2, local_heads, 32))
    instance._ready_rows = Mock(return_value=staged)
    instance._gather_columns = None
    embedded = instance.embed(np.zeros((2, 8)))
    if row_parallel:
        assert embedded is staged
    else:
        assert embedded.shape == (2, 8, 32)
    assert gather.call_count == int(tp > 1 and not row_parallel)
