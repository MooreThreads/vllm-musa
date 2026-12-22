# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check the QSA fused prepare contract at graph warmup and model forward."""

from __future__ import annotations

import ast
import inspect
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
NVIDIA = ROOT / "third_party/vllm/vllm/models/qwen4_exp/nvidia"
PREPARE = ROOT / "vllm_musa/kernels/qsa_prepare.py"


def test_fused_prepare_excludes_null_and_out_of_range_ring_blocks():
    mask = next(
        node.value
        for node in ast.walk(ast.parse(PREPARE.read_text()))
        if isinstance(node, ast.Assign)
        and ast.unparse(node.targets[0]) == "state_block_valid"
    )
    predicate = compile(ast.Expression(mask), str(PREPARE), "eval")
    for block in (-1, 0, 1, 3, 4):
        inputs = {"state_block": block, "num_state_blocks": 4}
        assert eval(predicate, inputs) == (0 < block < 4)


@pytest.mark.parametrize(
    "musa,cache_dtype,supports_fp8,expected",
    [
        (True, "bfloat16", False, True),
        (True, "fp8", True, True),
        (True, "fp8_e4m3", False, False),
        (True, "nvfp4", True, False),
        (False, "nvfp4", True, True),
    ],
)
def test_fused_prepare_cache_layout(musa, cache_dtype, supports_fp8, expected):
    tree = ast.parse((NVIDIA / "qsa.py").read_text())
    gate = next(
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and ast.unparse(node.targets[0]) == "self.use_fused_qsa_prepare"
    )
    layer = SimpleNamespace(
        use_fused_qk_norm_rope_gate=True,
        indexer=SimpleNamespace(use_fused_pre_indexer=True),
        kv_cache_dtype=cache_dtype,
        impl=SimpleNamespace(is_nvfp4=cache_dtype == "nvfp4"),
    )
    platform = SimpleNamespace(is_musa=lambda: musa, supports_fp8=lambda: supports_fp8)
    namespace = {"current_platform": platform, "self": layer}
    assert eval(compile(ast.Expression(gate), "qsa.py", "eval"), namespace) is expected
    layer.indexer.use_fused_pre_indexer = False
    assert not eval(compile(ast.Expression(gate), "qsa.py", "eval"), namespace)


@pytest.mark.parametrize("path", [PREPARE, NVIDIA / "qsa_indexer.py"])
def test_warmup_and_forward_bind_to_musa_prepare(path):
    definition = next(
        node
        for node in ast.parse(PREPARE.read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name == "qsa_prepare"
    )
    namespace = {}
    exec(compile(ast.Module([definition], []), str(PREPARE), "exec"), namespace)
    prepare = namespace["qsa_prepare"]
    call = next(
        node
        for node in ast.walk(ast.parse(path.read_text()))
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "qsa_prepare"
    )
    keywords = {item.arg: None for item in call.keywords}
    arguments = inspect.signature(prepare).bind(*([None] * len(call.args)), **keywords)
    if path == PREPARE:
        arguments.apply_defaults()
        assert arguments.arguments["main_nvfp4"] is False
    else:
        assert "main_nvfp4" in keywords
    arguments.arguments["main_nvfp4"] = True
    with pytest.raises(NotImplementedError, match="NVFP4"):
        prepare(*arguments.args, **arguments.kwargs)
