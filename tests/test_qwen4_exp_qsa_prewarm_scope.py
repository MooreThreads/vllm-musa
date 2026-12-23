# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check the QSA fused prepare contract and MUSA TileLang prewarm scope."""

from __future__ import annotations

import ast
import inspect
import sys
import types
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


def test_prewarm_compiles_prefill_only(monkeypatch):
    torch = pytest.importorskip("torch")
    calls = []

    def prewarm(*args, **kwargs) -> None:
        calls.append((args, kwargs))

    module = types.ModuleType("vllm_musa.jit_kernel.tilelang.qsa_sparse_attn_v2")
    module.prewarm_qsa_kernels = prewarm
    monkeypatch.setitem(
        sys.modules, "vllm_musa.jit_kernel.tilelang.qsa_sparse_attn_v2", module
    )

    # qsa imports the layer module back, so load the model module first.
    pytest.importorskip("vllm.models.qwen4_exp.nvidia.model")
    from vllm.models.qwen4_exp.nvidia.qsa import Qwen4ExpQSAAttention
    from vllm.platforms import current_platform

    monkeypatch.setattr(current_platform, "is_musa", lambda: True)
    layer = SimpleNamespace(
        num_heads=32,
        num_kv_heads=2,
        head_dim=128,
        indexer=SimpleNamespace(output_width=512),
        kv_cache_torch_dtype=torch.bfloat16,
    )
    vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(cudagraph_capture_sizes=[1, 2, 4, 8]),
        cache_config=SimpleNamespace(block_size=16),
        scheduler_config=SimpleNamespace(max_num_seqs=256),
    )

    Qwen4ExpQSAAttention._musa_prewarm_qsa_tilelang(layer, vllm_config)

    assert calls == [((16, 128, 512, 16, torch.bfloat16), {})]
