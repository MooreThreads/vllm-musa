# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for Eagle/Eagle3/DFlash FULL draft CUDAGraphs."""

from __future__ import annotations

import ast
import bisect
from dataclasses import dataclass, replace
from enum import Enum
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SERIES_DIR = REPO_ROOT / "vllm_musa" / "patches" / "series"
PATCH_V2_RUNNER = (
    SERIES_DIR / "00-foundation/vllm/v1/worker/gpu/model_states/default.py.patch"
)


class _Mode(Enum):
    NONE = 0
    PIECEWISE = 1
    FULL = 2


@dataclass(frozen=True)
class _Descriptor:
    cg_mode: _Mode
    num_tokens: int


@dataclass(frozen=True)
class _DraftDescriptor(_Descriptor):
    num_speculative_tokens: int


@pytest.mark.parametrize("mode", [_Mode.NONE, _Mode.PIECEWISE, _Mode.FULL])
def test_draft_graph_specialization_uses_only_captured_shapes(mode: _Mode) -> None:
    spec_decode = REPO_ROOT / "third_party/vllm/vllm/v1/worker/gpu/spec_decode"
    path = spec_decode / "autoregressive/cudagraph_utils.py"
    tree = ast.parse(path.read_text())
    manager = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "SpeculatorCudaGraphManager"
    )
    method = next(
        node
        for node in manager.body
        if isinstance(node, ast.FunctionDef) and node.name == "specialize_spec_tokens"
    )
    namespace = {
        "CUDAGraphMode": _Mode,
        "SpeculatorBatchDescriptor": _DraftDescriptor,
        "replace": replace,
    }
    exec(
        compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"),
        namespace,
    )
    specialize = namespace["specialize_spec_tokens"]
    descriptor = _Descriptor(mode, 8)
    captured = _DraftDescriptor(_Mode.FULL, 8, 3)
    state = SimpleNamespace(graphs={captured: object()})
    if mode != _Mode.FULL:
        assert specialize(state, descriptor, 3) is descriptor
        return
    assert specialize(state, descriptor, 3) == captured
    assert specialize(state, descriptor, 4) == _DraftDescriptor(_Mode.NONE, 8, 4)
    assert specialize(state, _Descriptor(mode, 16), 3).cg_mode == _Mode.NONE
    state.graphs[descriptor] = object()
    assert specialize(state, descriptor, 4) is descriptor


def test_dflash_capture_grid_uses_requests_not_shared_token_sizes() -> None:
    package = REPO_ROOT / "third_party/vllm/vllm"
    speculator = (
        package / "v1/worker/gpu/spec_decode/dflash/speculator.py"
    ).read_text()
    assert "decode_query_lens={self.num_query_per_req: self.max_num_reqs}" in speculator
    assert "if wants_full and supports_full:" in speculator
    config = package / "config/compilation.py"
    function = next(
        node
        for node in ast.parse(config.read_text()).body
        if isinstance(node, ast.FunctionDef)
        and node.name == "decode_cudagraph_capture_shapes"
    )
    namespace = {"bisect": bisect}
    exec(compile(ast.Module([function], []), str(config), "exec"), namespace)
    shapes = namespace[function.name]
    requests = [1, 2, 4, 8]
    grid = shapes(requests, {9: 8}, 72)
    assert [batch * query for batch, query in grid] == [9, 18, 36, 72]
    assert shapes(requests, {9: 8}, 30) == [(1, 9), (2, 9), (3, 9)]
    assert shapes(requests, {9: 2}, 72) == [(1, 9), (2, 9)]
    assert shapes(requests, {9: 8}, 8) == []


def test_mrv2_padded_is_prefilling_for_full_cudagraph_spec_decode() -> None:
    """Verify MRV2 DefaultModelState and FA3 pad is_prefilling on FULL."""
    patch_txt = PATCH_V2_RUNNER.read_text(encoding="utf-8")
    assert "vllm/v1/worker/gpu/model_states/default.py" in patch_txt
    assert "input_batch.prefill_runs_as_decode_np is not None" in patch_txt
    assert "input_batch.num_reqs < num_reqs" in patch_txt

    flash_attn_src = (
        REPO_ROOT / "vllm_musa" / "v1" / "attention" / "backends" / "flash_attn.py"
    ).read_text(encoding="utf-8")
    assert "padded_is_prefilling = torch.zeros(" in flash_attn_src

    # Simulate B=3 (12 tokens) padded to num_reqs=4 (16 tokens) for K=3 spec verify.
    for unpadded_b in (1, 2, 3):
        raw_is_prefilling = np.array([False] * unpadded_b, dtype=np.bool_)
        padded = np.zeros(4, dtype=np.bool_)
        padded[:unpadded_b] = raw_is_prefilling
        query_lens = np.array([4] * unpadded_b + [0] * (4 - unpadded_b), dtype=np.int32)
        is_prefill = (query_lens > 4) | padded
        assert is_prefill.shape == (4,)
        assert not bool(is_prefill.any())

    # Simulate B=4 with 1-token chunked-prefill tail (prefill_runs_as_decode_np[3]=True)
    raw_4 = np.array([False, False, False, True], dtype=np.bool_)
    runs_as_decode_4 = np.array([False, False, False, True], dtype=np.bool_)
    effective_4 = raw_4 & ~runs_as_decode_4
    assert not bool(effective_4.any())
