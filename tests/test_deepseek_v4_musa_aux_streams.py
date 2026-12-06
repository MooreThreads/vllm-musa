# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4 on MUSA keeps the aux-stream overlap only in FULL CUDA graphs."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
SERIES = ROOT / "vllm_musa/patches/series/02-models"
PATCHES = (
    SERIES / "vllm/models/deepseek_v4/attention.py.patch",
    SERIES / "vllm/models/deepseek_v41/attention.py.patch",
)
GATE = "_musa_deepseek_v4_aux_overlap()"
V4_ATTENTION = "vllm/models/deepseek_v4/attention.py"
V41_ATTENTION = "vllm/models/deepseek_v41/attention.py"


def _added_by_file() -> dict[str, list[str]]:
    added: dict[str, list[str]] = {}
    for patch_path in PATCHES:
        current = None
        for line in patch_path.read_text().splitlines():
            if line.startswith("+++ b/"):
                current = line[len("+++ b/") :]
                if current in {V4_ATTENTION, V41_ATTENTION}:
                    added.setdefault(current, [])
                else:
                    current = None
            elif (
                current is not None
                and line.startswith("+")
                and not line.startswith("+++")
            ):
                added[current].append(line[1:])
    return added


def test_patch_only_changes_the_attention_layers() -> None:
    assert set(_added_by_file()) == {V4_ATTENTION, V41_ATTENTION}
    for patch_path in PATCHES:
        assert "From: musa <musa@local>" in patch_path.read_text()


def test_gate_is_used_at_every_overlap_site() -> None:
    added = _added_by_file()
    added_text = "\n".join(line for lines in added.values() for line in lines)
    assert "_musa_deepseek_v4_serialize_long_prefill" not in added_text
    calls = {
        path: [line for line in lines if GATE in line and "def " not in line]
        for path, lines in added.items()
    }
    assert len(calls[V4_ATTENTION]) == 3
    assert len(calls[V41_ATTENTION]) == 2


def test_gate_under_real_graph_capture(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    if getattr(torch.version, "musa", None) is None:
        pytest.skip("needs MUSA")
    from vllm.config import CUDAGraphMode

    attn = pytest.importorskip("vllm.models.deepseek_v4.attention")

    def gate(mode: CUDAGraphMode, capture: bool) -> bool:
        ctx = SimpleNamespace(cudagraph_runtime_mode=mode)
        monkeypatch.setattr(attn, "get_forward_context", lambda: ctx)
        if not capture:
            return attn._musa_deepseek_v4_aux_overlap()
        x = torch.zeros(8, device="cuda")
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            result = attn._musa_deepseek_v4_aux_overlap()
            x.add_(1)
        return result

    # V1 captures FULL graphs under FULL; V2 captures them under NONE.
    assert gate(CUDAGraphMode.FULL, capture=False)
    assert gate(CUDAGraphMode.NONE, capture=True)
    # Breakable piecewise capture of prefill and mixed batches, and eager steps.
    assert not gate(CUDAGraphMode.PIECEWISE, capture=True)
    assert not gate(CUDAGraphMode.NONE, capture=False)
    assert not gate(CUDAGraphMode.PIECEWISE, capture=False)
