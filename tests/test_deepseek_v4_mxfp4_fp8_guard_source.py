# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Source-contract tests for DeepseekV4FP8Config MXFP4 FP8 capability guard."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
QUANT_CONFIG_PATCH = (
    ROOT
    / "vllm_musa/patches/series/02-models/vllm/models/deepseek_v4/quant_config.py.patch"
)


def _extract_mxfp4_dispatch_block() -> list[str]:
    lines = QUANT_CONFIG_PATCH.read_text(encoding="utf-8").splitlines()
    start = next(
        i
        for i, line in enumerate(lines)
        if "from vllm.platforms import current_platform" in line
    )
    end = next(
        i
        for i in range(start, len(lines))
        if "return Mxfp4MoEMethod(layer.moe_config)" in lines[i]
    )
    return [
        line[1:] if line.startswith(("+", " ")) else line
        for line in lines[start : end + 1]
    ]


def test_quant_config_patch_guards_mxfp4_with_supports_fp8() -> None:
    source = QUANT_CONFIG_PATCH.read_text(encoding="utf-8")
    assert "+                    if not current_platform.supports_fp8():" in source
    assert "+                        raise NotImplementedError(" in source


def test_mxfp4_dispatch_fails_fast_on_non_fp8_musa_gpu() -> None:
    """mp_31 uses MusaMxfp4MoEMethod; non-FP8 MUSA fails fast; CUDA falls through."""
    block = _extract_mxfp4_dispatch_block()
    body_lines = []
    in_import = False
    for line in block:
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("from "):
            in_import = "(" in stripped and ")" not in stripped
            continue
        if in_import:
            if ")" in stripped:
                in_import = False
            continue
        rel = line[16:] if line.startswith(" " * 16) else stripped
        body_lines.append("    " + rel)
    fn_src = (
        "def _dispatch(current_platform, layer, MusaMxfp4MoEMethod, Mxfp4MoEMethod):\n"
        + "\n".join(body_lines)
        + "\n"
    )
    ns: dict[str, object] = {}
    exec(fn_src, ns)
    dispatch = ns["_dispatch"]

    def musa_method(cfg: str) -> tuple[str, str]:
        return ("musa_mxfp4", cfg)

    def upstream_method(cfg: str) -> tuple[str, str]:
        return ("upstream_mxfp4", cfg)

    layer = SimpleNamespace(moe_config="cfg")
    s5000 = SimpleNamespace(is_musa=lambda: True, supports_fp8=lambda: True)
    s4000 = SimpleNamespace(is_musa=lambda: True, supports_fp8=lambda: False)
    cuda = SimpleNamespace(is_musa=lambda: False, supports_fp8=lambda: True)

    assert dispatch(s5000, layer, musa_method, upstream_method) == (
        "musa_mxfp4",
        "cfg",
    )
    with pytest.raises(NotImplementedError, match="FP8-capable MUSA GPU"):
        dispatch(s4000, layer, musa_method, upstream_method)
    assert dispatch(cuda, layer, musa_method, upstream_method) == (
        "upstream_mxfp4",
        "cfg",
    )
