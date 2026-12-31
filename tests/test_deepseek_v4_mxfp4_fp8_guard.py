# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests that DeepseekV4FP8Config guards MATE FP4FP8 MXFP4 with supports_fp8()."""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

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
    expected = (
        "+                if current_platform.is_musa()"
        " and current_platform.supports_fp8():"
    )
    assert expected in source
    assert "+                if current_platform.is_musa():" not in source


def test_quant_config_patch_hunk_line_counts_are_valid() -> None:
    lines = QUANT_CONFIG_PATCH.read_text(encoding="utf-8").splitlines()
    hunk_re = re.compile(r"^@@ -(\d+),(\d+) \+(\d+),(\d+) @@")
    i = 0
    hunks = 0
    while i < len(lines):
        m = hunk_re.match(lines[i])
        if not m:
            i += 1
            continue
        hunks += 1
        old_expected, new_expected = int(m.group(2)), int(m.group(4))
        old_count = new_count = 0
        i += 1
        while i < len(lines) and not lines[i].startswith(("@@ ", "diff --git ")):
            prefix = lines[i][:1]
            if prefix == " ":
                old_count += 1
                new_count += 1
            elif prefix == "-":
                old_count += 1
            elif prefix == "+":
                new_count += 1
            i += 1
        assert old_count == old_expected, (
            f"hunk {hunks}: old {old_count} != {old_expected}"
        )
        assert new_count == new_expected, (
            f"hunk {hunks}: new {new_count} != {new_expected}"
        )
    assert hunks >= 4


def test_mxfp4_dispatch_skips_mate_fp4fp8_on_non_fp8_musa_gpu() -> None:
    """mp_31 (supports_fp8=True) uses MusaMxfp4MoEMethod; mp_22/S4000 falls back."""
    block = _extract_mxfp4_dispatch_block()
    # Replace imports with local test doubles to run offline without torch_musa/vllm.
    body_lines = []
    for line in block:
        stripped = line.strip()
        if (
            not stripped
            or stripped.startswith("from ")
            or stripped.startswith("MusaMxfp4MoEMethod,")
            or stripped == ")"
        ):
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
    assert dispatch(s4000, layer, musa_method, upstream_method) == (
        "upstream_mxfp4",
        "cfg",
    )
    assert dispatch(cuda, layer, musa_method, upstream_method) == (
        "upstream_mxfp4",
        "cfg",
    )
