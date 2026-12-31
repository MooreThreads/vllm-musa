# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[1]
FA_UTILS_PATH = REPO_ROOT / "vllm_musa/v1/attention/backends/fa_utils.py"
FLASH_ATTN_PATH = REPO_ROOT / "vllm_musa/v1/attention/backends/flash_attn.py"


def _load_flash_attn_supports_fp8(supports_fp8_value: bool):
    source = FA_UTILS_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(FA_UTILS_PATH))
    func_node = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "flash_attn_supports_fp8"
    )
    module = ast.Module(body=[func_node], type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {
        "current_platform": SimpleNamespace(supports_fp8=lambda: supports_fp8_value),
    }
    exec(compile(module, str(FA_UTILS_PATH), "exec"), namespace)
    return namespace["flash_attn_supports_fp8"]


def test_flash_attn_supports_fp8_delegates_to_platform_supports_fp8() -> None:
    fn_s4000 = _load_flash_attn_supports_fp8(False)
    fn_s5000 = _load_flash_attn_supports_fp8(True)

    assert fn_s4000() is False
    assert fn_s5000() is True


def test_flash_attn_backend_and_impl_use_flash_attn_supports_fp8() -> None:
    source = FLASH_ATTN_PATH.read_text(encoding="utf-8")
    assert "return flash_attn_supports_fp8()" in source
    assert "not flash_attn_supports_fp8()" in source
