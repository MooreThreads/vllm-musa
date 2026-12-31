# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[1]
FLASHMLA_OPS_PATH = REPO_ROOT / "vllm_musa/v1/attention/ops/flashmla.py"
FLASHMLA_BACKEND_PATH = REPO_ROOT / "vllm_musa/v1/attention/backends/mla/flashmla.py"
PLATFORM_PATH = REPO_ROOT / "vllm_musa/platform.py"


def _load_is_flashmla_dense_supported(
    *,
    available: tuple[bool, str | None] = (True, None),
    is_musa: bool = True,
    capability: tuple[int, int] | None = (3, 1),
):
    source = FLASHMLA_OPS_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(FLASHMLA_OPS_PATH))
    func_node = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "is_flashmla_dense_supported"
    )
    module = ast.Module(body=[func_node], type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {
        "_is_flashmla_available": lambda: available,
        "current_platform": SimpleNamespace(
            is_musa=lambda: is_musa,
            get_device_capability=lambda: capability,
        ),
    }
    exec(compile(module, str(FLASHMLA_OPS_PATH), "exec"), namespace)
    return namespace["is_flashmla_dense_supported"]


def test_flashmla_dense_rejects_none_and_s4000_accepts_s5000() -> None:
    supported_none, reason_none = _load_is_flashmla_dense_supported(capability=None)()
    assert supported_none is False
    assert reason_none is not None
    assert "MUSA 3.x" in reason_none

    supported_s4000, reason_s4000 = _load_is_flashmla_dense_supported(
        capability=(2, 2)
    )()
    assert supported_s4000 is False
    assert reason_s4000 is not None
    assert "MUSA 3.x" in reason_s4000

    supported_s5000, reason_s5000 = _load_is_flashmla_dense_supported(
        capability=(3, 1)
    )()
    assert supported_s5000 is True
    assert reason_s5000 is None


def test_flashmla_dense_guards_availability_and_platform() -> None:
    supported_unavail, reason_unavail = _load_is_flashmla_dense_supported(
        available=(False, "flash_mla is not available."),
        capability=(3, 1),
    )()
    assert supported_unavail is False
    assert reason_unavail == "flash_mla is not available."

    supported_non_musa, reason_non_musa = _load_is_flashmla_dense_supported(
        is_musa=False,
        capability=(3, 1),
    )()
    assert supported_non_musa is False
    assert reason_non_musa is not None
    assert "MUSA" in reason_non_musa


def test_live_callers_use_vllm_musa_flashmla_dense_supported() -> None:
    backend_src = FLASHMLA_BACKEND_PATH.read_text(encoding="utf-8")
    platform_src = PLATFORM_PATH.read_text(encoding="utf-8")
    assert "from vllm_musa.v1.attention.ops.flashmla import (" in backend_src
    assert "is_flashmla_dense_supported" in backend_src
    assert (
        "from vllm_musa.v1.attention.ops.flashmla import is_flashmla_dense_supported"
        in platform_src
    )
