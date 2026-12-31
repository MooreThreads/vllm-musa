# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[1]
PATCH_PATH = (
    REPO_ROOT
    / "vllm_musa/patches/series/01-components/vllm/v1/attention/ops/flashmla.py.patch"
)


def _extract_patched_is_flashmla_dense_supported() -> str:
    lines = PATCH_PATH.read_text(encoding="utf-8").splitlines()
    body_lines: list[str] = [
        "def is_flashmla_dense_supported() -> tuple[bool, str | None]:"
    ]
    in_hunk = False
    for line in lines:
        if line.startswith("@@ "):
            in_hunk = True
            continue
        if not in_hunk:
            continue
        if line.startswith("-") and not line.startswith("---"):
            continue
        if line.startswith("+") and not line.startswith("+++"):
            body_lines.append(line[1:])
        elif line.startswith(" "):
            body_lines.append(line[1:])
    return "\n".join(body_lines) + "\n"


def _run_patched_fn(capability: tuple[int, int] | None) -> tuple[bool, str | None]:
    src = _extract_patched_is_flashmla_dense_supported()
    namespace = {
        "_is_flashmla_available": lambda: (True, None),
        "current_platform": SimpleNamespace(
            get_device_capability=lambda: capability,
        ),
    }
    exec(compile(src, str(PATCH_PATH), "exec"), namespace)
    return namespace["is_flashmla_dense_supported"]()


def test_flashmla_dense_handles_none_capability_without_type_error() -> None:
    supported, reason = _run_patched_fn(None)
    assert supported is False
    assert reason is not None
    assert "MUSA 3.x" in reason
    assert "Hopper" not in reason


def test_flashmla_dense_rejects_s4000_mp22_and_accepts_s5000_mp31() -> None:
    supported_s4000, reason_s4000 = _run_patched_fn((2, 2))
    assert supported_s4000 is False
    assert reason_s4000 is not None
    assert "MUSA 3.x" in reason_s4000

    supported_s5000, reason_s5000 = _run_patched_fn((3, 1))
    assert supported_s5000 is True
    assert reason_s5000 is None
