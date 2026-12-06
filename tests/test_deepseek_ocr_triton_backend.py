# SPDX-License-Identifier: Apache-2.0
"""Exercise DeepSeek-OCR's model-local backend configuration without a GPU."""

from pathlib import Path
from textwrap import dedent
from types import SimpleNamespace

import pytest

from tests._series_test_utils import patch_section

PATCH = (
    Path(__file__).parents[1]
    / "vllm_musa"
    / "patches"
    / "series"
    / "02-models/vllm/model_executor/models/deepseek_ocr.py.patch"
)


def test_route_is_model_local() -> None:
    source = patch_section(
        PATCH.read_text(encoding="utf-8"),
        "vllm/model_executor/models/deepseek_ocr.py",
    )
    assert "vllm/model_executor/models/deepseek_ocr.py" in source
    assert "get_vit_attn_backend" not in source
    assert "self.attn_backend" not in source
    assert "vllm/model_executor/models/config.py" not in source
    assert "vllm_musa/platform.py" not in source


@pytest.mark.parametrize("is_musa", [False, True])
@pytest.mark.parametrize("backend", [None, "TRITON_ATTN", "FLASH_ATTN", "CUSTOM"])
def test_model_backend_configuration(is_musa: bool, backend: str | None) -> None:
    source = patch_section(
        PATCH.read_text(encoding="utf-8"),
        "vllm/model_executor/models/deepseek_ocr.py",
    )
    hunk = source.split(
        "multimodal_config = vllm_config.model_config.multimodal_config\n", 1
    )[1].split("self.config = config", 1)[0]
    # Execute the constructor block supplied by the patch, not a duplicate policy.
    block = dedent(
        "\n".join(
            line[1:] for line in hunk.splitlines() if line.startswith("+        ")
        )
    )
    config = SimpleNamespace(mm_encoder_attn_backend=backend)
    namespace = {
        "_is_musa_runtime": lambda: is_musa,
        "multimodal_config": config,
        "AttentionBackendEnum": SimpleNamespace(
            FLASH_ATTN="FLASH_ATTN", TRITON_ATTN="TRITON_ATTN"
        ),
    }
    exec(compile(block, str(PATCH), "exec"), namespace)
    expected = "TRITON_ATTN" if is_musa and backend is None else backend
    assert config.mm_encoder_attn_backend == expected
