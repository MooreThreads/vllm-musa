"""Torchada strips inline PTX, leaving its FP16 output operands undefined."""

import subprocess
from pathlib import Path

import pytest

CSRC = Path(__file__).resolve().parents[1] / "third_party/vllm/csrc"


@pytest.mark.skipif(not CSRC.is_dir(), reason="requires the applied vLLM tree")
def test_musa_fp16_vectors_do_not_depend_on_inline_ptx(tmp_path):
    header = CSRC / "core/vec_dtypes/dtype_float16.cuh"
    (tmp_path / "musa_fp16.h").touch()
    source = subprocess.check_output(
        ["c++", "-E", "-P", "-DUSE_MUSA", "-I", tmp_path, "-include", header, "-"],
        input="",
        text=True,
    )

    assert "asm volatile" not in source
    assert "__half2float" in source
    assert "__float2half_rn" in source
    assert "__hfma2" in source
