# SPDX-License-Identifier: Apache-2.0
"""Contract checks for the common MATE 0.2.9 dependency cohort."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRIVATE_REQUIREMENTS = ROOT / "requirements/musa_private.txt"

MATE_029_COHORT = {
    "mate": ("0.2.9", "mate"),
    "mate-mubin": ("0.2.9", "mate_mubin"),
    "flash_attn_3": ("0.2.9+musa", "flash_attn_3"),
    "flash_mla": ("0.2.9+musa", "flash_mla"),
    "deep-gemm": ("0.2.9+musa", "deep_gemm"),
    "flashinfer-python": ("0.2.9+musa", "flashinfer"),
    "sageattention": ("0.2.9+musa", "sageattention"),
    "apache-tvm-ffi": ("0.1.11.post1+musa.1", "tvm_ffi"),
}

# tilelang-musa is not a direct pin: MATE requires it as a core dependency, so
# the requirement file only asks for mate and the Dockerfile reads the expected
# tilelang version back from that metadata instead of restating it.
MATE_PIN = "mate==0.2.9"


def _exact_requirements() -> dict[str, str]:
    requirements: dict[str, str] = {}
    for raw_line in PRIVATE_REQUIREMENTS.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = re.fullmatch(r"([^=<>!~\s]+)==([^\s]+)", line)
        assert match is not None, f"expected an exact private requirement: {line}"
        distribution, version = match.groups()
        distribution = distribution.split("[", 1)[0]
        assert distribution not in requirements, f"duplicate pin: {distribution}"
        requirements[distribution] = version
    return requirements


def test_mate_029_cohort_is_exactly_pinned() -> None:
    requirements = _exact_requirements()

    for distribution, (version, _) in MATE_029_COHORT.items():
        assert requirements.get(distribution) == version


def test_tilelang_comes_from_mate() -> None:
    requirements_text = PRIVATE_REQUIREMENTS.read_text(encoding="utf-8")
    assert MATE_PIN in requirements_text.splitlines()
    assert "tilelang_musa==" not in requirements_text, (
        "tilelang-musa must not be pinned by hand: mate requires it directly"
    )
    assert "[tilelang]" not in requirements_text, (
        "mate requires tilelang directly, without the [tilelang] extra"
    )
