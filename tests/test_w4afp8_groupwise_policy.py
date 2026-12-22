# SPDX-License-Identifier: Apache-2.0
from pathlib import Path

import pytest

from vllm_musa.kernels import packed_fp8_policy as policy


@pytest.mark.parametrize(
    "capacity,k,expected",
    [(4, 128, True), (4, 256, True), (4, 384, False), (0, 128, False)],
)
def test_use_group128(capacity, k, expected):
    assert policy._use_group128(capacity, k) is expected


def test_mate_pin_has_been_reviewed_for_masked_group128():
    pin_file = Path(__file__).resolve().parents[1] / "third_party/PINS"
    mate_pins = {
        line.split("=", 1)[0]: line.split("=", 1)[1]
        for line in pin_file.read_text().splitlines()
        if "=" in line and not line.startswith("#")
    }
    assert mate_pins.get("MATE_COMMIT") == (
        "d266318599834bb071d2fd629c52150774198fb7"
    ), (
        "Requalify masked group-128 at K=5120 and 2304 on S5000 with "
        "'python tests/kernels/test_w4afp8_moe.py' before accepting the new MATE pin."
    )
