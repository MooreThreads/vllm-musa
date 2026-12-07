# SPDX-License-Identifier: Apache-2.0
import pytest

from vllm_musa.kernels import w4afp8_policy as policy


@pytest.mark.parametrize(
    "capacity,k,expected",
    [(4, 128, True), (4, 256, True), (4, 384, False), (0, 128, False)],
)
def test_use_group128(capacity, k, expected):
    assert policy._use_group128(capacity, k) is expected
