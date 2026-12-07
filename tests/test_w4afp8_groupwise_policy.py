# SPDX-License-Identifier: Apache-2.0
import pytest

from vllm_musa.kernels import w4afp8_policy as policy


@pytest.fixture(autouse=True)
def reset_policy(monkeypatch):
    monkeypatch.delenv("VLLM_MUSA_W4AFP8_GROUPWISE_A", raising=False)
    policy._groupwise_a_max_k.cache_clear()
    yield
    policy._groupwise_a_max_k.cache_clear()


@pytest.mark.parametrize(("override", "limit"), [(None, 256), ("0", 0), ("1", None)])
def test_masked_groupwise_a_limit(monkeypatch, override, limit):
    if override is not None:
        monkeypatch.setenv("VLLM_MUSA_W4AFP8_GROUPWISE_A", override)
    assert policy._groupwise_a_max_k() == limit


def test_invalid_recipe_override_fails(monkeypatch):
    monkeypatch.setenv("VLLM_MUSA_W4AFP8_GROUPWISE_A", "2")
    with pytest.raises(ValueError, match="must be 0 or 1"):
        policy._groupwise_a_max_k()
