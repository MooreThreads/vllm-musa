# SPDX-License-Identifier: Apache-2.0
from pathlib import Path

import pytest
from packaging.requirements import Requirement

from vllm_musa.kernels import w4afp8_policy as policy


@pytest.fixture(autouse=True)
def reset_policy(monkeypatch):
    monkeypatch.delenv("VLLM_MUSA_W4AFP8_GROUPWISE_A", raising=False)
    policy._groupwise_a_max_k.cache_clear()
    yield
    policy._groupwise_a_max_k.cache_clear()


def test_pinned_mate_groupwise_a_policy_is_classified():
    pin_file = Path(__file__).resolve().parents[1] / "requirements/musa_private.txt"
    line = next(
        line for line in pin_file.read_text().splitlines() if line.startswith("mate==")
    )
    (pin,) = Requirement(line).specifier
    assert pin.version in policy._MATE_GROUPWISE_A_MAX_K, (
        f"Verify masked groupwise-A at K > 256 with MATE {pin.version} and "
        "record its maximum safe K before changing the pin"
    )


@pytest.mark.parametrize("version", ["0.2.8.post1", "0.2.8.post2"])
def test_known_mate_uses_group128_only_through_256(monkeypatch, version):
    monkeypatch.setattr(policy.metadata, "version", lambda name: version)
    assert policy._groupwise_a_max_k() == 256


@pytest.mark.parametrize("version", ["999.0", None])
def test_unclassified_mate_keeps_k_limit_and_warns_once(monkeypatch, caplog, version):
    def installed_version(name):
        if version is None:
            raise policy.metadata.PackageNotFoundError(name)
        return version

    monkeypatch.setattr(policy.metadata, "version", installed_version)
    assert policy._groupwise_a_max_k() == 256
    assert policy._groupwise_a_max_k() == 256
    assert len([r for r in caplog.records if "unclassified" in r.getMessage()]) == 1


@pytest.mark.parametrize(("override", "limit"), [("0", 0), ("1", None)])
def test_explicit_recipe_bypasses_version_detection(monkeypatch, override, limit):
    monkeypatch.setenv("VLLM_MUSA_W4AFP8_GROUPWISE_A", override)
    monkeypatch.setattr(policy.metadata, "version", lambda name: pytest.fail(name))
    assert policy._groupwise_a_max_k() == limit


def test_invalid_recipe_override_fails(monkeypatch):
    monkeypatch.setenv("VLLM_MUSA_W4AFP8_GROUPWISE_A", "2")
    with pytest.raises(ValueError, match="must be 0 or 1"):
        policy._groupwise_a_max_k()
