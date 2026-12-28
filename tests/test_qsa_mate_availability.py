from __future__ import annotations

import pytest

from vllm_musa.v1.attention.ops import qsa_mate


@pytest.fixture(autouse=True)
def clear_mate_qsa_availability_cache():
    qsa_mate.mate_qsa_available.cache_clear()
    yield
    qsa_mate.mate_qsa_available.cache_clear()


def test_mate_qsa_available_requires_musa(monkeypatch):
    calls = 0

    def load_qsa():
        nonlocal calls
        calls += 1
        return lambda *args, **kwargs: None

    monkeypatch.setattr(qsa_mate.current_platform, "is_musa", lambda: False)
    monkeypatch.setattr(qsa_mate, "_load_qsa", load_qsa)

    assert qsa_mate.mate_qsa_available() is False
    assert calls == 0


def test_mate_qsa_available_handles_missing_mate(monkeypatch):
    def load_qsa():
        raise ImportError("mate is not installed")

    monkeypatch.setattr(qsa_mate.current_platform, "is_musa", lambda: True)
    monkeypatch.setattr(qsa_mate, "_load_qsa", load_qsa)

    assert qsa_mate.mate_qsa_available() is False


def test_mate_qsa_available_accepts_installed_mate(monkeypatch):
    def load_qsa():
        return lambda *args, **kwargs: None

    monkeypatch.setattr(qsa_mate.current_platform, "is_musa", lambda: True)
    monkeypatch.setattr(qsa_mate, "_load_qsa", load_qsa)

    assert qsa_mate.mate_qsa_available() is True
