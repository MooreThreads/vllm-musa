# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 SandAI. All Rights Reserved.

"""The mHC gate must fail closed and never launch anything on its own.

The gate's whole job is to answer "can this MATE build run the fused mHC kernel
for this request" without guessing from a platform name, so these tests
monkeypatch MATE away and assert the answer, not the kernel.
"""

from __future__ import annotations

import pytest
import torch

from vllm_musa import mega_mhc


class _FakeCheck:
    def __init__(self, supported: bool, reason: str) -> None:
        self.supported = supported
        self.reason = reason
        self.calls: list[dict] = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return self.supported, self.reason


def _tensors():
    residual = torch.zeros(2, 4, 256)
    x = torch.zeros(2, 256)
    return x, residual


def test_gate_fails_closed_without_mate(monkeypatch):
    monkeypatch.setattr(mega_mhc, "_mega_mhc_api", lambda: None)
    x, residual = _tensors()
    assert mega_mhc.mega_mhc_support(x=x, residual=residual) == (
        False,
        "mate.mega_mhc is not installed",
    )
    assert mega_mhc.mega_mhc_forward(x=x, residual=residual) is None
    assert mega_mhc.megakernel_status() == {"mega_mhc_installed": False}


def test_gate_passes_the_request_through(monkeypatch):
    check = _FakeCheck(False, "residual is not on a MUSA device")
    monkeypatch.setattr(mega_mhc, "_mega_mhc_api", lambda: (check, object()))
    x, residual = _tensors()
    assert mega_mhc.mega_mhc_support(x=x, residual=residual, num_streams=4) == (
        False,
        "residual is not on a MUSA device",
    )
    assert check.calls == [{"x": x, "residual": residual, "num_streams": 4}]


def test_forward_is_none_when_the_gate_declines(monkeypatch):
    check = _FakeCheck(False, "hidden size not divisible by 128")
    forward = pytest.fail  # must not be called
    monkeypatch.setattr(mega_mhc, "_mega_mhc_api", lambda: (check, forward))
    x, residual = _tensors()
    assert mega_mhc.mega_mhc_forward(x=x, residual=residual) is None


def test_forward_returns_the_kernel_result_when_accepted(monkeypatch):
    check = _FakeCheck(True, "ok")
    sentinel = (torch.zeros(1),) * 4
    monkeypatch.setattr(mega_mhc, "_mega_mhc_api", lambda: (check, lambda **_: sentinel))
    x, residual = _tensors()
    assert mega_mhc.mega_mhc_forward(x=x, residual=residual) is sentinel


def test_status_reports_an_installed_mate(monkeypatch):
    monkeypatch.setattr(mega_mhc, "_mega_mhc_api", lambda: (_FakeCheck(True, "ok"), object()))
    assert mega_mhc.megakernel_status() == {"mega_mhc_installed": True}


def test_real_gate_on_this_machine():
    """Whatever this box has, the answer must be a bool and a reason."""
    x, residual = _tensors()
    supported, reason = mega_mhc.mega_mhc_support(x=x, residual=residual)
    assert isinstance(supported, bool)
    assert isinstance(reason, str) and reason
