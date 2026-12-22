# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only pytest plugin for FlashAttention and custom all-reduce tests."""

import sys
from types import ModuleType

import pytest


def _unexpected_kernel(*args, **kwargs):
    pytest.fail("CPU tests must not build or launch MUSA kernels")


def pytest_configure(config):
    # The native loader imports torchada before the tests can mock any launches.
    patch = pytest.MonkeyPatch()
    config.add_cleanup(patch.undo)
    loader = ModuleType("vllm_musa.jit_kernel.csrc.jit")
    loader.load_musa_jit = _unexpected_kernel
    patch.setitem(sys.modules, loader.__name__, loader)

    # These names are only exported by the backend on MUSA.
    from vllm_musa.v1.attention.backends import flash_attn

    for name in ("get_scheduler_metadata", "flash_attn_varlen_func"):
        patch.setattr(flash_attn, name, _unexpected_kernel, raising=False)
