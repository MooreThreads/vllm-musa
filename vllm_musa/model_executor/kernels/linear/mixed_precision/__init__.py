# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MUSA ``MPLinearKernel`` implementations.

Importing this package stays free of heavy imports because MATE is an optional
runtime dependency. ``install_hooks()`` imports the kernel module lazily and
preserves ``TritonW4A16LinearKernel`` as the fallback for W4A16 shapes outside
MATE's Marlin constraints (such as BF16 activations or group_size != 128).
"""

from __future__ import annotations

_REGISTERED = False


def install_hooks() -> None:
    """Register MATE W4A16 ahead of Triton W4A16 for ``(PlatformEnum.OOT, "mp")``."""
    global _REGISTERED
    if _REGISTERED:
        return
    _REGISTERED = True

    try:
        from .mate_w4a16 import MateW4A16LinearKernel
    except ImportError:
        return

    from vllm.model_executor.kernels.linear import (
        _POSSIBLE_KERNELS,
        register_linear_kernel,
    )
    from vllm.model_executor.kernels.linear.mixed_precision.triton_w4a16 import (
        TritonW4A16LinearKernel,
    )
    from vllm.platforms.interface import PlatformEnum

    existing = _POSSIBLE_KERNELS.get(PlatformEnum.OOT, [])
    if MateW4A16LinearKernel not in existing:
        register_linear_kernel(MateW4A16LinearKernel, PlatformEnum.OOT, "mp")
    existing = _POSSIBLE_KERNELS.get(PlatformEnum.OOT, [])
    if TritonW4A16LinearKernel not in existing:
        register_linear_kernel(TritonW4A16LinearKernel, PlatformEnum.OOT, "mp")


register = install_hooks
