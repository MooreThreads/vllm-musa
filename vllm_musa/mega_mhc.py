# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 SandAI. All Rights Reserved.

"""The capability gate for MATE's fused mHC post+pre kernel on MUSA.

The kernels live in MATE; this module only asks whether the installed MATE and
the current device can run a given request, and returns *why not* when they
cannot. Callers gate on these instead of on a platform name or a device string,
because a symbol can be importable while the device cannot execute it.

The gate is pure: no allocation, no process group, no kernel launch.
"""

from __future__ import annotations

from functools import cache
from typing import Any

import torch
from vllm.logger import init_logger

logger = init_logger(__name__)

__all__ = [
    "mega_mhc_forward",
    "mega_mhc_support",
    "megakernel_status",
]


@cache
def _mega_moe_api() -> tuple[Any, Any] | None:
    """Return ``(check, capabilities)`` from MATE, or ``None`` when absent."""
    try:
        from mate.mega_moe import check_mega_moe_support, get_mega_moe_capabilities
    except ImportError as error:  # pragma: no cover - exercised by monkeypatch
        logger.debug("mate.mega_moe is unavailable: %s", error)
        return None
    return check_mega_moe_support, get_mega_moe_capabilities


@cache
def _mega_mhc_api() -> tuple[Any, Any] | None:
    """Return ``(check, forward)`` for MATE's fused mHC, or ``None`` when absent."""
    try:
        from mate.mega_mhc import check_mega_mhc_support, mhc_fused_post_pre
    except ImportError:
        return None
    return check_mega_mhc_support, mhc_fused_post_pre


def _device_index(device: torch.device | str | None) -> int | None:
    if device is None:
        return None
    if isinstance(device, str):
        device = torch.device(device)
    return device.index


def mega_mhc_support(
    *,
    x: torch.Tensor,
    residual: torch.Tensor,
    num_streams: int = 4,
) -> tuple[bool, str]:
    """Whether MATE's fused mHC post+pre kernel can run this request.

    Returns ``(False, "mate.mega_mhc is not installed")`` until MATE ships the
    kernel; the caller then keeps its own implementation.
    """
    api = _mega_mhc_api()
    if api is None:
        return False, "mate.mega_mhc is not installed"
    supported, reason = api[0](x=x, residual=residual, num_streams=num_streams)
    return bool(supported), str(reason)


def mega_mhc_forward(
    *,
    x: torch.Tensor,
    residual: torch.Tensor,
    num_streams: int = 4,
    **kwargs: Any,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Run MATE's fused mHC post+pre when it is installed and this request fits.

    ``None`` means "keep the MUSA implementation"; the caller never has to know
    which of the two reasons applied.
    """
    api = _mega_mhc_api()
    if api is None:
        return None
    check, forward = api
    supported, reason = check(x=x, residual=residual, num_streams=num_streams)
    if not supported:
        logger.debug("mate.mega_mhc declined this request: %s", reason)
        return None
    return forward(x=x, residual=residual, num_streams=num_streams, **kwargs)


def megakernel_status(device: torch.device | str | None = None) -> dict[str, Any]:
    """One record for logs and bug reports.

    The MoE half deliberately lives in
    :mod:`vllm_musa.model_executor.layers.fused_moe.mate_mega_moe`, which is the
    single source of truth for that backend's shape gate.
    """
    del device
    return {
        "mega_mhc_installed": _mega_mhc_api() is not None,
    }
