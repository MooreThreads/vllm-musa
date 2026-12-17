# SPDX-License-Identifier: Apache-2.0

"""Small, import-order-safe Mooncake compatibility helpers."""

from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)

_LEGACY_DEVICE_ENV = "MOONCAKE_RDMA_DEVICES"
_FILTER_ENV = "MC_TE_FILTERS"
_SLICE_SIZE_ENV = "MC_SLICE_SIZE"

# Mooncake defaults MC_SLICE_SIZE to 64 KiB, which suits small control messages
# but throttles bulk KV hand-off.  A prefill->decode hand-off posts one
# descriptor per model layer (36 for Qwen3-8B), so a long-context request turns
# into tens of thousands of 64 KiB slices and the transfer engine's submit
# watermark becomes the bottleneck instead of the NIC.
#
# Measured on two S5000 nodes with 400G rails, Qwen3-8B, 21.9k prompt tokens
# (3.2 GB of KV per request), same connector and device filter on both sides:
# 64 KiB slices -> 151 ms (21 GB/s), 1 MiB slices -> 70 ms (46 GB/s, ~92% of
# line rate).  Below ~1.4 GB of KV the two settings are equivalent, so the
# larger slice does not penalise short requests.  Only the sending side has to
# use it.
_DEFAULT_SLICE_SIZE = 1 << 20


def configure_transfer_slice_size() -> None:
    """Raise Mooncake's transfer slice size for KV-heavy MUSA deployments.

    The helper only fills in a default: any ``MC_SLICE_SIZE`` set by the user is
    preserved verbatim, including an empty value.  It imports only the standard
    library and is called at the start of the MUSA general-plugin entry point,
    before the transfer engine reads its configuration, so it never touches
    upstream connector code.
    """

    if _SLICE_SIZE_ENV in os.environ:
        return

    os.environ[_SLICE_SIZE_ENV] = str(_DEFAULT_SLICE_SIZE)
    logger.info(
        "Set %s=%d for Mooncake bulk KV transfer (the 65536 default caps "
        "long-context throughput on S5000); export %s explicitly to override.",
        _SLICE_SIZE_ENV,
        _DEFAULT_SLICE_SIZE,
        _SLICE_SIZE_ENV,
    )


def configure_legacy_device_filter() -> None:
    """Map the old vLLM-MUSA HCA variable to Mooncake's official filter.

    The helper intentionally imports only the Python standard library.  It is
    called at the start of the MUSA general-plugin entry point, before vLLM can
    construct a Mooncake worker, and never replaces or monkeypatches upstream
    connector code.
    """

    legacy_value = os.environ.get(_LEGACY_DEVICE_ENV)
    if legacy_value is None:
        return

    # Presence, rather than truthiness, is intentional: MC_TE_FILTERS=""
    # explicitly requests the official all-devices/auto-discovery behavior.
    if _FILTER_ENV in os.environ:
        if os.environ[_FILTER_ENV] == legacy_value:
            logger.warning(
                "%s is deprecated and has the same value as %s, including "
                "after a prior compatibility mapping. Use %s directly.",
                _LEGACY_DEVICE_ENV,
                _FILTER_ENV,
                _FILTER_ENV,
            )
            return
        logger.warning(
            "%s is deprecated and ignored because %s is already set; use %s "
            "for Mooncake HCA filtering.",
            _LEGACY_DEVICE_ENV,
            _FILTER_ENV,
            _FILTER_ENV,
        )
        return

    if not legacy_value.strip():
        logger.warning(
            "%s is deprecated and empty; leaving Mooncake HCA auto-discovery "
            "enabled. Use %s for an explicit allow-list.",
            _LEGACY_DEVICE_ENV,
            _FILTER_ENV,
        )
        return

    os.environ[_FILTER_ENV] = legacy_value
    logger.warning(
        "%s is deprecated; mapped to %s for Mooncake Transfer Engine. "
        "Use %s directly for an explicit HCA allow-list.",
        _LEGACY_DEVICE_ENV,
        _FILTER_ENV,
        _FILTER_ENV,
    )


__all__ = [
    "configure_legacy_device_filter",
    "configure_transfer_slice_size",
]
