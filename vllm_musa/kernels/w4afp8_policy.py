# SPDX-License-Identifier: Apache-2.0
import logging
import os
from functools import cache
from importlib import metadata

_MASKED_ROUTE_LIMIT = 384
_MASKED_ROW_LIMIT = 18432

# Maximum K for MATE masked mutlass group-128 activation scales.
# The post1/post2 kernels share the same unguarded ScaleA prefetch.
# A verified fixed release can use None (unrestricted K).
_MATE_GROUPWISE_A_MAX_K: dict[str, int | None] = {
    "0.2.8.post1": 256,
    "0.2.8.post2": 256,
}


@cache
def _groupwise_a_max_k() -> int | None:
    """Resolve the cached scale policy for this process before the first GEMM."""
    override = os.getenv("VLLM_MUSA_W4AFP8_GROUPWISE_A")
    if override is not None:
        if override == "0":
            return 0
        if override == "1":
            return None
        raise ValueError("VLLM_MUSA_W4AFP8_GROUPWISE_A must be 0 or 1")

    try:
        version = metadata.version("mate")
    except metadata.PackageNotFoundError:
        version = "unknown"
    if version in _MATE_GROUPWISE_A_MAX_K:
        return _MATE_GROUPWISE_A_MAX_K[version]
    logging.getLogger(__name__).warning(
        "MATE %s is unclassified for masked W4AFP8 groupwise A. "
        "Using group-128 scales only for K <= 256. Set "
        "VLLM_MUSA_W4AFP8_GROUPWISE_A=1 for a verified prefetch fix.",
        version,
    )
    return 256
