# SPDX-License-Identifier: Apache-2.0
"""MUSA component-level memory accounting tests for vllm.utils.mem_utils."""

from unittest.mock import patch

from vllm.utils.mem_utils import (
    MemoryProfilingResult,
    MemorySnapshot,
    _calculate_non_kv_cache_memory,
)


def test_memory_profiling_uses_component_accounting_on_musa() -> None:
    result = MemoryProfilingResult(
        weights_memory=10,
        torch_peak_increase=20,
        non_torch_increase=30,
        total_consumed=100,
        transient_peak_headroom=50,
        before_create=MemorySnapshot(device="cpu", auto_measure=False),
    )

    with patch("vllm.utils.mem_utils.current_platform") as mock_platform:
        mock_platform.is_musa.return_value = True
        assert _calculate_non_kv_cache_memory(result) == 60

        mock_platform.is_musa.return_value = False
        assert _calculate_non_kv_cache_memory(result) == 150
