from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor


def contiguous_tile_rows(rows: int, keys: int, budget: int, adaptive: bool) -> int:
    """Bound BF16 scores including MATE's Q alignment and K padding."""
    if budget <= 0 or rows < (128 if adaptive and keys >= 32768 else 512):
        return 0
    row_bytes = ((keys + 63) // 64 * 64 + 128) * 2
    return min(rows, 2048 if adaptive else 512, budget // row_bytes // 4 * 4)


def use_deep_select(topk_backend: str, width: int, int32_indices: bool) -> bool:
    """Whether ``topk_backend`` selects a ``width``-logit row with DeepSelect.

    The dispatcher selects into an int32 index buffer, which is what every
    model allocates; an int64 buffer keeps the MUSA selector.
    """
    return topk_backend == "deep_select" and 0 < width < 2**23 and int32_indices


def can_select_into(logits, output, topk: int) -> bool:
    import torch
    from vllm.model_executor.layers.indexer_topk import is_deep_select_supported

    return (
        topk > 0
        and logits.dtype in (torch.bfloat16, torch.float32)
        and logits.stride(1) == 1
        and is_deep_select_supported(logits, topk)
        and output.stride(1) == 1
        and output.stride(0) % 8 == 0
        and output.storage_offset() % 8 == 0
    )


def use_candidate_indexer(
    computed_tokens: Sequence[int],
    threshold: int,
    scheduled_tokens: Sequence[int] | None = None,
) -> bool:
    """Select long batches; zero retains routing without context specialization."""
    if threshold == 0:
        return True
    if scheduled_tokens is None:
        return any(int(computed) + 1 >= threshold for computed in computed_tokens)
    if len(computed_tokens) != len(scheduled_tokens):
        raise ValueError("computed and scheduled token counts must have equal length")
    return any(
        int(scheduled) > 0 and int(computed) + int(scheduled) >= threshold
        for computed, scheduled in zip(computed_tokens, scheduled_tokens)
    )


def candidate_path_enabled() -> bool:
    from vllm.forward_context import get_forward_context

    descriptor = get_forward_context().batch_descriptor
    return descriptor is None or descriptor.use_sparse_indexer_candidates


def select_candidate_graph(
    descriptor: BatchExecutionDescriptor,
    computed_tokens: Sequence[int],
    threshold: int,
    scheduled_tokens: Sequence[int] | None = None,
) -> BatchExecutionDescriptor:
    return replace(
        descriptor,
        use_sparse_indexer_candidates=use_candidate_indexer(
            computed_tokens, threshold, scheduled_tokens
        ),
    )
