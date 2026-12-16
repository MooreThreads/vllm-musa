# SPDX-License-Identifier: Apache-2.0
"""MUSA fallback for ``GroupCoordinator.all_gatherv``.

On MUSA the DeepSeek-V4 indexer uses the TP device process group directly.
Gather equal-sized shards directly into rank order. For uneven shards, pad
to a common row count and discard padding before returning the result.
"""

from __future__ import annotations

import torch


def _fallback_enabled() -> bool:
    from vllm.platforms import current_platform

    return current_platform.is_out_of_tree() and current_platform.is_musa()


def _all_gatherv(
    group: object,
    world_size: int,
    input_: torch.Tensor,
    dim: int,
    sizes: list[int] | None,
) -> torch.Tensor:
    if sizes is None:
        sizes = [input_.shape[0]] * world_size
    assert world_size == len(sizes)
    assert input_.shape[dim] == sizes[group.rank_in_group], (
        f"{input_.shape[dim]} != {sizes[group.rank_in_group]}"
    )
    max_rows = max(sizes)
    tail = tuple(input_.shape[1:])
    # The coordinator wraps the ProcessGroup used by torch.distributed.
    process_group = getattr(group, "device_group", None) or group
    if max_rows and min(sizes) == max_rows:
        # Avoid copying a flat MCCL result into a list and concatenating it again.
        output = input_.new_empty((world_size * max_rows, *tail))
        torch.distributed.all_gather_into_tensor(
            output, input_.contiguous(), group=process_group
        )
        return output

    send = input_
    if input_.shape[dim] != max_rows:
        send = torch.cat(
            [input_, input_.new_zeros((max_rows - input_.shape[dim],) + tail)], dim
        )
    recv = [
        torch.empty((max_rows,) + tail, dtype=input_.dtype, device=input_.device)
        for _ in range(world_size)
    ]
    torch.distributed.all_gather(recv, send.contiguous(), group=process_group)
    return torch.cat([recv[i][: sizes[i]] for i in range(world_size)], dim)


def musa_all_gatherv(
    group: object,
    world_size: int,
    input_: torch.Tensor | list[torch.Tensor],
    dim: int = 0,
    sizes: list[int] | None = None,
) -> torch.Tensor | list[torch.Tensor] | None:
    """Gather rows on MUSA, or return ``None`` on other platforms."""
    if not _fallback_enabled():
        return None
    if world_size == 1:
        return input_
    if dim != 0:
        raise NotImplementedError("only dim 0 all-gatherv is supported")
    if isinstance(input_, list):
        return [_all_gatherv(group, world_size, t, dim, sizes) for t in input_]
    return _all_gatherv(group, world_size, input_, dim, sizes)
