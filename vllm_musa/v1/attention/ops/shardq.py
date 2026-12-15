"""ShardQ output restoration for the V projection."""

import torch
from vllm.triton_utils import tl, triton
from vllm.v1.attention.ops import shardq


@triton.jit
def _restore_for_v_up(
    src, token_ids, dst, head_stride, HEADS: tl.constexpr, WIDTH: tl.constexpr
):
    source = tl.program_id(0).to(tl.int64)
    head = source % HEADS
    token = tl.load(token_ids + source // HEADS).to(tl.int64)
    columns = tl.arange(0, WIDTH)
    values = tl.load(src + source * WIDTH + columns)
    tl.store(dst + head * head_stride + token * WIDTH + columns, values)


def unshard_out(
    out: torch.Tensor, metadata: shardq.ShardQMetadata, decode_out: torch.Tensor | None
) -> torch.Tensor:
    """Restore collective ShardQ output directly into the V projection layout."""
    if shardq._workspace is not None or not getattr(
        metadata.attn_metadata, "head_major_output", False
    ):
        return shardq.unshard_out(out, metadata, decode_out)

    counts = metadata.num_tokens_per_rank
    world = len(counts)
    heads, width = out.shape[1] // world, out.shape[2]
    send = out.unflatten(1, (world, heads)).transpose(0, 1).contiguous()
    rows = metadata.token_ids.numel()
    recv = out.new_empty((rows, heads, width))
    shardq._all_to_all(send, recv, None, counts)

    prefix = metadata.num_decode_tokens
    output = out.new_empty((heads, prefix + rows, width))
    _restore_for_v_up[(rows * heads,)](
        recv, metadata.token_ids, output[:, prefix:], output.stride(0), heads, width
    )
    restored = output.transpose(0, 1)
    if decode_out is not None:
        restored[:prefix] = decode_out
    return restored
