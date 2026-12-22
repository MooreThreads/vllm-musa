"""MUSA ShardQ support for the V projection and the sparse indexer."""

from typing import TYPE_CHECKING

import torch
from vllm import envs
from vllm.distributed import get_tp_group
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.attention.ops import shardq

from vllm_musa.optimization_contract import policy

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.models.deepseek_v4.attention import DeepseekV4Indexer
    from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerMetadata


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


def configure_indexer_shardq(
    indexer: "DeepseekV4Indexer", vllm_config: "VllmConfig"
) -> None:
    """Enable local query projection and its metadata together, before cache setup."""
    if (
        indexer.indexer_op.use_musa_native_indexer
        and not indexer.use_fp4_kv
        and not envs.VLLM_DISABLE_PYNCCL
        and policy.deepseek_v4_indexer_shardq_enabled(vllm_config)
    ):
        indexer.shardq_compact_query = True
        indexer.k_cache.use_shardq = True


# Reference: AMD's exchange_shardq_topk in
# vllm/v1/attention/ops/rocm_aiter_mla_sparse.py (vLLM #65555).
# MUSA keeps the split and restore order on the step metadata.
def exchange_shardq_topk(
    metadata: "DeepseekV32IndexerMetadata",
    topk_buffer: torch.Tensor,
    width: int,
) -> None:
    """V4 shards only the indexer. Attention needs every prefill row in token order."""
    split = metadata.shardq_split
    if split is None:
        return
    start = split.num_decode_tokens
    sizes = split.num_tokens_per_rank.tolist()
    group = get_tp_group()
    local = topk_buffer[start : start + sizes[group.rank_in_group], :width]
    gathered = group.all_gatherv(local.contiguous(), dim=0, sizes=sizes)
    if (rows := metadata.shardq_rows) is None:
        rows = async_tensor_h2d(split.token_ids + start, device=topk_buffer.device)
        metadata.shardq_rows = rows
    topk_buffer[:, :width].index_copy_(0, rows, gathered)
