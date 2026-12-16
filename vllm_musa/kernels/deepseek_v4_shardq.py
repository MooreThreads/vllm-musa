# SPDX-License-Identifier: Apache-2.0
"""MUSA DeepSeek-V4 indexer: shard scoring, not the attention heads."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm.config import CUDAGraphMode
from vllm.distributed import get_tp_group
from vllm.forward_context import get_forward_context
from vllm.utils.torch_utils import async_tensor_h2d

from vllm_musa.distributed.all_gatherv import musa_all_gatherv

if TYPE_CHECKING:
    from vllm.models.deepseek_v4.attention import DeepseekV4Indexer


def configure_shardq(indexer: DeepseekV4Indexer) -> None:
    """Opt the native FP8 indexer into the shared ShardQ metadata builder."""
    config = indexer.vllm_config
    parallel = config.parallel_config
    mode = config.compilation_config.cudagraph_mode or CUDAGraphMode.NONE
    if (
        config.attention_config.sparse_mla_shard_q
        and parallel.tensor_parallel_size > 1
        and parallel.decode_context_parallel_size == 1
        and parallel.prefill_context_parallel_size == 1
        and mode.mixed_mode() != CUDAGraphMode.FULL
    ):
        indexer.k_cache.use_shardq = True
        indexer.k_cache.gather_shardq_topk = True
        indexer.shardq_compact_query = True


def exchange_shardq_topk(indexer: DeepseekV4Indexer) -> None:
    """Restore prefill rows before head-sharded attention reads the shared buffer."""
    if not getattr(indexer.k_cache, "gather_shardq_topk", False):
        return
    buffer = indexer.topk_indices_buffer
    assert buffer is not None
    metadata = get_forward_context().attn_metadata
    if not isinstance(metadata, dict):
        # Each request contributes two rounded zigzag chunks per rank. Include
        # the padded send and receives that coexist with the unpadded result.
        config = indexer.vllm_config
        world = config.parallel_config.tensor_parallel_size
        requests = config.scheduler_config.max_num_seqs
        capacity = buffer.shape[0]
        padded = min(capacity, capacity // world + 2 * requests)
        _ = buffer.new_empty((capacity + (world + 1) * padded, indexer.topk_tokens))
        return

    prefill = metadata[indexer.k_cache.prefix].prefill
    if prefill is None or (split := prefill.shardq_split) is None:
        return
    # Even ranks without scoring chunks contribute their initialized -1 rows.
    start = split.num_decode_tokens
    sizes = split.num_tokens_per_rank.tolist()
    group = get_tp_group()
    topk = buffer[:, : indexer.topk_tokens]
    local = topk[start : start + sizes[group.rank_in_group]]
    gathered = musa_all_gatherv(group, group.world_size, local, dim=0, sizes=sizes)
    if gathered is None:
        gathered = group.all_gatherv(local.contiguous(), dim=0, sizes=sizes)
    if (rows := prefill.shardq_rows) is None:
        rows = async_tensor_h2d(split.token_ids + start, device=buffer.device)
        prefill.shardq_rows = rows
    topk.index_copy_(0, rows, gathered)
