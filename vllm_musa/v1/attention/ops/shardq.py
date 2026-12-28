"""DeepSeek-V4 ShardQ for the MUSA sparse indexer."""

from typing import TYPE_CHECKING

import torch
from vllm import envs
from vllm.distributed import get_tp_group
from vllm.utils.torch_utils import async_tensor_h2d

from vllm_musa.optimization_contract import policy

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.models.deepseek_v4.attention import DeepseekV4Indexer
    from vllm.v1.attention.backends.mla.indexer import (
        DeepseekV32IndexerPrefillMetadata,
    )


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


# Keep this exchange in vllm_musa so the MUSA indexer path does not depend on
# the ROCm-owned helper module.
def exchange_shardq_topk(
    prefill: "DeepseekV32IndexerPrefillMetadata",
    topk_buffer: torch.Tensor,
    width: int,
) -> None:
    """V4 shards only the indexer. Attention needs every prefill row in token order."""
    split = prefill.shardq_split
    if split is None:
        return
    start = split.num_decode_tokens
    sizes = split.num_tokens_per_rank.tolist()
    group = get_tp_group()
    local = topk_buffer[start : start + sizes[group.rank_in_group], :width]
    gathered = group.all_gatherv(local.contiguous(), dim=0, sizes=sizes)
    if (rows := prefill.shardq_rows) is None:
        rows = async_tensor_h2d(split.token_ids + start, device=topk_buffer.device)
        prefill.shardq_rows = rows
    topk_buffer[:, :width].index_copy_(0, rows, gathered)
