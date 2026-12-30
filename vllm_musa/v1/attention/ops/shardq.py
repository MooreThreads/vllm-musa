"""DeepSeek-V4 ShardQ for the MUSA sparse indexer."""

from typing import TYPE_CHECKING

from vllm import envs

from vllm_musa.optimization_contract import policy

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.models.deepseek_v4.attention import DeepseekV4Indexer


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
        indexer.k_cache.gather_shardq_topk = True
