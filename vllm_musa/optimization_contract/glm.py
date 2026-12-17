from __future__ import annotations

from dataclasses import replace

from .types import (
    ExecutionSignature,
    ModelFamily,
    ModelRole,
    ModelSignature,
    MusaOptimizationContract,
    OptimizationFeature,
)


def _is_glm5_dsa(model: ModelSignature) -> bool:
    architectures = set(model.outer_architectures or model.architectures)
    return "GlmMoeDsaForCausalLM" in architectures or model.model_type == "glm_moe_dsa"


def resolve_glm_contract(
    model: ModelSignature,
    execution: ExecutionSignature,
) -> MusaOptimizationContract | None:
    if not _is_glm5_dsa(model):
        return None

    model = replace(model, family=ModelFamily.GLM5, role=ModelRole.TEXT)
    preferred = {
        OptimizationFeature.GLM5_EAGER_MCCL_INIT,
    }
    if model.dtype == "bfloat16" and model.quantization == "fp8":
        preferred.add(OptimizationFeature.MOE_MASKED_FP8_ROW_SPLIT)
        preferred.add(OptimizationFeature.GLM5_SHARED_EXPERT_OVERLAP)
        preferred.add(OptimizationFeature.GLM5_PER_EXPERT_FP8_GEMM)
        if execution.enable_expert_parallel and not execution.enable_eplb:
            preferred.add(OptimizationFeature.MOE_PACKED_ROUTES)
        if model.uses_mla:
            preferred.add(OptimizationFeature.SPARSE_MLA_PACK_WEIGHTS)
            preferred.add(OptimizationFeature.SPARSE_MLA_DIRECT_V_UP)
            preferred.add(OptimizationFeature.SPARSE_MLA_PACK_DECODE_QUERY)
    if (
        model.dtype == "bfloat16"
        and model.quantization == "fp8"
        and model.uses_mla is True
        and model.index_topk == 2048
    ):
        preferred.add(OptimizationFeature.GLM5_SPARSE_MLA_MATE_PREFILL)
        if execution.decode_context_parallel_size == 1 and not execution.enable_dbo:
            preferred.add(OptimizationFeature.SPARSE_INDEXER_PREFILL_SCHEDULE)
        if (
            execution.decode_context_parallel_size == 1
            and execution.prefill_context_parallel_size == 1
        ):
            preferred.add(OptimizationFeature.SPARSE_MLA_SHARD_Q)
            if not execution.enable_dbo:
                preferred.add(OptimizationFeature.SPARSE_INDEXER_CONTIGUOUS_PREFILL)
                if execution.compilation_mode == "none":
                    preferred.add(OptimizationFeature.SPARSE_MLA_QKV_A_ROW_SPLIT)

    return MusaOptimizationContract(
        model=model,
        execution=execution,
        profile="glm5",
        supported_features=frozenset(preferred),
        preferred_features=frozenset(preferred),
    )
