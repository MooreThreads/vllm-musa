from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, IntFlag


class ModelFamily(str, Enum):
    UNKNOWN = "unknown"
    DEEPSEEK_V4 = "deepseek_v4"
    DEEPSEEK_V41 = "deepseek_v4.1"
    GLM5 = "glm5"
    PADDLEOCR_VL = "paddleocr_vl"
    QWEN2 = "qwen2"
    QWEN3 = "qwen3"
    QWEN35_36 = "qwen3.5_3.6"
    QWEN4_EXP = "qwen4_exp"


class ModelRole(str, Enum):
    UNKNOWN = "unknown"
    TEXT = "text_generation"
    MTP_DRAFT = "mtp_draft"
    COSYVOICE_TALKER = "cosyvoice_talker"


class OptimizationFeature(str, Enum):
    DEEPSEEK_V4_NATIVE_SPARSE_INDEXER = "deepseek_v4.native_sparse_indexer"
    DEEPSEEK_V4_INDEXER_SHARD_Q = "deepseek_v4.indexer_shard_q"
    DEEPSEEK_V4_MATERIALIZED_PREFILL_INDEXER = (
        "deepseek_v4.materialized_prefill_indexer"
    )
    DEEPSEEK_V4_TP8_FLASHMLA_SPARSE_PAGE256 = "deepseek_v4.tp8_flashmla_sparse_page256"
    DEEPSEEK_V4_TP8_MTP_SPARSE_PREFILL_HEADROOM = (
        "deepseek_v4.tp8_mtp_sparse_prefill_headroom"
    )
    DEEPSEEK_V4_TP8_MTP_ASYNC_PREFILL_QUEUE_FENCE = (
        "deepseek_v4.tp8_mtp_async_prefill_queue_fence"
    )
    DEEPSEEK_V4_TP8_FUSED_ADD_RMSNORM_BLOCK256 = (
        "deepseek_v4.tp8_fused_add_rmsnorm_block256"
    )
    DEEPSEEK_V4_CAR_GRAPH_INPUT_CAPTURE_GUARD = (
        "deepseek_v4.car_graph_input_capture_guard"
    )
    DEEPSEEK_V4_MTP_CAR_GRAPH_REGISTERED_INPUTS = (
        "deepseek_v4.mtp_car_graph_registered_inputs"
    )
    DEEPSEEK_V4_MTP_CAR_GRAPH_STAGING_ARENA = "deepseek_v4.mtp_car_graph_staging_arena"
    DEEPSEEK_V41_MXFP4_SHARED_EXPERT_OVERLAP = (
        "deepseek_v4.1.mxfp4_shared_expert_overlap"
    )
    DEEPSEEK_V41_SHARED_EXPERT_FOLD = "deepseek_v4.1.shared_expert_fold"
    DEEPSEEK_V41_DENSE_FP8_BLOCK128 = "deepseek_v4.1.dense_fp8_block128"
    DEEPSEEK_V41_W4AFP8_SHARED_EXPERT_OVERLAP = (
        "deepseek_v4.1.w4afp8_shared_expert_overlap"
    )
    QWEN_LEGACY_SAMPLING = "qwen.legacy_sampling"
    QWEN_FA3_SCHEDULER = "qwen.fa3_scheduler"
    QWEN_FA3_SINGLE_REQUEST_METADATA = "qwen.fa3_single_request_metadata"
    QWEN2_ROPE_KV_PRESPLIT = "qwen2.rope_kv_presplit"
    MINERU_QWEN2_VL_ROTARY = "qwen2_vl.mineru_rotary"
    QWEN3_QK_ROPE_KV_PRESPLIT = "qwen3.qk_rope_kv_presplit"
    QWEN3_DENSE_FP8_POST_GRAD_FUSIONS = "qwen3.dense_fp8_post_grad_fusions"
    QWEN35_GDN_WIDTH4_PREFILL = "qwen3.5_3.6.gdn_width4_prefill"
    QWEN_UNIFORM_DECODE_VIEWS = "qwen.uniform_decode_views"
    QWEN_UNIFORM_SAMPLE_COUNTS = "qwen.uniform_sample_counts"
    QWEN_SAMPLE_INPUT_VIEWS = "qwen.sample_input_views"
    QWEN_LEGACY_GUMBEL = "qwen.legacy_gumbel"
    QWEN_V2_GUMBEL = "qwen.v2_gumbel"
    QWEN_TP4_SHARDED_GUMBEL = "qwen.tp4_sharded_gumbel"
    QWEN4_EXP_FP8_BLOCK_MOE_GEMV = "qwen4_exp.fp8_block_moe_gemv"
    QWEN4_EXP_DEEPGEMM_PREFILL = "qwen4_exp.deepgemm_prefill"
    QWEN35_SHARED_EXPERT_FOLD = "qwen3.5_3.6.shared_expert_fold"
    QWEN35_INTERLEAVED_MROPE_QK = "qwen3.5_3.6.interleaved_mrope_qk"
    QWEN35_VISION_ROTARY_BF16 = "qwen3.5_3.6.vision_rotary_bf16"
    GLM5_SPARSE_MLA_MATE_PREFILL = "glm5.sparse_mla_mate_prefill"
    GLM5_EAGER_MCCL_INIT = "glm5.eager_mccl_init"
    GLM5_SHARED_EXPERT_OVERLAP = "glm5.shared_expert_overlap"
    GLM5_PER_EXPERT_FP8_GEMM = "glm5.per_expert_fp8_gemm"
    MOE_PACKED_ROUTES = "moe.packed_routes"
    MOE_MASKED_FP8_ROW_SPLIT = "moe.masked_fp8_row_split"
    SPARSE_INDEXER_PREFILL_SCHEDULE = "sparse_indexer.prefill_schedule"
    SPARSE_INDEXER_CONTIGUOUS_PREFILL = "sparse_indexer.contiguous_prefill"
    SPARSE_MLA_PACK_WEIGHTS = "sparse_mla.pack_weights"
    SPARSE_MLA_DIRECT_V_UP = "sparse_mla.direct_v_up"
    SPARSE_MLA_PACK_DECODE_QUERY = "sparse_mla.pack_decode_query"
    SPARSE_MLA_SHARD_Q = "sparse_mla.shard_q"
    SPARSE_MLA_QKV_A_ROW_SPLIT = "sparse_mla.qkv_a_row_split"
    PADDLEOCR_VL_ROTARY = "paddleocr_vl.rotary"


class FusedMoEOptimizationFeature(IntFlag):
    """Graph-static feature bits carried through the MUSA fused-MoE op."""

    QWEN4_FP8_BLOCK_MOE_GEMV = 1 << 0
    QWEN4_DEEPGEMM_PREFILL = 1 << 1


@dataclass(frozen=True, slots=True)
class ModelSignature:
    family: ModelFamily
    role: ModelRole
    architectures: tuple[str, ...]
    model_type: str | None
    dtype: str | None
    quantization: str | None
    hidden_size: int | None
    intermediate_size: int | None
    num_hidden_layers: int | None
    num_attention_heads: int | None
    num_key_value_heads: int | None
    head_dim: int | None
    vocab_size: int | None
    num_experts: int | None
    num_experts_per_tok: int | None
    num_shared_experts: int | None
    moe_intermediate_size: int | None
    expert_dtype: str | None
    hidden_act: str | None
    swiglu_limit: float | None
    gdn_conv_width: int | None
    gdn_conv_dim: int | None
    has_routed_experts: bool | None
    enforce_eager: bool
    outer_architectures: tuple[str, ...] = ()
    text_architectures: tuple[str, ...] = ()
    outer_model_type: str | None = None
    uses_mla: bool | None = None
    index_topk: int | None = None
    quant_block_shape: tuple[int, ...] | None = None
    is_hybrid: bool | None = None


@dataclass(frozen=True, slots=True)
class ExecutionSignature:
    tensor_parallel_size: int
    pipeline_parallel_size: int
    data_parallel_size: int
    decode_context_parallel_size: int
    has_speculative_config: bool
    has_quant_config: bool
    is_pooling_model: bool
    has_parallel_config: bool
    cache_dtype: str | None
    cache_block_size: int | None
    max_num_seqs: int | None
    attention_backend: str | None = None
    compilation_mode: str | None = None
    cudagraph_mode: str | None = None
    batch_invariant_enabled: bool = False
    speculative_method: str | None = None
    async_scheduling: bool = False
    enable_expert_parallel: bool = False
    enable_eplb: bool = False
    enable_dbo: bool = False
    v2_model_runner: bool = True
    prefill_context_parallel_size: int = 1


@dataclass(frozen=True, slots=True)
class MusaOptimizationContract:
    model: ModelSignature
    execution: ExecutionSignature
    profile: str
    supported_features: frozenset[OptimizationFeature]
    preferred_features: frozenset[OptimizationFeature]

    def supports(self, feature: OptimizationFeature) -> bool:
        return feature in self.supported_features

    def prefers(self, feature: OptimizationFeature) -> bool:
        return feature in self.preferred_features
