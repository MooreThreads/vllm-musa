# SPDX-License-Identifier: Apache-2.0
"""Contract-backed policy queries used by platform consumers.

Model eligibility belongs to the optimization-contract package.  Keeping these
small queries here prevents the platform module from becoming a registry of
model-name and shape predicates while preserving the dynamic guards in each
consumer.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any

from . import mega
from .deepseek_v41 import _DEEPSEEK_V41_MODEL_TYPES, matches_mxfp4_execution
from .resolver import _text_config, config_attr, resolve_optimization_contract
from .types import ModelFamily, MusaOptimizationContract, OptimizationFeature

_DEEPSEEK_V4_SPARSE_PADDED_HEADS = 64
_DEEPSEEK_V4_SPARSE_HEAD_DIM = 512
_DEEPSEEK_V4_SPARSE_DTYPE_BYTES = 2
# Contract default for DSV4 long-prefill materialized indexer logits. The
# generic environment knob remains available to non-DSV4 paths.
_DEEPSEEK_V4_LONG_PREFILL_LOGITS_MB = 512
# Gloo shard of indexer query rows pays off only past ~64k compressed keys
# (~256k tokens). Below that, per-layer D2H + CPU all_gather dominates.
_DEEPSEEK_V4_LONG_PREFILL_TP_PARTITION_MIN_SEQ_LEN = 65536
# DSV4 prefill score GEMMs above the multi-stream token threshold run on
# DeepGEMM bf16 rather than the FP32 SIMT path.
_DEEPSEEK_V4_PREFILL_SCORE_DEEPGEMM = True
_DEEPSEEK_V4_CUSTOM_AR_ALLOCATOR_MARGIN_BYTES = 512 * 1024 * 1024
_DEEPSEEK_V4_MTP4_TOKENS_PER_REQUEST = 5
# The exact MTP4 graph ladder is 5 * batch_size. The graph-local CAR contract
# covers descriptors whose launch grid stays below the long-descriptor path;
# the 32/64-request descriptors retain the standard collective. Keeping the
# set explicit prevents a future capture ladder from entering an unproved path
# merely because its token count happens to fit the arena.
_DEEPSEEK_V4_MTP_CAR_GRAPH_REQUEST_SIZES = (1, 2, 4, 8, 16)
_DEEPSEEK_V4_MTP_CAR_GRAPH_BUFFER_BYTES = 512 * 1024 * 1024
_DEEPSEEK_V4_MTP_CAR_EAGER_ALIGNMENT_BYTES = 4 * 1024 * 1024
_DEEPSEEK_V4_MTP_CAR_MAX_META_BYTES_PER_SLOT = 16 * 1024
_NON_FP8_QUANT_METHODS = frozenset(
    {
        "awq",
        "awq_marlin",
        "bitsandbytes",
        "experts_int8",
        "gguf",
        "gptq",
        "gptq_marlin",
        "marlin",
        "qqq",
        "smoothquant",
        "squeezellm",
        "w8a8_int8",
    }
)


@dataclass(frozen=True, slots=True)
class DeepSeekV4MtpCarGraphStagingPlan:
    """Capture-time resource contract for DSV4 MTP4 JIT CAR graphs."""

    eager_reserve_bytes: int
    capture_descriptors: frozenset[tuple[int, int]]
    car_ops_per_descriptor: int
    bytes_per_token: int
    graph_data_capacity_bytes: int
    graph_meta_capacity_bytes: int
    max_meta_bytes_per_slot: int
    communicator_buffer_bytes: int

    def allows_descriptor(self, descriptor: Any) -> bool:
        if descriptor is None or not bool(getattr(descriptor, "uniform", False)):
            return False
        if bool(getattr(descriptor, "has_lora", False)) or int(
            getattr(descriptor, "num_active_loras", 0) or 0
        ):
            return False
        num_tokens = getattr(descriptor, "num_tokens", None)
        num_reqs = getattr(descriptor, "num_reqs", None)
        if (
            not isinstance(num_tokens, int)
            or isinstance(num_tokens, bool)
            or not isinstance(num_reqs, int)
            or isinstance(num_reqs, bool)
        ):
            return False
        key = (num_tokens, num_reqs)
        return key in self.capture_descriptors

    def expected_descriptor_data_bytes(self, num_tokens: int) -> int:
        return self.car_ops_per_descriptor * num_tokens * self.bytes_per_token


class ExactIndexerMaterializationMode(Enum):
    """Which exact-indexer fast paths may materialize logits for top-k selection.

    STANDARD allows logits materialization for both exact prefill and decode.
    A successful V4.1 candidate lookup bypasses this path. This mode does
    not select the top-k backend.
    """

    DISABLED = "disabled"
    DECODE_ONLY = "decode_only"
    STANDARD = "standard"
    DEEPSEEK_V4 = "deepseek_v4"


def exact_indexer_materialization_mode(
    vllm_config: Any,
    *,
    contract: MusaOptimizationContract | None = None,
) -> ExactIndexerMaterializationMode:
    """Select the exact-indexer mode from the model family and contract.

    DeepSeek-V4 decode does not require the materialized-prefill preference;
    the preference extends eligibility to prefill on the same layout.
    """
    if contract is None:
        contract = resolve_optimization_contract(vllm_config)
    family = contract.model.family
    if family in (ModelFamily.GLM5, ModelFamily.DEEPSEEK_V41):
        return ExactIndexerMaterializationMode.STANDARD
    if family is ModelFamily.DEEPSEEK_V4:
        if contract.prefers(
            OptimizationFeature.DEEPSEEK_V4_MATERIALIZED_PREFILL_INDEXER
        ):
            return ExactIndexerMaterializationMode.DEEPSEEK_V4
        return ExactIndexerMaterializationMode.DECODE_ONLY
    return ExactIndexerMaterializationMode.DISABLED


def deepseek_v4_indexer_shardq_enabled(
    vllm_config: Any, *, contract: MusaOptimizationContract | None = None
) -> bool:
    """Allow per-step indexer rows only outside full prefill graph capture."""
    if contract is None:
        contract = resolve_optimization_contract(vllm_config)
    attention = vllm_config.attention_config
    return (
        contract.prefers(OptimizationFeature.DEEPSEEK_V4_INDEXER_SHARD_Q)
        and not contract.execution.enable_dbo
        and attention.sparse_mla_shard_q
        and attention.hisparse_config is None
        and contract.execution.cudagraph_mode != "full"
    )


def deepseek_v4_long_prefill_logits_budget_mb() -> int:
    """Return the validated DSV4 long-prefill logits budget in MiB."""
    return _DEEPSEEK_V4_LONG_PREFILL_LOGITS_MB


def deepseek_v4_long_prefill_tp_partition_min_seq_len() -> int:
    """Return the compressed-key length where Gloo TP sharding of indexer rows pays
    off."""
    return _DEEPSEEK_V4_LONG_PREFILL_TP_PARTITION_MIN_SEQ_LEN


def deepseek_v4_prefill_score_deepgemm_enabled() -> bool:
    """Return whether large DSV4 prefill score GEMMs run on DeepGEMM."""
    return _DEEPSEEK_V4_PREFILL_SCORE_DEEPGEMM


def deepseek_v41_indexer_context_threshold(vllm_config: Any) -> int:
    """Return the V2 cutoff, or zero to retain unspecialized candidate routing."""
    config = vllm_config.model_config.hf_text_config
    spec = vllm_config.speculative_config
    if (
        getattr(config, "model_type", None) not in ("deepseek_v41", "deepseek_v41_text")
        or getattr(config, "candidate_source_layer_id", -1) < 0
        or getattr(config, "candidate_topk_blocks", 0) <= 0
        or (spec is not None and getattr(spec, "method", None) != "dspark")
        or vllm_config.parallel_config.use_ubatching
        or vllm_config.parallel_config.data_parallel_size != 1
    ):
        return 0
    return 32768


def prefers_feature(vllm_config: Any, feature: OptimizationFeature) -> bool:
    """Return whether a config's frozen contract prefers ``feature``."""
    return resolve_optimization_contract(vllm_config).prefers(feature)


def select_masked_fp8_quant(moe_config: Any, default: Callable) -> Callable:
    """Bind the DeepEP LL activation quantizer once per expert layer."""
    if not moe_config.use_deepep_ll_kernels:
        return default

    from vllm.config import get_current_vllm_config_or_none

    config = get_current_vllm_config_or_none()
    if (
        config is not None
        and config.kernel_config.enable_moe_masked_fp8_row_split
        and prefers_feature(config, OptimizationFeature.MOE_MASKED_FP8_ROW_SPLIT)
    ):
        from vllm_musa.model_executor.layers.fused_moe.masked_quant import (
            row_split_masked_silu_mul_quant,
        )

        return row_split_masked_silu_mul_quant
    return default


def use_packed_routes(moe_config: Any) -> bool:
    if moe_config.per_expert_gemm_token_threshold is None:
        return False

    from vllm.config import get_current_vllm_config

    config = get_current_vllm_config()
    return config.kernel_config.enable_moe_packed_routes and prefers_feature(
        config, OptimizationFeature.MOE_PACKED_ROUTES
    )


def per_expert_fp8_gemm_token_threshold() -> int | None:
    from vllm.compilation.backends import model_tag
    from vllm.config import get_current_vllm_config_or_none
    from vllm.platforms import current_platform

    config = get_current_vllm_config_or_none()
    if (
        config is not None
        and config.kernel_config.enable_moe_per_expert_gemm
        and model_tag == "backbone"
        and prefers_feature(config, OptimizationFeature.GLM5_PER_EXPERT_FP8_GEMM)
        and current_platform.is_device_capability(31)
    ):
        return config.kernel_config.moe_per_expert_gemm_token_threshold
    return None


def deepseek_v4_mtp_car_graph_guard_enabled(vllm_config: Any) -> bool:
    """Guard eligible DSV4 MTP graph CAR even when no arena plan exists."""
    return resolve_optimization_contract(vllm_config).supports(
        OptimizationFeature.DEEPSEEK_V4_MTP_CAR_GRAPH_STAGING_ARENA
    )


def deepseek_v4_mtp_graph_registered_inputs_enabled(vllm_config: Any) -> bool:
    """Return the contract decision for the DSV4 MTP graph CAR path."""
    return prefers_feature(
        vllm_config,
        OptimizationFeature.DEEPSEEK_V4_MTP_CAR_GRAPH_REGISTERED_INPUTS,
    )


def deepseek_v4_mtp_car_graph_staging_plan(
    vllm_config: Any,
) -> DeepSeekV4MtpCarGraphStagingPlan | None:
    """Return the bounded DSV4 MTP4 graph staging plan, or fail closed."""
    if not prefers_feature(
        vllm_config,
        OptimizationFeature.DEEPSEEK_V4_MTP_CAR_GRAPH_STAGING_ARENA,
    ):
        return None
    speculative_config = getattr(vllm_config, "speculative_config", None)
    if (
        getattr(speculative_config, "num_speculative_tokens", None)
        != _DEEPSEEK_V4_MTP4_TOKENS_PER_REQUEST - 1
    ):
        return None
    scheduler_config = getattr(vllm_config, "scheduler_config", None)
    model_config = getattr(vllm_config, "model_config", None)
    text_config = getattr(model_config, "hf_text_config", None)
    max_num_batched_tokens = int(
        getattr(scheduler_config, "max_num_batched_tokens", 0) or 0
    )
    hidden_size = int(getattr(text_config, "hidden_size", 0) or 0)
    num_hidden_layers = int(getattr(text_config, "num_hidden_layers", 0) or 0)
    if max_num_batched_tokens <= 0 or hidden_size <= 0 or num_hidden_layers <= 0:
        return None
    required_eager_bytes = max_num_batched_tokens * hidden_size * 2
    alignment = _DEEPSEEK_V4_MTP_CAR_EAGER_ALIGNMENT_BYTES
    eager_reserve_bytes = (
        (required_eager_bytes + alignment - 1) // alignment * alignment
    )
    capture_descriptors = frozenset(
        (
            _DEEPSEEK_V4_MTP4_TOKENS_PER_REQUEST * num_reqs,
            num_reqs,
        )
        for num_reqs in _DEEPSEEK_V4_MTP_CAR_GRAPH_REQUEST_SIZES
    )
    # The exact DeepSeek-V4 graph contains two CAR sites per transformer layer
    # plus the final model-parallel reduction. Every captured CAR ordinal gets
    # a disjoint slice so graph replay never depends on host-side stream/queue
    # ordering to protect shared signal or staging storage. The capture-time
    # manifest checks the operation count and tensor bytes on every rank.
    car_ops_per_descriptor = 2 * num_hidden_layers + 1
    bytes_per_token = hidden_size * 2
    graph_slot_count = car_ops_per_descriptor * len(capture_descriptors)
    graph_data_capacity_bytes = (
        car_ops_per_descriptor
        * sum(num_tokens for num_tokens, _ in capture_descriptors)
        * bytes_per_token
    )
    # DSV4 H=4096 BF16 inputs and the conservative meta bound are both
    # 256-byte aligned, so runtime align(meta_size + input_bytes, 256) is
    # bounded exactly by input_bytes + max_meta_bytes_per_slot.
    graph_meta_capacity_bytes = (
        graph_data_capacity_bytes
        + graph_slot_count * _DEEPSEEK_V4_MTP_CAR_MAX_META_BYTES_PER_SLOT
    )
    required_communicator_buffer_bytes = max(
        eager_reserve_bytes + graph_data_capacity_bytes,
        eager_reserve_bytes
        + _DEEPSEEK_V4_MTP_CAR_MAX_META_BYTES_PER_SLOT
        + graph_meta_capacity_bytes,
    )
    communicator_buffer_bytes = (
        (
            required_communicator_buffer_bytes
            + _DEEPSEEK_V4_MTP_CAR_EAGER_ALIGNMENT_BYTES
            - 1
        )
        // _DEEPSEEK_V4_MTP_CAR_EAGER_ALIGNMENT_BYTES
        * _DEEPSEEK_V4_MTP_CAR_EAGER_ALIGNMENT_BYTES
    )
    if communicator_buffer_bytes > _DEEPSEEK_V4_MTP_CAR_GRAPH_BUFFER_BYTES:
        return None
    return DeepSeekV4MtpCarGraphStagingPlan(
        eager_reserve_bytes=eager_reserve_bytes,
        capture_descriptors=capture_descriptors,
        car_ops_per_descriptor=car_ops_per_descriptor,
        bytes_per_token=bytes_per_token,
        graph_data_capacity_bytes=graph_data_capacity_bytes,
        graph_meta_capacity_bytes=graph_meta_capacity_bytes,
        max_meta_bytes_per_slot=_DEEPSEEK_V4_MTP_CAR_MAX_META_BYTES_PER_SLOT,
        communicator_buffer_bytes=communicator_buffer_bytes,
    )


def deepseek_v4_mtp_async_prefill_queue_fence_enabled(vllm_config: Any) -> bool:
    """Return whether this execution contract needs the async queue fence."""
    return prefers_feature(
        vllm_config, OptimizationFeature.DEEPSEEK_V4_TP8_MTP_ASYNC_PREFILL_QUEUE_FENCE
    )


def deepseek_v4_mtp_prefill_step_requires_sync(scheduler_output: Any) -> bool:
    """Return whether a scheduler step contains DSV4 prefill/context work."""

    # New requests always contain context work. Cached requests expose the
    # scheduler's explicit context-phase fact, which remains correct when
    # structured output drops every speculative token from a pure decode step.
    if getattr(scheduler_output, "scheduled_new_reqs", ()):
        return True
    cached_reqs = getattr(scheduler_output, "scheduled_cached_reqs", None)
    return 0 in getattr(cached_reqs, "num_output_tokens", ())


def model_has_routed_experts(model_config: Any | None) -> bool:
    """Return whether a lightweight model config has routed experts.

    The platform no longer owns this predicate; this compatibility query is
    kept for tests and older consumers while the resolver remains the source
    of truth for complete ``VllmConfig`` objects.
    """
    if model_config is None:
        return False
    is_model_moe = getattr(model_config, "is_model_moe", None)
    if callable(is_model_moe):
        try:
            return bool(is_model_moe())
        except (AttributeError, TypeError, ValueError):
            return False
    is_moe = getattr(model_config, "is_moe", None)
    if is_moe is not None:
        return bool(is_moe)
    hf_text_config = getattr(model_config, "hf_text_config", None)
    if hf_text_config is None:
        hf_config = getattr(model_config, "hf_config", None)
        hf_text_config = getattr(hf_config, "text_config", hf_config)
    expert_values = [
        config_attr(hf_text_config, name)
        for name in (
            "num_experts",
            "moe_num_experts",
            "n_routed_experts",
            "num_local_experts",
        )
    ]
    if any(value is not None for value in expert_values):
        return any(bool(value) for value in expert_values)
    architectures = getattr(model_config, "architectures", None)
    if architectures is None:
        architectures = getattr(hf_text_config, "architectures", None)
    return any(
        "moe" in str(architecture).lower() for architecture in architectures or ()
    )


def deepseek_v4_flashmla_sparse_page_size(vllm_config: Any) -> int:
    """Return the contract-selected sparse FlashMLA page size."""
    if prefers_feature(
        vllm_config,
        OptimizationFeature.DEEPSEEK_V4_TP8_FLASHMLA_SPARSE_PAGE256,
    ):
        return 256
    return 64


def deepseek_v4_mtp_sparse_prefill_headroom_bytes(vllm_config: Any) -> int:
    """Return transient H64 query workspace omitted by MTP profiling.

    When JIT custom all-reduce is enabled, its persistent 512-MiB-class
    staging allocation increases fragmentation around the equally large
    padded query. Keep one additional staging-sized margin so the production
    query allocation remains satisfiable at high memory utilization. The
    explicit ``--disable-custom-all-reduce`` path does not need that margin.
    """
    if not prefers_feature(
        vllm_config,
        OptimizationFeature.DEEPSEEK_V4_TP8_MTP_SPARSE_PREFILL_HEADROOM,
    ):
        return 0
    scheduler_config = getattr(vllm_config, "scheduler_config", None)
    max_num_batched_tokens = int(
        getattr(scheduler_config, "max_num_batched_tokens", 0) or 0
    )
    if max_num_batched_tokens <= 0:
        return 0
    workspace_bytes = (
        max_num_batched_tokens
        * _DEEPSEEK_V4_SPARSE_PADDED_HEADS
        * _DEEPSEEK_V4_SPARSE_HEAD_DIM
        * _DEEPSEEK_V4_SPARSE_DTYPE_BYTES
    )
    parallel_config = getattr(vllm_config, "parallel_config", None)
    custom_all_reduce_enabled = not bool(
        getattr(parallel_config, "disable_custom_all_reduce", False)
    )
    if custom_all_reduce_enabled:
        workspace_bytes += _DEEPSEEK_V4_CUSTOM_AR_ALLOCATOR_MARGIN_BYTES
    return workspace_bytes


def will_capture_piecewise_cudagraph(vllm_config: Any) -> bool:
    """Return whether ``vllm_config`` may capture PIECEWISE CUDA graphs.

    Called from ``check_and_update_config`` (``VllmConfig.__post_init__``) before
    vLLM finalizes ``compilation_config.backend``/``mode`` and ``cudagraph_mode``
    defaults, as well as at layer construction once finalized. Exclude
    ``enforce_eager``, ``mode == NONE``, or an explicitly non-piecewise
    ``cudagraph_mode``; ``cudagraph_mode is None`` means not yet defaulted and
    resolves to ``FULL_AND_PIECEWISE`` in V1, except when MUSA DFlash full-wrap
    (``VLLM_MUSA_DFLASH_FULL_WRAP != "0"`` with positive speculative tokens)
    coerces ``cudagraph_mode`` to ``FULL``.
    """
    if getattr(vllm_config.model_config, "enforce_eager", False):
        return False
    comp = vllm_config.compilation_config
    if comp is None:
        return False
    mode = getattr(comp, "mode", None)
    if (
        mode == 0
        or getattr(mode, "name", None) == "NONE"
        or (isinstance(mode, str) and mode.strip().upper() == "NONE")
    ):
        return False
    cg_mode = getattr(comp, "cudagraph_mode", None)
    if cg_mode is None:
        spec_config = getattr(vllm_config, "speculative_config", None)
        use_dflash = getattr(spec_config, "use_dflash", None)
        is_dflash = spec_config is not None and (
            use_dflash()
            if callable(use_dflash)
            else getattr(spec_config, "method", None) == "dflash"
        )
        return not (
            is_dflash
            and bool(getattr(spec_config, "num_speculative_tokens", None))
            and os.environ.get("VLLM_MUSA_DFLASH_FULL_WRAP", "1") != "0"
        )
    return bool(cg_mode.has_piecewise_cudagraphs())


def _quant_config_may_use_fp8(vllm_config: Any) -> bool:
    quant_config = getattr(vllm_config, "quant_config", None)
    if quant_config is None:
        return False
    get_name = getattr(quant_config, "get_name", None)
    if callable(get_name):
        try:
            method_name = str(get_name() or "").strip().lower()
        except Exception:
            method_name = ""
        if method_name in _NON_FP8_QUANT_METHODS:
            return False
    else:
        model_quant = getattr(
            getattr(vllm_config, "model_config", None), "quantization", None
        )
        if (
            isinstance(model_quant, str)
            and model_quant.strip().lower() in _NON_FP8_QUANT_METHODS
        ):
            return False
    return True


def should_route_quantized_piecewise_ops_native(vllm_config: Any) -> bool:
    """Whether the FP8 PIECEWISE CUDAGraph native safety route applies."""
    if vllm_config is None:
        return False
    return _quant_config_may_use_fp8(vllm_config) and will_capture_piecewise_cudagraph(
        vllm_config
    )


def bind_quantized_piecewise_native_route(
    owner: Any, vllm_config: Any | None = None
) -> bool | None:
    """Bind the per-config quantized PIECEWISE native safety flag onto a layer."""
    if vllm_config is None:
        try:
            from vllm.config import get_current_vllm_config_or_none

            vllm_config = get_current_vllm_config_or_none()
        except Exception:
            vllm_config = None
    route = (
        should_route_quantized_piecewise_ops_native(vllm_config)
        if vllm_config is not None
        else None
    )
    owner._musa_quant_piecewise_native = route
    return route


def should_use_native_quantized_piecewise_op(owner: Any) -> bool:
    """Return whether an FP8-scale-sensitive OOT op should route to native."""
    from vllm_musa.utils.environ import envs

    if envs.VLLM_MUSA_CUSTOM_OP_USE_NATIVE.is_set():
        return envs.VLLM_MUSA_CUSTOM_OP_USE_NATIVE.get()
    bound = getattr(owner, "_musa_quant_piecewise_native", None)
    if bound is not None:
        return bool(bound)
    try:
        from vllm.config import get_current_vllm_config_or_none

        vllm_config = get_current_vllm_config_or_none()
    except Exception:
        vllm_config = None
    return should_route_quantized_piecewise_ops_native(vllm_config)


def sparse_indexer_context_threshold(vllm_config: Any) -> int:
    """Return V2 sparse-indexer candidate context cutoff, or zero if unspecialized."""
    return deepseek_v41_indexer_context_threshold(vllm_config)


def async_prefill_queue_fence_fn(vllm_config: Any):
    """Return the step-sync predicate when async prefill queue fencing is required."""
    if deepseek_v4_mtp_async_prefill_queue_fence_enabled(vllm_config):
        return deepseek_v4_mtp_prefill_step_requires_sync
    return False


def extra_kv_cache_headroom_reserve_bytes(vllm_config: Any) -> int:
    """Return model-specific KV-cache scratch headroom bytes to reserve on MUSA."""
    config = getattr(getattr(vllm_config, "model_config", None), "hf_config", None)
    architectures = set(getattr(config, "architectures", None) or ())
    if not any("DeepseekV4" in architecture for architecture in architectures):
        return 0
    spec_config = getattr(vllm_config, "speculative_config", None)
    if spec_config is None or getattr(spec_config, "num_speculative_tokens", 0) <= 0:
        return 0
    if getattr(vllm_config.parallel_config, "tensor_parallel_size", 1) != 8:
        return 0

    model_config = vllm_config.model_config
    scheduler_config = vllm_config.scheduler_config
    cache_config = vllm_config.cache_config
    num_layers = model_config.get_num_layers(vllm_config.parallel_config)
    sparse_layers = sum(
        1
        for layer_idx in range(num_layers)
        if layer_idx >= getattr(config, "first_k_dense_replace", num_layers)
        and (layer_idx + 1) % max(1, getattr(config, "k_dense_replace", 1)) != 0
    )
    if sparse_layers == 0:
        return 0

    max_tokens = scheduler_config.max_num_batched_tokens
    compress_ratio = 4
    top_k = getattr(config, "index_topk", 2048)
    window_size = getattr(config, "sliding_window", 0) or 0
    combined_topk = ((top_k + window_size + 127) // 128) * 128
    max_model_len = model_config.max_model_len
    n = (max_model_len + compress_ratio - 1) // compress_ratio
    m = n + window_size + max_tokens
    head_dim = getattr(config, "kv_lora_rank", 512)

    per_layer_bytes = max_tokens * combined_topk * 4 + max_tokens * m * head_dim * 2
    return int(per_layer_bytes * sparse_layers * cache_config.gpu_memory_utilization)


def should_skip_v2_kernel_warmup(vllm_config: Any) -> bool:
    """Return whether MUSA V2 dummy-decode kernel warmup must be skipped."""
    if getattr(vllm_config.device_config, "device_type", None) != "musa":
        return False
    hf_config = getattr(vllm_config.model_config, "hf_config", None)
    return getattr(hf_config, "model_type", None) in ("qwen3_5", "qwen3_5_moe")


def use_mega_mhc(vllm_config: Any, num_tokens: int | None) -> bool:
    if num_tokens is not None and num_tokens < mega.MEGA_MHC_MIN_TOKENS:
        return False
    config = getattr(vllm_config, "additional_config", {})
    if (
        not isinstance(config, Mapping)
        or config.get(mega.MEGA_MHC_CONFIG_KEY, True) is not True
    ):
        return False
    text_config = _text_config(getattr(vllm_config, "model_config", None))
    if getattr(text_config, "model_type", None) not in _DEEPSEEK_V41_MODEL_TYPES:
        return False
    return matches_mxfp4_execution(resolve_optimization_contract(vllm_config))


def musa_forward_context(vllm_config: Any, num_tokens: int | None) -> dict[str, bool]:
    if use_mega_mhc(vllm_config, num_tokens):
        return {mega.MEGA_MHC_CONFIG_KEY: True}
    return {}


def run_musa_pre_input_prep_warmup(
    worker: Any, cudagraph_capture_sizes: list[int]
) -> None:
    """Warm MUSA model-specific decoder kernels before input-prep JIT warmup."""
    import sys

    kw = sys.modules.get("vllm.model_executor.warmup.kernel_warmup")
    model = worker.get_model()
    max_tokens = worker.scheduler_config.max_num_batched_tokens
    mhc_warmup = getattr(kw, "deepseek_v4_mhc_warmup", None)
    if mhc_warmup is not None:
        mhc_warmup(
            model,
            max_tokens=max_tokens,
            cudagraph_capture_sizes=cudagraph_capture_sizes,
        )

    if not use_mega_mhc(worker.vllm_config, max_tokens):
        return

    from vllm_musa.deepseek_v4_mhc import warmup_mate_mega_mhc_for_model

    warmup_mate_mega_mhc_for_model(
        model,
        max_tokens=max_tokens,
        cudagraph_capture_sizes=cudagraph_capture_sizes,
    )


def run_musa_jit_kernel_warmup(worker: Any) -> None:
    """Warm MUSA model-specific JIT kernels during input-prep warmup."""
    import sys

    kw = sys.modules.get("vllm.model_executor.warmup.kernel_warmup")
    qsa_warmup = getattr(kw, "qwen4_exp_qsa_triton_warmup", None)
    if qsa_warmup is not None:
        qsa_warmup(worker)
    sparse_mla_warmup = getattr(kw, "sparse_mla_triton_warmup", None)
    if sparse_mla_warmup is not None:
        sparse_mla_warmup(worker)


def uniform_sampling_metadata_hints(
    vocab_size: int,
    *,
    no_top_k: bool,
    all_random: bool,
    num_reqs: int,
    top_k_cpu: Any,
    temperature_cpu: Any,
) -> tuple[int | None, float | None]:
    """Return validated CPU uniform top-k and temperature hints for V1 sampling."""
    import numpy as np

    if num_reqs <= 0 or vocab_size not in (151936, 152064, 248320):
        return None, None

    uniform_top_k = None
    if not no_top_k:
        top_k_slice = top_k_cpu[:num_reqs]
        candidate_top_k = int(top_k_slice[0])
        if candidate_top_k == 50 and bool(np.all(top_k_slice == candidate_top_k)):
            uniform_top_k = candidate_top_k

    uniform_temperature = None
    if all_random:
        temp_slice = temperature_cpu[:num_reqs]
        if bool(np.all(temp_slice == np.float32(1.0))):
            uniform_temperature = 1.0

    return uniform_top_k, uniform_temperature


def requires_eager_mccl_device_init(vllm_config: Any, backend: str) -> bool:
    """Return whether multi-node PP MCCL init requires an explicit device_id."""
    if vllm_config is None or backend != "mccl":
        return False
    parallel = getattr(vllm_config, "parallel_config", None)
    if (
        parallel is None
        or getattr(parallel, "nnodes", 1) <= 1
        or getattr(parallel, "pipeline_parallel_size", 1) <= 1
    ):
        return False
    contract = resolve_optimization_contract(vllm_config)
    return contract.prefers(OptimizationFeature.GLM5_EAGER_MCCL_INIT)
