# SPDX-License-Identifier: Apache-2.0
"""Contract-backed policy queries used by platform consumers.

Model eligibility belongs to the optimization-contract package.  Keeping these
small queries here prevents the platform module from becoming a registry of
model-name and shape predicates while preserving the dynamic guards in each
consumer.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from .resolver import config_attr, resolve_optimization_contract
from .types import OptimizationFeature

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
    if (
        getattr(config, "model_type", None) != "deepseek_v41"
        or getattr(config, "candidate_topk_blocks", 0) <= 0
        or vllm_config.speculative_config is not None
        or not vllm_config.use_v2_model_runner
        or vllm_config.parallel_config.use_ubatching
        or vllm_config.parallel_config.data_parallel_size != 1
    ):
        return 0
    return 32768


def prefers_feature(vllm_config: Any, feature: OptimizationFeature) -> bool:
    """Return whether a config's frozen contract prefers ``feature``."""
    return resolve_optimization_contract(vllm_config).prefers(feature)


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
