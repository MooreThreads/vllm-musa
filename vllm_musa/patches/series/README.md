# vLLM v0.32.0 build-time patch series

Currently **169 patches** (+ **6 upstream entries** in `99-upstream/`)
apply, in `series/series` manifest order, to the immutable vLLM commit named by
`VLLM_COMMIT` in `third_party/PINS` (`5df63a7203cdb9328d824a27b682e77c7b9928be`,
release `v0.32.0`). Build-time source patches are separate from the runtime
registrations in `vllm_musa/patches/`.

## Four-tier 1:1 file-mapped layout

`series/series` is a Quilt-style manifest and the single source of truth for
patch application order across `build_apply.py`, `manifest.py`, and
`tools/musa_sync.py`. Every MUSA source adaptation maps 1:1 to its target
upstream file path (`<tier>/<vllm-relpath>.patch`):

- `00-foundation/` (66 single-file patches): `csrc/` LibTorch Stable ABI and
  `mcc` adaptations, platform/compilation/cudagraph hooks, distributed/MCCL/Gloo
  communication, and model-neutral V1/V2 worker, warmup, and sampler hooks.
  Zero model-family names appear in `00-foundation/` Python additions;
  model-specific policies live in `vllm_musa/optimization_contract/` and
  `vllm_musa/v1/`.
- `01-components/` (63 single-file patches): shared operator and subsystem
  adaptations mirroring `vllm/` paths (attention, MLA, fused MoE, FP8/INT8
  quantization, Mamba/GDN, speculative decoding, KV connectors).
- `02-models/` (40 single-file patches): model-family adaptations mirroring
  `vllm/models/` and `vllm/model_executor/models/` (DeepSeek-V4/V4.1, Qwen,
  GLM, multimodal).
- `99-upstream/` (6 PR entries): upstream vLLM cherry-picks that the pin does
  not carry. All four are verbatim (`pp-shared-indexer-topk`,
  `no-repeat-ngram-logits-processor`, `deepencoder-log2e-constexpr`), and
  `shardq-primitives.patch` is the `shardq.py` + test pair from `#63956`, taken
  as-is and annotated with the PR number and the upstream cherry-pick sha, so
  `upgrade-plan` plans the drop; all four are dropped on a pin bump once
  present upstream. Two are
  MUSA-context ports that `upgrade-plan` reviews instead of dropping:
  `index-cache-dsv4.patch` (upstream `#51209`) and `shardq-dsv4-attention.patch`
  (upstream `#70007`), both still open upstream; the ShardQ entry must follow
  the IndexCache one because both edit
  `vllm/models/deepseek_v4/attention.py`.

Do not edit `.patch` files directly. Edit files in `third_party/vllm` and run
`python3.12 tools/musa_sync.py sync-files` (or `musa_sync regen` when editing
commits directly), then verify with
`python3.12 tools/musa_sync.py check-series --repo third_party/vllm --round-trip`.

## Current patch inventory

| Patch | Tier | Responsibility |
| --- | --- | --- |
| `00-foundation/csrc/activation_kernels.cu.patch` | `00-foundation` | MUSA source adaptation for `csrc/activation_kernels.cu` |
| `00-foundation/csrc/core/cuda_compat.h.patch` | `00-foundation` | MUSA source adaptation for `csrc/core/cuda_compat.h` |
| `00-foundation/csrc/custom_all_reduce.cu.patch` | `00-foundation` | MUSA source adaptation for `csrc/custom_all_reduce.cu` |
| `00-foundation/csrc/custom_all_reduce.cuh.patch` | `00-foundation` | MUSA source adaptation for `csrc/custom_all_reduce.cuh` |
| `00-foundation/csrc/mamba/selective_scan_fwd.cu.patch` | `00-foundation` | MUSA source adaptation for `csrc/mamba/selective_scan_fwd.cu` |
| `00-foundation/csrc/moe/topk_softmax_kernels.cu.patch` | `00-foundation` | MUSA source adaptation for `csrc/moe/topk_softmax_kernels.cu` |
| `00-foundation/csrc/moe/topk_softplus_sqrt_kernels.cu.patch` | `00-foundation` | MUSA source adaptation for `csrc/moe/topk_softplus_sqrt_kernels.cu` |
| `00-foundation/csrc/moe/torch_bindings.cpp.patch` | `00-foundation` | MUSA source adaptation for `csrc/moe/torch_bindings.cpp` |
| `00-foundation/csrc/musa_cache_ops_reg.cu.patch` | `00-foundation` | MUSA source adaptation for `csrc/musa_cache_ops_reg.cu` |
| `00-foundation/csrc/musa_cuda_view.cu.patch` | `00-foundation` | MUSA source adaptation for `csrc/musa_cuda_view.cu` |
| `00-foundation/csrc/musa_torch_bindings.cpp.patch` | `00-foundation` | MUSA source adaptation for `csrc/musa_torch_bindings.cpp` |
| `00-foundation/csrc/ops.h.patch` | `00-foundation` | MUSA source adaptation for `csrc/ops.h` |
| `00-foundation/csrc/quantization/activation_kernels.cu.patch` | `00-foundation` | MUSA source adaptation for `csrc/quantization/activation_kernels.cu` |
| `00-foundation/csrc/quantization/fused_kernels/quant_conversions.cuh.patch` | `00-foundation` | MUSA source adaptation for `csrc/quantization/fused_kernels/quant_conversions.cuh` |
| `00-foundation/csrc/quantization/w8a8/int8/scaled_quant.cu.patch` | `00-foundation` | MUSA source adaptation for `csrc/quantization/w8a8/int8/scaled_quant.cu` |
| `00-foundation/csrc/sampler.cu.patch` | `00-foundation` | MUSA source adaptation for `csrc/sampler.cu` |
| `00-foundation/csrc/topk.cu.patch` | `00-foundation` | MUSA source adaptation for `csrc/topk.cu` |
| `00-foundation/csrc/torch_bindings.cpp.patch` | `00-foundation` | MUSA source adaptation for `csrc/torch_bindings.cpp` |
| `00-foundation/csrc/type_convert.cuh.patch` | `00-foundation` | MUSA source adaptation for `csrc/type_convert.cuh` |
| `00-foundation/tests/conftest.py.patch` | `00-foundation` | MUSA source adaptation for `tests/conftest.py` |
| `00-foundation/vllm/compilation/backends.py.patch` | `00-foundation` | MUSA source adaptation for `vllm/compilation/backends.py` |
| `00-foundation/vllm/compilation/caching.py.patch` | `00-foundation` | MUSA source adaptation for `vllm/compilation/caching.py` |
| `00-foundation/vllm/compilation/passes/pass_manager.py.patch` | `00-foundation` | MUSA source adaptation for `vllm/compilation/passes/pass_manager.py` |
| `00-foundation/vllm/compilation/piecewise_backend.py.patch` | `00-foundation` | MUSA source adaptation for `vllm/compilation/piecewise_backend.py` |
| `00-foundation/vllm/config/profiler.py.patch` | `00-foundation` | MUSA source adaptation for `vllm/config/profiler.py` |
| `00-foundation/vllm/distributed/device_communicators/all2all.py.patch` | `00-foundation` | MUSA source adaptation for `vllm/distributed/device_communicators/all2all.py` |
| `00-foundation/vllm/distributed/device_communicators/cuda_communicator.py.patch` | `00-foundation` | MUSA source adaptation for `vllm/distributed/device_communicators/cuda_communicator.py` |
| `00-foundation/vllm/distributed/device_communicators/custom_all_reduce.py.patch` | `00-foundation` | MUSA source adaptation for `vllm/distributed/device_communicators/custom_all_reduce.py` |
| `00-foundation/vllm/distributed/parallel_state.py.patch` | `00-foundation` | MUSA source adaptation for `vllm/distributed/parallel_state.py` |
| `00-foundation/vllm/forward_context.py.patch` | `00-foundation` | MUSA source adaptation for `vllm/forward_context.py` |
| `00-foundation/vllm/ir/tolerances.py.patch` | `00-foundation` | MUSA source adaptation for `vllm/ir/tolerances.py` |
| `00-foundation/vllm/model_executor/warmup/kernel_warmup.py.patch` | `00-foundation` | MUSA source adaptation for `vllm/model_executor/warmup/kernel_warmup.py` |
| `00-foundation/vllm/platforms/cuda.py.patch` | `00-foundation` | MUSA source adaptation for `vllm/platforms/cuda.py` |
| `00-foundation/vllm/platforms/rocm.py.patch` | `00-foundation` | MUSA source adaptation for `vllm/platforms/rocm.py` |
| `00-foundation/vllm/platforms/xpu.py.patch` | `00-foundation` | MUSA source adaptation for `vllm/platforms/xpu.py` |
| `00-foundation/vllm/profiler/wrapper.py.patch` | `00-foundation` | MUSA source adaptation for `vllm/profiler/wrapper.py` |
| `00-foundation/vllm/third_party/flash_linear_attention/ops/layernorm_guard.py.patch` | `00-foundation` | MUSA source adaptation for `vllm/third_party/flash_linear_attention/ops/layernorm_guard.py` |
| `00-foundation/vllm/tilelang_utils/__init__.py.patch` | `00-foundation` | MUSA source adaptation for `vllm/tilelang_utils/__init__.py` |
| `00-foundation/vllm/triton_utils/__init__.py.patch` | `00-foundation` | MUSA source adaptation for `vllm/triton_utils/__init__.py` |
| `00-foundation/vllm/triton_utils/musa.py.patch` | `00-foundation` | MUSA source adaptation for `vllm/triton_utils/musa.py` |
| `00-foundation/vllm/utils/jit_monitor.py.patch` | `00-foundation` | MUSA source adaptation for `vllm/utils/jit_monitor.py` |
| `00-foundation/vllm/utils/mem_utils.py.patch` | `00-foundation` | MUSA source adaptation for `vllm/utils/mem_utils.py` |
| `00-foundation/vllm/utils/multi_stream_utils.py.patch` | `00-foundation` | MUSA source adaptation for `vllm/utils/multi_stream_utils.py` |
| `00-foundation/vllm/utils/nccl.py.patch` | `00-foundation` | MUSA source adaptation for `vllm/utils/nccl.py` |
| `00-foundation/vllm/utils/torch_utils.py.patch` | `00-foundation` | MUSA source adaptation for `vllm/utils/torch_utils.py` |
| `00-foundation/vllm/v1/attention/backends/fa_utils.py.patch` | `00-foundation` | MUSA source adaptation for `vllm/v1/attention/backends/fa_utils.py` |
| `00-foundation/vllm/v1/cudagraph_dispatcher.py.patch` | `00-foundation` | MUSA source adaptation for `vllm/v1/cudagraph_dispatcher.py` |
| `00-foundation/vllm/v1/sample/metadata.py.patch` | `00-foundation` | MUSA source adaptation for `vllm/v1/sample/metadata.py` |
| `00-foundation/vllm/v1/worker/encoder_cudagraph.py.patch` | `00-foundation` | MUSA source adaptation for `vllm/v1/worker/encoder_cudagraph.py` |
| `00-foundation/vllm/v1/worker/gpu/async_utils.py.patch` | `00-foundation` | MUSA source adaptation for `vllm/v1/worker/gpu/async_utils.py` |
| `00-foundation/vllm/v1/worker/gpu/block_table.py.patch` | `00-foundation` | MUSA source adaptation for `vllm/v1/worker/gpu/block_table.py` |
| `00-foundation/vllm/v1/worker/gpu/cudagraph_utils.py.patch` | `00-foundation` | MUSA source adaptation for `vllm/v1/worker/gpu/cudagraph_utils.py` |
| `00-foundation/vllm/v1/worker/gpu/input_batch.py.patch` | `00-foundation` | MUSA source adaptation for `vllm/v1/worker/gpu/input_batch.py` |
| `00-foundation/vllm/v1/worker/gpu/model_runner.py.patch` | `00-foundation` | MUSA source adaptation for `vllm/v1/worker/gpu/model_runner.py` |
| `00-foundation/vllm/v1/worker/gpu/model_states/default.py.patch` | `00-foundation` | MUSA source adaptation for `vllm/v1/worker/gpu/model_states/default.py` |
| `00-foundation/vllm/v1/worker/gpu/pp_cpu_broadcast.py.patch` | `00-foundation` | MUSA source adaptation for `vllm/v1/worker/gpu/pp_cpu_broadcast.py` |
| `00-foundation/vllm/v1/worker/gpu/pp_utils.py.patch` | `00-foundation` | MUSA source adaptation for `vllm/v1/worker/gpu/pp_utils.py` |
| `00-foundation/vllm/v1/worker/gpu/sample/gumbel.py.patch` | `00-foundation` | MUSA source adaptation for `vllm/v1/worker/gpu/sample/gumbel.py` |
| `00-foundation/vllm/v1/worker/gpu/sample/penalties.py.patch` | `00-foundation` | MUSA source adaptation for `vllm/v1/worker/gpu/sample/penalties.py` |
| `00-foundation/vllm/v1/worker/gpu/sample/sampler.py.patch` | `00-foundation` | MUSA source adaptation for `vllm/v1/worker/gpu/sample/sampler.py` |
| `00-foundation/vllm/v1/worker/gpu/sample/watermark.py.patch` | `00-foundation` | MUSA source adaptation for `vllm/v1/worker/gpu/sample/watermark.py` |
| `00-foundation/vllm/v1/worker/gpu_input_batch.py.patch` | `00-foundation` | MUSA source adaptation for `vllm/v1/worker/gpu_input_batch.py` |
| `00-foundation/vllm/v1/worker/gpu_model_runner.py.patch` | `00-foundation` | MUSA source adaptation for `vllm/v1/worker/gpu_model_runner.py` |
| `00-foundation/vllm/v1/worker/gpu_worker.py.patch` | `00-foundation` | MUSA source adaptation for `vllm/v1/worker/gpu_worker.py` |
| `00-foundation/vllm/v1/worker/mamba_utils.py.patch` | `00-foundation` | MUSA source adaptation for `vllm/v1/worker/mamba_utils.py` |
| `00-foundation/vllm/v1/worker/utils.py.patch` | `00-foundation` | MUSA source adaptation for `vllm/v1/worker/utils.py` |
| `01-components/tests/kernels/quantization/test_triton_w4a16.py.patch` | `01-components` | MUSA source adaptation for `tests/kernels/quantization/test_triton_w4a16.py` |
| `01-components/tests/v1/sample/test_diffusion_gemma_reads.py.patch` | `01-components` | MUSA source adaptation for `tests/v1/sample/test_diffusion_gemma_reads.py` |
| `01-components/vllm/config/kernel.py.patch` | `01-components` | MUSA source adaptation for `vllm/config/kernel.py` |
| `01-components/vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py.patch` | `01-components` | MUSA source adaptation for `vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py` |
| `01-components/vllm/distributed/kv_transfer/kv_connector/v1/multi_connector.py.patch` | `01-components` | MUSA source adaptation for `vllm/distributed/kv_transfer/kv_connector/v1/multi_connector.py` |
| `01-components/vllm/ir/ops/__init__.py.patch` | `01-components` | MUSA source adaptation for `vllm/ir/ops/__init__.py` |
| `01-components/vllm/ir/ops/gated_qkv.py.patch` | `01-components` | MUSA source adaptation for `vllm/ir/ops/gated_qkv.py` |
| `01-components/vllm/model_executor/kernels/attention/dsa/candidate_blocks.py.patch` | `01-components` | MUSA source adaptation for `vllm/model_executor/kernels/attention/dsa/candidate_blocks.py` |
| `01-components/vllm/model_executor/kernels/linear/__init__.py.patch` | `01-components` | MUSA source adaptation for `vllm/model_executor/kernels/linear/__init__.py` |
| `01-components/vllm/model_executor/kernels/linear/mixed_precision/triton_w4a16.py.patch` | `01-components` | MUSA source adaptation for `vllm/model_executor/kernels/linear/mixed_precision/triton_w4a16.py` |
| `01-components/vllm/model_executor/kernels/linear/scaled_mm/BlockScaledMMLinearKernel.py.patch` | `01-components` | MUSA source adaptation for `vllm/model_executor/kernels/linear/scaled_mm/BlockScaledMMLinearKernel.py` |
| `01-components/vllm/model_executor/kernels/mhc/tilelang.py.patch` | `01-components` | MUSA source adaptation for `vllm/model_executor/kernels/mhc/tilelang.py` |
| `01-components/vllm/model_executor/layers/attention/attention.py.patch` | `01-components` | MUSA source adaptation for `vllm/model_executor/layers/attention/attention.py` |
| `01-components/vllm/model_executor/layers/fused_moe/activation.py.patch` | `01-components` | MUSA source adaptation for `vllm/model_executor/layers/fused_moe/activation.py` |
| `01-components/vllm/model_executor/layers/fused_moe/experts/deep_gemm_moe.py.patch` | `01-components` | MUSA source adaptation for `vllm/model_executor/layers/fused_moe/experts/deep_gemm_moe.py` |
| `01-components/vllm/model_executor/layers/fused_moe/fused_moe.py.patch` | `01-components` | MUSA source adaptation for `vllm/model_executor/layers/fused_moe/fused_moe.py` |
| `01-components/vllm/model_executor/layers/fused_moe/routed_experts.py.patch` | `01-components` | MUSA source adaptation for `vllm/model_executor/layers/fused_moe/routed_experts.py` |
| `01-components/vllm/model_executor/layers/fused_moe/router/gate_linear.py.patch` | `01-components` | MUSA source adaptation for `vllm/model_executor/layers/fused_moe/router/gate_linear.py` |
| `01-components/vllm/model_executor/layers/fused_moe/runner/moe_runner.py.patch` | `01-components` | MUSA source adaptation for `vllm/model_executor/layers/fused_moe/runner/moe_runner.py` |
| `01-components/vllm/model_executor/layers/fused_moe/runner/shared_experts.py.patch` | `01-components` | MUSA source adaptation for `vllm/model_executor/layers/fused_moe/runner/shared_experts.py` |
| `01-components/vllm/model_executor/layers/indexer_topk.py.patch` | `01-components` | MUSA source adaptation for `vllm/model_executor/layers/indexer_topk.py` |
| `01-components/vllm/model_executor/layers/layernorm.py.patch` | `01-components` | MUSA source adaptation for `vllm/model_executor/layers/layernorm.py` |
| `01-components/vllm/model_executor/layers/logits_processor.py.patch` | `01-components` | MUSA source adaptation for `vllm/model_executor/layers/logits_processor.py` |
| `01-components/vllm/model_executor/layers/mamba/mamba_mixer2.py.patch` | `01-components` | MUSA source adaptation for `vllm/model_executor/layers/mamba/mamba_mixer2.py` |
| `01-components/vllm/model_executor/layers/mamba/ops/ssd_chunk_scan.py.patch` | `01-components` | MUSA source adaptation for `vllm/model_executor/layers/mamba/ops/ssd_chunk_scan.py` |
| `01-components/vllm/model_executor/layers/mamba/ops/ssd_combined.py.patch` | `01-components` | MUSA source adaptation for `vllm/model_executor/layers/mamba/ops/ssd_combined.py` |
| `01-components/vllm/model_executor/layers/mhc.py.patch` | `01-components` | MUSA source adaptation for `vllm/model_executor/layers/mhc.py` |
| `01-components/vllm/model_executor/layers/minimax_rms_norm/lamport_workspace.py.patch` | `01-components` | MUSA source adaptation for `vllm/model_executor/layers/minimax_rms_norm/lamport_workspace.py` |
| `01-components/vllm/model_executor/layers/quantization/__init__.py.patch` | `01-components` | MUSA source adaptation for `vllm/model_executor/layers/quantization/__init__.py` |
| `01-components/vllm/model_executor/layers/quantization/auto_awq.py.patch` | `01-components` | MUSA source adaptation for `vllm/model_executor/layers/quantization/auto_awq.py` |
| `01-components/vllm/model_executor/layers/quantization/auto_gptq.py.patch` | `01-components` | MUSA source adaptation for `vllm/model_executor/layers/quantization/auto_gptq.py` |
| `01-components/vllm/model_executor/layers/quantization/fp8.py.patch` | `01-components` | MUSA source adaptation for `vllm/model_executor/layers/quantization/fp8.py` |
| `01-components/vllm/model_executor/layers/quantization/modelopt.py.patch` | `01-components` | MUSA source adaptation for `vllm/model_executor/layers/quantization/modelopt.py` |
| `01-components/vllm/model_executor/layers/quantization/online/base.py.patch` | `01-components` | MUSA source adaptation for `vllm/model_executor/layers/quantization/online/base.py` |
| `01-components/vllm/model_executor/layers/quantization/utils/fp8_utils.py.patch` | `01-components` | MUSA source adaptation for `vllm/model_executor/layers/quantization/utils/fp8_utils.py` |
| `01-components/vllm/model_executor/layers/rotary_embedding/mrope.py.patch` | `01-components` | MUSA source adaptation for `vllm/model_executor/layers/rotary_embedding/mrope.py` |
| `01-components/vllm/model_executor/layers/sparse_attn_indexer.py.patch` | `01-components` | MUSA source adaptation for `vllm/model_executor/layers/sparse_attn_indexer.py`; carries the ShardQ top-k exchange (`reserve_shardq_exchange`/`exchange_shardq_topk`, gathered through `vllm_musa/distributed/all_gatherv.py`) and marks the pin's own prefill row shard inactive inside the op whenever this step built a ShardQ split (`shardq_active`) |
| `01-components/vllm/utils/deep_gemm.py.patch` | `01-components` | MUSA source adaptation for `vllm/utils/deep_gemm.py` |
| `01-components/vllm/v1/attention/backends/gdn_attn.py.patch` | `01-components` | MUSA source adaptation for `vllm/v1/attention/backends/gdn_attn.py` |
| `01-components/vllm/v1/attention/backends/mamba_attn.py.patch` | `01-components` | MUSA source adaptation for `vllm/v1/attention/backends/mamba_attn.py` |
| `01-components/vllm/v1/attention/backends/mla/flashmla.py.patch` | `01-components` | MUSA source adaptation for `vllm/v1/attention/backends/mla/flashmla.py` |
| `01-components/vllm/v1/attention/backends/mla/flashmla_sparse.py.patch` | `01-components` | MUSA source adaptation for `vllm/v1/attention/backends/mla/flashmla_sparse.py` |
| `01-components/vllm/v1/attention/backends/mla/indexer.py.patch` | `01-components` | MUSA source adaptation for `vllm/v1/attention/backends/mla/indexer.py`; builds the ShardQ indexer metadata (`shardq_gather_indices`, `shardq_split`, `shardq_query_start_loc_cpu`, `shardq_rows`, `req_start`) and keeps the pin's prefill row shard on the steps that built no ShardQ split (`split is None`, rank-uniform), so row sharding and token sharding never combine |
| `01-components/vllm/v1/attention/backends/mla/sparse_swa.py.patch` | `01-components` | MUSA source adaptation for `vllm/v1/attention/backends/mla/sparse_swa.py` |
| `01-components/vllm/v1/attention/backends/utils.py.patch` | `01-components` | MUSA source adaptation for `vllm/v1/attention/backends/utils.py` |
| `01-components/vllm/v1/attention/ops/common.py.patch` | `01-components` | MUSA source adaptation for `vllm/v1/attention/ops/common.py` |
| `01-components/vllm/v1/attention/ops/dcp_alltoall.py.patch` | `01-components` | MUSA source adaptation for `vllm/v1/attention/ops/dcp_alltoall.py` |
| `01-components/vllm/v1/attention/ops/flashmla.py.patch` | `01-components` | MUSA source adaptation for `vllm/v1/attention/ops/flashmla.py` |
| `01-components/vllm/v1/attention/ops/triton_attention_helpers.py.patch` | `01-components` | MUSA source adaptation for `vllm/v1/attention/ops/triton_attention_helpers.py` |
| `01-components/vllm/v1/attention/ops/triton_turboquant_decode.py.patch` | `01-components` | MUSA source adaptation for `vllm/v1/attention/ops/triton_turboquant_decode.py` |
| `01-components/vllm/v1/attention/ops/triton_unified_attention.py.patch` | `01-components` | MUSA source adaptation for `vllm/v1/attention/ops/triton_unified_attention.py` |
| `01-components/vllm/v1/core/sched/async_scheduler.py.patch` | `01-components` | MUSA source adaptation for `vllm/v1/core/sched/async_scheduler.py` |
| `01-components/vllm/v1/core/sched/output.py.patch` | `01-components` | MUSA source adaptation for `vllm/v1/core/sched/output.py` |
| `01-components/vllm/v1/engine/core.py.patch` | `01-components` | MUSA source adaptation for `vllm/v1/engine/core.py` |
| `01-components/vllm/v1/sample/ops/topk_topp_triton.py.patch` | `01-components` | MUSA source adaptation for `vllm/v1/sample/ops/topk_topp_triton.py` |
| `01-components/vllm/v1/sample/rejection_sampler.py.patch` | `01-components` | MUSA source adaptation for `vllm/v1/sample/rejection_sampler.py` |
| `01-components/vllm/v1/spec_decode/dflash.py.patch` | `01-components` | MUSA source adaptation for `vllm/v1/spec_decode/dflash.py` |
| `01-components/vllm/v1/spec_decode/llm_base_proposer.py.patch` | `01-components` | MUSA source adaptation for `vllm/v1/spec_decode/llm_base_proposer.py` |
| `01-components/vllm/v1/spec_decode/utils.py.patch` | `01-components` | MUSA source adaptation for `vllm/v1/spec_decode/utils.py` |
| `01-components/vllm/v1/worker/gpu/spec_decode/dflash/speculator.py.patch` | `01-components` | MUSA source adaptation for `vllm/v1/worker/gpu/spec_decode/dflash/speculator.py` |
| `01-components/vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py.patch` | `01-components` | MUSA source adaptation for `vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py` |
| `01-components/vllm/v1/worker/gpu/spec_decode/utils.py.patch` | `01-components` | MUSA source adaptation for `vllm/v1/worker/gpu/spec_decode/utils.py` |
| `01-components/vllm/config/attention.py.patch` | `01-components` | MUSA source adaptation for `vllm/config/attention.py`; adds the off-by-default `sparse_mla_shard_q` / `sparse_mla_shard_q_min_tokens` ShardQ knobs |
| `02-models/vllm/model_executor/models/deepseek_ocr.py.patch` | `02-models` | MUSA source adaptation for `vllm/model_executor/models/deepseek_ocr.py` |
| `02-models/vllm/model_executor/models/deepseek_v2.py.patch` | `02-models` | MUSA source adaptation for `vllm/model_executor/models/deepseek_v2.py` |
| `02-models/vllm/model_executor/models/paddleocr_vl.py.patch` | `02-models` | MUSA source adaptation for `vllm/model_executor/models/paddleocr_vl.py` |
| `02-models/vllm/model_executor/models/qwen2_vl.py.patch` | `02-models` | MUSA source adaptation for `vllm/model_executor/models/qwen2_vl.py` |
| `02-models/vllm/model_executor/models/qwen3_5.py.patch` | `02-models` | MUSA source adaptation for `vllm/model_executor/models/qwen3_5.py` |
| `02-models/vllm/model_executor/models/qwen3_moe.py.patch` | `02-models` | MUSA source adaptation for `vllm/model_executor/models/qwen3_moe.py` |
| `02-models/vllm/model_executor/models/qwen3_next.py.patch` | `02-models` | MUSA source adaptation for `vllm/model_executor/models/qwen3_next.py` |
| `02-models/vllm/model_executor/warmup/flashinfer_sparse_mla_warmup.py.patch` | `02-models` | MUSA source adaptation for `vllm/model_executor/warmup/flashinfer_sparse_mla_warmup.py` |
| `02-models/vllm/model_executor/warmup/qwen4_exp_qsa_warmup.py.patch` | `02-models` | MUSA source adaptation for `vllm/model_executor/warmup/qwen4_exp_qsa_warmup.py` |
| `02-models/vllm/models/deepseek_v32/common/kernels.py.patch` | `02-models` | MUSA source adaptation for `vllm/models/deepseek_v32/common/kernels.py` |
| `02-models/vllm/models/deepseek_v4/attention.py.patch` | `02-models` | MUSA source adaptation for `vllm/models/deepseek_v4/attention.py` |
| `02-models/vllm/models/deepseek_v4/common/ops/fused_compress_quant_cache.py.patch` | `02-models` | MUSA source adaptation for `vllm/models/deepseek_v4/common/ops/fused_compress_quant_cache.py` |
| `02-models/vllm/models/deepseek_v4/common/ops/fused_inv_rope_fp8_quant.py.patch` | `02-models` | MUSA source adaptation for `vllm/models/deepseek_v4/common/ops/fused_inv_rope_fp8_quant.py` |
| `02-models/vllm/models/deepseek_v4/common/ops/fused_mtp_input_rmsnorm.py.patch` | `02-models` | MUSA source adaptation for `vllm/models/deepseek_v4/common/ops/fused_mtp_input_rmsnorm.py` |
| `02-models/vllm/models/deepseek_v4/common/ops/save_partial_states.py.patch` | `02-models` | MUSA source adaptation for `vllm/models/deepseek_v4/common/ops/save_partial_states.py` |
| `02-models/vllm/models/deepseek_v4/compressor.py.patch` | `02-models` | MUSA source adaptation for `vllm/models/deepseek_v4/compressor.py` |
| `02-models/vllm/models/deepseek_v4/nvidia/dspark.py.patch` | `02-models` | MUSA source adaptation for `vllm/models/deepseek_v4/nvidia/dspark.py` |
| `02-models/vllm/models/deepseek_v4/nvidia/flashmla.py.patch` | `02-models` | MUSA source adaptation for `vllm/models/deepseek_v4/nvidia/flashmla.py` |
| `02-models/vllm/models/deepseek_v4/nvidia/model.py.patch` | `02-models` | MUSA source adaptation for `vllm/models/deepseek_v4/nvidia/model.py` |
| `02-models/vllm/models/deepseek_v4/nvidia/mtp.py.patch` | `02-models` | MUSA source adaptation for `vllm/models/deepseek_v4/nvidia/mtp.py` |
| `02-models/vllm/models/deepseek_v4/nvidia/ops/o_proj.py.patch` | `02-models` | MUSA source adaptation for `vllm/models/deepseek_v4/nvidia/ops/o_proj.py` |
| `02-models/vllm/models/deepseek_v4/quant_config.py.patch` | `02-models` | MUSA source adaptation for `vllm/models/deepseek_v4/quant_config.py` |
| `02-models/vllm/models/deepseek_v41/attention.py.patch` | `02-models` | MUSA source adaptation for `vllm/models/deepseek_v41/attention.py` |
| `02-models/vllm/models/deepseek_v41/common/engram.py.patch` | `02-models` | MUSA source adaptation for `vllm/models/deepseek_v41/common/engram.py` |
| `02-models/vllm/models/deepseek_v41/common/ops/cache_utils.py.patch` | `02-models` | MUSA source adaptation for `vllm/models/deepseek_v41/common/ops/cache_utils.py` |
| `02-models/vllm/models/deepseek_v41/common/ops/fused_compress_quant_cache.py.patch` | `02-models` | MUSA source adaptation for `vllm/models/deepseek_v41/common/ops/fused_compress_quant_cache.py` |
| `02-models/vllm/models/deepseek_v41/nvidia/dspark.py.patch` | `02-models` | MUSA source adaptation for `vllm/models/deepseek_v41/nvidia/dspark.py` |
| `02-models/vllm/models/deepseek_v41/nvidia/flashmla.py.patch` | `02-models` | MUSA source adaptation for `vllm/models/deepseek_v41/nvidia/flashmla.py` |
| `02-models/vllm/models/deepseek_v41/nvidia/model.py.patch` | `02-models` | MUSA source adaptation for `vllm/models/deepseek_v41/nvidia/model.py` |
| `02-models/vllm/models/deepseek_v41/nvidia/vl_model.py.patch` | `02-models` | MUSA source adaptation for `vllm/models/deepseek_v41/nvidia/vl_model.py` |
| `02-models/vllm/models/qwen4_exp/common/ngram_embedding.py.patch` | `02-models` | MUSA source adaptation for `vllm/models/qwen4_exp/common/ngram_embedding.py` |
| `02-models/vllm/models/qwen4_exp/common/qsa_cache.py.patch` | `02-models` | MUSA source adaptation for `vllm/models/qwen4_exp/common/qsa_cache.py` |
| `02-models/vllm/models/qwen4_exp/nvidia/hyperconnection.py.patch` | `02-models` | MUSA source adaptation for `vllm/models/qwen4_exp/nvidia/hyperconnection.py` |
| `02-models/vllm/models/qwen4_exp/nvidia/indexer_qsa.py.patch` | `02-models` | MUSA source adaptation for `vllm/models/qwen4_exp/nvidia/indexer_qsa.py` |
| `02-models/vllm/models/qwen4_exp/nvidia/ops/cute_dsl/hc_down_silu.py.patch` | `02-models` | MUSA source adaptation for `vllm/models/qwen4_exp/nvidia/ops/cute_dsl/hc_down_silu.py` |
| `02-models/vllm/models/qwen4_exp/nvidia/ops/qsa.py.patch` | `02-models` | MUSA source adaptation for `vllm/models/qwen4_exp/nvidia/ops/qsa.py` |
| `02-models/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py.patch` | `02-models` | MUSA source adaptation for `vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py` |
| `02-models/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py.patch` | `02-models` | MUSA source adaptation for `vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py` |
| `02-models/vllm/models/qwen4_exp/nvidia/qsa.py.patch` | `02-models` | MUSA source adaptation for `vllm/models/qwen4_exp/nvidia/qsa.py` |
| `02-models/vllm/tokenizers/registry.py.patch` | `02-models` | MUSA source adaptation for `vllm/tokenizers/registry.py` |
| `99-upstream/pp-shared-indexer-topk.patch` | `99-upstream` | Verbatim upstream cherry-pick (`99-upstream/pp-shared-indexer-topk.patch`) |
| `99-upstream/no-repeat-ngram-logits-processor.patch` | `99-upstream` | Verbatim upstream cherry-pick (`99-upstream/no-repeat-ngram-logits-processor.patch`) |
| `99-upstream/deepencoder-log2e-constexpr.patch` | `99-upstream` | Verbatim upstream cherry-pick (`99-upstream/deepencoder-log2e-constexpr.patch`) |
| `99-upstream/index-cache-dsv4.patch` | `99-upstream` | MUSA-context port of upstream `vllm-project/vllm#51209` IndexCache for DeepSeek-V4 (`use_index_cache`, `index_topk_freq`, `index_topk_pattern`), applied on top of the untouched `02-models/.../attention.py` adaptation |
| `99-upstream/shardq-dsv4-attention.patch` | `99-upstream` | DeepSeek-V4 opt-in adapted from upstream `vllm-project/vllm#70007` (the inlined opt-in condition, `use_shardq`/`gather_shardq_topk`, compact query rows), applied at indexer construction because MUSA has no `deepseek_v4/amd/` directory; the IndexCache `skip_topk` branch keeps its upstream shape and a skipped layer reaches the sparse attention stage through the pin's existing `indexer is None` / `compressor is not None` path. The file is owned by `index-cache-dsv4.patch`, so this rides as a MUSA follow-up for that entry rather than a `02-models` edit; `#70007` is still open upstream, so `upgrade-plan` reviews it |
| `99-upstream/shardq-primitives.patch` | `99-upstream` | `vllm/v1/attention/ops/shardq.py` and `tests/v1/attention/test_shardq.py` from upstream `vllm-project/vllm#63956`: zigzag token split, `ShardQSplit`/`build_shardq_split`, and the symmetric-memory `ShardQWorkspace` with its Triton `shard_q`/`unshard_out` kernels plus the NCCL all-to-all fallback. Verbatim: subject ends with `(#63956)` and the body carries `(cherry picked from commit 17da5f3b)` so `parse_upstream_pick` resolves the provenance and `upgrade-plan` plans the drop. On MUSA the eight round-trip cases still fail because the test spawns a Gloo group that cannot all_to_all MUSA tensors (not a CI job; the MUSA path exchanges through `all_gatherv`); a pin bump that carries `#63956` drops the entry and the limitation goes with it |
