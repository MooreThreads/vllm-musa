# vLLM v0.32.0 build-time patch series

Currently **193 patches** (+ **8 upstream entries** in `99-upstream/`)
apply, in `series/series` manifest order, to the immutable vLLM commit named by
`VLLM_COMMIT` in `third_party/PINS` (`5df63a7203cdb9328d824a27b682e77c7b9928be`,
release `v0.32.0`). Build-time source patches are separate from the runtime
registrations in `vllm_musa/patches/`.

## Four-tier 1:1 file-mapped layout

`series/series` is a Quilt-style manifest and the single source of truth for
patch application order across `build_apply.py`, `manifest.py`, and
`tools/musa_sync.py`. Every MUSA source adaptation maps 1:1 to its target
upstream file path (`<tier>/<vllm-relpath>.patch`):

- `00-foundation/` (70 single-file patches): `csrc/` LibTorch Stable ABI and
  `mcc` adaptations, platform/compilation/cudagraph hooks, distributed/MCCL/Gloo
  communication, and model-neutral V1/V2 worker, warmup, and sampler hooks.
  Zero model-family names appear in `00-foundation/` Python additions;
  model-specific policies live in `vllm_musa/optimization_contract/` and
  `vllm_musa/v1/`.
- `01-components/` (77 single-file patches): shared operator and subsystem
  adaptations mirroring `vllm/` paths (attention, MLA, fused MoE, FP8/INT8
  quantization, Mamba/GDN, speculative decoding, KV connectors).
- `02-models/` (46 single-file patches): model-family adaptations mirroring
  `vllm/models/` and `vllm/model_executor/models/` (DeepSeek-V4/V4.1, Qwen,
  GLM, multimodal).
- `99-upstream/` (8 PR entries): multi-file upstream vLLM cherry-picks.
  On pin bumps, use `musa_sync upgrade-plan` to identify entries to drop
  and local changes to review, including the V4 IndexCache adaptation.

  The two indexer ShardQ patches backport selected vLLM changes to v0.32.
  `upgrade-plan` may flag them for `review` because they differ from the
  upstream commits. A `review` asks whether any local changes must be kept.
  Here the differences come from selecting only the required changes and
  adapting them to v0.32 APIs. MUSA-specific enablement and top-k exchange
  live separately in `vllm_musa/`, so each backport can be dropped once
  the target pin provides its functionality.

  Drop #65555 when upgrading to v0.36: v0.36.0rc1 already provides both
  prefill metadata fields. Once #70007 merges into upstream main, drop its
  backport at the first pin upgrade that includes the indexer query optimization.

Do not edit `.patch` files directly. Edit files in `third_party/vllm` and run
`python3.12 tools/musa_sync.py sync-files` (or `musa_sync regen` when editing
commits directly), then verify with
`python3.12 tools/musa_sync.py check-series --repo third_party/vllm --round-trip`.

## Current patch inventory

| Patch | Tier | Responsibility |
| --- | --- | --- |
| `00-foundation/csrc/activation_kernels.cu.patch` | `00-foundation` | MUSA source adaptation for `csrc/activation_kernels.cu` |
| `00-foundation/csrc/core/cuda_compat.h.patch` | `00-foundation` | MUSA source adaptation for `csrc/core/cuda_compat.h` |
| `00-foundation/csrc/core/vec_dtypes/dtype_float16.cuh.patch` | `00-foundation` | MUSA source adaptation for `csrc/core/vec_dtypes/dtype_float16.cuh` |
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
| `00-foundation/csrc/quantization/w8a8/fp8/common.cuh.patch` | `00-foundation` | MUSA source adaptation for `csrc/quantization/w8a8/fp8/common.cuh` |
| `00-foundation/csrc/cache_kernels.cu.patch` | `00-foundation` | MUSA source adaptation for `csrc/cache_kernels.cu` |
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
| `00-foundation/vllm/v1/worker/workspace.py.patch` | `00-foundation` | MUSA source adaptation for `vllm/v1/worker/workspace.py` |
| `01-components/tests/kernels/quantization/test_triton_w4a16.py.patch` | `01-components` | MUSA source adaptation for `tests/kernels/quantization/test_triton_w4a16.py` |
| `01-components/tests/v1/sample/test_diffusion_gemma_reads.py.patch` | `01-components` | MUSA source adaptation for `tests/v1/sample/test_diffusion_gemma_reads.py` |
| `01-components/vllm/config/attention.py.patch` | `01-components` | MUSA sparse indexer prefill schedule configuration |
| `01-components/vllm/config/kernel.py.patch` | `01-components` | MUSA source adaptation for `vllm/config/kernel.py` |
| `01-components/vllm/config/model.py.patch` | `01-components` | MUSA source adaptation for `vllm/config/model.py` |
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
| `01-components/vllm/model_executor/layers/attention/mla_attention.py.patch` | `01-components` | Pack sparse MLA K and V projection weights once at load time. |
| `01-components/vllm/model_executor/layers/fused_moe/activation.py.patch` | `01-components` | MUSA source adaptation for `vllm/model_executor/layers/fused_moe/activation.py` |
| `01-components/vllm/model_executor/layers/fused_moe/all2all_utils.py.patch` | `01-components` | MUSA source adaptation for `vllm/model_executor/layers/fused_moe/all2all_utils.py` |
| `01-components/vllm/model_executor/layers/fused_moe/config.py.patch` | `01-components` | Select per-expert GEMM eligibility at layer construction. |
| `01-components/vllm/model_executor/layers/fused_moe/deep_gemm_utils.py.patch` | `01-components` | Optionally emit aligned per-expert row counts during scatter. |
| `01-components/vllm/model_executor/layers/fused_moe/experts/batched_deep_gemm_moe.py.patch` | `01-components` | Bind the masked activation quantizer when constructing DeepEP LL experts. |
| `01-components/vllm/model_executor/layers/fused_moe/experts/deep_gemm_moe.py.patch` | `01-components` | Dispatch eligible large-M gate/up and down projections using aligned per-expert row counts. |
| `01-components/vllm/model_executor/layers/fused_moe/experts/triton_moe.py.patch` | `01-components` | MUSA prefill-scale fused SiLU+FP8 group-quant dispatch for refined TP block shapes |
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
| `01-components/vllm/model_executor/layers/mla.py.patch` | `01-components` | Split the replicated Q/KV A projection by token for eligible ShardQ prefills |
| `01-components/vllm/model_executor/layers/quantization/__init__.py.patch` | `01-components` | MUSA source adaptation for `vllm/model_executor/layers/quantization/__init__.py` |
| `01-components/vllm/model_executor/layers/quantization/auto_awq.py.patch` | `01-components` | MUSA source adaptation for `vllm/model_executor/layers/quantization/auto_awq.py` |
| `01-components/vllm/model_executor/layers/quantization/auto_gptq.py.patch` | `01-components` | MUSA source adaptation for `vllm/model_executor/layers/quantization/auto_gptq.py` |
| `01-components/vllm/model_executor/layers/quantization/fp8.py.patch` | `01-components` | MUSA source adaptation for `vllm/model_executor/layers/quantization/fp8.py` |
| `01-components/vllm/model_executor/layers/quantization/modelopt.py.patch` | `01-components` | MUSA source adaptation for `vllm/model_executor/layers/quantization/modelopt.py` |
| `01-components/vllm/model_executor/layers/quantization/online/base.py.patch` | `01-components` | MUSA source adaptation for `vllm/model_executor/layers/quantization/online/base.py` |
| `01-components/vllm/model_executor/layers/quantization/utils/fp8_utils.py.patch` | `01-components` | MUSA source adaptation for `vllm/model_executor/layers/quantization/utils/fp8_utils.py` |
| `01-components/vllm/model_executor/layers/rotary_embedding/mrope.py.patch` | `01-components` | MUSA source adaptation for `vllm/model_executor/layers/rotary_embedding/mrope.py` |
| `01-components/vllm/model_executor/layers/sparse_attn_indexer.py.patch` | `01-components` | MUSA source adaptation for `vllm/model_executor/layers/sparse_attn_indexer.py` |
| `01-components/vllm/parser/engine/registered_adapters.py.patch` | `01-components` | MUSA source adaptation for `vllm/parser/engine/registered_adapters.py` |
| `01-components/vllm/reasoning/__init__.py.patch` | `01-components` | MUSA source adaptation for `vllm/reasoning/__init__.py` |
| `01-components/vllm/renderers/registry.py.patch` | `01-components` | MUSA source adaptation for `vllm/renderers/registry.py` |
| `01-components/vllm/tool_parsers/__init__.py.patch` | `01-components` | MUSA source adaptation for `vllm/tool_parsers/__init__.py` |
| `01-components/vllm/transformers_utils/config.py.patch` | `01-components` | MUSA source adaptation for `vllm/transformers_utils/config.py` |
| `01-components/vllm/utils/deep_gemm.py.patch` | `01-components` | MUSA source adaptation for `vllm/utils/deep_gemm.py` |
| `01-components/vllm/v1/attention/backends/gdn_attn.py.patch` | `01-components` | MUSA source adaptation for `vllm/v1/attention/backends/gdn_attn.py` |
| `01-components/vllm/v1/attention/backends/mamba_attn.py.patch` | `01-components` | MUSA source adaptation for `vllm/v1/attention/backends/mamba_attn.py` |
| `01-components/vllm/v1/attention/backends/mla/flashmla.py.patch` | `01-components` | MUSA source adaptation for `vllm/v1/attention/backends/mla/flashmla.py` |
| `01-components/vllm/v1/attention/backends/mla/flashmla_sparse.py.patch` | `01-components` | MUSA source adaptation for `vllm/v1/attention/backends/mla/flashmla_sparse.py` |
| `01-components/vllm/v1/attention/backends/mla/indexer.py.patch` | `01-components` | MUSA source adaptation for `vllm/v1/attention/backends/mla/indexer.py` |
| `01-components/vllm/v1/attention/backends/mla/sparse_swa.py.patch` | `01-components` | MUSA source adaptation for `vllm/v1/attention/backends/mla/sparse_swa.py` |
| `01-components/vllm/v1/attention/backends/utils.py.patch` | `01-components` | MUSA source adaptation for `vllm/v1/attention/backends/utils.py` |
| `01-components/vllm/v1/attention/ops/common.py.patch` | `01-components` | MUSA source adaptation for `vllm/v1/attention/ops/common.py` |
| `01-components/vllm/v1/attention/ops/dcp_alltoall.py.patch` | `01-components` | MUSA source adaptation for `vllm/v1/attention/ops/dcp_alltoall.py` |
| `01-components/vllm/v1/attention/ops/flashmla.py.patch` | `01-components` | MUSA source adaptation for `vllm/v1/attention/ops/flashmla.py` |
| `01-components/vllm/v1/attention/ops/triton_attention_helpers.py.patch` | `01-components` | MUSA source adaptation for `vllm/v1/attention/ops/triton_attention_helpers.py` |
| `01-components/vllm/v1/attention/ops/triton_reshape_and_cache_flash.py.patch` | `01-components` | MUSA source adaptation for `vllm/v1/attention/ops/triton_reshape_and_cache_flash.py` |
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
| `02-models/vllm/model_executor/models/config.py.patch` | `02-models` | MUSA source adaptation for `vllm/model_executor/models/config.py` |
| `02-models/vllm/model_executor/models/deepseek_ocr.py.patch` | `02-models` | MUSA source adaptation for `vllm/model_executor/models/deepseek_ocr.py` |
| `02-models/vllm/model_executor/models/deepseek_v2.py.patch` | `02-models` | MUSA source adaptation for `vllm/model_executor/models/deepseek_v2.py` |
| `02-models/vllm/model_executor/models/paddleocr_vl.py.patch` | `02-models` | MUSA source adaptation for `vllm/model_executor/models/paddleocr_vl.py` |
| `02-models/vllm/model_executor/models/qwen2_vl.py.patch` | `02-models` | MUSA source adaptation for `vllm/model_executor/models/qwen2_vl.py` |
| `02-models/vllm/model_executor/models/qwen3_5.py.patch` | `02-models` | MUSA source adaptation for `vllm/model_executor/models/qwen3_5.py` |
| `02-models/vllm/model_executor/models/qwen3_moe.py.patch` | `02-models` | MUSA source adaptation for `vllm/model_executor/models/qwen3_moe.py` |
| `02-models/vllm/model_executor/models/qwen3_next.py.patch` | `02-models` | MUSA source adaptation for `vllm/model_executor/models/qwen3_next.py` |
| `02-models/vllm/model_executor/models/registry.py.patch` | `02-models` | MUSA source adaptation for `vllm/model_executor/models/registry.py` |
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
| `02-models/vllm/parser/qwen4.py.patch` | `02-models` | MUSA source adaptation for `vllm/parser/qwen4.py` |
| `02-models/vllm/reasoning/qwen4_engine_reasoning_parser.py.patch` | `02-models` | MUSA source adaptation for `vllm/reasoning/qwen4_engine_reasoning_parser.py` |
| `02-models/vllm/renderers/qwen4.py.patch` | `02-models` | MUSA source adaptation for `vllm/renderers/qwen4.py` |
| `02-models/vllm/tokenizers/registry.py.patch` | `02-models` | MUSA source adaptation for `vllm/tokenizers/registry.py` |
| `02-models/vllm/tool_parsers/qwen4_engine_tool_parser.py.patch` | `02-models` | MUSA source adaptation for `vllm/tool_parsers/qwen4_engine_tool_parser.py` |
| `99-upstream/pp-shared-indexer-topk.patch` | `99-upstream` | Verbatim upstream cherry-pick (`99-upstream/pp-shared-indexer-topk.patch`) |
| `99-upstream/no-repeat-ngram-logits-processor.patch` | `99-upstream` | Verbatim upstream cherry-pick (`99-upstream/no-repeat-ngram-logits-processor.patch`) |
| `99-upstream/deepencoder-log2e-constexpr.patch` | `99-upstream` | Verbatim upstream cherry-pick (`99-upstream/deepencoder-log2e-constexpr.patch`) |
| `99-upstream/sparse-mla-shardq.patch` | `99-upstream` | Partial v0.32 backport of vLLM #63956: public MLA exchange, positions-aware scorer metadata and FlashMLA row/head handling |
| `99-upstream/index-cache-dsv4.patch` | `99-upstream` | MUSA-context port of upstream `vllm-project/vllm#51209` IndexCache for DeepSeek-V4 (`use_index_cache`, `index_topk_freq`, `index_topk_pattern`), applied on top of the untouched `02-models/.../attention.py` adaptation; DBO/ubatching falls back to the full indexer |
| `99-upstream/deepseek-moe-sp-layout.patch` | `99-upstream` | Backport of upstream `vllm-project/vllm#50691`: track MoE sequence-parallel layout explicitly for single-token batches, preserving the v0.32 PP indexer buffers |
| `99-upstream/shardq-indexer-metadata.patch` | `99-upstream` | Partial v0.32 backport of vLLM #65555: store the split (`shardq_split`) and cached row indices (`shardq_rows`) on the indexer prefill metadata to restore token order after top-k exchange |
| `99-upstream/deepseek-v4-indexer-shardq.patch` | `99-upstream` | Partial v0.32 backport of vLLM #70007: project and quantize only the DeepSeek-V4 indexer queries assigned to each TP rank, keeping the compressor and main attention on all rows |
