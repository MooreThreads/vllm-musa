# vLLM v0.32.0 build-time patch series

Currently **183 patches** (+ **3 upstream entries** in `99-upstream/`)
apply, in `series/series` manifest order, to the immutable vLLM commit named by
`VLLM_COMMIT` in `third_party/PINS` (`5df63a7203cdb9328d824a27b682e77c7b9928be`,
release `v0.32.0`). Build-time source patches are separate from the runtime
registrations in `vllm_musa/patches/`.

## Four-tier 1:1 file-mapped layout

`series/series` is a Quilt-style manifest and the single source of truth for
patch application order across `build_apply.py`, `manifest.py`, and
`tools/musa_sync.py`. Every MUSA source adaptation maps 1:1 to its target
upstream file path (`<tier>/<vllm-relpath>.patch`):

- `00-foundation/` (75 single-file patches): `csrc/` regular-ABI and `mcc`
  adaptations, platform/compilation/cudagraph hooks, distributed/MCCL/Gloo
  communication, and model-neutral V1/V2 worker, warmup, and sampler hooks.
  Zero model-family names appear in `00-foundation/` Python additions;
  model-specific policies live in `vllm_musa/optimization_contract/` and
  `vllm_musa/v1/`.
- `01-components/` (67 single-file patches): shared operator and subsystem
  adaptations mirroring `vllm/` paths (attention, MLA, fused MoE, FP8/INT8
  quantization, Mamba/GDN, speculative decoding, KV connectors).
- `02-models/` (41 single-file patches): model-family adaptations mirroring
  `vllm/models/` and `vllm/model_executor/models/` (DeepSeek-V4/V4.1, Qwen,
  GLM, multimodal).
- `99-upstream/` (3 PR entries): multi-file upstream vLLM cherry-picks
  predating `VLLM_COMMIT`, automatically dropped on pin bumps once present
  upstream.

Do not edit `.patch` files directly. Edit files in `third_party/vllm` and run
`python3.12 tools/musa_sync.py sync-files` (or `musa_sync regen` when editing
commits directly), then verify with
`python3.12 tools/musa_sync.py check-series --repo third_party/vllm --round-trip`.

## Legacy v0.28 lineage dispositions

v0.28 0065: superseded by the Triton boolean-grouping adaptation in
`01-components/vllm/v1/attention/ops/triton_attention_helpers.py.patch` and
`02-models/vllm/models/deepseek_v32/common/kernels.py.patch`.
v0.28 0177: superseded by the staged indexer dispatcher in
`01-components/vllm/model_executor/layers/sparse_attn_indexer.py.patch`.

| v0.28 | Disposition / v0.32 source evidence | Validation still needed |
| --- | --- | --- |
| `0065` | Intermediate Triton grouping is directly provided by `01-components/vllm/v1/attention/ops/triton_attention_helpers.py.patch` and `02-models/vllm/models/deepseek_v32/common/kernels.py.patch`. | No separate intermediate patch needed. |
| `0069` | Sparse MLA zero-offset allocation is absent: `kv_cache_utils.py` packs per-spec `offset=byte_offset` into shared tensors, exposed by `kv_cache_interface.py` as strided views. | MATE sparse decode with multiple blocks and a nonzero spec offset; do not force zero offset on the shared allocation. |
| `0088` | Installed pinned-vLLM planner APIs expose dedicated-pool accounting inconsistent with shared-pool precheck, override and auto-fit; connectors exclude separate pooling. | Align dedicated-pool memory/override/auto-fit checks with actual per-pool allocations and null blocks; run a fully instantiated Qwen model config and MUSA scheduler/model regression. |
| `0089` | The 288-thread small-batch MoE alignment scan was not carried into the relocated `csrc/moe/moe_align_sum_kernels.cu` (1024-thread path). | Performance opportunity, not an established correctness failure; profile small-batch Qwen MoE first. |
| `0090` | Folded into `02-models/vllm/models/deepseek_v4/attention.py.patch` (small-M FP32 score GEMM dispatch). | Check the model's score path on MUSA. |
| `0093` | Folded into `02-models/vllm/models/deepseek_v4/compressor.py.patch` (C4 indexer compression). | Check the DeepSeek-V4 C4 path on MUSA. |
| `0108` | Qwen3-VL vision-block graph capture was carried from v0.28 and is canceled on v0.32: the vision encoder runs the ordinary path. | Qwen3-VL/Qwen3.5 multimodal smoke on the ordinary encoder path. |
| `0114` | Regular-ABI `csrc/musa_cuda_view.cu` and `_C` registration live in `00-foundation/csrc/musa_cuda_view.cu.patch`. | Native build/import and pinned-memory CPU-offload view smoke. |
| `0115` | Relocated MoE helper includes live in `00-foundation/csrc/core/cuda_compat.h.patch`. | Native extension build. |
| `0116` | Pinned `csrc/torch_bindings.cpp` registers `_C_cuda_utils` schemas and implementations; `setup.py` links `cuda_utils_kernels.cu` into the stable extension. | Native build and op invocation. |
| `0118` | Folded into `00-foundation/vllm/triton_utils/__init__.py.patch`. | Import with the installed Triton distribution. |
| `0119` | The v0.32 runner passes `num_scheduled_tokens_np` and `batch_req_state.is_prefilling_np` to `_musa_select_uniform_decode_model_inputs`; the Qwen hook checks both arrays' shapes, values and prefill state. | Source call contract matches; run Qwen uniform decode including fallback/priming. |
| `0126` | Chained rejection predicate is folded into `01-components/vllm/v1/sample/rejection_sampler.py.patch`. | Speculative rejection test on MUSA. |
| `0129` | Scalarized stochastic rejection predicate is folded into `01-components/vllm/v1/sample/rejection_sampler.py.patch`. | Speculative rejection test on MUSA. |
| `0131` | The DeepSeek-V4 Model Runner V1 pin is canceled on v0.32: DeepseekV32, DeepseekV4 and GlmMoeDsa default to Model Runner V2. | DeepSeek-V4.1 and GLM-5.3 on Model Runner V2, including MTP with async scheduling and PP2. |
| `0137` | Dedicated Mamba pools with Mooncake remain excluded because the store scheduler owns the coordinator's shared `block_pool`. | Connector-to-pool ownership routing and hybrid P/D validation before admission. |
| `0139` | Pinned `ModelConfig._get_transformers_backend_cls` guards empty `self.architectures` before indexing. | Nested Transformers model-config test. |
| `0140` | Coupled SSD shape-key/pruning and tile adaptation lives in `01-components/vllm/model_executor/layers/mamba/ops/ssd_combined.py.patch`. | SSD shape and model test. |
| `0148` | MTP metadata ownership is folded into `01-components/vllm/v1/spec_decode/llm_base_proposer.py.patch`. | Async MTP lifecycle test. |
| `0158` | Recent-indexer metadata removal is an intermediate change canceled by the final attention-layer adaptation. | Check final learned-indexer dispatch; do not replay the temporary deletion. |
| `0161` | Learned decode graph guard belongs to `01-components/vllm/model_executor/layers/sparse_attn_indexer.py.patch` and `02-models/vllm/models/deepseek_v4/attention.py.patch`. | Captured DeepSeek-V4 learned-indexer decode. |
| `0162` | Learned paged-MQA decode belongs to `01-components/vllm/model_executor/layers/sparse_attn_indexer.py.patch` and `01-components/vllm/v1/attention/backends/mla/indexer.py.patch`. | Captured DeepSeek-V4 paged-MQA decode. |
| `0175` | Pinned `gather_batch_req_state` sets `prefill_runs_as_decode_np` for one-token extension over existing context and passes `decode_graph_eligible` to graph selection. | Confirm padded-draft and PCP cases on MUSA. |
| `0177` | Intermediate top-k selector is superseded by staged indexer dispatch in `01-components/vllm/model_executor/layers/sparse_attn_indexer.py.patch`. | No separate intermediate patch needed. |
| `0186` | Pinned `triton_w4a16_gemm` calls `torch.ops.vllm.triton_w4a16_gemm`; its registered implementation chooses M-dependent tiles and split-K at invocation. | Compile/capture with distinct runtime M values. |
| `0192` | Old hybrid attention page-64/alignment fast path has no proven equivalent across the new grouping and Mamba layouts. | Supported hybrid configuration, group pages/addresses and MUSA model run. |

## Current patch inventory

| Patch | Tier | Responsibility |
| --- | --- | --- |
| `00-foundation/csrc/activation_kernels.cu.patch` | `00-foundation` | MUSA source adaptation for `csrc/activation_kernels.cu` |
| `00-foundation/csrc/attention/merge_attn_states.cu.patch` | `00-foundation` | MUSA source adaptation for `csrc/attention/merge_attn_states.cu` |
| `00-foundation/csrc/core/cuda_compat.h.patch` | `00-foundation` | MUSA source adaptation for `csrc/core/cuda_compat.h` |
| `00-foundation/csrc/custom_all_reduce.cu.patch` | `00-foundation` | MUSA source adaptation for `csrc/custom_all_reduce.cu` |
| `00-foundation/csrc/custom_all_reduce.cuh.patch` | `00-foundation` | MUSA source adaptation for `csrc/custom_all_reduce.cuh` |
| `00-foundation/csrc/mamba/selective_scan_fwd.cu.patch` | `00-foundation` | MUSA source adaptation for `csrc/mamba/selective_scan_fwd.cu` |
| `00-foundation/csrc/moe/moe_align_sum_kernels.cu.patch` | `00-foundation` | MUSA source adaptation for `csrc/moe/moe_align_sum_kernels.cu` |
| `00-foundation/csrc/moe/moe_ops.h.patch` | `00-foundation` | MUSA source adaptation for `csrc/moe/moe_ops.h` |
| `00-foundation/csrc/moe/topk_softmax_kernels.cu.patch` | `00-foundation` | MUSA source adaptation for `csrc/moe/topk_softmax_kernels.cu` |
| `00-foundation/csrc/moe/topk_softplus_sqrt_kernels.cu.patch` | `00-foundation` | MUSA source adaptation for `csrc/moe/topk_softplus_sqrt_kernels.cu` |
| `00-foundation/csrc/moe/torch_bindings.cpp.patch` | `00-foundation` | MUSA source adaptation for `csrc/moe/torch_bindings.cpp` |
| `00-foundation/csrc/musa_cache_ops_reg.cu.patch` | `00-foundation` | MUSA source adaptation for `csrc/musa_cache_ops_reg.cu` |
| `00-foundation/csrc/musa_cuda_view.cu.patch` | `00-foundation` | MUSA source adaptation for `csrc/musa_cuda_view.cu` |
| `00-foundation/csrc/musa_dispatch_utils.h.patch` | `00-foundation` | MUSA source adaptation for `csrc/musa_dispatch_utils.h` |
| `00-foundation/csrc/musa_torch_bindings.cpp.patch` | `00-foundation` | MUSA source adaptation for `csrc/musa_torch_bindings.cpp` |
| `00-foundation/csrc/ops.h.patch` | `00-foundation` | MUSA source adaptation for `csrc/ops.h` |
| `00-foundation/csrc/quantization/activation_kernels.cu.patch` | `00-foundation` | MUSA source adaptation for `csrc/quantization/activation_kernels.cu` |
| `00-foundation/csrc/quantization/fused_kernels/fused_layernorm_dynamic_per_token_quant.cu.patch` | `00-foundation` | MUSA source adaptation for `csrc/quantization/fused_kernels/fused_layernorm_dynamic_per_token_quant.cu` |
| `00-foundation/csrc/quantization/fused_kernels/quant_conversions.cuh.patch` | `00-foundation` | MUSA source adaptation for `csrc/quantization/fused_kernels/quant_conversions.cuh` |
| `00-foundation/csrc/quantization/w8a8/fp8/nvidia/quant_utils.cuh.patch` | `00-foundation` | MUSA source adaptation for `csrc/quantization/w8a8/fp8/nvidia/quant_utils.cuh` |
| `00-foundation/csrc/quantization/w8a8/int8/scaled_quant.cu.patch` | `00-foundation` | MUSA source adaptation for `csrc/quantization/w8a8/int8/scaled_quant.cu` |
| `00-foundation/csrc/sampler.cu.patch` | `00-foundation` | MUSA source adaptation for `csrc/sampler.cu` |
| `00-foundation/csrc/topk.cu.patch` | `00-foundation` | MUSA source adaptation for `csrc/topk.cu` |
| `00-foundation/csrc/torch_bindings.cpp.patch` | `00-foundation` | MUSA source adaptation for `csrc/torch_bindings.cpp` |
| `00-foundation/csrc/torch_utils.h.patch` | `00-foundation` | MUSA source adaptation for `csrc/torch_utils.h` |
| `00-foundation/csrc/type_convert.cuh.patch` | `00-foundation` | MUSA source adaptation for `csrc/type_convert.cuh` |
| `00-foundation/tests/conftest.py.patch` | `00-foundation` | MUSA source adaptation for `tests/conftest.py` |
| `00-foundation/tests/utils_/test_mem_utils.py.patch` | `00-foundation` | MUSA source adaptation for `tests/utils_/test_mem_utils.py` |
| `00-foundation/vllm/compilation/backends.py.patch` | `00-foundation` | MUSA source adaptation for `vllm/compilation/backends.py` |
| `00-foundation/vllm/compilation/caching.py.patch` | `00-foundation` | MUSA source adaptation for `vllm/compilation/caching.py` |
| `00-foundation/vllm/compilation/cuda_graph.py.patch` | `00-foundation` | MUSA source adaptation for `vllm/compilation/cuda_graph.py` |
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
| `01-components/tests/kernels/ir/test_gated_qkv.py.patch` | `01-components` | MUSA source adaptation for `tests/kernels/ir/test_gated_qkv.py` |
| `01-components/tests/kernels/quantization/test_triton_w4a16.py.patch` | `01-components` | MUSA source adaptation for `tests/kernels/quantization/test_triton_w4a16.py` |
| `01-components/tests/test_config.py.patch` | `01-components` | MUSA source adaptation for `tests/test_config.py` |
| `01-components/tests/v1/attention/test_gdn_metadata_builder.py.patch` | `01-components` | MUSA source adaptation for `tests/v1/attention/test_gdn_metadata_builder.py` |
| `01-components/tests/v1/sample/test_diffusion_gemma_reads.py.patch` | `01-components` | MUSA source adaptation for `tests/v1/sample/test_diffusion_gemma_reads.py` |
| `01-components/tests/v1/sample/test_rejection_sampler.py.patch` | `01-components` | MUSA source adaptation for `tests/v1/sample/test_rejection_sampler.py` |
| `01-components/tests/v1/worker/test_draft_tokens_handler.py.patch` | `01-components` | MUSA source adaptation for `tests/v1/worker/test_draft_tokens_handler.py` |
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
| `01-components/vllm/model_executor/layers/sparse_attn_indexer.py.patch` | `01-components` | MUSA source adaptation for `vllm/model_executor/layers/sparse_attn_indexer.py` |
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
| `02-models/tests/tokenizers_/test_registry.py.patch` | `02-models` | MUSA source adaptation for `tests/tokenizers_/test_registry.py` |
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
