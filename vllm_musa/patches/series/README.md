# vLLM v0.32.0 build-time patch series

These patches apply, in `series/series` manifest order, to the immutable vLLM
commit named by `VLLM_COMMIT` in `third_party/PINS`
(`5df63a7203cdb9328d824a27b682e77c7b9928be`, release `v0.32.0`). Build-time
source patches are separate from the runtime registrations in
`vllm_musa/patches/`.

## Four-tier semantic layout

`series/series` is a Quilt-style manifest and the single source of truth for
patch application order across `build_apply.py`, `manifest.py`, and
`tools/musa_sync.py`. Every patch carries a `Musa-Series: <tier>/<slug>.patch`
commit trailer in `third_party/vllm` and resides in one of four monotonic tiers:

- `00-foundation/` (24 patches): `csrc/` regular-ABI and `mcc` adaptations,
  platform/compilation/cudagraph hooks, distributed/MCCL/Gloo communication,
  and model-neutral V1/V2 worker, warmup, and sampler hooks. Zero model-family
  names appear in `00-foundation/` additions; model-specific policies live in
  `vllm_musa/optimization_contract/` and `vllm_musa/v1/`.
- `01-components/` (22 patches): operator and subsystem hooks (`attention/`,
  `moe/`, `quantization/`, `mamba/`, `spec_decode/`, `kv_connector/`).
- `02-models/` (12 patches): model-family adaptations (`deepseek_v4/`, `qwen/`,
  `multimodal/`).
- `99-upstream/` (3 entries): single-PR upstream vLLM cherry-picks predating
  `VLLM_COMMIT`, automatically dropped on pin bumps once present upstream.

Functional-group ownership and required validation gates are derived directly
from the `<tier>/<subfamily>` directory hierarchy by `tools/patch_metadata.py`;
`legacy-lineage.json` records the 26 v0.28 numbers without a separate entry and
their remaining validation. Run `python3.12 tools/musa_sync.py report --metadata`
for a concise index.

Do not edit `.patch` files directly. Edit the corresponding commits in the
applied `third_party/vllm` checkout (retaining each commit's `Musa-Series:`
trailer), then export them with `musa_sync regen` and verify canonical round-trip
with `musa_sync check-series --repo third_party/vllm --round-trip`.

## Legacy v0.28 lineage dispositions

v0.28 0065: superseded by the Triton boolean-grouping adaptation in
`01-components/attention/triton-attention-ops.patch` and
`02-models/deepseek_v4/deepseek-v32-triton-kernels.patch`.
v0.28 0177: superseded by the staged indexer dispatcher in
`01-components/attention/sparse-attn-indexer.patch`. Neither intermediate patch
has its own entry.

| v0.28 | Disposition / v0.32 source evidence | Validation still needed |
| --- | --- | --- |
| `0065` | Intermediate Triton grouping is directly provided by `01-components/attention/triton-attention-ops.patch` and `02-models/deepseek_v4/deepseek-v32-triton-kernels.patch`. | No separate intermediate patch needed. |
| `0069` | Sparse MLA zero-offset allocation is absent: `kv_cache_utils.py` packs per-spec `offset=byte_offset` into shared tensors, exposed by `kv_cache_interface.py` as strided views. | MATE sparse decode with multiple blocks and a nonzero spec offset; do not force zero offset on the shared allocation. |
| `0088` | Installed pinned-vLLM planner APIs expose dedicated-pool accounting inconsistent with shared-pool precheck, override and auto-fit; connectors exclude separate pooling. | Align dedicated-pool memory/override/auto-fit checks with actual per-pool allocations and null blocks; run a fully instantiated Qwen model config and MUSA scheduler/model regression. |
| `0089` | The 288-thread small-batch MoE alignment scan was not carried into the relocated `csrc/moe/moe_align_sum_kernels.cu` (1024-thread path). | Performance opportunity, not an established correctness failure; profile small-batch Qwen MoE first. |
| `0090` | Folded into `02-models/deepseek_v4/deepseek-v4-attention.patch` (small-M FP32 score GEMM dispatch). | Check the model's score path on MUSA. |
| `0093` | Folded into `02-models/deepseek_v4/deepseek-v4-compressor-and-ops.patch` (C4 indexer compression). | Check the DeepSeek-V4 C4 path on MUSA. |
| `0108` | Qwen3-VL vision-block graph capture was carried from v0.28 and is canceled on v0.32: the vision encoder runs the ordinary path. | Qwen3-VL/Qwen3.5 multimodal smoke on the ordinary encoder path. |
| `0114` | Regular-ABI `csrc/musa_cuda_view.cu` and `_C` registration live in `00-foundation/csrc-native-cuda-view.patch`. | Native build/import and pinned-memory CPU-offload view smoke. |
| `0115` | Relocated MoE helper includes live in `00-foundation/csrc-cuda-compat-and-type-convert.patch`. | Native extension build. |
| `0116` | Pinned `csrc/torch_bindings.cpp` registers `_C_cuda_utils` schemas and implementations; `setup.py` links `cuda_utils_kernels.cu` into the stable extension. | Native build and op invocation. |
| `0118` | Folded into `00-foundation/triton-and-tilelang-utils.patch`. | Import with the installed Triton distribution. |
| `0119` | The v0.32 runner passes `num_scheduled_tokens_np` and `batch_req_state.is_prefilling_np` to `_musa_select_uniform_decode_model_inputs`; the Qwen hook checks both arrays' shapes, values and prefill state. | Source call contract matches; run Qwen uniform decode including fallback/priming. |
| `0126` | Chained rejection predicate is folded into `01-components/spec_decode/rejection-sampler.patch`. | Speculative rejection test on MUSA. |
| `0129` | Scalarized stochastic rejection predicate is folded into `01-components/spec_decode/rejection-sampler.patch`. | Speculative rejection test on MUSA. |
| `0131` | The DeepSeek-V4 Model Runner V1 pin is canceled on v0.32: DeepseekV32, DeepseekV4 and GlmMoeDsa default to Model Runner V2. | DeepSeek-V4.1 and GLM-5.3 on Model Runner V2, including MTP with async scheduling and PP2. |
| `0137` | Dedicated Mamba pools with Mooncake remain excluded because the store scheduler owns the coordinator's shared `block_pool`. | Connector-to-pool ownership routing and hybrid P/D validation before admission. |
| `0139` | Pinned `ModelConfig._get_transformers_backend_cls` guards empty `self.architectures` before indexing. | Nested Transformers model-config test. |
| `0140` | Coupled SSD shape-key/pruning and tile adaptation lives in `01-components/mamba/mamba2-ssd-kernels-and-mixer.patch`. | SSD shape and model test. |
| `0148` | MTP metadata ownership is folded into `01-components/spec_decode/spec-decode-proposers.patch`. | Async MTP lifecycle test. |
| `0158` | Recent-indexer metadata removal is an intermediate change canceled by the final attention-layer adaptation. | Check final learned-indexer dispatch; do not replay the temporary deletion. |
| `0161` | Learned decode graph guard belongs to `01-components/attention/sparse-attn-indexer.patch` and `02-models/deepseek_v4/deepseek-v4-attention.patch`. | Captured DeepSeek-V4 learned-indexer decode. |
| `0162` | Learned paged-MQA decode belongs to `01-components/attention/sparse-attn-indexer.patch` and `01-components/attention/mla-indexer-and-candidates.patch`. | Captured DeepSeek-V4 paged-MQA decode. |
| `0175` | Pinned `gather_batch_req_state` sets `prefill_runs_as_decode_np` for one-token extension over existing context and passes `decode_graph_eligible` to graph selection. | Confirm padded-draft and PCP cases on MUSA. |
| `0177` | Intermediate top-k selector is superseded by staged indexer dispatch in `01-components/attention/sparse-attn-indexer.patch`. | No separate intermediate patch needed. |
| `0186` | Pinned `triton_w4a16_gemm` calls `torch.ops.vllm.triton_w4a16_gemm`; its registered implementation chooses M-dependent tiles and split-K at invocation. | Compile/capture with distinct runtime M values. |
| `0192` | Old hybrid attention page-64/alignment fast path has no proven equivalent across the new grouping and Mamba layouts. | Supported hybrid configuration, group pages/addresses and MUSA model run. |

## Current patch inventory

| Patch | Tier / Scope | Responsibility |
| --- | --- | --- |
| `00-foundation/csrc-custom-all-reduce.patch` | Foundation (`csrc`) | Port custom all-reduce CUDA kernels and headers to MUSA regular Tensor ABI |
| `00-foundation/csrc-mamba-selective-scan.patch` | Foundation (`csrc`) | Adapt `selective_scan_fwd` kernel to regular Tensor ABI with BF16 float fallback |
| `00-foundation/csrc-quant-activation-kernels.patch` | Foundation (`csrc`) | Adapt `csrc/quantization/activation_kernels.cu` guards and non-constexpr BF16 constants for `mcc` |
| `00-foundation/csrc-activation-kernels.patch` | Foundation (`csrc`) | Guard CUDA-only activation kernels in `csrc/activation_kernels.cu` on MUSA builds |
| `00-foundation/csrc-topk-and-sampler.patch` | Foundation (`csrc`) | Guard CUDA-only `topk.cu` and `sampler.cu` (`top_k_per_row`) kernels on MUSA builds |
| `00-foundation/csrc-moe-bindings-and-align.patch` | Foundation (`csrc`) | Adapt MoE Torch library bindings and `moe_align_sum_kernels.cu` for MUSA |
| `00-foundation/csrc-moe-regular-abi-kernels.patch` | Foundation (`csrc`) | Build relocated MoE top-k softmax/softplus kernels with regular `at::Tensor` ABI and scalar row loads |
| `00-foundation/csrc-torch-bindings-and-cache-ops.patch` | Foundation (`csrc`) | Register `PrivateUse1` stable ops and regular-ABI `_C_cache_ops` bridge in `csrc/musa_cache_ops_reg.cu` |
| `00-foundation/csrc-cuda-compat-and-type-convert.patch` | Foundation (`csrc`) | Adapt `cuda_compat.h`, `type_convert.cuh`, and `torch_utils.h` device helpers for MUSA |
| `00-foundation/csrc-attention-merge-states.patch` | Foundation (`csrc`) | Adapt `merge_attn_states.cu` to regular `at::Tensor` ABI |
| `00-foundation/csrc-quantization-kernels.patch` | Foundation (`csrc`) | Use portable INT8 rounding and boxable strides in stable quantization kernels |
| `00-foundation/csrc-native-cuda-view.patch` | Foundation (`csrc`) | Register regular-ABI UVA CPU-to-device tensor view op (`csrc/musa_cuda_view.cu`) |
| `00-foundation/compilation-backends-and-passes.patch` | Foundation (compile) | Adapt compilation backends, caching, pass manager, and piecewise backend for MUSA |
| `00-foundation/cudagraph-dispatcher-and-streams.patch` | Foundation (graph) | Select MUSA-owned graph capture streams, draft FULL keys, and candidate batch descriptors |
| `00-foundation/triton-and-tilelang-utils.patch` | Foundation (triton) | Adapt Triton Gluon/version helpers, JIT monitor, watermark Philox, and TileLang guard |
| `00-foundation/profiler-and-mem-utils.patch` | Foundation (profiler) | Accept MUSA profiler activity and restore component memory accounting |
| `00-foundation/torch-and-stream-utils.patch` | Foundation (utils) | Lazy weak-ref kernels, dedicated non-default current stream, FA2 import guard, and stream-wait handoff |
| `00-foundation/distributed-communicators-and-mccl.patch` | Foundation (dist) | Adapt CUDA communicator, custom all-reduce, DeepEP cleanup, MCCL resolver, and eager MCCL init hook |
| `00-foundation/v2-pp-gloo-cpu-broadcast.patch` | Foundation (dist) | Stage MRv2 pipeline-parallel sampled-token and draft broadcasts over Gloo CPU subgroup |
| `00-foundation/gpu-worker-device-and-allocator.patch` | Foundation (worker) | Adapt `gpu_worker.py` device init, V2 warmup policy hook, headroom hook, and ordinary capture segments |
| `00-foundation/kernel-warmup-hooks.patch` | Foundation (worker) | Gate CUDA-only warmups and dispatch MUSA kernel warmup hooks in `kernel_warmup.py` |
| `00-foundation/v1-worker-model-runner-hooks.patch` | Foundation (runner) | Add V1 runner contract hooks, pinned speculative metadata buffers, async queue fence, and hybrid decode guards |
| `00-foundation/v2-worker-model-runner-hooks.patch` | Foundation (runner) | Add V2 runner hooks, block table, per-step output copy stream rotation, and adaptive verification capture guard |
| `00-foundation/v2-worker-sampler-hooks.patch` | Foundation (sampler) | Add V2 sampler input-view, uniform sample-count, host count reuse, and sharded Gumbel hooks |
| `01-components/attention/attention-layer-and-helpers.patch` | Components (`attention`) | Export attention compatibility helpers, strided mRoPE copy, and fused QK-mRoPE KV-cache update hook |
| `01-components/attention/ir-gated-qkv-op.patch` | Components (`attention`) | Add generic `gated_qkv_rms_norm_rope` IR custom op and kernel priority plumbing |
| `01-components/attention/deepselect-topk-backend.patch` | Components (`attention`) | Resolve `sparse_indexer_topk_backend="deep_select"` on `mp_31` MUSA devices |
| `01-components/attention/sparse-attn-indexer.patch` | Components (`attention`) | Route `SparseAttnIndexer` MUSA prefill, decode, staged radix/DeepSelect top-k, and candidate scoring |
| `01-components/attention/mla-indexer-and-candidates.patch` | Components (`attention`) | Adapt MLA indexer schedule metadata, TP row sharding, adaptive verification trim, and MUSA candidate block selection |
| `01-components/attention/mla-flashmla-backends.patch` | Components (`attention`) | Adapt FlashMLA, FlashMLA sparse, and sparse SWA backends for MATE |
| `01-components/attention/triton-attention-ops.patch` | Components (`attention`) | Adapt Triton attention helpers, unified attention, and TurboQuant decode for MUSA Triton 3.2 |
| `01-components/moe/fused-moe-layer.patch` | Components (`moe`) | Adapt `fused_moe.py` even-K/scalar-scale fast paths, BF16 tile specialization, Triton 3.2 hashing, and SwiGLU clamp |
| `01-components/moe/moe-experts-and-router.patch` | Components (`moe`) | Adapt MoE activation, DeepGEMM experts/utils, routed experts, and linear router gate |
| `01-components/moe/shared-experts-stream-overlap.patch` | Components (`moe`) | Gate MoE shared-expert auxiliary-stream overlap to validated W4AFP8 shapes |
| `01-components/quantization/fp8-and-online-quant.patch` | Components (`quantization`) | Adapt FP8, register-resident group quant, ModelOpt, online quant, and `w4afp8` registration |
| `01-components/quantization/linear-kernel-dispatch.patch` | Components (`quantization`) | Route FP8, fine-block FP8, and W4A16 linear kernels on MUSA |
| `01-components/quantization/triton-w4a16.patch` | Components (`quantization`) | Enable and tune Triton W4A16 AWQ/GPTQ GEMM tiles, split-K, and small-M unpack on MUSA |
| `01-components/quantization/rmsnorm-and-lamport.patch` | Components (`quantization`) | Enable Gemma RMSNorm inplace residual donation and MiniMax Lamport workspace on MUSA |
| `01-components/mamba/mhc-layer-and-tilelang.patch` | Components (`mamba`) | Route HyperConnection layer and delayed mHC pre-blocks to MUSA projections |
| `01-components/mamba/gdn-and-mamba-attention-backends.patch` | Components (`mamba`) | Adapt GDN and Mamba2 attention backends, CPU conv1d seq_lens, and full-decode metadata reuse |
| `01-components/mamba/mamba2-ssd-kernels-and-mixer.patch` | Components (`mamba`) | Route Mamba2 SSD to FlashInfer and adapt Triton SSD chunk scan pointers, strides, and tiles |
| `01-components/spec_decode/sampling-and-penalties.patch` | Components (`spec_decode`) | Adapt Triton top-k/top-p, V2 sample penalties, and TP logits gather skip hook |
| `01-components/spec_decode/rejection-sampler.patch` | Components (`spec_decode`) | Apply rejection sampling constraints and Triton 3.2 scalar predicates and typed optional pointers |
| `01-components/spec_decode/spec-decode-proposers.patch` | Components (`spec_decode`) | Adapt Eagle/MTP base proposer FULL graph wrapping, DFlash proposer/speculator, and spec decode utils |
| `01-components/spec_decode/draft-tokens-per-step-d2h.patch` | Components (`spec_decode`) | Retain per-request structured-output draft tokens and bind one stream/event per D2H copy |
| `01-components/kv_connector/mooncake-and-multi-connector.patch` | Components (`kv_connector`) | Support KV-first FlashAttention in Mooncake and skip Prometheus observe when metrics are absent |
| `02-models/deepseek_v4/deepseek-v2-mla-and-pp.patch` | Models (`deepseek_v4`) | Carry shared indexer top-k across generic PP and fuse DeepSeek-V2 MLA projection RMSNorm |
| `02-models/deepseek_v4/deepseek-v32-triton-kernels.patch` | Models (`deepseek_v4`) | Split chained boolean operators in DeepSeek-V3.2 Triton kernels |
| `02-models/deepseek_v4/deepseek-v4-attention.patch` | Models (`deepseek_v4`) | Adapt DeepSeek-V4 attention contract, score DeepGEMM routing, learned indexer dispatch, and aux-stream overlap |
| `02-models/deepseek_v4/deepseek-v4-compressor-and-ops.patch` | Models (`deepseek_v4`) | Route DeepSeek-V4 native sparse compressor, fused `save_partial`, inv-RoPE FP8, and MTP RMSNorm ops |
| `02-models/deepseek_v4/deepseek-v4-flashmla-and-dspark.patch` | Models (`deepseek_v4`) | Adapt DeepSeek-V4 FlashMLA direct-out, DSpark KV-only insert, and DeepGEMM FP8 `o_proj` |
| `02-models/deepseek_v4/deepseek-v4-model-and-quant.patch` | Models (`deepseek_v4`) | Adapt DeepSeek-V4 model, MTP, SwiGLU FP8 clamp fusion, shared-expert fold, and FP8 block quant config |
| `02-models/deepseek_v4/deepseek-v41-attention-and-swa.patch` | Models (`deepseek_v4`) | Adapt DeepSeek-V4.1 attention, MATE SWA direct prefill, ratio-2 compressor, and DSpark KV insert |
| `02-models/deepseek_v4/deepseek-v41-model-and-engram.patch` | Models (`deepseek_v4`) | Enable DeepSeek-V4.1 model, packed W4AFP8 experts, and Engram row projections on MUSA |
| `02-models/qwen/qwen3-moe-and-next.patch` | Models (`qwen`) | Fold Qwen3/Qwen3.5 shared experts into `fused_moe` and wire fused gated QKV RMSNorm MRoPE |
| `02-models/qwen/qwen4-exp-qsa-and-mhc.patch` | Models (`qwen`) | Enable Qwen4Exp QSA attention, fast radix top-k, TileLang prefill, fused QSA prepare, and mHC SiLU |
| `02-models/multimodal/deepseek-ocr.patch` | Models (`multimodal`) | Fix DeepSeek-OCR tokenizer registration, vision FP32 precision, and default Triton ViT attention |
| `02-models/multimodal/vl-rotary-and-diffusion-gemma.patch` | Models (`multimodal`) | Add PaddleOCR-VL, Qwen2-VL, and Qwen3.5-VL rotary fast paths and enable DiffusionGemma MUSA read tests |
| `99-upstream/pp-shared-indexer-topk.patch` | Upstream (`#59961`) | Carry the shared indexer top-k across pipeline stages (`63d3d39c8472`) |
| `99-upstream/no-repeat-ngram-logits-processor.patch` | Upstream (`#57540`) | Add GPU no-repeat n-gram logits processor (`b1dcae362bba`, `f81df53c577e`) |
| `99-upstream/deepencoder-log2e-constexpr.patch` | Upstream (`#62858`) | Make `LOG2E` a Triton constexpr in DeepEncoder attention (`4d679ebea96b`) |

Currently **58 patches** and **3 upstream entries** in `99-upstream/`.

## Verification gates

Every patch in `series/series` applies non-overlappingly against the immutable
`VLLM_COMMIT` tree and passes reverse-apply verification (`git apply --reverse --check`)
against the final applied tree, enabling idempotent detection even without a
`.git/.musa-series-applied` stamp.

To verify the stack offline:

1. `python3.12 tools/musa_sync.py report --metadata`
2. `python3.12 tools/musa_sync.py check-series --repo <pristine-vllm> --replay`
3. `python3.12 tools/musa_sync.py verify --repo <pristine-vllm>`
4. `python3.12 tools/musa_sync.py check-series --repo third_party/vllm --round-trip`

## Upstream commits and pin bumps

`99-upstream/` holds upstream vLLM commits that `VLLM_COMMIT` predates:

- `99-upstream/pp-shared-indexer-topk.patch`: `63d3d39c84724daeaf098eae209fb3b6bdec02d2` (#59961)
- `99-upstream/no-repeat-ngram-logits-processor.patch`: `b1dcae362bba63cf718173600f730c435d48ed71` and `f81df53c577e16da6c04669476b8014fdb155130` (#57540)
- `99-upstream/deepencoder-log2e-constexpr.patch`: `4d679ebea96bc42a0fb313f5f27490be71e9b425` (#62858)

Add new upstream cherry-picks with `musa_sync backport <sha> [--from <vLLM clone>]`.
On a vLLM pin bump, run `musa_sync upgrade-plan <new ref> --history <full vLLM clone>`,
then `musa_sync rebase <new ref> --drop-upstreamed --history <clone>`, update
`third_party/PINS`, and run `musa_sync regen`.
