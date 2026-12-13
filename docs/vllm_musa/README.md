# vllm_musa

Python package that plugs into vLLM's platform and general plugin system to enable high-performance inference on Moore Threads MUSA GPUs (MTGPU / S5000 `mp_31`).

## Package Entry Points

| Entry Point | Function | Purpose |
|---|---|---|
| `vllm.platform_plugins` | `musa_platform_plugin` | Registers `MUSAPlatform` when MUSA hardware is detected |
| `vllm.general_plugins` | `register_out_of_tree` | Idempotently registers runtime object patches, OOT layers, IR lowerings, adapters, and custom-op preloads |
| `vllm.general_plugins` | `register_attn_backends` | Idempotently registers MUSA attention backend overrides |
| Console script | `collect_env` | Prints MUSA environment, provider, pin, and patch diagnostics (`vllm_collect_env`) |

For developer guidance on adding IR providers, OOT layers, Torch custom ops, and attention backends, see [Registering vLLM Extensions on MUSA](registration.md). For the build-time patch series workflow, see [MUSA Divergence Management](../mdm-developer-guide.md).

## Module Overview

### `platform.py` – Platform Definition

Implements `MUSAPlatform` (`MUSAPlatformBase`, an out-of-tree `Platform` subclass) with two variants auto-selected at import:

- **`MtmlMUSAPlatform`** – Uses MTML (`pymtml`) for device queries without initializing a MUSA context (with device-name architecture inference fallback when MTML capability reporting is unavailable).
- **`NonMtmlMUSAPlatform`** – Falls back to `torch.musa` / `torchada` runtime queries when MTML is unavailable.

Key platform responsibilities:
- Device capability, memory, and MtLink topology queries;
- Preloading all AOT C++ extensions (`vllm._C`, `vllm._C_stable_libtorch`, `vllm._moe_C`, `vllm._deepselect_C`, `vllm_musa._C`) in `import_kernels()` and MUSA IR providers in `import_ir_kernels()`;
- Attention backend selection (`MUSAFlashAttentionBackend` via MATE/`flash_attn_3`, `MUSAFlashMLABackend` and `MUSAFlashMLASparseBackend` via MATE/FlashMLA, plus Triton/Flex/Tree fallbacks);
- Inductor + CUDAGraph / MUSA Graph compilation configuration and custom post-grad fusion passes.

### `worker.py` – MTGPU Worker

`MTGPUWorker` extends vLLM's V1 `Worker` for MTGPU execution and is selected automatically when `worker_cls == "auto"`.

### `patches/` – Build-Time Patch Series & Runtime Object Patches (MDM)

`vllm-musa` manages upstream divergences through `vllm_musa/patches/manifest.py` and `tools/musa_sync.py`:

- **`patches/series/` (Categories 1–3, 4b)** – Ordered `git format-patch` mailbox series applied to the pinned `third_party/vllm` checkout at build time (`setup.py`), organized into four semantic tiers:
  - `00-foundation/`: Core runtime, C++/CUDA headers, compiler/graph plumbing, and V1/V2 worker foundations;
  - `01-components/`: Shared model-executor layers, attention/MLA metadata builders, quantization, and kernels;
  - `02-models/`: Model-specific adaptations (DeepSeek-V4/V4.1, GLM-5, Qwen3.5/3.6/Qwen4Exp, OCR/VLM models);
  - `99-upstream/`: Verbatim cherry-picks from upstream vLLM commits that predate `VLLM_COMMIT` in `third_party/PINS`.
- **`patches/module-drift/` (Category 4a)** – Drift tripwire diffs against pristine upstream for modified OOT shadow modules (`flash_attn.py`, `mla/flashmla.py`, `mla/common.py`).
- **`patches/*.patch.py` (Category 6)** – Explicit `def apply()` live-object patches invoked by `apply_object_patches()` during `register_out_of_tree()` (e.g., `torch._functorch.config`, `torch._inductor.config`, `vllm.compilation.*`, `vllm.distributed.parallel_state`, `vllm.v1.spec_decode.eagle`, `vllm._custom_ops`).

### `ir/` – MUSA IR Operator Lowerings

Registers MUSA-native operator implementations (`rms_norm`, `rotary_embedding`, `silu_and_mul`, etc.) into `vllm.ir` ahead of upstream fallbacks when `import_ir_kernels()` runs.

### `jit_kernel/` & `kernels/` – JIT and Triton/TileLang Kernels

- **`jit_kernel/`** – On-demand `mcc` / TVM-FFI and TileLang JIT kernels cached under `~/.cache/vllm_musa_jit/` (RoPE, RMSNorm, MoE glue, FA3 metadata lookup, QSA fast top-k, custom all-reduce).
- **`kernels/`** – MUSA Triton, TileLang, and MATE adapter kernels (fine-block FP8 GEMV/GEMM, mHC pre-norm, DeepSeek-V4 RoPE+KV pack, sparse MQA dispatch, MATE QSA adapters).

### `optimization_contract/` – Model & Topology Capability Contracts

Resolves an immutable `MusaOptimizationContract` (`ModelSignature` + `ExecutionSignature` -> `supported_features` / `preferred_features`) once per engine/runner so model- and topology-specific fast paths fail closed outside their validated shapes.

### `model_executor/` – OOT Layer & Linear Kernel Implementations

Custom `forward_oot` layers and linear kernel adapters registered via `register_model_executor_layers()` and `register_model_executor_adapters()`:

| Module | Functionality |
|---|---|
| `layers/activation.py` | Activation functions (`SiluAndMul`, `SiluAndMulWithClamp`, Gelu variants) |
| `layers/layernorm.py` | `RMSNorm` / `GemmaRMSNorm` OOT dispatch |
| `layers/rotary_embedding/base.py` | MUSA JIT RoPE & vision rotary dispatch (with CPU fallback guard) |
| `layers/fused_moe/` | Shape-calibrated FP8 / BF16 FusedMoE dispatch (DeepGEMM, GEMV, upstream Triton) |
| `layers/mamba/gdn/qwen_gdn_linear_attn.py` | Qwen3.5 Gated DeltaNet OOT layer backed by MATE |
| `layers/musa_sparse_attn_indexer.py` | Extracted MUSA sparse-attention indexer scoring, paged MQA materialization, and DeepSelect / radix top-k helpers |
| `layers/quantization/` | FP8 quantization methods, input quantization, and block-scale utilities |
| `kernels/linear/scaled_mm/` | MUSA DeepGEMM, fine-block FP8 GEMV, and `torch._scaled_mm` linear kernels |
| `kernels/linear/mixed_precision/` | MATE Marlin W4A16 linear kernel with `TritonW4A16LinearKernel` fallback |
| `warmup/deep_gemm_warmup.py` | DeepGEMM and paged MQA metadata startup warmup |

#### FP8 MoE backend dispatch

On S5000, block-128 E4M3 MoE layers use a shape-keyed `auto` policy. Offline-calibrated per-rank shapes select native GEMV for small token batches; large eligible prefill invocations use the contiguous DeepGEMM path; intermediate and uncalibrated shapes fall back to upstream fused-MoE. `VLLM_MUSA_FUSED_MOE_DISPATCH` (`auto`, `upstream`, `gemv`, `grouped_gemm`) provides a diagnostic override without bypassing dtype, layout, EP, or graph-capture safety gates.

### `distributed/` – Collectives & KV-Transfer Connectors

- **`device_communicators/musa_jit_custom_all_reduce.py`** – MUSA IPC custom all-reduce communicator and graph-capture staging arena.
- **Mooncake KV Connector** – Uses upstream vLLM's Mooncake connector with `mooncake-transfer-engine-musa` (`MC_TE_FILTERS` for RDMA HCA selection; defaults `MC_SLICE_SIZE` to `1048576` bytes for S5000 long-context KV transfer).

### `v1/` – Attention Backends, Speculative Decode & Sampling

- `v1/attention/backends/flash_attn.py` – `MUSAFlashAttentionBackend` (MATE FA3 varlen + kvcache decode/verify, Qwen direct decode schedule, and opt-in per-window AOT scheduler metadata via `VLLM_MUSA_FA3_AOT_PER_WINDOW=1`).
- `v1/attention/backends/mla/` – `MUSAFlashMLABackend` and `MUSAFlashMLASparseBackend` (MATE FlashMLA dense & sparse attention, shared-pool block-64 FP8 KV flattening, batch-invariant single-split scheduling).
- `v1/attention/backends/turboquant.py` – TurboQuant KV-cache compression backend (`turboquant_k8v4`, `turboquant_4bit_nc`, `turboquant_k3v4_nc`, `turboquant_3bit_nc`).
- `v1/sample/` – MUSA logits-domain radix top-k/top-p masking, FlashInfer probability-domain sampling, and CPU-state uniform Gumbel fast paths.

### `_custom_ops.py` – Python Wrappers for AOT C++ Ops

Thin Python wrappers and device/shape validators around the native operators registered in `vllm_musa._C` (`torch.ops._C_musa_ops.*`).
