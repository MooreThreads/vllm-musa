# csrc

Native C++/MUSA (`.mu` / `.cu`) AOT extensions built by `setup.py` for `vllm-musa`.

## Built Native Extensions

`setup.py` compiles five native C++/MUSA shared libraries against the pinned third-party sources in `third_party/PINS` (`VLLM_COMMIT`, `FLASHINFER_COMMIT`, `DEEPSELECT_COMMIT`) and preloads them via `MUSAPlatformBase.import_kernels()`:

| Extension | Namespace | Source Root | Purpose |
|---|---|---|---|
| `vllm._C` | `torch.ops._C` | Patched `third_party/vllm/csrc/` | Core vLLM cache, layernorm, rotary, activation, FP8/INT8 quant, and custom all-reduce ops |
| `vllm._C_stable_libtorch` | `torch.ops._C_cache_ops`, `_C_cuda_utils` | Patched `third_party/vllm/csrc/` | Libtorch-stable paged KV cache (`reshape_and_cache*`), UVA view, and device attribute ops |
| `vllm._moe_C` | `torch.ops._moe_C` | Patched `third_party/vllm/csrc/moe/` | MoE routing and alignment kernels (`moe_align_block_size`, `topk_softmax`, `topk_softplus_sqrt`) |
| `vllm._deepselect_C` | `torch.ops.deep_select` | `third_party/deepselect/csrc/musa_api.mu` | MUSA MUTLASS radix top-k selector for large-width sparse attention indexers |
| `vllm_musa._C` | `torch.ops._C_musa_ops` | `csrc/musa/` + `third_party/flashinfer/csrc/` | MUSA-specific GEMV, norm/quant fusion, sparse indexer/compressor, mHC, and sampling kernels |

---

## `csrc/musa/` (`torch.ops._C_musa_ops`)

Registered in `csrc/musa/torch_bindings.cpp` and declared in `csrc/musa/musa_ops.h`:

### GEMV, Norm & Quantization Kernels

| Operator | Source File | Description |
|---|---|---|
| `musa_fused_gemv` | `gemv.mu` | Fused small-batch dense / FP8-block / W4A16 GEMV (with optional SwiGLU) |
| `musa_fused_gemv_moe` | `gemv.mu` | Fused small-batch MoE GEMV with top-k routing weights and optional SwiGLU clamp |
| `musa_fused_add_rms_norm` | `fused_add_rmsnorm.mu` | Vectorized residual-add + RMSNorm for hidden sizes up to 8192 |
| `musa_reshape_and_cache_flash_nhd` | `cache_kernels.mu` | Direct NHD KV-cache scatter for FlashAttention |
| `silu_and_mul_per_token_group_fp8_quant` | `quantization/silu_and_mul_per_token_group_fp8_quant.cu` | Fused SwiGLU + per-token-group FP8 E4M3 quantization |
| `silu_and_mul_clamp_per_token_group_fp8_quant` | `quantization/silu_and_mul_per_token_group_fp8_quant.cu` | Fused clamped SwiGLU + per-token-group FP8 E4M3 quantization |
| `fused_add_rms_norm_per_token_group_fp8_quant` | `quantization/fused_add_rms_norm_per_token_group_fp8_quant.cu` | Fused residual-add + RMSNorm + per-token-group FP8 quantization |
| `per_token_group_quant_8bit_vec` | `quantization/per_token_group_quant_8bit_vec.cu` | Vectorized 128-bit per-token-group 8-bit quantization |

### Sampling & Logits-Masking Kernels

| Operator | Source File | Description |
|---|---|---|
| `musa_top_k_top_p_sampling_from_probs` | `sampler.mu` | Joint top-k/top-p rejection sampling from probabilities (FlashInfer MUSA port) |
| `musa_chunked_min_p_sampling_from_probs` | `min_p_sampler.mu` | Chunked radix min-p sampling from probabilities on S5000 for Qwen vocabularies |
| `musa_top_k_mask_logits` | `top_k_mask_logits.mu` | In-place logits-domain radix top-k masking without full-vocab sort |
| `musa_top_p_mask_logits` | `top_p_mask_logits.mu` | In-place fused logits-domain radix top-k + top-p masking |
| `musa_rubymine_top_k_renorm_probs` | `top_k_renorm.mu` | Specialized radix `top_k=50` probability renormalization for Qwen vocabularies |
| `top_k_renorm_probs`, `top_p_renorm_probs`, `min_p_sampling_from_probs`, `top_p_sampling_from_probs` | `third_party/flashinfer/csrc/{renorm,sampling}.cu` | FlashInfer probability renormalization and min-p / top-p sampling |

### Sparse MLA, Indexer & HyperConnection (`mHC`) Kernels

| Operator | Source File | Description |
|---|---|---|
| `deepseek_v4_qnorm_rope_kv_insert` | `attention/deepseek_v4_cache_store.mu` | Fused Q-RMSNorm, RoPE, head padding, and FP8 sparse MLA KV-cache pack |
| `deepseek_v4_c4_indexer_compress_cache` | `attention/deepseek_v4_c4_indexer_compressor.mu` | C4 compressed indexer state-to-KV cache update |
| `deepseek_v4_sparse_compress_cache` | `attention/deepseek_v4_sparse_compressor.mu` | General sparse attention state compression and KV cache update |
| `deepseek_v4_fused_inv_rope_fp8_quant` | `attention/deepseek_v4_inv_rope_fp8_quant.mu` | Fused inverse-RoPE and groupwise FP8 output quantization |
| `deepseek_v4_indexer_topk_decode`, `deepseek_v4_indexer_topk_prefill` | `attention/deepseek_v4_indexer_topk.mu` | Native 64-head FP8 sparse-indexer score + top-k (`k <= 512`) |
| `deepseek_v4_sparse_indexer_topk_decode`, `deepseek_v4_sparse_indexer_topk_remap_decode` | `attention/deepseek_v4_sparse_indexer_topk.mu` | Staged radix top-k (`k <= 512`) over materialized logits with optional candidate-block remap |
| `sparse_indexer_fill_all`, `sparse_indexer_topk`, `sparse_indexer_topk_decode` | `attention/glm52_indexer_topk.mu` | Windowed and decode top-k (`k <= 2048`) over materialized logits plus short-sequence identity fill |
| `glm52_indexer_topk_decode`, `glm52_indexer_topk_prefill` | `attention/glm52_indexer_topk.mu` | Native 32-head FP8 sparse-indexer score + top-k for GLM-5 |
| `deepseek_v4_mhc_pre` | `mhc/deepseek_v4_mhc_pre.mu` | Fused multi-stream HyperConnection pre-norm and Sinkhorn mixing |

Supporting headers under `csrc/musa/`: `musa_ops.h`, `common.muh`, `dtype.muh` (`mp_31` vector types and cache-hinted loads/stores), `vec_utils.muh`, and `include/`.
