# DeepSeek-V4.1-Flash-1017-MXFP4

## Overview

DeepSeek-V4.1-Flash-1017 is served directly from the official MXFP4 checkpoint
as a single-node TP8 deployment on eight S5000 GPUs with expert parallelism.
This recipe covers two DSpark profiles for the same deployment shape:

- **Adaptive-5**: five draft tokens with adaptive verification enabled.
- **Fixed-4**: four draft tokens with adaptive verification disabled.

> [!TIP]
> Use Adaptive-5 when adaptive verification is desired. Keep Fixed-4 as the
> four-token comparison profile.

## Model source

The official MXFP4 checkpoint (`expert_dtype="fp4"`, `weight_block_size=[32, 32]`,
`scale_fmt="ue8m0"`, served natively via MATE `FP4FP8` grouped MoE GEMMs without
offline MoE weight conversion) is available from
[ModelScope](https://modelscope.cn/models/deepseek-ai/DeepSeek-V4.1-Flash-1017)
and [Hugging Face](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017).

## At a glance

| Setting | Value |
|---|---|
| Hardware | 8x S5000 |
| Deployment shape | Single node |
| Precision | MXFP4 |
| Architecture | MoE |
| Tensor parallelism | TP8 |
| Expert parallelism | EP8 |
| Attention backend | FlashMLA |
| KV cache | FP8 |
| Speculative decoding | DSpark Adaptive-5 or Fixed-4 |
| Maximum context | 135,168 tokens |
| Maximum batched tokens | 8,192 |
| Maximum sequences | 16 |
| GPU memory utilization | 0.935 |
| Prefix caching | Off |
| CUDA graphs | `FULL_DECODE_ONLY` |
| Model runner | V2 |

## Prerequisites

- Eight S5000 GPUs available to one TP8 server.
- The MXFP4 checkpoint mounted at `/models/DeepSeek-V4.1-Flash-1017`, or an
  equivalent path substituted in both commands.
- MATE, FlashMLA, and `vllm-musa` installed in the environment.

## Launching the server

### DSpark Adaptive-5

```bash
vllm serve /models/DeepSeek-V4.1-Flash-1017 \
  --trust-remote-code \
  --tokenizer-mode deepseek_v41 \
  --reasoning-parser deepseek_v41 \
  --limit-mm-per-prompt '{"image":0}' \
  --tensor-parallel-size 8 \
  --enable-expert-parallel \
  --served-model-name DeepSeek-V4.1-Flash \
  --max-model-len 135168 \
  --max-num-seqs 16 \
  --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.935 \
  --kv-cache-dtype fp8 \
  --no-enable-prefix-caching \
  --enable-chunked-prefill \
  --attention-backend FLASHMLA \
  --compilation-config '{"mode":"NONE","cudagraph_mode":"FULL_DECODE_ONLY","max_cudagraph_capture_size":96,"cudagraph_capture_sizes":[4,6,12,24,48,96],"cudagraph_copy_inputs":false}' \
  --async-scheduling \
  --port 8000 \
  --speculative-config '{"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"greedy","enable_adaptive_verification":true}'
```

### DSpark Fixed-4

```bash
vllm serve /models/DeepSeek-V4.1-Flash-1017 \
  --trust-remote-code \
  --tokenizer-mode deepseek_v41 \
  --reasoning-parser deepseek_v41 \
  --limit-mm-per-prompt '{"image":0}' \
  --tensor-parallel-size 8 \
  --enable-expert-parallel \
  --served-model-name DeepSeek-V4.1-Flash \
  --max-model-len 135168 \
  --max-num-seqs 16 \
  --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.935 \
  --kv-cache-dtype fp8 \
  --no-enable-prefix-caching \
  --enable-chunked-prefill \
  --attention-backend FLASHMLA \
  --compilation-config '{"mode":"NONE","cudagraph_mode":"FULL_DECODE_ONLY","max_cudagraph_capture_size":80,"cudagraph_capture_sizes":[4,5,10,20,40,80],"cudagraph_copy_inputs":false}' \
  --async-scheduling \
  --port 8000 \
  --speculative-config '{"method":"dspark","num_speculative_tokens":4,"draft_sample_method":"greedy","enable_adaptive_verification":false}'
```

## MATE kernels

### MegaMHC (enabled by default)

MegaMHC runs independently of `moe_backend` for eligible MXFP4 delayed post/pre
operations with at least 257 tokens per rank, counted after any sequence-parallel
sharding. Smaller batches use the existing mHC path. Look for
`MATE MegaMHC executed` in the worker logs.

To disable MegaMHC, add `--additional-config '{"musa_enable_mega_mhc":false}'`.

### Optional MegaMoE and MegaGate

MegaMoE and MegaGate are off by default. With MATE `0.2.9`, add
`--kernel-config '{"moe_backend":"deep_gemm_mega_moe"}'` to enable MegaMoE and
eligible MegaGate calls. Look for `MATE MegaMoE executed` and
`MATE MegaGate executed` in the worker logs.

On S5000, MATE MegaMoE uses FP8 × FP8. It loads the same MXFP4 checkpoint
but expands routed experts to E4M3 with FP32 block scales in memory. Loading
fails if the weights cannot be represented exactly. This path uses more GPU
memory than the default packed FP4 path. Shared experts run separately.

For a single 512K-token prompt plus 1K output tokens with MegaMoE on eight
80 GiB S5000s, set `PYTORCH_MUSA_ALLOC_CONF=expandable_segments:True` and
apply these memory overrides. The graph sizes below assume six tokens per
decode step.

```bash
  --max-model-len 528384 \
  --max-num-seqs 1 \
  --max-num-batched-tokens 3072 \
  --gpu-memory-utilization 0.942 \
  --compilation-config '{"mode":"NONE","cudagraph_mode":"FULL_DECODE_ONLY","max_cudagraph_capture_size":6,"cudagraph_capture_sizes":[4,6],"cudagraph_copy_inputs":false}'
```

## 1M long-context overrides

To run 1M (`1,048,576`) context testing on a single 8x S5000 (80 GiB) node,
start from the **DSpark Fixed-4** command above (keeping all shared flags
unchanged), enable expandable allocator segments, and apply only the parameter
differences below:

```bash
export PYTORCH_MUSA_ALLOC_CONF=expandable_segments:True
```

| Parameter | Default (135K) | 1M override | Notes |
|---|---|---|---|
| `--max-model-len` | `135168` | `1048576` | Full 1M context window |
| `--max-num-seqs` | `16` | `4` | Up to 4 concurrent sequences (`min(4, max_num_seqs) == 4` keeps the 4-slice workspace reservation; use `1` to shrink it for single-stream runs) |
| `--gpu-memory-utilization` | `0.935` | `0.90` | Allocates ~25.1 GiB FP8 KV cache (~12.0M tokens) while leaving headroom for 1M sparse-prefill workspace (`--max-num-batched-tokens 8192` remains unchanged) |
| `--compilation-config` | `max_cudagraph_capture_size: 80`, `cudagraph_capture_sizes: [4,5,10,20,40,80]` | `'{"mode":"NONE","cudagraph_mode":"FULL_DECODE_ONLY","max_cudagraph_capture_size":20,"cudagraph_capture_sizes":[4,5,10,15,20],"cudagraph_copy_inputs":false}'` | Matches Fixed-4 decode graph capture sizes up to 4 sequences (`5 * max_num_seqs = 20`) |

## Verify the endpoint

```bash
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"DeepSeek-V4.1-Flash","messages":[{"role":"user","content":"What is 2+3? Reply with only the digit."}],"temperature":0,"max_tokens":16,"chat_template_kwargs":{"thinking":false}}'
```

The recorded semantic response is `5`.

Return to the [cookbook index](../README.md).
