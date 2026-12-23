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
| Prefix caching | On (Mooncake Store) |
| Image input | One image per prompt |
| CUDA graphs | `FULL_DECODE_ONLY` |
| Model runner | V2 |

## Prerequisites

- Eight S5000 GPUs available to one TP8 server.
- The MXFP4 checkpoint mounted at `/models/DeepSeek-V4.1-Flash-1017`, or an
  equivalent path substituted in both commands.
- MATE, FlashMLA, and `vllm-musa` installed in the environment.
- `mooncake-transfer-engine-musa==0.3.14` installed in the environment.
- An existing, absolute, writable SSD/NVMe directory with enough capacity for
  the Mooncake offload tier.

## Single-node Mooncake store

Start the master and client in separate terminals on the TP8 node. Use the
same addresses throughout; all three IP variables can point to the same host.

```bash
mooncake_master \
  --port=50051 \
  --enable_metric_reporting=true \
  --metrics_port=9003 \
  --enable_offload=true \
  --offload_on_evict=false \
  --logtostderr=true
```

In a second terminal on the same node, start the standalone store client:

```bash
export MOONCAKE_MASTER_IP="<mooncake-master-address>"
export MOONCAKE_CLIENT_IP="<mooncake-store-client-address>"
export MOONCAKE_SSD_DIR="<existing-ssd-directory>"
export MOONCAKE_OFFLOAD_STORAGE_BACKEND_DESCRIPTOR="bucket_storage_backend"
export MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES=34359738368
export MOONCAKE_OFFLOAD_FILE_STORAGE_PATH="${MOONCAKE_SSD_DIR}"

mooncake_client \
  --master_server_address="${MOONCAKE_MASTER_IP}:50051" \
  --metadata_server=P2PHANDSHAKE \
  --host="${MOONCAKE_CLIENT_IP}:50053" \
  --port=50052 \
  --protocol=tcp \
  --global_segment_size=400GB \
  --local_buffer_size=512MB \
  --enable_offload=true \
  --logtostderr=true
```

Create `mooncake_config.json` in the directory from which vLLM will start:

```bash
export MOONCAKE_MASTER_IP="<mooncake-master-address>"

cat > mooncake_config.json <<EOF
{
  "mode": "standalone-store",
  "metadata_server": "P2PHANDSHAKE",
  "master_server_address": "${MOONCAKE_MASTER_IP}:50051",
  "global_segment_size": 0,
  "local_buffer_size": "5GB",
  "protocol": "tcp",
  "device_name": "",
  "enable_offload": true
}
EOF
```

`MOONCAKE_SSD_DIR` is the local SSD/NVMe directory used by the Mooncake client
for KV blocks evicted from its host-DRAM segment. It must be an existing,
absolute, writable path with enough capacity. `MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES`
is the SSD staging buffer size, not the directory capacity. The
`mooncake_config.json` file does not select this directory; it only configures
vLLM's connection to the standalone store.

The vLLM command below uses `MooncakeStoreConnector` with `kv_both`, so the
same server can write and read prefix KV blocks from the standalone store.

## Launching the server

### DSpark Adaptive-5

```bash
export MOONCAKE_CLIENT_IP="<mooncake-store-client-address>"
export VLLM_IP="<vllm-node-address>"
export MOONCAKE_CONFIG_PATH="${PWD}/mooncake_config.json"
export MOONCAKE_PREFERRED_SEGMENT="${MOONCAKE_CLIENT_IP}:50053"
export VLLM_HOST_IP="${VLLM_IP}"

vllm serve /models/DeepSeek-V4.1-Flash-1017 \
  --trust-remote-code \
  --tokenizer-mode deepseek_v41 \
  --reasoning-parser deepseek_v41 \
  --tool-call-parser deepseek_v41 \
  --enable-auto-tool-choice \
  --limit-mm-per-prompt '{"image":1}' \
  --tensor-parallel-size 8 \
  --enable-expert-parallel \
  --served-model-name DeepSeek-V4.1-Flash \
  --max-model-len 135168 \
  --max-num-seqs 16 \
  --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.935 \
  --kv-cache-dtype fp8 \
  --enable-prefix-caching \
  --enable-chunked-prefill \
  --attention-backend FLASHMLA \
  --compilation-config '{"mode":"NONE","cudagraph_mode":"FULL_DECODE_ONLY","max_cudagraph_capture_size":96,"cudagraph_capture_sizes":[4,6,12,24,48,96],"cudagraph_copy_inputs":false}' \
  --async-scheduling \
  --port 8000 \
  --kv-transfer-config '{"kv_connector":"MooncakeStoreConnector","kv_role":"kv_both","kv_connector_extra_config":{"cache_prefix":"dsv41-1017-mxfp4-tp8"}}' \
  --speculative-config '{"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"greedy","enable_adaptive_verification":true}'
```

### DSpark Fixed-4

```bash
export MOONCAKE_CLIENT_IP="<mooncake-store-client-address>"
export VLLM_IP="<vllm-node-address>"
export MOONCAKE_CONFIG_PATH="${PWD}/mooncake_config.json"
export MOONCAKE_PREFERRED_SEGMENT="${MOONCAKE_CLIENT_IP}:50053"
export VLLM_HOST_IP="${VLLM_IP}"

vllm serve /models/DeepSeek-V4.1-Flash-1017 \
  --trust-remote-code \
  --tokenizer-mode deepseek_v41 \
  --reasoning-parser deepseek_v41 \
  --tool-call-parser deepseek_v41 \
  --enable-auto-tool-choice \
  --limit-mm-per-prompt '{"image":1}' \
  --tensor-parallel-size 8 \
  --enable-expert-parallel \
  --served-model-name DeepSeek-V4.1-Flash \
  --max-model-len 135168 \
  --max-num-seqs 16 \
  --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.935 \
  --kv-cache-dtype fp8 \
  --enable-prefix-caching \
  --enable-chunked-prefill \
  --attention-backend FLASHMLA \
  --compilation-config '{"mode":"NONE","cudagraph_mode":"FULL_DECODE_ONLY","max_cudagraph_capture_size":80,"cudagraph_capture_sizes":[4,5,10,20,40,80],"cudagraph_copy_inputs":false}' \
  --async-scheduling \
  --port 8000 \
  --kv-transfer-config '{"kv_connector":"MooncakeStoreConnector","kv_role":"kv_both","kv_connector_extra_config":{"cache_prefix":"dsv41-1017-mxfp4-tp8"}}' \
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
| `--max-num-seqs` | `16` | `8` | Schedule up to eight sequences per iteration. |
| `--gpu-memory-utilization` | `0.935` | `0.90` | The MXFP4 run reported 24.72 GiB available for the FP8 KV cache (11,773,563 tokens). Keep `--max-num-batched-tokens 8192`. |
| `--compilation-config` | `max_cudagraph_capture_size: 80`, `cudagraph_capture_sizes: [4,5,10,20,40,80]` | `'{"mode":"NONE","cudagraph_mode":"FULL_DECODE_ONLY","max_cudagraph_capture_size":20,"cudagraph_capture_sizes":[4,5,10,15,20],"cudagraph_copy_inputs":false}'` | Fixed-4 uses up to 5 tokens per sequence. Decode steps above 20 tokens run eagerly. |

### Verify eight concurrent requests

Send eight chat requests together, each asking for 48 consecutive integers
with a different starting value from 100 to 107. On eight S5000 GPUs with
the 1M overrides and Mooncake offload enabled, all eight returned HTTP 200,
the correct sequence and `finish_reason: "stop"` (26 prompt tokens and 96
completion tokens each). This checks eight active sequences, not eight
1M-token prompts.

Check `/metrics` during generation to distinguish running requests from
queued ones:

```bash
curl -fsS http://127.0.0.1:8000/metrics | grep -E '^vllm:num_requests_(running|waiting)\{'
```

The MXFP4 Fixed-4 startup log and peak sample showed:

```text
Available KV cache memory: 24.72 GiB
MUSA KV cache size: 11,773,563 tokens, Maximum concurrency for 1,048,576 tokens per request: 11.23x
INFO:     Application startup complete.
vllm:num_requests_running{engine="0",model_name="DeepSeek-V4.1-Flash"} 8.0
vllm:num_requests_waiting{engine="0",model_name="DeepSeek-V4.1-Flash"} 0.0
```

## Verify the endpoint

```bash
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"DeepSeek-V4.1-Flash","messages":[{"role":"user","content":"What is 2+3? Reply with only the digit."}],"temperature":0,"max_tokens":16,"chat_template_kwargs":{"thinking":false}}'
```

Expect `5`. This short request checks the endpoint, not prefix reuse. To
[verify Mooncake reuse](deepseek-v4.1-flash-1017-w4afp8.md#verify-mooncake-reuse),
replay a long prompt with the MXFP4 server and its own `cache_prefix`.

On the same eight-sequence server, a 5,137-token prompt ending in the
question above returned `5`. The following counter confirms successful
store writes, not reads from SSD:

```text
vllm:mooncake_store_operation_total{engine="0",model_name="DeepSeek-V4.1-Flash",operation="save_put",status="ok"} 9.0
```

## Verify image input

Use a solid red PNG as `red.png` and check `choices[0].message.content`:

```bash
image=$(base64 -w 0 red.png) &&
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' --data-binary @- <<EOF
{
  "model": "DeepSeek-V4.1-Flash",
  "messages": [{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": "data:image/png;base64,${image}"}},
    {"type": "text", "text": "Name the color in this image. One English word."}
  ]}],
  "temperature": 0, "max_tokens": 96, "chat_template_kwargs": {"thinking": false}
}
EOF
```

On eight S5000 GPUs, MXFP4 Fixed-4 with the 1M overrides, `--max-num-seqs 8`
and Mooncake offload enabled returned HTTP 200 and `Red` for a 336 × 336 red PNG.

Return to the [cookbook index](../README.md).
