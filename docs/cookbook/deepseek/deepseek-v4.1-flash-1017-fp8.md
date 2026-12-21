# DeepSeek-V4.1-Flash-1017-FP8

## Overview

DeepSeek-V4.1-Flash-1017-FP8 is served as a single-node TP8 deployment on
eight S5000 GPUs with FlashMLA. This recipe covers two DSpark profiles for the
same deployment shape:

- **Adaptive-5**: five draft tokens with adaptive verification enabled.
- **Fixed-4**: four draft tokens with adaptive verification disabled.

> [!TIP]
> Use Adaptive-5 when adaptive verification is desired. Keep Fixed-4 as the
> four-token comparison profile.

## Model source

The MUSA-converted FP8 checkpoint is available from
[ModelScope](https://modelscope.cn/models/MooreThreads/DeepSeek-V4.1-Flash-1017-FP8-mt).

## At a glance

| Setting | Value |
|---|---|
| Hardware | 8x S5000 |
| Deployment shape | Single node |
| Precision | FP8 |
| Architecture | MoE |
| Tensor parallelism | TP8 |
| Attention backend | FlashMLA |
| KV cache | FP8 |
| Speculative decoding | DSpark Adaptive-5 or Fixed-4 |
| Maximum context | 135,168 tokens |
| Maximum batched tokens | 8,192 |
| Maximum sequences | 16 |
| GPU memory utilization | 0.935 |
| Prefix caching | On (Mooncake Store, unverified with FP8) |
| Image input | One image per prompt for evaluation; unverified with this profile |
| CUDA graphs | `FULL_DECODE_ONLY` |
| Model runner | V2 |

## Prerequisites

- Eight S5000 GPUs available to one TP8 server.
- The FP8 checkpoint mounted at `/models/DeepSeek-V4.1-Flash-1017-FP8`, or an
  equivalent path substituted in both commands.
- FlashMLA and `vllm-musa` installed in the environment.
- `mooncake-transfer-engine-musa==0.3.14` installed in the environment.
- An existing, absolute, writable SSD/NVMe directory with enough capacity for
  the Mooncake offload tier.

## Single-node Mooncake store

The Mooncake profile has not been verified with this FP8 checkpoint. For
local prefix caching only, skip this section and omit the environment exports
and `--kv-transfer-config` from the launch command.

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

vllm serve /models/DeepSeek-V4.1-Flash-1017-FP8 \
  --trust-remote-code \
  --tokenizer-mode deepseek_v41 \
  --reasoning-parser deepseek_v41 \
  --tool-call-parser deepseek_v41 \
  --enable-auto-tool-choice \
  --limit-mm-per-prompt '{"image":1}' \
  --tensor-parallel-size 8 \
  --hf-overrides '{"expert_dtype":"fp8"}' \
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
  --kv-transfer-config '{"kv_connector":"MooncakeStoreConnector","kv_role":"kv_both","kv_connector_extra_config":{"cache_prefix":"dsv41-1017-fp8-tp8"}}' \
  --speculative-config '{"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"greedy","enable_adaptive_verification":true}'
```

### DSpark Fixed-4

```bash
export MOONCAKE_CLIENT_IP="<mooncake-store-client-address>"
export VLLM_IP="<vllm-node-address>"
export MOONCAKE_CONFIG_PATH="${PWD}/mooncake_config.json"
export MOONCAKE_PREFERRED_SEGMENT="${MOONCAKE_CLIENT_IP}:50053"
export VLLM_HOST_IP="${VLLM_IP}"

vllm serve /models/DeepSeek-V4.1-Flash-1017-FP8 \
  --trust-remote-code \
  --tokenizer-mode deepseek_v41 \
  --reasoning-parser deepseek_v41 \
  --tool-call-parser deepseek_v41 \
  --enable-auto-tool-choice \
  --limit-mm-per-prompt '{"image":1}' \
  --tensor-parallel-size 8 \
  --hf-overrides '{"expert_dtype":"fp8"}' \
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
  --kv-transfer-config '{"kv_connector":"MooncakeStoreConnector","kv_role":"kv_both","kv_connector_extra_config":{"cache_prefix":"dsv41-1017-fp8-tp8"}}' \
  --speculative-config '{"method":"dspark","num_speculative_tokens":4,"draft_sample_method":"greedy","enable_adaptive_verification":false}'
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
| `--max-num-seqs` | `16` | `1` | Single-sequence 1M budget (clamps the sparse-prefill workspace to 1 slice) |
| `--max-num-batched-tokens` | `8192` | `4096` | Bounded chunked-prefill batch size within 80 GiB |
| `--gpu-memory-utilization` | `0.935` | Replace with `--kv-cache-memory-bytes 2415919104` | Explicitly reserves 2.25 GiB FP8 KV cache (~1.19M tokens) while leaving >2 GiB runtime activation headroom |
| `--compilation-config` | `max_cudagraph_capture_size: 80`, `cudagraph_capture_sizes: [4,5,10,20,40,80]` | `'{"mode":"NONE","cudagraph_mode":"FULL_DECODE_ONLY","max_cudagraph_capture_size":5,"cudagraph_capture_sizes":[4,5],"cudagraph_copy_inputs":false}'` | Captures only the single-request Fixed-4 decode graphs (`[4, 5]` tokens) |

## Verify the endpoint

```bash
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"DeepSeek-V4.1-Flash","messages":[{"role":"user","content":"What is 2+3? Reply with only the digit."}],"temperature":0,"max_tokens":16,"chat_template_kwargs":{"thinking":false}}'
```

Expect `5`. This short request checks the endpoint, not prefix reuse. To
[verify Mooncake reuse](deepseek-v4.1-flash-1017-w4afp8.md#verify-mooncake-reuse),
replay a long prompt with the FP8 server and its own `cache_prefix`.

For multimodal evaluation, run the [single-image check](deepseek-v4.1-flash-1017-mxfp4.md#verify-image-input)
against the FP8 server. Check the answer, not just the HTTP status.

Return to the [cookbook index](../README.md).
