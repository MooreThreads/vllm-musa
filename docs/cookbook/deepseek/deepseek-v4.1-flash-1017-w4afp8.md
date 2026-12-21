# DeepSeek-V4.1-Flash-1017-W4AFP8

## Overview

DeepSeek-V4.1-Flash-1017-W4AFP8 is served as a single-node TP8 deployment on
eight S5000 GPUs with expert parallelism. This recipe covers two DSpark
profiles for the same deployment shape:

- **Adaptive-5**: five draft tokens with adaptive verification enabled.
- **Fixed-4**: four draft tokens with adaptive verification disabled.

> [!TIP]
> Use Adaptive-5 when adaptive verification is desired. Keep Fixed-4 as the
> four-token comparison profile.

## Model source

The MUSA-converted W4AFP8 checkpoint is available from
[ModelScope](https://modelscope.cn/models/MooreThreads/DeepSeek-V4.1-Flash-1017-W4AFP8-mt).

## At a glance

| Setting | Value |
|---|---|
| Hardware | 8x S5000 |
| Deployment shape | Single node |
| Precision | W4AFP8 |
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
| CUDA graphs | `FULL_DECODE_ONLY` |
| Model runner | V2 |

## Prerequisites

- Eight S5000 GPUs available to one TP8 server.
- The W4AFP8 checkpoint mounted at
  `/models/DeepSeek-V4.1-Flash-1017-W4AFP8-mt`, or an equivalent path
  substituted in both commands.
- FlashMLA and `vllm-musa` installed in the environment.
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

vllm serve /models/DeepSeek-V4.1-Flash-1017-W4AFP8-mt \
  --trust-remote-code \
  --tokenizer-mode deepseek_v41 \
  --reasoning-parser deepseek_v41 \
  --tool-call-parser deepseek_v41 \
  --enable-auto-tool-choice \
  --limit-mm-per-prompt '{"image":0}' \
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
  --kv-transfer-config '{"kv_connector":"MooncakeStoreConnector","kv_role":"kv_both","kv_connector_extra_config":{"cache_prefix":"dsv41-1017-w4afp8-tp8"}}' \
  --speculative-config '{"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"greedy","enable_adaptive_verification":true}'
```

### DSpark Fixed-4

```bash
export MOONCAKE_CLIENT_IP="<mooncake-store-client-address>"
export VLLM_IP="<vllm-node-address>"
export MOONCAKE_CONFIG_PATH="${PWD}/mooncake_config.json"
export MOONCAKE_PREFERRED_SEGMENT="${MOONCAKE_CLIENT_IP}:50053"
export VLLM_HOST_IP="${VLLM_IP}"

vllm serve /models/DeepSeek-V4.1-Flash-1017-W4AFP8-mt \
  --trust-remote-code \
  --tokenizer-mode deepseek_v41 \
  --reasoning-parser deepseek_v41 \
  --tool-call-parser deepseek_v41 \
  --enable-auto-tool-choice \
  --limit-mm-per-prompt '{"image":0}' \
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
  --kv-transfer-config '{"kv_connector":"MooncakeStoreConnector","kv_role":"kv_both","kv_connector_extra_config":{"cache_prefix":"dsv41-1017-w4afp8-tp8"}}' \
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
| `--max-num-seqs` | `16` | `8` | Schedule up to eight sequences per iteration. |
| `--gpu-memory-utilization` | `0.935` | `0.90` | The W4AFP8 run reported 25.62 GiB available for the FP8 KV cache (~12.2M tokens). Keep `--max-num-batched-tokens 8192` for 1M sparse prefill. |
| `--compilation-config` | `max_cudagraph_capture_size: 80`, `cudagraph_capture_sizes: [4,5,10,20,40,80]` | `'{"mode":"NONE","cudagraph_mode":"FULL_DECODE_ONLY","max_cudagraph_capture_size":20,"cudagraph_capture_sizes":[4,5,10,15,20],"cudagraph_copy_inputs":false}'` | Fixed-4 uses up to 5 tokens per sequence. Decode steps above 20 tokens run eagerly. |

With these 1M settings on eight S5000 GPUs, eight concurrent short chat
requests each returned `5`. The test used 12 prompt tokens per request, not
eight 1M-token prompts.

## Verify the endpoint

```bash
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"DeepSeek-V4.1-Flash","messages":[{"role":"user","content":"What is 2+3? Reply with only the digit."}],"temperature":0,"max_tokens":16,"chat_template_kwargs":{"thinking":false}}'
```

Expect `5`. This short request checks the endpoint, not prefix reuse.

## Verify Mooncake reuse

Send a long prompt and wait for a successful `save_put` in
`vllm:mooncake_store_operation_total` on the server's `/metrics` endpoint.

```bash
curl -fsS http://127.0.0.1:8000/metrics | grep '^vllm:mooncake_store_operation_total{' | grep 'operation="save_put"' | grep 'status="ok"'
```

Restart only vLLM, keeping the same checkpoint, `cache_prefix` and hash
settings. Leave the master and client running. Replay the identical request
and check the counters on the restarted server:

```bash
curl -fsS http://127.0.0.1:8000/metrics | grep -E '^vllm:(external_)?prefix_cache_(hits|queries)_total\{'
```

Look for an increase in `vllm:external_prefix_cache_hits_total`, not just
local hits. In the W4AFP8 Fixed-4 run, replaying a 19,827-token prompt ending
in `What is 2+3? Reply with only the digit.` returned `5`. Mooncake supplied
19,584 tokens (98.8%) and the local prefix cache supplied none.

The server logged these writes before the restart:

```text
save_put_count=16, save_put_avg_ms=10.153, save_put_p90_ms=14.953, save_put_total_keys=91, save_put_total_bytes=20966400, save_put_failed_keys=0, save_put_error_count=0
```

Startup and `/metrics` excerpts from the restarted server:

```text
MUSA KV cache size: 12,200,719 tokens, Maximum concurrency for 1,048,576 tokens per request: 11.64x
INFO:     Application startup complete.
INFO:     127.0.0.1:43636 - "POST /v1/chat/completions HTTP/1.1" 200 OK
vllm:mooncake_store_operation_total{engine="0",model_name="DeepSeek-V4.1-Flash",operation="load_get",status="ok"} 8.0
vllm:external_prefix_cache_queries_total{engine="0",model_name="DeepSeek-V4.1-Flash"} 19827.0
vllm:external_prefix_cache_hits_total{engine="0",model_name="DeepSeek-V4.1-Flash"} 19584.0
vllm:prefix_cache_hits_total{engine="0",model_name="DeepSeek-V4.1-Flash"} 0.0
```

Return to the [cookbook index](../README.md).
