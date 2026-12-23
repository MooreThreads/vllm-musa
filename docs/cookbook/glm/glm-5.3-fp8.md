# GLM-5.3 FP8

## Overview

This recipe uses sparse FlashMLA with FP8 KV and DeepSelect on S5000. Start
with **mixed serving** on two nodes. For independent prefill and decode
capacity, use **2P2D** on four nodes with direct Mooncake KV transfer.

## At a glance

| Setting | Mixed serving | 2P2D prefill | 2P2D decode |
|---|---|---|---|
| Hardware | 2 × 8 S5000 | 2 × 8 S5000 | 2 × 8 S5000 |
| Parallelism | TP8 / PP2 / EP8 | TP8 / PP2 / EP8 | TP2 / DP8 / EP16 |
| Speculative decoding | MTP5 or DFlash2 (7) | MTP5 | MTP5 |
| Configured tokens per request | 133,120 | 263,168 | 133,120 |
| Batched tokens | 4,096 | 16,384 | 256 per DP rank |
| Maximum sequences | 16 | 128 | 9 per DP rank |
| CUDA graphs | `FULL_DECODE_ONLY` | Eager | `FULL_DECODE_ONLY` |

## Prerequisites

Mount the [GLM-5.3 checkpoint](https://modelscope.cn/models/ZhipuAI/GLM-5.3)
at the same path on every node. Use Bash in the vLLM-MUSA image. Replace
the example IPs and interface with addresses reachable across the cluster.

Use rank 0 on the mixed head, P0 or D0, and rank 1 on the mixed worker,
P1 or D1. Set `VLLM_HOST_IP` to the local address on each node.

```bash
MODEL_PATH=/models/zai-org/GLM-5.3
HEAD_IP=192.0.2.10  # Mixed head or P0
NODE_RANK=0
export VLLM_HOST_IP=192.0.2.10
export GLOO_SOCKET_IFNAME=bond0 MCCL_SOCKET_IFNAME=bond0 NCCL_SOCKET_IFNAME=bond0
```

## Mixed serving

Run the same profile on both nodes. Rank 0 serves the API and rank 1 runs
headless. PP2 splits the 78 target layers evenly across the two nodes.
The examples allow 128K input plus 2K output per request. The startup log
reports the KV cache capacity shared by all concurrent requests.

### MTP5 (default)

```bash
api=(--host "$HEAD_IP" --port 8000)
if (( NODE_RANK == 1 )); then
  api=(--headless)
fi

vllm serve "$MODEL_PATH" \
  --served-model-name glm53 --trust-remote-code \
  --tensor-parallel-size 8 --pipeline-parallel-size 2 \
  --enable-expert-parallel --enable-ep-weight-filter \
  --nnodes 2 --node-rank "$NODE_RANK" \
  --master-addr "$HEAD_IP" --master-port 29866 \
  --kv-cache-dtype fp8 --sparse-indexer-topk-backend deep_select \
  --max-model-len 133120 --max-num-seqs 16 --max-num-batched-tokens 4096 \
  --gpu-memory-utilization 0.90 \
  --compilation-config '{"mode":"NONE","cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --cudagraph-capture-sizes {1..64} \
  --speculative-config '{"method":"mtp","num_speculative_tokens":5}' \
  "${api[@]}"
```

For longer MTP5 requests, a two-node run with `--max-model-len 263232`
and `--gpu-memory-utilization 0.92` completed 256K input plus 1K output
at concurrency one with a warm prefix.

### DFlash2 (7 draft tokens)

Mount the matching DFlash2 checkpoint on both nodes. With Model Runner V2,
the draft uses FlashAttention with BF16 KV. Set its KV dtype to `auto`
to avoid inheriting the target's FP8 MLA format. Disable the MUSA DFlash
graph override to keep the decode-only capture profile.

```bash
api=(--host "$HEAD_IP" --port 8000)
if (( NODE_RANK == 1 )); then
  api=(--headless)
fi

VLLM_MUSA_DFLASH_FULL_WRAP=0 vllm serve "$MODEL_PATH" \
  --served-model-name glm53 --trust-remote-code \
  --tensor-parallel-size 8 --pipeline-parallel-size 2 \
  --enable-expert-parallel --enable-ep-weight-filter \
  --nnodes 2 --node-rank "$NODE_RANK" \
  --master-addr "$HEAD_IP" --master-port 29866 \
  --kv-cache-dtype fp8 --sparse-indexer-topk-backend deep_select \
  --max-model-len 133120 --max-num-seqs 16 --max-num-batched-tokens 4096 \
  --gpu-memory-utilization 0.90 \
  --compilation-config '{"mode":"NONE","cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --cudagraph-capture-sizes {1..64} \
  --speculative-config '{"method":"dflash","model":"/models/GLM-5.3-DFlash2","num_speculative_tokens":7,"kv_cache_dtype":"auto","attention_backend":"FLASH_ATTN"}' \
  "${api[@]}"
```

## 2P2D with Mooncake

Use two prefill nodes (P0, P1) and two decode nodes (D0, D1). Install
`mooncake-transfer-engine-musa` and enable RDMA with unlimited locked memory
on all four nodes. Decode pulls KV directly from prefill. Start both pairs
before starting the proxy on D0.

### 1. Prefill

Set `HEAD_IP` to P0 on both prefill nodes. Run the following on P0 and P1.

```bash
export VLLM_MOONCAKE_BOOTSTRAP_PORT=18998
api=(--host "$HEAD_IP" --port 18152)
if (( NODE_RANK == 1 )); then
  api=(--headless)
fi

vllm serve "$MODEL_PATH" \
  --served-model-name glm53 --trust-remote-code \
  --tensor-parallel-size 8 --pipeline-parallel-size 2 --enable-expert-parallel \
  --nnodes 2 --node-rank "$NODE_RANK" \
  --master-addr "$HEAD_IP" --master-port 29952 \
  --kv-cache-dtype fp8 --sparse-indexer-topk-backend deep_select \
  --max-model-len 263168 --max-num-seqs 128 --max-num-batched-tokens 16384 \
  --gpu-memory-utilization 0.90 --enforce-eager \
  --speculative-config '{"method":"mtp","num_speculative_tokens":5}' \
  --kv-transfer-config '{"kv_connector":"MooncakeConnector","kv_role":"kv_producer"}' \
  "${api[@]}"
```

### 2. Decode

Choose the same profile on D0 and D1. The decode limit covers the tokenized
prompt **plus** generated tokens and sets the end-to-end context limit.

| Priority | Parallelism | Model length | Batched tokens per rank | D0 / D1 start rank |
|---|---|---:|---:|---|
| Long context | TP2 / DP8 / EP16 | 133,120 | 256 | 0 / 4 |
| Aggregate output throughput | TP1 / DP16 / EP16 | 33,792 | 64 | 0 / 8 |

With TP2, each replica splits the weights across two GPUs, leaving more
memory for long contexts. The configured budget fits a 128K prompt plus
2K output tokens. TP1 doubles the replica count for higher aggregate
output throughput on shorter requests, with a budget of 32K input plus
1K output. With TP2, DeepEP low latency splits the 256-token budget across
two ranks, reserving 128 rows per sender. TP1 uses a smaller batch budget
to limit communication buffer memory.

Set `D0` to the first decode node's IP. Select `TP=2` for long context or
`TP=1` for higher concurrency. On multi-NIC hosts, set `MCCL_IB_HCA` and
`NCCL_IB_HCA` to the local RoCE device list in GPU order.

```bash
D0=192.0.2.20
TP=2
if (( TP == 2 )); then
  max_len=133120
  max_seqs=9
  batch_tokens=256
else
  max_len=33792
  max_seqs=8
  batch_tokens=64
fi
local_dp=$((8 / TP))

vllm serve "$MODEL_PATH" \
  --served-model-name glm53 --trust-remote-code \
  --tensor-parallel-size "$TP" --enable-expert-parallel \
  --data-parallel-size "$((2 * local_dp))" --data-parallel-size-local "$local_dp" \
  --data-parallel-start-rank "$((NODE_RANK * local_dp))" \
  --data-parallel-address "$D0" --data-parallel-rpc-port 14357 \
  --api-server-count 1 --host "$VLLM_HOST_IP" --port 18157 \
  --all2all-backend deepep_low_latency \
  --kv-cache-dtype fp8 --sparse-indexer-topk-backend deep_select \
  --max-model-len "$max_len" --max-num-seqs "$max_seqs" \
  --max-num-batched-tokens "$batch_tokens" \
  --gpu-memory-utilization 0.95 \
  --attention-config '{"sparse_mla_prefill_workspace_factor":2}' \
  --compilation-config '{"mode":"NONE","cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --cudagraph-capture-sizes {1..64} \
  --speculative-config '{"method":"mtp","num_speculative_tokens":5}' \
  --kv-transfer-config '{"kv_connector":"MooncakeConnector","kv_role":"kv_consumer"}'
```

### 3. Proxy

In a separate shell on D0, set the three addresses to match P0, D0 and D1.
The bootstrap port must match `VLLM_MOONCAKE_BOOTSTRAP_PORT` on prefill.

```bash
HEAD_IP=192.0.2.10
D0=192.0.2.20
D1=192.0.2.21
python3 /vllm-workspace/examples/disaggregated/mooncake_connector/mooncake_connector_proxy.py \
  --host "$D0" --port 18180 \
  --prefill "http://$HEAD_IP:18152" 18998 \
  --decode "http://$D0:18157" --decode "http://$D1:18157"
```

## Verify the endpoint

For mixed serving, send requests to rank 0. For 2P2D, wait for
`All prefiller instances are ready` and send requests to the proxy.

```bash
BASE_URL=http://192.0.2.10:8000  # For 2P2D use http://192.0.2.20:18180
curl -sS "$BASE_URL/v1/completions" \
  -H 'Content-Type: application/json' \
  -d '{"model":"glm53","prompt":"Question: What is 7 + 7?\nAnswer:","temperature":0,"max_tokens":32}'
```

Check that the response contains the answer `14`.

## Chat templates

For GLM-5.3 checkpoints that ignore `enable_thinking=false`, copy the
checkpoint's chat template and replace its final generation prompt with
the [upstream workaround](https://github.com/vllm-project/vllm/issues/54744#issuecomment-5506461377).

```jinja
{%- if add_generation_prompt -%}
    <|assistant|>{{- '<think></think>' if (enable_thinking is defined and not enable_thinking) else '<think>' -}}
{%- endif -%}
```

Pass `--chat-template /tmp/glm53-template.nothink.jinja` with the modified
file on every serving node. Send `"chat_template_kwargs":{"enable_thinking":false}`
to `/v1/chat/completions`.

## GLM-5.2 FP8

For GLM-5.2 use the same two-node environment. Its native template
supports `enable_thinking=false`.

```bash
api=(--host "$HEAD_IP" --port 8000)
if (( NODE_RANK == 1 )); then
  api=(--headless)
fi

vllm serve /models/zai-org/GLM-5.2-FP8 \
  --served-model-name glm52 --trust-remote-code \
  --tensor-parallel-size 8 --pipeline-parallel-size 2 --enable-expert-parallel \
  --nnodes 2 --node-rank "$NODE_RANK" --master-addr "$HEAD_IP" --master-port 29560 \
  --max-model-len 16384 --tool-call-parser glm47 --enable-auto-tool-choice \
  --reasoning-parser glm45 \
  --compilation-config '{"mode":"NONE","cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8]}' \
  "${api[@]}"
```

Return to the [cookbook index](../README.md).
