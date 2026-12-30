# GLM-5.3 FP8

## Overview

GLM-5.3 FP8 is served across two eight-GPU nodes with tensor parallelism,
pipeline parallelism, and expert parallelism. The recommended profile keeps
asynchronous scheduling enabled and captures decode-only CUDA graphs.

GLM-5.2 FP8 uses the same serving topology and compilation profile. The
checkpoint path, served model name, and no-thinking template handling are
different; see the GLM-5.2 section below.

## At a glance

| Setting | Value |
|---|---|
| Hardware | 2 nodes, 8x S5000 per node |
| Precision | FP8 |
| Tensor parallelism | TP8 |
| Pipeline parallelism | PP2 |
| Expert parallelism | Enabled |
| KV cache dtype | Auto |
| Maximum context | 16,384 tokens |
| Compilation mode | `NONE` |
| CUDAGraph mode | `FULL_DECODE_ONLY` |
| Capture sizes | 1, 2, 4, 8 |

## ShardQ for long FP8 KV prefill

On compatible GLM-5 DSA layers, ShardQ assigns prefill query rows to TP ranks.
The indexer normally scores only its local rows; attention exchanges Q and
output within the TP group. When a sharing group crosses a pipeline boundary,
the sending stage gathers each owner's Top-K rows into original token order.
Replicated rows, including decode, use TP rank zero's ordering. The ordinary
PP sender partitions this identical table across TP ranks. For a ShardQ step,
the exporter pads the row count to a TP multiple so each rank sends whole
rows and the group transfers one padded table in total. The receiver drops
the trailing padding when it copies the step's input rows, then reads
its own prefill rows by token ID; decode rows remain head-sharded.

The launch examples below use `auto` KV and do not demonstrate ShardQ. To test
ShardQ, pass `--kv-cache-dtype fp8` on both stages. Eligible prefill steps use
ShardQ by default; no enable flag is needed. To compare with ShardQ off, keep
FP8 KV and the other settings unchanged and add
`--attention-config '{"sparse_mla_shard_q": false}'` to both stage commands.
If a command already has `--attention-config`, merge the key into its existing
JSON object. DeepSelect and prefill schedule reuse keep their own settings.

To compare only ShardQ output layout, keep ShardQ enabled and pass
`--attention-config '{"sparse_mla_head_major_output": false}'` on both stages.

Eligible ShardQ prefills split the Q/KV A projection across TP ranks by
default. To disable only this split, pass
`--attention-config '{"sparse_mla_qkv_a_row_split": false}'` on both stages.
With compilation mode `NONE`, only pure ShardQ prefill
steps with 4096–16384 rows divisible by the TP size qualify. This includes
target-model prefill with MTP and `FULL_DECODE_ONLY`.

The tested layout is TP8 with FP8 KV. ShardQ requires TP greater than one,
PCP1/DCP1, and the FP8 mixed-batch kernel (fewer than 32 query heads per TP
rank). Full mixed-batch capture is excluded. Enabling DBO does not disable
ShardQ, but this combination has not been validated on MUSA. Speculative decoding
does not disqualify the target model; MTP draft layers do not use ShardQ.
HiSparse uses a separate prefill path that is not yet adapted.
Steps below the minimum (1024 prefill rows by default) or without a context
longer than `index_topk` do not use ShardQ.

Contiguous FP8 indexer scoring can run without ShardQ. Adaptive tiling
requires a ShardQ plan and at least one eligible request on the local rank.
Both default on for eligible GLM prefill steps.
To compare against paged scoring, add
`--attention-config '{"sparse_indexer_contiguous_prefill": false}'`.
To disable only adaptive tiling, use
`--attention-config '{"sparse_indexer_adaptive_prefill_tiling": false}'`.
Keep the same top-k backend and MATE settings in both runs.

## Prerequisites

- The checkpoint mounted at `/models/zai-org/GLM-5.3` on both nodes.
- A locally created no-thinking template uploaded as
  `/tmp/glm53-template.nothink.jinja` on both nodes. GLM-5.2 uses its
  checkpoint-provided template and does not use this override.
- The same network interface and checkpoint contents on both nodes.

## GLM-5.3 no-thinking chat template

The GLM-5.3 no-thinking template is derived from the workaround documented in
the vLLM issue comment
[`vllm-project/vllm#54744`](https://github.com/vllm-project/vllm/issues/54744#issuecomment-5506461377).
Create a local file named `glm53-template.nothink.jinja` before starting the
servers. Start from the model's original GLM-5.3 chat template and apply the
exact reasoning blocks shown below; this cookbook does not depend on an
internal workspace or ticket path. Upload the file to both nodes, for example:

```bash
scp glm53-template.nothink.jinja <head-node>:/tmp/glm53-template.nothink.jinja
scp glm53-template.nothink.jinja <worker-node>:/tmp/glm53-template.nothink.jinja
```

The resulting `/tmp/glm53-template.nothink.jinja` is then passed with
`--chat-template` in both launch commands.

The behaviorally relevant parts are kept below so the `enable_thinking=false`
behavior is auditable:

```jinja
[gMASK]<sop>
{%- set effective_reasoning_effort = reasoning_effort if reasoning_effort is defined and reasoning_effort in ['low', 'high'] else 'max' -%}
{%- if effective_reasoning_effort is not none -%}<|system|>Reasoning Effort: {{ effective_reasoning_effort | capitalize }}{%- endif -%}
{%- set clear_thinking = clear_thinking if clear_thinking is defined else false -%}
```

For prior assistant messages, the template separates visible text from
reasoning and emits an explicit empty thinking block when it must be hidden:

```jinja
{%- set content = visible_text(m.content) %}
{%- if m.reasoning_content is string %}
    {%- set reasoning_content = m.reasoning_content %}
{%- elif '</think>' in content %}
    {%- set reasoning_content = content.split('</think>')[0].split('<think>')[-1] %}
    {%- set content = content.split('</think>')[-1] %}
{%- endif %}
{%- if (not clear_thinking or loop.index0 > ns.last_user_index) and reasoning_content is defined -%}
{{ '<think>' + reasoning_content +  '</think>'}}
{%- else -%}
{{ '<think></think>' }}
{%- endif -%}
{%- if content.strip() -%}
{{ content.strip() }}
{%- endif -%}
```

For a new assistant turn, `enable_thinking=false` selects the same explicit
empty block instead of opening a reasoning block:

```jinja
{%- if add_generation_prompt -%}
    <|assistant|>{{- '<think></think>' if (enable_thinking is defined and not enable_thinking) else '<think>' -}}
{%- endif -%}
```

Use the template together with `enable_thinking=false` in GLM-5.3 requests.
This workaround is not required for GLM-5.2: its checkpoint template honors
`enable_thinking=false` directly.

## Environment

Run on both nodes:

```bash
export IFACE_NAME=bond0
export HEAD_HOST=<head-node-address>
export MASTER_PORT=29560
export GLOO_SOCKET_IFNAME="$IFACE_NAME"
export NCCL_SOCKET_IFNAME="$IFACE_NAME"
export MCCL_SOCKET_IFNAME="$IFACE_NAME"
export TORCH_MUSA_ARCH_LIST=31
```

The validated profile leaves `VLLM_MUSA_SPARSE_MLA_TILELANG`,
`VLLM_MUSA_SPARSE_INDEXER_GRAPH_EXACT_DECODE`, `MCCL_LAZY_INIT`, and
`VLLM_MOE_USE_DEEP_GEMM` unset. The exact-decode variable selects an optional
indexer provider; it is not a capture-state signal and is not required by this
profile.

## Validation

| Item | Value |
|---|---|
| Checkpoint | [`ZhipuAI/GLM-5.3`](https://modelscope.cn/models/ZhipuAI/GLM-5.3) (ModelScope) @ 4ed051d0bc96b7224b0de11888cf11ba9b035b7b |
| Hardware | 16x S5000 |
| Served request | 2K/1K, 3K/1K, 3.5K/1K, 4K/1K, 4K/1.5K, 500 prompts each |

## Recommended graph profile

Run on the head node:

```bash
vllm serve /models/zai-org/GLM-5.3 \
  --enable-expert-parallel \
  --tensor-parallel-size 8 \
  --pipeline-parallel-size 2 \
  --nnodes 2 \
  --node-rank 0 \
  --master-addr "$HEAD_HOST" \
  --master-port "$MASTER_PORT" \
  --trust-remote-code \
  --served-model-name glm53 \
  --max-model-len 16384 \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm45 \
  --async-scheduling \
  --chat-template /tmp/glm53-template.nothink.jinja \
  --compilation-config \
  '{"mode":"NONE","cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8],"max_cudagraph_capture_size":8}' \
  --host 0.0.0.0 \
  --port 8000
```

Run on the worker node with the same environment:

```bash
vllm serve /models/zai-org/GLM-5.3 \
  --enable-expert-parallel \
  --tensor-parallel-size 8 \
  --pipeline-parallel-size 2 \
  --nnodes 2 \
  --node-rank 1 \
  --master-addr "$HEAD_HOST" \
  --master-port "$MASTER_PORT" \
  --trust-remote-code \
  --served-model-name glm53 \
  --max-model-len 16384 \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm45 \
  --async-scheduling \
  --chat-template /tmp/glm53-template.nothink.jinja \
  --compilation-config \
  '{"mode":"NONE","cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8],"max_cudagraph_capture_size":8}' \
  --headless
```

## Eager diagnostic profile

Add `--enforce-eager` and remove `--compilation-config` from both commands.
Use this profile to isolate graph-capture failures; it is not the recommended
performance configuration.

## GLM-5.2 FP8

Use the same two-node TP8 + PP2 + EP commands and the same compilation
configuration, with these substitutions:

```text
checkpoint: /models/zai-org/GLM-5.2-FP8
served name: glm52
```

Do not pass `--chat-template /tmp/glm53-template.nothink.jinja` for GLM-5.2.
For accuracy requests, use the checkpoint template and send:

```json
{"chat_template_kwargs":{"enable_thinking":false}}
```

The recorded GLM-5.2 graph smoke used this native-template path and returned
clean answer content with zero reasoning tokens. The GLM-5.3 workaround is
needed because its original template does not read `enable_thinking`, as
documented in [vLLM issue #54744](https://github.com/vllm-project/vllm/issues/54744#issuecomment-5506461377).

## Sparse MLA FP8 layouts

GLM-5.2 and GLM-5.3 FP8 pack K/V projection weights at load time and write
the V projection directly to a matching output buffer by default. Query packing
requires FP8 KV and a decode-only batch; the `auto` KV examples above do not
exercise it.

To compare against the original paths, add the following to the stage being
tested. Keep only the keys you want to disable and merge them into any existing
`--attention-config` object. ShardQ and prefill schedule reuse are independent.

```bash
--attention-config '{"sparse_mla_pack_weights":false,"sparse_mla_direct_v_up":false,"sparse_mla_pack_decode_query":false}'
```

## Large-M FP8 grouped MoE

On MP31, GLM-5 DSA models (including GLM-5.2 and GLM-5.3) use MATE's
per-expert GEMM for both routed projections when a block-FP8 DeepGEMM step
processes more than 512 input rows by default. To tune the cutoff, pass e.g.
`--kernel-config '{"moe_per_expert_gemm_token_threshold": 1024}'`: 1024 rows
use the original path, 1025 use per-expert GEMM. Zero allows every nonempty
eligible step. Draft layers and unsupported models keep the original path.
To disable it regardless of row count, pass `--kernel-config '{"enable_moe_per_expert_gemm": false}'`.

With EP enabled and expert load balancing disabled, eligible per-expert steps
pack local routes by default. To compare only the permutation, keep the threshold
unchanged and pass `--kernel-config '{"enable_moe_packed_routes": false}'`.
If `--kernel-config` is already set, merge the key into the existing JSON
object to preserve the tuned threshold.

With expert parallelism the per-expert path quantizes through the last
aligned expert row, including padding between experts.

## DeepEP low-latency FP8 quantization

GLM-5.2 and GLM-5.3 FP8 use row splitting by default when batched DeepGEMM
runs with DeepEP low latency. To disable only row splitting, pass
`--kernel-config '{"enable_moe_masked_fp8_row_split":false}'`. Merge this key
into any existing `--kernel-config` object. It does not change per-expert GEMM.

## Verification

The startup log should include:

```text
Using GLM DSA MATE sparse-MLA adapter.
```

For GLM-5.2 accuracy requests, pass `enable_thinking=false` to the native
checkpoint template. GLM-5.3 deployments using the override template may pass
`clear_thinking=true`.
Keep the full response when scoring natural-language math answers; a
boxed-answer-only parser undercounts valid responses.

Return to the [cookbook index](../README.md).
