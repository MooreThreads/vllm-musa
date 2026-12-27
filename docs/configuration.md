# Configuration

## Runtime environment

```bash
export MUSA_VISIBLE_DEVICES=0
export VLLM_WORKER_MULTIPROC_METHOD=spawn
```

`MUSA_VISIBLE_DEVICES` is authoritative. Keep it aligned with the devices
assigned to the process; do not infer the MUSA list from a CUDA-only setting.
Its syntax is similar to `CUDA_VISIBLE_DEVICES`, but MUSA remains the source of
truth on this platform.

Optional runtime variables:

| Variable | Purpose |
|---|---|
| `VLLM_MUSA_CUSTOM_OP_USE_NATIVE` | Select the native custom-op path (default: false; vLLM-MUSA may force it on for quantized PIECEWISE graphs) |
| `VLLM_MUSA_DENSE_BF16_GEMV` | Enable the dense BF16 M=1 GEMV fast path for the tuned Qwen3-8B decode shapes `(6144, 4096)`, `(4096, 4096)`, and `(4096, 12288)` on mp_22 (S4000-class) only (default: enabled; set `0` to fall back to muDNN) |
| `VLLM_USE_V2_MODEL_RUNNER` | Force Model Runner V2 (`1`) or V1 (`0`) |
| `VLLM_MUSA_WORKER_TERMINATION_TIMEOUT_S` | Set the V1 worker shutdown timeout (default: 4 seconds) |
| `VLLM_USE_DEEP_GEMM` | Enable DeepGEMM where supported |
| `VLLM_USE_DEEP_GEMM_E8M0` | Select E8M0 scale handling |
| `VLLM_DEEP_GEMM_WARMUP` | Control DeepGEMM warmup behavior |

Use the model recipe as the source of truth before overriding a variable.

For quantized models captured with `PIECEWISE` graphs, vLLM-MUSA can force the
native custom-op path to preserve FP8 buffer lifetime and output correctness.
Do not force `VLLM_MUSA_CUSTOM_OP_USE_NATIVE=0` for that combination unless you
have separately verified semantic output; eager, `FULL_DECODE_ONLY`, and BF16
paths are not subject to this specific override.

V0 is not supported by this release line. V1 is the default engine; supported
architectures such as Qwen3, DeepSeek-V2, and Llama can select Model Runner V2
automatically. Set
`VLLM_USE_V2_MODEL_RUNNER=0` to force V1 or `1` to force V2 when diagnosing a
model-specific issue.

## DeepSeek EAGLE draft layout

`EagleDeepSeekMTPModel` expects full token rows at each draft layer. Its
loop does not pass the sequence-parallel layout to the next layer, so do
not stack draft layers after a sequence-parallel MoE layer. This concerns
draft depth, not `num_speculative_tokens`. GLM-5.x DSA uses a separate MTP
path that gathers sharded outputs.

## Local expert routes

For GLM DSA BF16/FP8 with expert parallelism enabled and expert load
balancing disabled, per-expert DeepGEMM packs local routes when an expert
map is available and no expert token counts were supplied.
Set `--kernel-config '{"enable_moe_packed_routes": false}'` to keep the
original permutation without disabling per-expert GEMM.

## MoE FP8 activation quantization

On eligible GLM-5.x DSA models with BF16 activations and FP8 weights, batched
DeepGEMM with DeepEP low latency splits masked SiLU and FP8 quantization
across row groups by default. To use the original quantizer, pass
`--kernel-config '{"enable_moe_masked_fp8_row_split":false}'`. Setting the
key to `true` does not enable this path on other models.

## Sparse indexer top-k

The DeepSeek-V4 family and GLM-5.x indexers score keys into BF16 logits and
select each row's top-k with the MUSA radix kernels
(`--sparse-indexer-topk-backend auto`, the default).

`--sparse-indexer-topk-backend deep_select` selects with
[DeepSelect](https://github.com/MooreThreads/DeepSelect) on S5000 instead. It is
built into `vllm._deepselect_C` and dispatched by vLLM's `SparseIndexerTopk`.
The backend covers DeepSeek-V4 family decode and the DeepSeek-V4.1 candidate
indexer. For GLM-5.x FP8, DeepSelect supports both decode and prefill. In prefill it
selects from materialized logits for each eligible request, including in mixed
batches. With `auto`, prefill keeps the MUSA windowed selector.

Eligible GLM-5.x and DeepSeek-V4.1 (`FP8`, `W4AFP8`, and native `MXFP4`)
prefill layers reuse MATE paged MQA scoring schedules for the same chunk and
row tile by default. To rebuild the schedule per layer, pass
`--attention-config '{"sparse_indexer_reuse_prefill_schedule":false}'`.

On GLM DSA FP8, eligible 64-token pages are gathered once per scoring
chunk at 512 or more query rows. With a ShardQ plan, adaptive tiling uses
one gather per request, up to 2048 rows per tile, and a 128-row minimum
for contexts of at least 32768 tokens. Adjacent requests that do not qualify
stay together subject to the original chunking limits. If none qualify,
that rank keeps the original chunker. Both paths respect the logits budget.
Set `sparse_indexer_adaptive_prefill_tiling` to `false` in `--attention-config`
to retain the original chunker, or `sparse_indexer_contiguous_prefill` to
`false` to keep paged scoring, including its schedule reuse policy.

## Sparse MLA query sharding (ShardQ)

`sparse_mla_shard_q` defaults to `true`: eligible GLM-5.3 FP8 prefill steps
can split query rows across tensor-parallel ranks, including the prefill rows
of mixed batches. Pure decode does not use query-row sharding.

To disable only ShardQ, run `vllm serve` with
`--attention-config '{"sparse_mla_shard_q": false}'`. If the command already
has `--attention-config`, add the key to that JSON object. This does not change
the top-k backend (including DeepSelect) or prefill schedule reuse.

Eligible MUSA ShardQ exchanges restore the output in head-major storage
for the V projection. Set `sparse_mla_head_major_output` to `false` in
`--attention-config` to restore token-major storage instead. Direct peer
writes and decode-only steps are unaffected.

On GLM DSA FP8, `sparse_mla_qkv_a_row_split` defaults to `true` and splits
the replicated Q/KV A projection across TP ranks. An all-gather
restores token order before normalization. This requires compilation mode `NONE`
and an active ShardQ plan covering all 4096–16384 rows of a pure prefill step.
The row count must be divisible by the TP size. Target-model prefill with MTP
is eligible. Mixed steps, decode, LoRA and DBO keep the full projection.
Set the key to `false` to keep the full projection without disabling ShardQ.

## Sparse MLA FP8 layouts

These `--attention-config` options default to `true` on eligible GLM-5.x DSA
models with BF16 activations and FP8 weights. Setting them to `true` does not
enable these paths on other models. To disable one, set its key to `false`
in the existing JSON object.

| Key | Optimization |
| --- | --- |
| `sparse_mla_pack_weights` | Pack K and V projection weights once at load time. |
| `sparse_mla_direct_v_up` | Write the V projection directly into the output when the dtypes match. |
| `sparse_mla_pack_decode_query` | Combine query concatenation and head padding for decode-only batches with FP8 MLA KV cache. |

## Native builds and ccache

The following variables are available for native extension builds:

| Variable | Purpose |
|---|---|
| `VLLM_MUSA_USE_CCACHE` | Enable or disable ccache (default: `1` when available) |
| `VLLM_MUSA_CCACHE` | Choose the ccache executable (default: first in `PATH`) |
| `VLLM_MUSA_CCACHE_DIR` | Set the cache directory (default: `<repo>/.ccache`) |
| `VLLM_MUSA_CCACHE_MAXSIZE` | Set the cache size |
| `VLLM_MUSA_REAL_MCC` | Choose the underlying MUSA compiler (default: detected `mcc`) |

When ccache is available, source installs route both the host C++ compiler and
MUSA `mcc` through it. The generated wrapper normalizes MUSA-only inputs such
as `.mu` sources for caching while preserving the flags passed to `mcc`.

Inspect cache behavior with:

```bash
ccache --zero-stats
pip install -e . --no-build-isolation -v
ccache --show-stats
```

## Third-party source clones

`setup.py` materializes the pinned vLLM, FlashInfer and DeepSelect
revisions from github.com before it builds the MUSA extensions. It fetches only the pinned
commit (`git fetch --depth 1`), not the repository history, and routes that
fetch through a GitHub mirror:

| Variable | Purpose |
|---|---|
| `VLLM_MUSA_GIT_PROXY` | Mirror serving the github.com fetch (default: `https://gh-proxy.org/`) |
| `VLLM_MUSA_GIT_PROXY_STALL_S` | Fail a mirrored attempt after this many seconds without transfer progress (default: `60`; `0` disables the guard) |
| `VLLM_MUSA_GIT_RETRY_ATTEMPTS` | Attempts per candidate (default: `8`); the mirror gets half of them |
| `VLLM_MUSA_GIT_RETRY_DELAY_S` | Base retry delay (default: `10`), multiplied by the attempt number |

The default mirror is used unless the variable says otherwise:

```bash
# default: fetch through https://gh-proxy.org/
pip install . --no-build-isolation -v

# fetch from github.com directly
VLLM_MUSA_GIT_PROXY=0 pip install . --no-build-isolation -v

# use a different mirror
VLLM_MUSA_GIT_PROXY=https://ghproxy.net/ pip install . --no-build-isolation -v
```

The value must be a prefix that serves the full repository URL, that is
`<mirror>https://github.com/<owner>/<repo>.git`. `0`, `false`, `off`, `no`,
`none`, and `disabled` disable it; an unset or empty value keeps the default. The
rewrite is passed to git for the duration of one command, so the materialized
tree keeps the canonical github.com remote and no persistent git configuration
is written. `https://gh-proxy.com/` is the second entry point of the same
service: the git endpoints are answered directly by both hosts, so the choice is
about which one the local network reaches, not about a redirect on every
request.

A mirror that fails is abandoned after half of `VLLM_MUSA_GIT_RETRY_ATTEMPTS`
(four attempts by default) and the fetch then retries github.com directly, so a
flaky link costs time rather than failing the build. An attempt that fails after
the whole stall window without receiving anything is not retried: an unreachable
host answers nothing on the second try either, so the next candidate runs
instead. A mirrored attempt also carries git's low-speed guard: when the transfer
makes no progress for `VLLM_MUSA_GIT_PROXY_STALL_S` seconds the attempt fails and
the direct fetch runs, while a steady slow transfer is left alone — a total
timeout cannot tell those apart. The direct fetch keeps no guard, like any plain
`git fetch`.

Because only the pinned commit is transferred, the build no longer downloads the
upstream history. That transfer, not the mirror, is the dominant cost of a
source install on a restricted network.

## Scheduler and graph settings

Model pages in [the cookbook](cookbook/README.md) pin the scheduler, memory,
attention, and graph settings that belong together. Change one setting at a
time and re-check startup logs before using a different profile in production.
