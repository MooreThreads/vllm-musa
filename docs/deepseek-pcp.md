# DeepSeek-V4.1 native prefill context parallelism

## Code ownership

The implementation is upstream vLLM PCP backported to the immutable v0.32.0 pin
in `third_party/PINS`. The upstream backports live in
`vllm_musa/patches/series/99-upstream/` after the MUSA file-mapped tiers
(`00-foundation/`, `01-components/`, `02-models/`). The manifest order and
inventory are listed in `vllm_musa/patches/series/series` and
`vllm_musa/patches/series/README.md`.

MUSA uses the standard `GPUModelRunner`, `PCPManager`, and
`DeepseekV41ModelState` without private MUSA-only PCP runner or model-state
subclasses, attention interception, or per-MoE-layer routing gathers.

## Data flow

1. The native PCP manager splits each prefill into balanced DualChunkSwap rows
   and builds rank-local request, position, slot and padding metadata. Block
   tables attach at KV initialization; the manager also participates in profiling.
2. Attention and compressor projections operate on rank-local tokens. Ratio-2
   compression exchanges predecessor boundary rows and publishes the latest ring
   state rather than gathering full `kv_score` tensors and recomputing the whole
   chunk on every rank.
3. SWA KV and compressed latents are gathered in rank-major order. Cache slot
   mappings and positions follow that exact payload order. Main compressed KV
   and indexer K are published from the same gathered latent.
4. MUSA writes SWA KV through a KV-only entry point (`deepseek_v4_kv_rope_insert`).
   The subsequent fused local query preparation receives an empty slot mapping,
   so it does not write KV a second time. KV-only execution allocates no dummy
   query tensor on either the Triton path or the native C++ fallback.
5. Sparse attention indexing (`SparseAttnIndexer`) runs MUSA candidate/exact
   scoring whenever `dcp_world_size == 1` (including `use_pcp=True`), since
   every PCP rank already holds the complete paged indexer K cache. Decoder
   replay batches compute `use_sparse_indexer_candidates` from the global
   request lengths so candidate selection stays consistent with pre-replay
   source layers.
6. Single-request `pack8` SWA-only prefill fast-path is gated off under PCP
   (`not self.use_pcp`) because DualChunkSwap splits requests into non-contiguous
   position segments.
7. Input IDs are gathered at the model forward boundary, not at every MoE layer.
   Native PCP padding metadata covers gathered routing rows; replay prepares its
   own aligned inputs. Expert computation retains upstream TP-by-PCP semantics.
8. Engram lookback uses local chunk starts, skips empty chunks, and promotes
   request indices to int64 before multiplying by the token stride.
9. Encoder replay rebuilds only missing window state on a prefix hit. Decoder
   replay publishes source KV first, then keeps the required trailing-window and
   scoring rows. The replay batch has its own PCP metadata and padding.

Collectives stay on the default stream, in identical rank order. The
shared-expert-fold PCP guard and independent mHC reduction fix remain active.

## MUSA-specific code

- `vllm_musa/_custom_ops.py`: packed SWA KV-only dispatch (`deepseek_v4_kv_rope_insert`).
- `vllm_musa/kernels/deepseek_v4_rope_kv_insert.py`: KV-only specialization
  (`kv_rope_insert_only`) of the Triton packing kernel with storage-bounds
  validation; no query programs or query allocation.
- `csrc/musa/attention/deepseek_v4_cache_store.mu`: binds `deepseek_v4_kv_rope_insert`
  over `deepseek_v4_kv_rope_pack_kernel` as the zero-allocation native fallback.
- `00-foundation/vllm/distributed/device_communicators/cuda_communicator.py.patch`:
  supports arbitrary scatter axes when MUSA `reduce_scatter` falls back to the
  base communicator.
- `01-components/vllm/model_executor/layers/sparse_attn_indexer.py.patch`:
  enables MUSA candidate and exact sparse indexing under PCP (`dcp_world_size == 1`).
- `99-upstream/musa-pcp-deepseek-v41-kv-insert.patch`: routes PCP KV-only inserts
  to `_musa_deepseek_v4_kv_rope_insert`, guards `pack8` SWA prefill under PCP,
  and propagates `use_sparse_indexer_candidates` into decoder replay batches.
- `worker.py` and `vllm_musa/v1/worker/request_token_staging.py`: preallocates
  DeepSeek request-token UVA staging pools on MRV2 without replacing the native
  runner.

The native extension must be rebuilt for the `deepseek_v4_kv_rope_insert` C++
binding. Reapplying Python patches alone is not sufficient for its fallback path.

## Runtime scope

The target is DeepSeek-V4.1 TP4/PCP2 on eight MUSA GPUs, using MRV2, DCP=PP=DP=1,
packed FP8 KV, and `cudagraph_mode=NONE`. APC requires SWA bounded replay;
PCP bounded replay also requires APC, and is disabled upstream without it. The
upstream model retains its own feature checks; this backport does not enable
PCP with DSpark, KV transfer, microbatching, or MegaMoE. DeepSeek-V4 PCP is not
advertised by these DeepSeek-V4.1 backports.

Keep validated cookbook launch arguments, model length and memory utilization.
This implementation does not add a fixed KV-cache memory budget, change indexer
tile size, or replace custom all-reduce configuration. For prefill comparisons,
use one output token and record all configuration differences explicitly.

## Validation

Offline gates:

Use a pristine pinned checkout for `verify` and replay. Apply the complete series
once to a fresh checkout for build validation; do not force a full replay onto an
already patched tree when updating an entry.

```bash
python3.10 tools/musa_sync.py check-series --repo <clean-pinned-vllm> --replay
python3.10 tools/musa_sync.py check-series --repo <maintenance-vllm> --round-trip
python3.10 tools/musa_sync.py verify --repo <clean-pinned-vllm>
VLLM_PCP_TEST_REPO=<patched-vllm> python3.10 -m pytest -q tests/test_deepseek_pcp.py
```

Device gates, after a clean patch application and native rebuild:

- KV-only cache bytes must match the existing fused MUSA writer for Triton and
  native paths, including negative slots, partial mappings, and zero rows.
- Run upstream PCP compressor, replay, Engram and routing tests on MUSA. Exercise
  ratio-2 groups split across ranks, empty chunks, mixed decode/prefill batches,
  prompt-logprob/aux-output row retention, and APC encoder/decoder SWA bounded
  replay.
- Run end-to-end TP4/PCP2 serving smoke tests on DeepSeek-V4.1 across short and
  long contexts (>= 32K tokens, exercising two-level candidate indexing) and
  compare semantic output and prefill latency against TP8.
