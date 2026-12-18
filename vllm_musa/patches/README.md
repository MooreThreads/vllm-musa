# vLLM MUSA Platform Patches

vLLM-MUSA carries two distinct kinds of change to upstream vLLM:

1. **Build-time source patches (`series/`)** — applied to a cloned, pinned
   `third_party/vllm@<commit>` at build time via `build_apply.py`.
2. **Import-time object patches (`*.patch.py`)** — explicit in-process monkey
   patches for live Python objects with no source-diff form.

There is no runtime source-file rewriting and no silent fallback path.

## 1. Source patches — layered build-time `git` series

`setup.py` materializes the pinned upstream vLLM into `third_party/vllm` and
applies `vllm_musa/patches/series/` before building/installing, writing an
idempotency stamp at `third_party/vllm/.git/.musa-series-applied`.

```text
series/
├── series                   # explicit Quilt-style apply-order manifest
├── 00-foundation/           # 1:1 <vllm-path>.patch: csrc, platform, dist, compile, worker hooks
├── 01-components/           # 1:1 <vllm-path>.patch: attention, moe, quantization, mamba, spec_decode
├── 02-models/               # 1:1 <vllm-path>.patch: model-family adaptations (vllm/models/**, etc.)
└── 99-upstream/             # upstream backports, one PR or commit per entry
```

Tier dependency & ownership contract:
- Unidirectional ordering (`00-foundation -> 01-components -> 02-models -> 99-upstream`).
- Every patch in `00-foundation/`, `01-components/`, and `02-models/` modifies
  exactly one upstream file at `<tier>/<vllm-relpath>.patch` (`manifest.musa_series_path_for_file`),
  preventing multi-patch hunk collisions and fixup chains.
- `00-foundation/` must not introduce specific model-family references (`qwen`, `deepseek`, etc.);
  model-specific fast paths live in `vllm_musa/` behind generic runner hooks.
- Run `python tools/musa_sync.py sync-files` after editing `third_party/vllm` to
  export/refresh the 1:1 file-mapped series and `series/series` manifest.
- Before changing `third_party/PINS`, run `musa_sync.py upgrade-plan` against
  the target commit. `rebase --drop-upstreamed` drops confirmed matches, not
  `review` entries. Check local adaptations against the target implementation
  before retiring a backport.

Useful environment controls:
- `VLLM_MUSA_NO_BUILD_PATCH=1` — skip build-time patch application.
- `SKIP_THIRD_PARTY=1` — reuse an already staged `third_party/` checkout.
- `VLLM_MUSA_FORCE_CLEAN_THIRD_PARTY=1` — allow `setup.py` to overwrite dirty
  untracked/modified developer edits in `third_party/`.

## 2. Object patches — import-time `apply()` (live objects, not source)

Live-object monkey patches run in deterministic filename order via
`vllm_musa.patches.apply_object_patches()` during general plugin registration:

| File | Purpose |
|---|---|
| `torch___functorch__config.patch.py` | Filters unknown `torch._functorch.config` keys in compile contexts. |
| `torch___inductor__config.patch.py` | Filters unknown `torch._inductor.config` keys in compile contexts. |
| `vllm___custom_ops.patch.py` | Routes `vllm._custom_ops` RMSNorm/RoPE/FP8 calls to MUSA-safe implementations. |
| `vllm__compilation__backends.patch.py` | Filters unsupported `torch.compile` kwargs and installs Qwen2 pre-split FX pass. |
| `vllm__compilation__compiler_interface.patch.py` | Forwards `use_aot_compile` and filters functorch config overrides for `torch_musa`. |

Model Runner V2 uses `vllm/v1/worker/gpu/spec_decode/` instead of the V1
Eagle proposer. The former Eagle kernel preload and opt-in
`VLLM_MUSA_DRAFT_TP1` override no longer run. Do not rely on that environment
variable to change the draft model's tensor-parallel group.

Convention for an object patch file:

```python
PATCHES: list = []            # must remain empty (source edits belong in series/)
PATCH_REQUIRED: bool = True   # default True; return False from apply() if target module is absent

def apply() -> bool | None:   # idempotent; called by apply_object_patches()
    ...
```

Set `VLLM_MUSA_STRICT_PATCHES=1` to fail fast on any required object-patch error.

## 3. Patch report & Torchada flags

- `vllm_musa.patch_report()` (surfaced by `vllm_collect_env`) reports both static
  metadata and real runtime execution status (`not-run`, `applied`, `skipped`,
  `load-failed`, `error`, `misplaced-source-patch`).
- `vllm_musa/__init__.py` sets `TORCHADA_DYNAMO_TENSOR_IS_CUDA=1` by default
  before `import torchada` (version pinned in `requirements/common.txt`) so
  `Tensor.is_cuda` reports `True` inside `torch.compile` on MUSA (matching eager). Set
  `TORCHADA_DYNAMO_TENSOR_IS_CUDA=0` before importing `vllm_musa` to disable.
- `torch.cuda.is_available()` intentionally remains `False` by default so
  platform-disambiguating code (`current_platform`, `collect_env`, `tilelang`)
  stays accurate.
