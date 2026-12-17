# vLLM-MUSA Agent Instructions

Working instructions for AI coding agents (**Antigravity (`agy`)**, **Claude Code
(`claude`)**, and **Codex (`codex`)**) and contributors in `vllm-musa`.

- `AGENTS.md` is loaded directly by Antigravity and Codex, and imported into
  `CLAUDE.md` via `@AGENTS.md`.
- Canonical task skills live under `.claude/skills/<name>/SKILL.md` and are
  mirrored via relative symlinks under `.agents/skills/<name>` so Antigravity,
  Claude Code, and Codex share one source of truth.
- When this repository is checked out inside a multi-repo meta-workspace (such
  as `../AGENTS.md`), read the parent workspace contract first for ticket, GPU
  lease, and remote-container rules. Never commit internal hostnames,
  credentials, or ephemeral worktree state into `vllm-musa`.

## MUSA Runtime Invariants

1. **Import order & `torchada` flags**: `vllm_musa/__init__.py` sets
   `os.environ.setdefault("TORCHADA_DYNAMO_TENSOR_IS_CUDA", "1")` **before**
   `import torchada` so `@torch.compile` / TorchDynamo traces upstream
   `tensor.is_cuda` guards on MUSA tensors. Keep `import torchada` ahead of
   Torch-ecosystem imports that capture CUDA symbols.
2. **Do NOT enable `TORCHADA_FORCE_CUDA_AVAILABLE=1` globally**:
   `torch.cuda.is_available()` intentionally remains `False` on MUSA and
   `torch.version.cuda` remains `None` so platform dispatchers (`vllm/collect_env.py`,
   `current_platform.is_musa()`) distinguish MUSA from NVIDIA CUDA.
3. **No GPU `float64`**: MUSA hardware/MUDNN does not support general `float64`
   GPU kernels; route MUSA reductions/samplers through `float32` where needed.
4. **Attention backends**: MUSA FlashAttention and MLA are served via MATE /
   `flash_attn_3` and MUSA FlashMLA; do not assume upstream `flash_attn` wheels
   exist.
5. **Strict runtime object patches**: Every `vllm_musa/patches/*.patch.py`
   module defaults to `PATCH_REQUIRED = True` so `VLLM_MUSA_STRICT_PATCHES=1`
   raises `RuntimeError` if any runtime hook fails to apply (while standing down
   cleanly on `ImportError` when optional upstream modules are absent).
6. **Performance vs functional smokes**: Functional smokes may set
   `TORCHDYNAMO_DISABLE=1` to isolate eager correctness; performance claims must
   keep normal `VLLM_COMPILE` and CUDAGraph capture enabled.

## 4-Tier `1:1` Patch Series Architecture

Upstream `vllm` is pinned by immutable commit SHA in `third_party/PINS`
(`VLLM_TAG` + `VLLM_COMMIT`) and patched at build time from
`vllm_musa/patches/series/series` via `vllm_musa/patches/build_apply.py`:

| Tier | Path Convention | Granularity & Contract |
|---|---|---|
| `00-foundation/` | `00-foundation/<vllm-relpath>.patch` | **1 upstream file = 1 patch.** Build/CMake, `csrc/`, platform discovery, distributed, compilation/Inductor, and thin worker/engine hooks. **Zero model-family names allowed** (CI-enforced). |
| `01-components/` | `01-components/<vllm-relpath>.patch` | **1 upstream file = 1 patch.** Attention, quantization, FusedMoE, custom ops, speculative decoding, KV cache, and multimodal encoders. |
| `02-models/` | `02-models/<vllm-relpath>.patch` | **1 upstream file = 1 patch.** Model implementations (`vllm/model_executor/models/**`) and HF config adapters (`vllm/transformers_utils/configs/**`). |
| `99-upstream/` | `99-upstream/<pr-slug>.patch` | **1 upstream PR/commit = 1 multi-file patch** (`git cherry-pick -x`), applied after all MUSA tiers so version bumps auto-drop merged entries via `musa_sync upgrade-plan`. |

Key rules when touching divergences:

- Prefer placing substantial MUSA logic in `vllm_musa/**` modules and keeping
  `00-foundation/` / `01-components/` patches as 1-3 line thin hooks.
- `manifest.tier_for_upstream_path()` and `manifest.musa_series_path_for_file()`
  in `vllm_musa/patches/manifest.py` deterministically map every upstream file
  to one MUSA patch path; two MUSA patches never touch the same file.
- `setup.py:_ensure_clean_checkout` verifies `.git/.musa-series-applied` against
  the worktree digest (`build_apply.stamp_describes_worktree`) and refuses to
  wipe uncommitted developer edits in `third_party/vllm`. Pass
  `SKIP_THIRD_PARTY=1` to build with in-place edits, or run
  `python tools/musa_sync.py sync-files` to export edits into `series/`.

## Common Workflows & Commands

```bash
# 1. Export live edits in third_party/vllm into 1:1 <tier>/<vllm-relpath>.patch files:
python tools/musa_sync.py sync-files

# 2. Cherry-pick an upstream vLLM commit into 99-upstream/<slug>.patch:
python tools/musa_sync.py rebase
python tools/musa_sync.py backport <40-char-upstream-sha>

# 3. Offline patch-series & static regression gates (no GPU needed):
python tools/musa_sync.py check-series
python tools/musa_sync.py check-series --repo third_party/vllm --round-trip
python tools/musa_sync.py verify
python tools/musa_sync.py report --metadata
pytest tests/test_manifest.py tests/test_manifest_completeness.py \
  tests/test_musa_sync.py tests/test_musa_sync_upstream.py tests/test_patches.py
pre-commit run --all-files
```

## Skill Routing

Load the matching repository skill before starting these workflows:

| Task | Skill (`claude` / `agy` & `codex`) |
|---|---|
| Upgrade `third_party/PINS` (`VLLM_TAG` / `VLLM_COMMIT`) to a newer upstream vLLM | `.claude/skills/vllm-pin-upgrade/SKILL.md` (`.agents/skills/vllm-pin-upgrade/SKILL.md`) |
| Add, modify, decoupled-hook refactor, or backport patches in `vllm_musa/patches/` | `.claude/skills/musa-patch-series/SKILL.md` (`.agents/skills/musa-patch-series/SKILL.md`) |
