---
name: musa-patch-series
description: Use when adding, editing, refactoring, or backporting build-time patches or runtime object patches under vllm_musa/patches/ in vllm-musa; enforces 4-tier 1:1 file mapping, foundation purity, and check-series gates.
---

# MUSA Patch Series Authoring & Maintenance (`vllm-musa`)

## 1. When to Use

Activate this skill whenever modifying upstream `vllm` files via `third_party/vllm`,
adding/removing entries in `vllm_musa/patches/series/`, cherry-picking an
upstream `vllm` PR, or editing `vllm_musa/patches/*.patch.py` / `manifest.py`.

- **Do NOT use** for pure `vllm_musa/**` Python/C++ changes that touch zero
  upstream `vllm` files and zero `manifest.py` entries.
- **Do NOT** hand-edit `.patch` hunks or `index` lines in an editor; always
  generate patches through `tools/musa_sync.py` (`sync-files`, `backport`, or
  `regen`).

## 2. Start (Preflight & Divergence Classification)

Check repository state and pick the lightest divergence mechanism before editing
upstream source:

```bash
git status --short --branch
python tools/musa_sync.py report --metadata
```

| Need | Mechanism | Location |
|---|---|---|
| Missing CUDA->MUSA symbol/API mapping | `torchada` (preferred over `vllm-musa` patches) | `torchada` repo |
| Platform capability / backend selection | `MUSAPlatform` method override | `vllm_musa/platform.py` |
| Upstream `vllm` PR merged after current `VLLM_COMMIT` | `python tools/musa_sync.py backport <sha>` | `vllm_musa/patches/series/99-upstream/<slug>.patch` |
| Necessary edit to an upstream `vllm` / `csrc` file | 1-file-per-patch MUSA diff (`sync-files`) | `vllm_musa/patches/series/{00-foundation,01-components,02-models}/<vllm-relpath>.patch` |
| Live-object hook on `torch.*` or optional module | Category-6 runtime object patch (`PATCH_REQUIRED = True`) | `vllm_musa/patches/<module>.patch.py` + `manifest.py` |

## 3. Execute & Validate

### Workflow A — Add or Edit a MUSA File Patch (`00-foundation`, `01-components`, `02-models`)

1. Ensure `third_party/vllm` holds the current patched tree (`pip install -e . --no-build-isolation`
   or `python tools/musa_sync.py rebase`).
2. Put reusable MUSA logic inside `vllm_musa/**`, and edit `third_party/vllm/<vllm-relpath>`
   with the minimal hook.
   - **Foundation purity rule**: If `manifest.tier_for_upstream_path("<vllm-relpath>")`
     returns `"00-foundation"`, the patch **must not** mention specific model
     families (`deepseek`, `qwen`, `glm`, `llama`, `nemotron`, `ovis`, etc.).
3. Export all working-tree changes into canonical `1:1` patches and `series/series`:
   ```bash
   python tools/musa_sync.py sync-files
   ```
4. If the patch count changed, update the count in `vllm_musa/patches/series/README.md`.

### Workflow B — Backport an Upstream vLLM Commit (`99-upstream/`)

```bash
python tools/musa_sync.py rebase
python tools/musa_sync.py backport <40-char-upstream-sha> --from <local-vllm-clone-or-omit>
# Update "**N upstream entries**" in vllm_musa/patches/series/README.md
```

### Mandatory Offline Validation Gates

```bash
python tools/musa_sync.py check-series
python tools/musa_sync.py check-series --repo third_party/vllm --round-trip
git -C third_party/vllm worktree add --detach /tmp/vllm-pin-check "$(sed -n 's/^VLLM_COMMIT=//p' third_party/PINS)"
python tools/musa_sync.py check-series --repo /tmp/vllm-pin-check --replay
git -C third_party/vllm worktree remove --force /tmp/vllm-pin-check
python tools/musa_sync.py verify
pytest -q tests/test_manifest.py tests/test_manifest_completeness.py \
  tests/test_musa_sync.py tests/test_musa_sync_upstream.py tests/test_patches.py
```

## 4. Decide (Gate Failures & Remedies)

| Gate Error | Cause | Fix |
|---|---|---|
| `missing Musa-Series: <tier>/<path>.patch trailer` | Commit created manually in `third_party/vllm` without trailer | Run `python tools/musa_sync.py sync-files` or amend commit with `Musa-Series: <path>` |
| `test_musa_tiers_enforce_one_to_one_file_bijection` fails | Multi-file MUSA patch, wrong path, or `.gitignore` masking patch | Run `python tools/musa_sync.py sync-files` so path equals `manifest.musa_series_path_for_file(target)` |
| `test_foundation_tier_has_zero_model_family_references` fails | Model-specific branch added to a `00-foundation/` file | Move model policy into `vllm_musa/optimization_contract/policy.py` or `02-models/` |
| `test_foundation_thin_hooks_resolve_to_real_vllm_musa_ callables` fails | Patched file calls a renamed/missing `vllm_musa.*` helper | Fix the helper name/signature in `vllm_musa/` and re-export patch |
| `build-path-conflict` in `--replay` | `git am -3` used 3-way fuzz that `git apply --recount -p1` rejects | Run `musa_sync rebase && musa_sync regen` against the exact `VLLM_COMMIT` |

## 5. Deliver

Stage explicit paths only (`git add vllm_musa/patches/... tests/...`), verify
`pre-commit run --all-files` passes, and run focused MUSA hardware unit/server
smokes for any runtime behavior change (`csrc/` edits require native rebuild;
Python-only `third_party/vllm` + `vllm_musa/` edits run live in editable installs
with `SKIP_THIRD_PARTY=1` when rebuilding extensions).
