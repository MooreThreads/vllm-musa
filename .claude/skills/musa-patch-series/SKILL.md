---
name: musa-patch-series
description: Use when patching upstream vLLM files in vllm-musa (editing third_party/vllm, adding/removing 1:1 patches, touching 99-upstream files, adding csrc kernels, or editing *.patch.py); enforces 4-tier 1:1 mapping, foundation purity, and check-series gates.
---

# Patching Upstream vLLM in `vllm-musa` (4-Tier `1:1` Workflow)

## 1. When to Use

Activate this skill whenever you need to modify upstream `vllm` code via
`third_party/vllm`, add/retire a `.patch` in `vllm_musa/patches/series/`,
cherry-pick an upstream `vllm` PR, wire a patched `csrc/` kernel in `setup.py`,
or edit `vllm_musa/patches/*.patch.py` / `manifest.py`.

- **Do NOT** hand-edit `.patch` hunks, `index` lines, or `Musa-Series:` trailers
  in an editor; always generate patches via `tools/musa_sync.py`.
- **Do NOT** put MUSA-authored unit tests inside `third_party/vllm/tests/`; put
  all MUSA unit tests directly under `vllm-musa/tests/` (only patch upstream
  `tests/` when unblocking an upstream test harness constraint such as MUSA
  `block_size=64` or `is_cuda_alike()`).

## 2. Start (Preflight & Layer Decision)

Check repo state and pick the **lightest** mechanism before touching `third_party/vllm`:

```bash
git status --short --branch
python tools/musa_sync.py report --metadata
```

| Requirement | Preferred Mechanism | Target Location |
|---|---|---|
| Missing CUDA->MUSA symbol, header, or C++/Python API shim | Fix in **`torchada`** first | `torchada` repository |
| Platform capability, backend routing, or config check | Override on `MUSAPlatform` | `vllm_musa/platform.py` |
| Upstream `vllm` PR merged after `third_party/PINS:VLLM_COMMIT` | `musa_sync backport <sha>` | `vllm_musa/patches/series/99-upstream/<slug>.patch` |
| Necessary edit to an upstream `vllm/` or `csrc/` file | Thin hook in `third_party/vllm` + `musa_sync sync-files` | `vllm_musa/patches/series/{00-foundation,01-components,02-models}/<vllm-relpath>.patch` |
| Live-object patch on `torch.*` or post-import symbol | Category-6 object patch (`PATCH_REQUIRED = True`) | `vllm_musa/patches/<module>.patch.py` + `manifest.py` |

## 3. Execute & Validate (Five Core Scenarios)

### Scenario A — Add or Edit an Ordinary MUSA File Patch (`00/01/02` Tiers)

1. Ensure `third_party/vllm` holds the current patched tree (`pip install -e . --no-build-isolation`
   or `python tools/musa_sync.py rebase`).
2. Put substantial MUSA logic in `vllm_musa/**` and edit `third_party/vllm/<vllm-relpath>`
   with a minimal 1-3 line hook.
   - **Foundation purity gate**: If `manifest.tier_for_upstream_path("<vllm-relpath>") == "00-foundation"`,
     the diff **must not** introduce model-family names (`deepseek`, `qwen`,
     `glm`, `llama`, `nemotron`, `ovis`, etc.); route model predicates through
     `vllm_musa/optimization_contract/policy.py`.
3. Export working-tree changes into canonical `1:1` patches + `series/series`:
   ```bash
   python tools/musa_sync.py sync-files
   ```
   (`sync-files` automatically ignores editable-install noise on `pyproject.toml`
   and `requirements/`.)
4. If a new file was patched, update `Currently **N patches**` and the inventory
   table in `vllm_musa/patches/series/README.md`.

### Scenario B — Edit a File Already Owned by a `99-upstream/` Entry

`musa_sync sync-files` intentionally fails closed (`FAIL (upstream-owned)`) if
you edit a file touched by `99-upstream/*.patch`, so it never overwrites an
upstream cherry-pick. Layer a MUSA follow-up commit explicitly instead:

```bash
python tools/musa_sync.py rebase
$EDITOR third_party/vllm/<upstream-owned-file>
git -C third_party/vllm add <upstream-owned-file>
git -C third_party/vllm commit -m "MUSA: <why the follow-up is needed>" \
  -m "Musa-Series: 99-upstream/<followup-slug>.patch"
python tools/musa_sync.py regen
# Update "**N upstream entries**" + inventory row in vllm_musa/patches/series/README.md
```

### Scenario C — Delete / Retire an Obsolete MUSA Patch

```bash
PIN=$(sed -n 's/^VLLM_COMMIT=//p' third_party/PINS)
# For a modified upstream file, restore it to the pristine pin:
git -C third_party/vllm checkout "${PIN}" -- <vllm-relpath>
# (Or if the patch created a brand-new file in third_party/vllm, rm it:)
# rm -f third_party/vllm/<new-file-relpath>

python tools/musa_sync.py sync-files
# Update the patch count and remove the row in vllm_musa/patches/series/README.md
```

### Scenario D — Modify or Add a `third_party/vllm/csrc/` C++/CUDA Kernel

1. Prefer native PyTorch 2.13 LibTorch Stable ABI (`STABLE_COMPILE_ARGS` in
   `setup.py`) over rewriting `torch::stable::Tensor` back to `torch::Tensor`.
2. Edit `third_party/vllm/csrc/<file>` (if adding a new `.cu`/`.cpp` file, wire
   it into `VLLM_CSRC_SOURCES` / `VLLM_STABLE_CSRC_SOURCES` / `VLLM_MOE_CSRC_SOURCES`
   in `setup.py` with a 1-line comment).
3. Test the native build **in place** using `SKIP_THIRD_PARTY=1` so `setup.py`
   keeps your uncommitted `third_party/vllm` edits (and does not write a build
   stamp):
   ```bash
   SKIP_THIRD_PARTY=1 VLLM_MUSA_USE_CCACHE=1 pip install -e . --no-build-isolation -v
   ```
4. Once verified on MUSA hardware, run `python tools/musa_sync.py sync-files` to
   capture `00-foundation/csrc/<file>.patch`.

### Scenario E — Backport an Upstream vLLM PR (`99-upstream/`)

```bash
python tools/musa_sync.py rebase
python tools/musa_sync.py backport <40-char-upstream-sha> --from <local-vllm-clone-or-omit>
# Update "**N upstream entries**" + inventory row in vllm_musa/patches/series/README.md
```

### Mandatory Offline Validation Gates

```bash
python tools/musa_sync.py check-series
python tools/musa_sync.py check-series --repo third_party/vllm --round-trip
git -C third_party/vllm worktree add --detach /tmp/vllm-pin-check "$(sed -n 's/^VLLM_COMMIT=//p' third_party/PINS)"
python tools/musa_sync.py check-series --repo /tmp/vllm-pin-check --replay
git -C third_party/vllm worktree remove --force /tmp/vllm-pin-check
python tools/musa_sync.py verify
python tools/musa_sync.py report --metadata
pytest -q tests/test_patch_metadata.py tests/test_manifest.py \
  tests/test_manifest_completeness.py tests/test_musa_sync.py \
  tests/test_musa_sync_upstream.py tests/test_patches.py -k TestBuildTimeSeries
```

## 4. Decide (Gate Failures & Remedies)

| Gate Error | Cause | Fix |
|---|---|---|
| `FAIL (upstream-owned)` in `sync-files` | Edited file is touched by a `99-upstream/` entry | Follow **Scenario B** (`rebase` + commit with `Musa-Series: 99-upstream/<slug>.patch` + `regen`) |
| `missing Musa-Series: <tier>/<path>.patch trailer` | Manual commit in `third_party/vllm` lacks trailer | Run `python tools/musa_sync.py sync-files` or amend commit with `Musa-Series:` |
| `missing/unknown current patch rows` in `report --metadata` | `series/README.md` table or count out of sync with `series/series` | Update count + inventory table in `vllm_musa/patches/series/README.md` |
| `test_foundation_tier_has_zero_model_family_references` fails | Model-family identifier added to `00-foundation/` | Move model check into `vllm_musa/optimization_contract/policy.py` or `02-models/` |
| `test_foundation_thin_hooks_resolve_to_real_vllm_musa_callables` fails | Hook calls a missing/renamed `vllm_musa.*` symbol | Align helper name in `vllm_musa/` and re-run `sync-files` |
| `build-path-conflict` in `--replay` | `git am -3` needed 3-way fuzz that `git apply --recount -p1` rejects | Run `musa_sync rebase && musa_sync regen` against pristine `VLLM_COMMIT` |

## 5. Deliver

Stage explicit paths only (`git add vllm_musa/patches/... setup.py tests/...`),
verify `pre-commit run --all-files` passes, and run focused MUSA hardware
unit/serving smokes when runtime or native `csrc/` behavior changed.
