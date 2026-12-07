---
name: vllm-pin-upgrade
description: Use when upgrading third_party/PINS (VLLM_TAG and VLLM_COMMIT) in vllm-musa to a newer upstream vLLM release or commit; executes 4-tier 1:1 patch replay, conflict triage, seam audits, and offline+MUSA hardware verification gates.
---

# vLLM Upstream Pin Upgrade (`vllm-musa`)

## 1. When to Use

Activate this skill whenever planning, executing, or validating a `third_party/PINS`
upgrade (`VLLM_TAG` / `VLLM_COMMIT`) in `vllm-musa`.

- **Supported architecture**: 4-tier patch series (`00-foundation/`,
  `01-components/`, `02-models/` 1-file-per-patch + `99-upstream/` 1-PR-per-patch
  ordered by `vllm_musa/patches/series/series`), Category-4a `module-drift/*.diff`
  tripwires, Category-5 `vllm_musa/` modules, and Category-6 `*.patch.py` object
  patches.
- **Hard stops**:
  - Do **not** overwrite `third_party/PINS` before running `musa_sync upgrade-plan`
    and `musa_sync rebase --drop-upstreamed` (`upgrade-plan` compares the old pin
    against the new ref).
  - Do **not** bump `FLASHINFER_COMMIT` or `DEEPSELECT_COMMIT` incidentally in
    the same step unless specifically validated for the MUSA `csrc` build.
  - Do **not** claim upgrade readiness from CPU-only gates alone; native build +
    MUSA hardware smoke is mandatory before merge.

## 2. Start (Preflight & Read-Only Upgrade Plan)

Verify a clean `vllm-musa` worktree and a **full-history** upstream `vllm` clone
(`third_party/vllm` is shallow by default and cannot resolve arbitrary merge
ancestry without `--history` or `--fetch`):

```bash
git status --short --branch
cat third_party/PINS

# Ensure <FULL_VLLM_CLONE> has the target tag/commit fetched:
git -C <FULL_VLLM_CLONE> fetch origin <NEW_REF> --tags
NEW_SHA=$(git -C <FULL_VLLM_CLONE> rev-parse --verify "<NEW_REF>^{commit}")
echo "Target VLLM_COMMIT=${NEW_SHA}"

# Read-only classification of all current series entries (keep PINS on OLD commit):
python tools/musa_sync.py upgrade-plan "${NEW_SHA}" --history <FULL_VLLM_CLONE> --all
```

Settle every `drop` and `review` row before replaying:

| `upgrade-plan` Verdict | Group | Action |
|---|---|---|
| `drop` | `upstream` (`99-upstream/*.patch`) | Upstream `<NEW_REF>` already contains the commit/PR/patch-id; `--drop-upstreamed` omits it automatically. |
| `review` | `upstream` (differs from upstream / reverted) | Inspect whether the backport carried MUSA-specific edits or was reverted upstream; delete if obsolete, or move residual MUSA-only lines into the owning `00/01/02` file patch. |
| `review` | `fix` (`99-upstream/` non-cherry-pick) | Delete if it only adapted a dropped `99-upstream/` entry; convert to `<tier>/<vllm-relpath>.patch` if MUSA still needs it. |
| `review` | `musa` (`00/01/02`) | Upstream incorporated an equivalent change; verify parity against `<NEW_SHA>` and `git rm` if redundant. |

## 3. Execute & Validate (Tiered Replay + Seam Audit + Gates)

### Step 3.1 — Replay Tier-by-Tier onto `<NEW_SHA>`

`series/series` replays in strict dependency order (`00-foundation -> 01-components -> 02-models -> 99-upstream`),
and each MUSA patch touches **exactly one file**:

```bash
python tools/musa_sync.py rebase "${NEW_SHA}" --drop-upstreamed --history <FULL_VLLM_CLONE>
```

When `CONFLICT: <entry>` stops `git am -3`:

1. Inspect upstream's change in that single file:
   `git -C <FULL_VLLM_CLONE> log -p <OLD_COMMIT>.."${NEW_SHA}" -- <vllm-relpath>`
2. Resolve `third_party/vllm/<vllm-relpath>` using the **Decision Table (§4)**
   (keep `00-foundation/` 100% free of model-family names; keep hooks thin and
   place MUSA logic in `vllm_musa/`).
3. Continue `git am --continue` and queue remaining entries from `series/series`
   (see `docs/mdm-developer-guide.md` §5), **or** once all desired file states
   are materialized in `third_party/vllm`, update `third_party/PINS` and run
   `python tools/musa_sync.py sync-files` to rebuild clean `1:1` commits +
   `Musa-Series:` trailers automatically.

### Step 3.2 — Update `third_party/PINS`, Regenerate Series & Audit Non-Series Seams

```bash
# 1. Write new VLLM_TAG and 40-char VLLM_COMMIT to third_party/PINS, then regenerate:
$EDITOR third_party/PINS
python tools/musa_sync.py regen

# 2. Check & refresh Category-4a module-drift tripwires if upstream shadows moved:
python tools/musa_sync.py verify
# If Cat-4a tripwires report drift, port relevant upstream changes into the
# vllm_musa/ shadow module first, then refresh tripwires:
# python tools/musa_sync.py regen --area module

# 3. Update version/count references in docs & pin contract tests:
git grep -n "<OLD_TAG_OR_COMMIT_PREFIX>"
# Update: vllm_musa/patches/series/README.md, README.md, README_CN.md,
#         tests/test_musa_sync.py::test_read_pin
```

### Step 3.3 — Mandatory Offline Gates (CPU-Only, Must Be 100% Green)

```bash
# Series mailbox, 1:1 bijection, round-trip, replay, and metadata gates:
python tools/musa_sync.py check-series
python tools/musa_sync.py check-series --repo third_party/vllm --round-trip
git -C third_party/vllm worktree add --detach /tmp/vllm-pin-verify "${NEW_SHA}"
python tools/musa_sync.py check-series --repo /tmp/vllm-pin-verify --replay
git -C third_party/vllm worktree remove --force /tmp/vllm-pin-verify
python tools/musa_sync.py verify
python tools/musa_sync.py report --metadata

# Applied-tree Python AST/compile + undefined-name static gate + reverse-apply check:
python -c '
import pathlib, py_compile, tempfile, subprocess
from vllm_musa.patches import build_apply, manifest
sdir = pathlib.Path("vllm_musa/patches/series")
py_targets = sorted({
    t for p in build_apply.series_files(sdir)
    for t in manifest.patch_targets(p) if t.endswith(".py")
})
for rel in py_targets:
    f = pathlib.Path("third_party/vllm") / rel
    if f.is_file():
        py_compile.compile(str(f), doraise=True)
subprocess.run(
    ["ruff", "check", "--select", "E9,F821,F823",
     *[str(pathlib.Path("third_party/vllm") / r) for r in py_targets
       if (pathlib.Path("third_party/vllm") / r).is_file()]],
    check=True,
)
print(f"PASS static check on {len(py_targets)} patched Python files")
'

# Offline contract pytest + pre-commit:
pytest -q tests/test_manifest.py tests/test_manifest_completeness.py \
  tests/test_musa_sync.py tests/test_musa_sync_upstream.py \
  tests/test_patches.py tests/test_git_proxy.py
pre-commit run --all-files
```

### Step 3.4 — Mandatory MUSA Hardware Gates (S5000)

Inside an isolated MUSA container with `VLLM_MUSA_USE_CCACHE=1`:

1. **Clean build & 3-pass `build_apply` idempotency**:
   `pip install -e . --no-build-isolation -v` (confirm `MUSA build patch: applied`
   on pass 1 and `already-applied` on pass 2 with and without stamp).
2. **Strict object-patch & runtime invariant gate**:
   Run with `VLLM_MUSA_STRICT_PATCHES=1`: verify `vllm_musa.patches.patch_report()`
   shows zero `error`/`load-failed` entries, `torch.cuda.is_available() is False`,
   and `@torch.compile(fullgraph=True)` traces `x.is_cuda` on a MUSA tensor.
3. **GPU unit test slice**:
   `RUN_MUSA_TESTS=1 pytest -q tests/` on subsystems touched by upstream deltas.
4. **Compiled + CUDAGraph `vllm serve` semantic smokes**:
   Verify HTTP `/v1/completions` or `/v1/chat/completions` returns coherent output
   (not startup-only) on at least one dense `FLASH_ATTN` model (e.g., `Qwen3`)
   and one MoE/MLA `FLASH_MLA` model (e.g., `DeepSeek-V2-Lite` / `DeepSeek-V4`).

## 4. Decide (Failure Signal -> Fix Layer Routing)

| Upgrade Failure Signal | Owning Layer | Required Action |
|---|---|---|
| Missing CUDA macro, runtime/driver symbol, or `cpp_extension` porting rule | `torchada` | Add mapping + unit test in `torchada`; only carry a temporary `csrc/` guard in `vllm-musa` if blocked on a `torchada` release, and list it under Outstanding Items. |
| New abstract/expected method on `Platform` (`vllm/platforms/interface.py`) | `vllm_musa/platform.py` | Mirror signature and semantics from `vllm/platforms/cuda.py` in `vllm_musa/platform.py`. |
| Upstream added/moved/renamed `.cu`/`.cpp` file in `CMakeLists.txt` | `setup.py` + `00-foundation/csrc/...` | Update `VLLM_CSRC_SOURCES` / `VLLM_STABLE_CSRC_SOURCES` / `MOE_CSRC_SOURCES` in `setup.py` with a 1-line rationale comment. |
| Worker / runner / compile hook conflict in `00-foundation/` | `vllm_musa/**` + `00-foundation/<file>.patch` | Keep MUSA implementation inside `vllm_musa/` and reduce the upstream file diff to a thin helper call (never put model names in `00-foundation/`). |
| Attention / MoE / quantization / spec-decode signature drift | `01-components/<file>.patch` or `vllm_musa/model_executor/**` | Adapt MUSA subclass/op signature with safe defaults first; run `musa_sync sync-files` to refresh the `1:1` patch. |
| Single model file (`vllm/model_executor/models/<m>.py`) fails to apply or import | `02-models/vllm/model_executor/models/<m>.py.patch` | Re-port against upstream's new model file; if blocked on missing weights/hardware, isolate and document explicitly without blocking `00-foundation` or other models. |
| `VLLM_MUSA_STRICT_PATCHES=1` raises in `vllm_musa/patches/*.patch.py` | Category-6 `.patch.py` | Update the target symbol/signature in `.patch.py` (or retire the `.patch.py` + `manifest.py` `_CAT6` entry if upstream fixed the root cause). |

## 5. Deliver (PR & Evidence Contract)

Commit `third_party/PINS`, regenerated `vllm_musa/patches/series/`, updated
`vllm_musa/` shims, docs, and tests cleanly (never `git add .`), and structure
the PR description with:

1. **Pin Delta**: `<OLD_TAG> (<OLD_SHA12>) -> <NEW_TAG> (<NEW_SHA12>)`, plus
   `torchada` / `MATE` / `torch_musa` versions validated.
2. **`99-upstream/` & MUSA Patch Disposition Table**: Entries automatically
   dropped (upstreamed), retired, newly added, or re-homed across
   `00-foundation/`, `01-components/`, and `02-models/`.
3. **Category-4a / 5 / 6 Seam Audit**: Status of `module-drift/*.diff` tripwires
   and `VLLM_MUSA_STRICT_PATCHES=1` `patch_report()` output.
4. **Offline & S5000 Hardware Gate Summary**: Exact commands + pass counts for
   `musa_sync`, static gates, GPU `pytest`, and compiled+CUDAGraph `vllm serve`
   HTTP smokes.
5. **Outstanding / Deferred Items**: Any temporarily disabled kernel, pending
   `torchada` upstreaming, or unverified model family with owner and follow-up plan.
