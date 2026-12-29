# Running vLLM-Omni on a pinned vLLM-MUSA

vLLM-MUSA pins one upstream vLLM commit per release branch
(`third_party/PINS`) and validates that commit on MUSA. vLLM-Omni declares **no**
`vllm` requirement, tracks vLLM main, and imports vLLM internals directly. The
two projects move on different clocks, so an Omni tree is usually newer than the
pin and the mismatch is not a dependency-resolution problem: pip will happily
produce an image that imports today and dies in a model tomorrow.

This document records the retained compatibility framework, the current
vLLM 0.36 state, and how to measure the next drift. The old vLLM 0.32/0.33/0.34
relocation, backport and adapter work has been removed; the framework that
consumes the table remains.

## What runs what, and when

| Entry point | When | Invoked by |
|---|---|---|
| `tests/test_omni_compat.py` | every PR that touches the shim | `.github/workflows/omni-compat.yml` |
| `tools/check_omni_compat.py` | image build, after installing Omni | `docker/omni.Dockerfile` |
| `python -m vllm_musa.omni_compat install-pth` | image build, before installing Omni | `docker/omni.Dockerfile` |
| `python -m vllm_musa.omni_compat status` | on demand in a running image | operator |
| `docker/omni/verify_shim.py` | image build, after everything else | `docker/omni.Dockerfile` |

`check_omni_compat.py` is what a person runs when taking a newer Omni ref. It
is pure AST over the two source trees, so it runs without a device. `status`
prints the installed shim state as JSON. `verify_shim.py` imports the installed
vLLM and checks that the hooks are live; `--require-omni` additionally imports
Omni, which needs a MUSA device.

## Why a shim, and not version gates in the code

A version gate adapts the code it lives in. Here the tree that has to bend is
**vLLM-Omni**, which we do not own and must be able to take at an arbitrary
upstream commit. There is nowhere in that source tree to put the gate.

The equivalent for a third-party consumer runs one level down: make the pinned
vLLM present the surface the newer caller expects. That is why
`vllm_musa/omni_compat/` exists. It is scoped to images that run Omni, not
imported by `import vllm_musa`.

The framework keeps three properties:

* an explicit patch ledger: one table row per divergence, with its reason,
  version range, and the condition that makes it dead;
* the real vLLM always wins over a shim for a module the pin provides;
* an audit that runs on CPU and names drift before a user does.

## The vLLM 0.36 state

The 0.36 alignment retired every relocation, backport and adapter row. The audit
against Omni main on the vLLM 0.36.0 pin reports:

| Pass | Result |
|---|---|
| imports | 5105 checked, 0 shimmed, 2 declared unsupported, 0 blocking |
| module attributes | 162 checked, 0 shimmed, 3 declared unsupported, 0 missing |
| calls | 1783 calls to 295 pinned symbols, 0 pin offences, 1 declared upstream Omni bug |
| staleness | 4 declared unsupported rows still needed, 0 stale |
| semantics | skipped (no `--target-vllm` in the build gate) |

The two guarded imports (an NPU rejection-sampler import and an XPU FP8 kernel
import) are ordinary `try/except ImportError` optional dependencies and are not
defects. The four `UNSUPPORTED` rows are:

* `vllm.v1.cudagraph_dispatcher.CudagraphDispatcher` — optional Mammoth MoE
  cudagraph routing;
* `vllm.model_executor.models.minicpmo5_5.MiniCPMO5_5` — the optional MiniCPM-o
  5.5 model;
* `vllm.v1.sample.ops.topk_topp_sampler.empty_exponential_noise_like` and
  `sample_with_exponential_noise` — optional batched seeded sampling helpers that
  `vllm_omni/patch.py` feature-detects, keeping the stock fallback;
* `vllm.compilation.monitor.cudagraph_capturing_enabled` — an NPU-only static
  shape decode path.

These rows do not synthesize code. They make the fatal image gate report a known
gap instead of failing the build as an unexplained import, and they are
version-gated so a newer pin re-opens the question.

## The mechanism

### One table

`vllm_musa/omni_compat/table.py` is the only file to edit when a new divergence
appears. The kinds are:

| Kind | What it means | Does the finder serve code? |
|---|---|---|
| `RELOCATION` | module moved, symbols unchanged | yes, delegates to the old module |
| `BACKPORT` | module or symbol absent | yes, a module under `backports/` implements it |
| `ADAPTER` | symbol exists but a newer call shape breaks | patches the pinned module after import |
| `CAPABILITY` | same name and arity, different meaning | no; reports the unsupported path |
| `UNSUPPORTED` | module or symbol absent and intentionally not shimmed | no; reports the declared gap |

If a row's `applies_to` does not match the installed vLLM, it is inert. If the
pin starts providing the module or symbols, the staleness pass calls the row
dead and the gate fails until it is deleted.

### Hook positions

The serving hook is **appended** to `sys.meta_path`: Python consults ordinary
finders first, so a module the pin already provides is never shadowed. The
adapter hook is **inserted first**, because a module that loads normally would
otherwise never reach its patch.

The startup path is a `.pth` file that imports
`vllm_musa_omni_compat_pth` and installs the finders before Omni's CLI binds
moved symbols. The bootstrap is kept independent of the package's `__init__`,
which imports torchada and torch; it loads the table by file path and must stay
cheap enough for every image interpreter.

Both finders are installed even when the table currently has no served or
adapted rows. On vLLM 0.36 that is the normal state: the hooks are inert but
kept live, so `install-pth`, the startup probe and the image verifier all check
the framework and not an accidental absence. An empty finder returns `None` for
every lookup and changes no import.

### Declared unsupported is not a shim

`CAPABILITY` is for a value/semantics mismatch under the same signature.
`UNSUPPORTED` is for a missing module or symbol that the pin cannot usefully
provide (an optional model, an optional optimization, or a non-MUSA platform
path). The audit lists both as declared gaps; a real unshimmed import still
fails. Do not write a wrapper that guesses at semantics just to make the gate
green.

### The audit sees optional imports and writes correctly

`tools/check_omni_compat.py` distinguishes:

* an import guarded by `try/except ImportError` or `TYPE_CHECKING` from one that
  runs on the ordinary import path;
* a read of a pinned module attribute from an assignment or `del` target;
* a row that covers a missing symbol from a row that merely declares it
  unsupported.

The report schema contains the `declared_unsupported` lists for imports and
attributes, and the verdict line names the passes that actually ran.

## Finding the next drift

Run against the installed vLLM in an image:

```bash
python3 tools/check_omni_compat.py --omni-root /vllm-workspace/vllm-omni
```

Or against two extracted trees, with the semantic diff:

```bash
python3 tools/check_omni_compat.py \
  --omni-root ./vllm-omni \
  --vllm-root ./vllm-0.36.0/vllm --vllm-version 0.36.0 \
  --target-vllm ./vllm-0.37.0/vllm \
  --report report.json
```

The tool returns exit code 1 for a blocking import, a missing module attribute,
a breaking call, a stale row, or a semantic break. A declared unsupported path
is printed and is not fatal.

## The image

Build the base, then the Omni image. Both targets in `docker/omni.Dockerfile`
sync this checkout's shim into the base wheel, activate it with `install-pth`,
and run the fatal audit and `verify_shim.py`.

```bash
docker build --network host -f docker/musa.Dockerfile -t <base-tag> .
bash docker/build_omni_image.sh --base <base-tag> --omni-ref <branch-tag-or-sha>
bash docker/build_omni_image.sh --base <base-tag> --target test
```

The base build uses `VLLM_MUSA_GIT_PROXY` (defaulting to the repository's GitHub
mirror) for both the Python source fetch and Cargo's git dependencies. Pass `0`
for direct GitHub fetches on a host that can reach it.

The installed compatibility report is `/opt/vllm-omni-compat.json`; the runtime
shim report is `/opt/vllm-omni-shim-verify.json`. The image build runs the
driverless verifier, which reports device-dependent sampler skips. On a leased
device, run the strict form:

```bash
python /opt/omni-compat/verify_shim.py --require-omni
```

The production target installs a MUSA-targeted Omni wheel; the `test` target
installs Omni editable from `/vllm-workspace/vllm-omni`. Run the upstream
examples and benchmarks from `/vllm-workspace/omni` to preserve their import
paths.

## Adding support for a newer Omni ref

1. Run the audit against the candidate ref with `--target-vllm` pointed at the
   vLLM it targets.
2. Add one `ShimEntry` per new divergence:
   * moved module, same symbols -> `RELOCATION` with `source=`;
   * absent module -> `BACKPORT` plus a module under `backports/` built from
     pinned APIs;
   * present module, newer call shape -> `ADAPTER` plus a module under
     `adapters/` exposing `apply(module) -> list[str]`;
   * present name, changed meaning -> `CAPABILITY` naming the unsupported path;
   * absent module or symbol intentionally not provided -> `UNSUPPORTED` with
     the feature path.
3. Add tests for both the positive and negative cases. The retained framework
   tests exercise relocation, backport and adapter rows with synthetic entries.
4. Build the image and run the hardware smoke. Static passes cannot see
   behaviour drift.

When the pin moves forward, rows whose `applies_to` no longer matches go inert
on their own, and the staleness pass tells you which ones to delete.

## Verified

### Static

`tests/test_omni_compat.py` and `tests/test_omni_headless_wheels.py` pass on
Python 3.12 without a device. The audit above was run against Omni main
`1a1507ae92b1c9655242978b50d95244d676ec63` and the patched vLLM 0.36.0 tree and
returned `PASS` for imports, attributes, calls and staleness.

### Image chain

The standard base -> Omni build chain is validated on the `10.20.36.5` S5000
host. The current build evidence, including the base image, both Omni targets,
the fatal audit report, and the Qwen-Image-2.1 semantic smoke, is recorded in
workspace ticket `MUSA-100165`.

### Not run

The semantic pass against a future vLLM target (`--target-vllm`) is not part of
the image gate. Its findings are review questions, not current build failures.
