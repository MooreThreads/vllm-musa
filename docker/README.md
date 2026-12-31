# Building the vLLM-MUSA image

`docker/build_image.sh` builds the vLLM plugin for Moore Threads (MUSA) GPUs into
a runnable Docker image from `docker/musa.Dockerfile`. It is the supported entry
point — it defines every setting in one place and passes them to the build as
`--build-arg`s, so the Dockerfile itself carries no hardcoded URLs or versions.

The resulting image contains:

- the MUSA runtime SDK (installed from apt),
- the MUSA/MT runtime wheels (`torch`, `torch_musa`, `tilelang_musa`,
  `apache-tvm-ffi`, and `torch_c_dlpack_ext`),
- the MATE core, `mate-mubin`, and every wrapper discovered in the pinned checkout,
- `torchada` and the other common runtime dependencies from the public index,
- a bundled `vllm-musa` wheel containing the `vllm` and `vllm_musa` import packages,
- the `vllm-rs` executable when `BUILD_VLLM_RS=1`,
- `mooncake-transfer-engine-musa`,
- `pytest`, so the repository's pytest-based validation can run directly in the
  image.

The default `vllm-openai` target starts `vllm serve` in `/vllm-workspace`.
The directory follows the upstream vLLM runtime layout, with the MUSA
repository's `examples/` and `benchmarks/` alongside `collect_env.py` and
`torch_lib_versions.txt`. The `final` target opens a shell with the same layout.
Use the `test` target for an editable checkout under `/vllm-workspace`.
The production-style `final` and `vllm-openai` targets install the bundled
wheel and do not retain the upstream source checkout.

## Prerequisites

- **Docker** on the build host.
- **Network access** from the build to:
  - the Moore Threads pip index (`MUSA_PIP_INDEX_URL`) — hosts the MUSA/MT
    wheels,
  - a public PyPI index/mirror (`PYPI_INDEX_URL`) — ordinary third-party wheels
    and the vendored vLLM's dependencies,
  - the MUSA apt source (`MUSA_APT_SOURCE`) — the runtime SDK,
  - GitHub — the pinned MATE wrapper, vendored vLLM/FlashInfer/DeepSelect clones, the Rust
    frontend's `llm-multimodal` dependency when the Rust frontend is enabled.
- A MUSA GPU is required for serving and accelerator smoke tests.

## Quick start

For v0.32.0 deployments, use the release `vllm-openai` image:

```bash
export VLLM_MUSA_IMAGE=registry.mthreads.com/mcconline/inference/vllm/vllm-openai:v0.32.0
docker pull "${VLLM_MUSA_IMAGE}"
```

The registry tag is published independently of this branch and may carry a
different dependency revision. Verify package versions before benchmarking; use
the source-built image below for exact branch parity.

To build the same serving target from source, run from the repository root:

```bash
bash docker/build_image.sh
```

## Build a vLLM-Omni image

Use [`docs/omni_compat.md`](../docs/omni_compat.md) for the compatibility
contract and use `docker/build_omni_image.sh` for the actual derived-image
build. `docker/build_image.sh` builds the vLLM-MUSA base image only.

The Omni build must start from a vLLM-MUSA image whose Python, torch, MUSA,
and pinned vLLM versions are known. Resolve and record the image digest before
building. Export Omni from a clean local checkout when reproducibility matters.

```bash
VLLM_MUSA_IMAGE=sh-harbor.mthreads.com/mcctest/vllm:<musa-tag>
VLLM_OMNI_CLONE=/path/to/vllm-omni
OMNI_REF=<omni-commit-or-ref>

bash docker/build_omni_image.sh \
  --base "${VLLM_MUSA_IMAGE}" \
  --omni-clone "${VLLM_OMNI_CLONE}" \
  --omni-ref "${OMNI_REF}" \
  --tag "vllm-omni-musa:${OMNI_REF//\//-}"
```

The script accepts a branch, tag, or commit and defaults to `origin/main`.
It records the resolved Omni commit in the image. The production target
installs the Omni wheel, and `--target test` installs Omni in editable mode.
Both targets sync this checkout's compatibility shim into the base wheel,
activate it with `install-pth`, and run the installed compatibility audit and
driverless shim verification. The resulting image inherits
`VLLM_WORKER_MULTIPROC_METHOD=spawn` from the vLLM-MUSA base.

Set `OMNI_IMAGE` to the built image tag and check the serving options with
`docker run --rm "$OMNI_IMAGE" vllm serve --omni --help`. For device selection,
model setup, and an image-generation smoke, follow the
[Qwen-Image cookbook](../docs/cookbook/qwen-image/README.md).

## Run the vLLM-MUSA base image

With the defaults, `docker/build_image.sh` produces this tag.

```
vllm-musa:ubuntu22.04_py3.12_musa_runtime_5.2_pytorch_release_2.13.0.post1_musa5.2.0
```

The release image accepts the model and engine arguments directly. This block
is self-contained; set the visible-device list explicitly through
`MUSA_VISIBLE_DEVICES`, which is authoritative for vLLM-MUSA. The Docker host
must provide the MUSA container runtime; this generic example relies on the
host's runtime configuration rather than selecting a runtime by name.

```bash
export VLLM_MUSA_IMAGE=registry.mthreads.com/mcconline/inference/vllm/vllm-openai:v0.32.0
MODEL_PATH=/path/to/model
VISIBLE_DEVICES=0
docker run --rm --privileged --ipc=host --network=host \
  --env MUSA_VISIBLE_DEVICES="${VISIBLE_DEVICES}" \
  --env MTHREADS_VISIBLE_DEVICES="${VISIBLE_DEVICES}" \
  -v "${MODEL_PATH}:${MODEL_PATH}:ro" \
  "${VLLM_MUSA_IMAGE}" "${MODEL_PATH}" --host 0.0.0.0
```

If the host does not configure a MUSA-compatible default runtime, follow the
host platform's container-runtime setup before starting the image. Keep the
MUSA visibility setting scoped to the GPUs assigned to this container.
Because these examples use `--ipc=host`, shared-memory capacity comes from the
host IPC namespace; a separate `--shm-size` setting is not applied.
Treat this as an isolated-host/test shape. The `--privileged` flag is shown for
broad host compatibility and grants wide device access. For production,
replace it with the platform's least-privilege MUSA device policy (and explicit
RDMA devices when using Mooncake); the visibility variables scope vLLM's
logical devices but do not reduce Docker privileges.

To build and run a local serving image instead of using the release image:

```bash
MODEL_PATH=/path/to/model
VISIBLE_DEVICES=0
export VLLM_MUSA_SOURCE_IMAGE=vllm-musa:v0.28.0-local
IMAGE_TAG="${VLLM_MUSA_SOURCE_IMAGE}" bash docker/build_image.sh
docker run --rm --privileged --ipc=host --network=host \
  --env MUSA_VISIBLE_DEVICES="${VISIBLE_DEVICES}" \
  --env MTHREADS_VISIBLE_DEVICES="${VISIBLE_DEVICES}" \
  -v "${MODEL_PATH}:${MODEL_PATH}:ro" \
  "${VLLM_MUSA_SOURCE_IMAGE}" "${MODEL_PATH}" --host 0.0.0.0
```

Every setting is an environment variable — override by exporting it or prefixing
the command, e.g.:

```bash
MUSA_RUNTIME_VERSION=5.2 IMAGE_TAG=vllm-musa:dev bash docker/build_image.sh
```

Any extra arguments are forwarded verbatim to `docker build`, so you can also pass
`--build-arg`, `--target`, `--no-cache`, etc.:

```bash
bash docker/build_image.sh --no-cache --build-arg http_proxy=http://proxy:8118
```

Build the shell/test target under a separate tag when arbitrary container
commands should run without overriding an entrypoint:

```bash
IMAGE_TAG=vllm-musa:test bash docker/build_image.sh --target test
```

Verify the workspace and test-runner contract with:

```bash
docker run --rm --entrypoint /bin/bash vllm-musa:test \
  -lc 'test "$PWD" = /vllm-workspace && python -m pytest --version'
```

The `test` target is the source-bearing development image. It keeps
`/vllm-workspace/third_party/vllm` and installs the editable distributions.
The default `vllm-openai` and `final` targets are production-style images.
They install the bundled `vllm-musa` wheel and do not rely on source paths
under `/vllm-workspace`.

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `BASE_IMAGE` | `ubuntu:22.04` | Base image. Point at a local/mirror image if Docker Hub is unreachable, or an `mthreads/musa:*-devel` image to reuse its runtime. |
| `UBUNTU_APT_MIRROR` | `http://mirrors.aliyun.com/ubuntu` | Ubuntu archive and security mirror used by the bootstrap apt transaction. HTTP is intentional because a minimal base image may not have `ca-certificates` yet. Override with an HTTPS or internal mirror when its CA is already trusted. |
| `PYTHON_VERSION` | `3.12` | System Python version. Only `3.12` is accepted: the torch wheels pinned in `requirements/musa_private.txt` are published for cp312 on x86_64 only. |
| `DEADSNAKES_MIRROR_URL` | empty | Optional apt mirror for the Python 3.12 packages; empty uses `ppa:deadsnakes/ppa`. |
| `DEADSNAKES_GPGKEY_URL` | empty | Signing key URL; required with `DEADSNAKES_MIRROR_URL`. |
| `GET_PIP_URL` | `https://bootstrap.pypa.io/get-pip.py` | Location of `get-pip.py` used to bootstrap pip. |
| `PIP_BOOTSTRAP_INDEX_URL` | value of `PYPI_INDEX_URL` | Index used by the pip bootstrap. |
| `MUSA_APT_SOURCE` | `https://dl.mthreads.com/repo/repository/ubuntu2204/` | apt repo for the MUSA runtime SDK. |
| `INSTALL_MUSA_STACK` | `auto` | `auto`: install the MUSA apt stack unless the base already provides `mcc`; `0`: skip (base image supplies the runtime). |
| `MUSA_RUNTIME_VERSION` | `5.2` | MUSA runtime line as `major.minor`; derives apt package names (e.g. `musa-toolkit-5-2`). |
| `MCCL_VERSION` | `2.4.0` | MCCL (collective communication library) version. |
| `MTSHMEM_VERSION` | `3.2.5.1` | mtshmem version: ships the NVSHMEM bootstrap and transport plugins (uid, ibrc, ibgda) that DeepEP dlopens from `/usr/local/mtshmem/lib`. |
| `PYPI_INDEX_URL` | `https://mirrors.ustc.edu.cn/pypi/simple` | Public index for ordinary third-party wheels **and** the vendored vLLM's dependencies. |
| `MUSA_PIP_INDEX_URL` | `https://dl.mthreads.com/repo/api/pypi/pypi/simple` | Moore Threads index for the MUSA/MT wheels. |
| `VLLM_MUSA_GIT_PROXY` | `https://gh-proxy.org/` | Mirror for the pinned source fetches that `setup.py` performs while building the image. Empty keeps the default; `0` fetches from github.com directly. |
| `MATE_REPOSITORY` | `https://github.com/MooreThreads/mate.git` | Source repository used to build the pinned MATE compatibility wrappers. The commit remains authoritative in `third_party/PINS`. |
| `MOONCAKE_VERSION` | `0.3.14` | Exact `mooncake-transfer-engine-musa` version installed from `PYPI_INDEX_URL`. The wheel provides both the Transfer Engine and the Store bindings. |
| `BUILD_VLLM_RS` | `1` | `1`: build and install the `vllm-rs` executable; `0`: omit it and skip the Rust toolchain setup. |
| `IMAGE_REPOSITORY` | `vllm-musa` | Image repository name. |
| `IMAGE_FLAVOR` | `ubuntu22.04_py<py>_musa_runtime_<ver>_pytorch_release_<torch>` | Tag flavor; `<torch>` is derived from `requirements/musa_private.txt` and sanitized for Docker tags. |
| `IMAGE_TAG` | `${IMAGE_REPOSITORY}:${IMAGE_FLAVOR}` | Full image tag. |

## Common scenarios

**Use a specific PyPI mirror** (ordinary wheels + vendored vLLM deps):

```bash
PYPI_INDEX_URL=https://<mirror>/simple bash docker/build_image.sh
```

**Build behind an HTTP proxy** (covers apt, git, and every pip step, including the
nested vLLM install):

```bash
bash docker/build_image.sh \
  --build-arg http_proxy=http://<proxy>:<port> \
  --build-arg https_proxy=http://<proxy>:<port> \
  --build-arg no_proxy=.mthreads.com
```

Keep `no_proxy=.mthreads.com` so the MUSA wheel index and apt source stay on a
direct connection.

**Docker Hub not reachable** — build from a locally-present base:

```bash
BASE_IMAGE=<local-ubuntu-22.04-image> bash docker/build_image.sh
```

**Override the MUSA runtime line**:

```bash
MUSA_RUNTIME_VERSION=5.2 MUSA_APT_SOURCE=<5.2-apt-repo> bash docker/build_image.sh
```

The prebuilt MUSA Mooncake wheel is installed after the torch and vLLM stacks.
It provides both the Transfer Engine (`mooncake.engine`) and the Store bindings
(`mooncake.store`); the image stage checks both imports. Pin a different
published build with `MOONCAKE_VERSION`; the image does not clone or compile
Mooncake source.

**Skip the Rust frontend:**

```bash
BUILD_VLLM_RS=0 bash docker/build_image.sh
```

**Build only up to the dependency layer** (installs the wheels, skips the vLLM
compile and the import verify — handy for verifying the pip install offline of a
GPU):

```bash
bash docker/build_image.sh --target vllm_musa_deps
```

## GPU access during the build

The build uses the MUSA SDK and disables device injection. Build-time checks
verify versions for packages that initialize a MUSA device at import time.
The final image enables device visibility after these checks.

## Verify the built image

```bash
docker run --rm <MUSA GPU flags> \
  --entrypoint python \
  vllm-musa:ubuntu22.04_py3.12_musa_runtime_5.2_pytorch_release_2.13.0.post1_musa5.2.0 \
  -c "import torch, torch_musa; print('musa available:', torch.musa.is_available())"
```

On a MUSA GPU you should see `musa available: True`.

Mooncake over RoCE also requires host networking and explicit RDMA device
access. See the
[container and RDMA prerequisites](../examples/disaggregated/disaggregated_serving/README.md#container-and-rdma-prerequisites)
for the documented container shape and host-runtime prerequisite.

## How it works (build stages)

`docker/musa.Dockerfile` is multi-stage:

1. **base** — base image and shell behavior only.
2. **apt_base** — generic build environment, toolchain, and Python from apt.
3. **devel** — the MUSA SDK from apt (`INSTALL_MUSA_STACK`), MUSA library paths,
   and guarded compatibility shims.
4. **vllm_musa_deps** — MUSA architecture selectors and Python dependencies,
   installed in three passes:
   1. MUSA/MT wheels from `MUSA_PIP_INDEX_URL` only (`--no-deps`),
   2. ordinary third-party wheels from `PYPI_INDEX_URL`,
   3. the MUSA wheels' remaining ordinary deps from `PYPI_INDEX_URL`.

   The split keeps MUSA-owned names such as `torch` and `torch_musa` on the
   internal index, so pip never pulls unrelated public CUDA builds.
5. **mate_packages** — checks out the immutable `MATE_COMMIT` from
   `third_party/PINS`, builds the core, `mate-mubin`, and every wrapper discovered in the checkout,
   then installs their local wheels. It also reads the complete pinned MATE metadata,
   routes MUSA-owned dependencies through the Moore Threads index and ordinary
   dependencies through public PyPI. MUBIN artifacts are downloaded and verified
   by MATE's build backend, with `MATE_MUBIN_SOURCE_DIR` available for a local cache.
6. **vllm_musa_installed** — copies the source, builds `vllm-musa` + vendored
   vLLM in editable mode, and verifies the installed dependencies.
7. **vllm_rs_build** — optionally builds the `vllm-rs` executable
   (`BUILD_VLLM_RS`) without carrying the Rust toolchain into the final image.
8. **vllm_wheel** — packages the patched vLLM source and prepared native
   extensions into the `vllm-musa` wheel.
9. **vllm_runtime** — installs the local MATE wrapper wheels and the vLLM wheel
   with its public dependencies and the
   private stack constraints, then copies the runtime workspace files.

   Building this target also runs the preceding `vllm_wheel` stage and its
   bundled-wheel verification.
10. **test** — exposes the source-bearing editable installation.
11. **mooncake** — installs the pinned `mooncake-transfer-engine-musa` wheel on
   top of the torch/vLLM stack.
12. **final** — verifies wheel ownership and dependencies, enables MUSA device
    visibility, and opens a shell by default.
13. **vllm-openai** — the default serving target, with `vllm serve` as its
   entrypoint.

The Triton `3.2.0` pin is intentional for the MUSA 5.2 stack and is maintained
independently of the PyTorch release. Validate image imports, Inductor, and
compiled serving before changing it. The wheel and editable install use the
same public runtime requirements, including NumPy below 2 and a compatible
OpenCV release.

For the reasoning behind the pip-index split and the runtime shims, see the
comments in `docker/musa.Dockerfile`.

## Installing the wheel outside the image

In the bundled runtime, `vllm --version` reports the `vllm-musa` distribution
version from `pyproject.toml` (`0.1.36` for this snapshot). To check the
upstream source instead, compare `vllm.__version__` and
`vllm._version.__commit_id__` with `VLLM_TAG` (without the leading `v`) and
`VLLM_COMMIT` in `third_party/PINS`. The published `v0.32.0` image does not
include this upgrade.

Build a source distribution with `python -m build --sdist` from a checkout or
source export. To build a wheel from the unpacked archive, prepare the MUSA SDK
and Python dependencies described in the installation guide, then run
`python -m build --wheel --no-isolation` in the unpacked directory. The wheel
build prepares the commits recorded in `third_party/PINS`.

The image build checks out `MATE_COMMIT` and builds the core, MUBIN, and every wrapper from that checkout. MATE's backend fetches and verifies the pre-generated MUBIN artifacts.

The `vllm-musa` wheel bundles both Python import packages. Install the pinned
hardware dependencies from the MUSA index first, then resolve the wheel's
public dependencies with the same pins as constraints:

```bash
python -m pip install --no-deps --index-url "${MUSA_PIP_INDEX_URL}" \
  -r requirements/musa_private.txt
python docker/build_mate_packages.py \
  --pins third_party/PINS --requirements /tmp/mate-built-requirements.txt \
  --wheel-requirements /tmp/mate-built-wheel-requirements.txt \
  --private-requirements requirements/musa_private.txt \
  --source-dir /tmp/mate-source --wheel-dir /tmp/mate-wheels
python -m pip install --no-deps --index-url "${MUSA_PIP_INDEX_URL}" \
  -r /tmp/mate-build-private-dependencies.txt
python -m pip install --no-deps --index-url "${MUSA_PIP_INDEX_URL}" \
  -r /tmp/mate-build-tilelang-dependencies.txt
python docker/install_mate_dependencies.py \
  --distribution tilelang-musa \
  --private-requirements requirements/musa_private.txt \
  --output /tmp/mate-tilelang-public-dependencies.txt
python -m pip install --index-url "${PYPI_INDEX_URL}" \
  -c requirements/common.txt \
  -r /tmp/mate-tilelang-public-dependencies.txt \
  -r /tmp/mate-build-public-dependencies.txt
python -m pip install --no-index --force-reinstall --no-deps /tmp/mate-wheels/*.whl
python -m pip install --no-deps --index-url "${MUSA_PIP_INDEX_URL}" \
  -r requirements/musa_private.txt
python -m pip install --index-url "${PYPI_INDEX_URL}" \
  -c requirements/musa_private.txt -c /tmp/mate-built-requirements.txt \
  /path/to/vllm_musa-*.whl
```

> [!NOTE]
> Production images provide both `vllm` and `vllm_musa` through the single
> `vllm-musa` distribution and do not install a separate `vllm` distribution.
> When installing third-party packages on top of `vllm-openai` or `final`,
> avoid letting pip pull an upstream CUDA `vllm` wheel from PyPI (use
> `--no-deps` or pin/filter the `vllm` requirement).

### Building for S4000

MP31 (S5000) remains the default. For S4000 use
`MTGPU_TARGET=mp_22 bash docker/build_image.sh`. The script accepts
`mp_22`, `mp22`, `22` or `2.2` and the corresponding MP31 spellings.
It sets build flags for native extensions, including those compiled with
torch_musa, and selects the MATE JIT target. MATE packages use the
`MATE_COMMIT` in `third_party/PINS`. Selecting `2.2` does not establish
MATE kernel support. Native FP8 GEMV is unavailable on MP22.

The default image flavor gains an `_mp22` suffix. Use distinct tags for
custom flavors. **The image still installs a precompiled torch_musa wheel
and S5000 MCCL.** The wheel tested reported only MP31. Build flags cannot
retarget those binaries. Prepare a derived environment before serving.

### S4000 BF16 smoke test (MP22 only)

Use Python 3.12, MUSA SDK 5.2.0 and Torch 2.13.0.post1+musa5.2.0.
To reproduce the separate torch_musa build, check out torch_musa
`e0cc0eebcad3ac5449315c2c6115ee9220c0f3b9` with its pinned submodules
and PyTorch v2.13.0. Apply the torch_musa patches to the PyTorch source
tree. Use GCC 11 for both the host compiler and the MCC toolchain.
Provide the S4000 runtime and development packages (`mccl-s4000` and
`mccl-s4000-dev`, both 2.4.0). Set `MCCL_ROOT` to their SDK prefix
and `PYTORCH_REPO_PATH` to the patched source. In the torch_musa checkout
use these settings for the wheel build.

```bash
export TORCH_MUSA_ARCH_LIST=22 GLIBCXX_USE_CXX11_ABI=1 USE_MCCL=1
export USE_KINETO=0 BUILD_TEST=0 TORCH_DEVICE_BACKEND_AUTOLOAD=0
export MCCL_INCLUDE_DIR="$MCCL_ROOT/include" MCCL_LIB_DIR="$MCCL_ROOT/lib"
export LD_LIBRARY_PATH="$MCCL_LIB_DIR:${LD_LIBRARY_PATH:-}"
python setup.py bdist_wheel
```

Install the resulting wheel separately with `pip install --no-deps
--target "$MP22_SITE" "$MP22_WHEEL"`. In the derived image put that
directory first on `PYTHONPATH` and the S4000 library directory first on
`LD_LIBRARY_PATH`. Verify that `libmusa_python.so` resolves `libmccl.so.2`
to the S4000 runtime (`libmccl.so.2.11.4`). Neither binary is supplied
here. Run the tests from the matching source checkout.

```bash
python -c 'import torch, torch_musa; assert torch.musa.device_count() == 1 and torch.musa.get_device_capability() == (2, 2) and "22" in torch.musa.get_arch_list() and torch.distributed.is_backend_available("mccl")'
python -m pytest -q -c /dev/null --noconftest tests/test_mp22_triton_kv.py
VLLM_MUSA_ROPE_STORE_HINT=default vllm serve "$MODEL_DIR" --host localhost --dtype bfloat16 --max-model-len 4096 --max-num-seqs 4 --block-size 32 --gpu-memory-utilization 0.75 --enforce-eager --no-enable-prefix-caching --generation-config vllm --attention-backend TRITON_ATTN
```

Mount Qwen3-8B read-only and set `MODEL_DIR` to its mount point. Use a single isolated S4000 and
container loopback. The default RoPE store policy can select an unsupported
MP31 instruction. This recipe selects ordinary stores and Triton explicitly.
The standard cache writer uses eight 128-thread warps on MP22, within the
1024-thread block limit. Other devices retain their original launch policy.
The smoke test covers BF16 with ordinary paged KV. It makes no claim about
MATE, FP8, multi-device execution or relative performance.
