# Installation

This page contains the detailed installation paths for vLLM-MUSA. For a
model-specific launch command, start with the [serving cookbook](cookbook/README.md).

## Requirements

- x86_64 Linux and CPython 3.12 (the pinned MUSA wheels target this
  interpreter/platform pair).
- A Moore Threads GPU with a compatible MUSA driver and toolkit.
- The upstream vLLM `v0.36.0` release pinned in `third_party/PINS` and its matching PyTorch/MUSA wheels.

The MUSA build pins PyTorch and torch_musa `2.13.0.post1+musa5.2.0` in
`requirements/musa_private.txt`. Do not substitute upstream CPU CI wheels.

## Package indexes

The install uses two package indexes:

| Index | Provides |
|---|---|
| Moore Threads | `torch`, `torch_musa`, `triton`, and the other MUSA runtime wheels in [requirements/musa_private.txt](../requirements/musa_private.txt) |
| Public PyPI | `torchada`, ordinary build/runtime dependencies, and vendored vLLM dependencies |

The image build pins one MATE commit, discovers every PEP 517 project in that checkout, builds the core, MUBIN, and all wrappers locally, and reads dependencies from the generated wheel metadata.

Install the MUSA wheels from the Moore Threads index first with `--no-deps`.
Otherwise an unpinned package such as `torch` can resolve to a public CUDA
build instead of the MUSA build.

## Container

The quickest way to start serving is the published v0.32.0 release image:

```bash
export VLLM_MUSA_IMAGE=registry.mthreads.com/mcconline/inference/vllm/vllm-openai:v0.32.0
docker pull "${VLLM_MUSA_IMAGE}"
```

The registry tag is published independently of this branch and can carry a
different dependency revision. Verify the installed package versions against
the branch pins; build and use the local image below when exact parity is
required.

The image uses `vllm serve` as its entrypoint, so pass the model path followed
by the engine arguments from the [serving cookbook](cookbook/README.md). Apply
your deployment's standard MUSA runtime and model-volume flags to
`docker run`.

To build an image from source instead, run `bash docker/build_image.sh` from
the repository root. Use `--target test` for an editable shell/test image, or
`--target final` for a shell image with the bundled wheel. Build arguments and
image compatibility notes are maintained in
[docker/README.md](../docker/README.md).

## Source install

To test the candidate, start in this branch's checkout, not the published
0.32.0 image. Verify `VLLM_TAG` and `VLLM_COMMIT` before installing the
Moore Threads wheels and then the public dependencies:

```bash
grep '^VLLM_' third_party/PINS

export MUSA_PIP_INDEX_URL=https://dl.mthreads.com/repo/api/pypi/pypi/simple
export PYPI_INDEX_URL=https://pypi.org/simple

pip install --no-deps --index-url "${MUSA_PIP_INDEX_URL}" \
  -r requirements/musa_private.txt
pip install --index-url "${PYPI_INDEX_URL}" \
  -r requirements/build.txt -r requirements/common.txt

# Build MATE core, MUBIN, and every wrapper from the pinned checkout. The
# command writes dependencies parsed from the final wheel metadata.
python docker/build_mate_packages.py \
  --pins third_party/PINS --requirements /tmp/mate-built-requirements.txt \
  --wheel-requirements /tmp/mate-built-wheel-requirements.txt \
  --private-requirements requirements/musa_private.txt \
  --source-dir /tmp/mate-source --wheel-dir /tmp/mate-wheels
python -m pip install --index-url "${MUSA_PIP_INDEX_URL}" \
  --no-deps --only-binary=:all: -r /tmp/mate-build-private-dependencies.txt
python -m pip install --index-url "${MUSA_PIP_INDEX_URL}" \
  --no-deps --only-binary=:all: -r /tmp/mate-build-tilelang-dependencies.txt
python docker/install_mate_dependencies.py \
  --distribution tilelang-musa \
  --private-requirements requirements/musa_private.txt \
  --output /tmp/mate-tilelang-public-dependencies.txt
python -m pip install --index-url "${PYPI_INDEX_URL}" \
  -r /tmp/mate-tilelang-public-dependencies.txt \
  -r /tmp/mate-build-public-dependencies.txt
python -m pip install --no-index --force-reinstall --no-deps /tmp/mate-wheels/*.whl

export PIP_INDEX_URL="${PYPI_INDEX_URL}"
pip install . --no-build-isolation -v
```

In an existing environment, upgrade torchada to the `requirements/common.txt` pin
first: `setup.py` imports `torchada.arch` at build time.

The install fetches the pinned vLLM, FlashInfer and DeepSelect commits
(without their history) from github.com, through `https://gh-proxy.org/` by default. Set
`VLLM_MUSA_GIT_PROXY=0` to fetch github.com directly, or set it to another
mirror base URL; see
[Configuration](configuration.md#third-party-source-clones).

For an editable install:

```bash
pip install -e . --no-build-isolation -v
```

This is the source-development workflow. It creates editable installs for the
MUSA package and the patched upstream checkout under `third_party/vllm`.
Production images install the bundled `vllm-musa` wheel instead.

Verify that the plugin can be imported:

```bash
python -c "from vllm_musa import musa_platform_plugin; print('MUSA plugin loaded')"
python -c "from vllm_musa.platform import mtml_available; print(mtml_available)"
```

`requirements/musa_private.txt` is the source of truth for the MUSA stack; do
not substitute a public CUDA wheel with the same package name.

## Device visibility

Set `MUSA_VISIBLE_DEVICES` before starting a server. It is the authoritative
device list used by the plugin:

```bash
export MUSA_VISIBLE_DEVICES=0
export VLLM_WORKER_MULTIPROC_METHOD=spawn
```

For ccache, native compiler selection, and build troubleshooting, see
[Configuration](configuration.md).
