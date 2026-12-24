#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

PYTHON_VERSION="${PYTHON_VERSION:-3.12}"
BASE_IMAGE="${BASE_IMAGE:-ubuntu:22.04}"
UBUNTU_APT_MIRROR="${UBUNTU_APT_MIRROR:-http://mirrors.aliyun.com/ubuntu}"

if [[ "${PYTHON_VERSION}" != "3.12" ]]; then
    echo "vllm-musa supports only PYTHON_VERSION=3.12 (got ${PYTHON_VERSION})" >&2
    exit 1
fi

DEADSNAKES_MIRROR_URL="${DEADSNAKES_MIRROR_URL:-}"
DEADSNAKES_GPGKEY_URL="${DEADSNAKES_GPGKEY_URL:-}"
GET_PIP_URL="${GET_PIP_URL:-https://bootstrap.pypa.io/get-pip.py}"
MUSA_APT_SOURCE="${MUSA_APT_SOURCE:-https://dl.mthreads.com/repo/repository/ubuntu2204/}"
INSTALL_MUSA_STACK="${INSTALL_MUSA_STACK:-auto}"
MUSA_RUNTIME_VERSION="${MUSA_RUNTIME_VERSION:-5.2}"
MCCL_VERSION="${MCCL_VERSION:-2.4.0}"
MTSHMEM_VERSION="${MTSHMEM_VERSION:-3.2.5.1}"

# Python package indexes. MUSA/MT wheels (torch, torch_musa, mate, MUBIN, ...)
# resolve from the internal Moore Threads index only; ordinary third-party
# wheels resolve from public PyPI. MATE compatibility wrappers are built from
# the pinned source checkout during the image build. See docker/musa.Dockerfile
# for why the two indexes are not merged.
PYPI_INDEX_URL="${PYPI_INDEX_URL:-https://mirrors.ustc.edu.cn/pypi/simple}"
PIP_BOOTSTRAP_INDEX_URL="${PIP_BOOTSTRAP_INDEX_URL:-${PYPI_INDEX_URL}}"
MUSA_PIP_INDEX_URL="${MUSA_PIP_INDEX_URL:-https://dl.mthreads.com/repo/api/pypi/pypi/simple}"

# GitHub mirror for the vendored vLLM/FlashInfer fetch performed by setup.py.
# Leave empty for setup.py's default (https://gh-proxy.org/), or set 0 to fetch
# from github.com directly.
VLLM_MUSA_GIT_PROXY="${VLLM_MUSA_GIT_PROXY:-}"
MATE_REPOSITORY="${MATE_REPOSITORY:-https://github.com/MooreThreads/mate.git}"

PYTORCH_RELEASE="$(
    awk -F'==' '/^torch==/ {gsub(/\.\*/, "", $2); print $2; exit}' \
        requirements/musa_private.txt
)"
if [[ -z "${PYTORCH_RELEASE}" ]]; then
    echo "Failed to derive PyTorch release from requirements/musa_private.txt" >&2
    exit 1
fi
PYTORCH_RELEASE_TAG="$(printf '%s' "${PYTORCH_RELEASE}" | sed 's/[^A-Za-z0-9_.-]/_/g')"

VLLM_MUSA_COMMIT="$(git rev-parse HEAD)"
VLLM_MUSA_REF="$(git describe --tags --exact-match 2>/dev/null || git branch --show-current)"
VLLM_TAG="$(awk -F= '$1 == "VLLM_TAG" {print $2; exit}' third_party/PINS)"
MATE_COMMIT="$(awk -F= '$1 == "MATE_COMMIT" {print $2; exit}' third_party/PINS)"

MOONCAKE_VERSION="${MOONCAKE_VERSION:-0.3.14}"
BUILD_VLLM_RS="${BUILD_VLLM_RS:-1}"

# Use one selector for the compiler, torch_musa and MATE.
selector="${MTGPU_TARGET:-mp_31}"
case "${selector,,}" in
    mp_31|mp31|3.1|31) target=mp_31; torch_arch=31; mate_arch=3.1; suffix="" ;;
    mp_22|mp22|2.2|22) target=mp_22; torch_arch=22; mate_arch=2.2; suffix="_mp22" ;;
    *) echo "MTGPU_TARGET must be mp_31 or mp_22" >&2; exit 2 ;;
esac
IMAGE_REPOSITORY="${IMAGE_REPOSITORY:-vllm-musa}"
IMAGE_FLAVOR="${IMAGE_FLAVOR:-ubuntu22.04_py${PYTHON_VERSION}_musa_runtime_${MUSA_RUNTIME_VERSION}_pytorch_release_${PYTORCH_RELEASE_TAG}${suffix}}"
IMAGE_TAG="${IMAGE_TAG:-${IMAGE_REPOSITORY}:${IMAGE_FLAVOR}}"

docker build \
    --network host \
    -f docker/musa.Dockerfile \
    -t "${IMAGE_TAG}" \
    --build-arg MTGPU_TARGET="${target}" \
    --build-arg TORCH_MUSA_ARCH_LIST="${torch_arch}" \
    --build-arg MATE_MUSA_ARCH_LIST="${mate_arch}" \
    --build-arg BASE_IMAGE="${BASE_IMAGE}" \
    --build-arg UBUNTU_APT_MIRROR="${UBUNTU_APT_MIRROR}" \
    --build-arg PYTHON_VERSION="${PYTHON_VERSION}" \
    --build-arg DEADSNAKES_MIRROR_URL="${DEADSNAKES_MIRROR_URL}" \
    --build-arg DEADSNAKES_GPGKEY_URL="${DEADSNAKES_GPGKEY_URL}" \
    --build-arg GET_PIP_URL="${GET_PIP_URL}" \
    --build-arg PIP_BOOTSTRAP_INDEX_URL="${PIP_BOOTSTRAP_INDEX_URL}" \
    --build-arg MUSA_APT_SOURCE="${MUSA_APT_SOURCE}" \
    --build-arg PYPI_INDEX_URL="${PYPI_INDEX_URL}" \
    --build-arg VLLM_MUSA_GIT_PROXY="${VLLM_MUSA_GIT_PROXY}" \
    --build-arg MATE_REPOSITORY="${MATE_REPOSITORY}" \
    --build-arg MATE_COMMIT="${MATE_COMMIT}" \
    --build-arg MUSA_PIP_INDEX_URL="${MUSA_PIP_INDEX_URL}" \
    --build-arg INSTALL_MUSA_STACK="${INSTALL_MUSA_STACK}" \
    --build-arg MUSA_RUNTIME_VERSION="${MUSA_RUNTIME_VERSION}" \
    --build-arg MCCL_VERSION="${MCCL_VERSION}" \
    --build-arg MTSHMEM_VERSION="${MTSHMEM_VERSION}" \
    --build-arg MOONCAKE_VERSION="${MOONCAKE_VERSION}" \
    --build-arg BUILD_VLLM_RS="${BUILD_VLLM_RS}" \
    --build-arg VLLM_MUSA_COMMIT="${VLLM_MUSA_COMMIT}" \
    --build-arg VLLM_MUSA_REF="${VLLM_MUSA_REF}" \
    --build-arg VLLM_TAG="${VLLM_TAG}" \
    "$@" \
    .
