# vllm-musa image for Ubuntu 22.04 and the MUSA apt stack. Release flow only --
# do not add validation-only wheel/tar download-and-extract logic here.

ARG BASE_IMAGE=ubuntu:22.04
ARG PYTHON_VERSION=3.12
# Ubuntu 22.04 (jammy) does not ship Python 3.12 in its default archive.
# Leave the PPA configurable for mirrors used by isolated build networks.
ARG DEADSNAKES_MIRROR_URL=
ARG DEADSNAKES_GPGKEY_URL=
ARG GET_PIP_URL=https://bootstrap.pypa.io/get-pip.py
ARG PIP_BOOTSTRAP_INDEX_URL=https://pypi.org/simple

FROM ${BASE_IMAGE} AS base

SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ENTRYPOINT []
# Derived serving images can enable device injection by default.
ENV MTHREADS_VISIBLE_DEVICES=void

ARG PYTHON_VERSION
ARG DEADSNAKES_MIRROR_URL
ARG DEADSNAKES_GPGKEY_URL
ARG GET_PIP_URL
ARG PIP_BOOTSTRAP_INDEX_URL

FROM base AS apt_base

ARG PYTHON_VERSION
ARG DEADSNAKES_MIRROR_URL
ARG DEADSNAKES_GPGKEY_URL
ARG GET_PIP_URL
ARG PIP_BOOTSTRAP_INDEX_URL

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    VLLM_WORKER_MULTIPROC_METHOD=spawn

RUN sed -i 's@http://archive.ubuntu.com/ubuntu/@http://mirrors.aliyun.com/ubuntu/@g' /etc/apt/sources.list

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        bash \
        build-essential \
        ca-certificates \
        ccache \
        cmake \
        curl \
        g++-12 \
        gcc-12 \
        git \
        git-lfs \
        gnupg \
        infiniband-diags \
        libcairo2-dev \
        libcurl4-openssl-dev \
        libdrm2 \
        libibverbs-dev \
        libmkl-core \
        libmkl-gnu-thread \
        libmkl-intel-lp64 \
        libnuma1 \
        libomp-dev \
        libopenblas-base \
        libopenmpi-dev \
        librdmacm-dev \
        libssl-dev \
        libstdc++-12-dev \
        libtool \
        libyaml-dev \
        lsb-release \
        lsof \
        make \
        ninja-build \
        numactl \
        openmpi-bin \
        openssh-client \
        patchelf \
        pkg-config \
        python-is-python3 \
        rdma-core \
        software-properties-common \
        unzip \
        xz-utils \
        zip && \
    rm -rf /var/lib/apt/lists/*

# Install the system interpreter directly, without uv or a virtual environment,
# and keep the image on jammy for the MUSA apt stack.
RUN if [[ "${PYTHON_VERSION}" != "3.12" ]]; then \
        echo "This image supports only PYTHON_VERSION=3.12 (got ${PYTHON_VERSION})" >&2; \
        exit 1; \
    fi && \
    if python3 -c 'import sys; raise SystemExit(0 if sys.version_info[:2] == (3, 12) else 1)' \
        >/dev/null 2>&1 && command -v pip >/dev/null 2>&1; then \
        echo "Keeping Python 3.12 from BASE_IMAGE"; \
    else \
        if [[ -n "${DEADSNAKES_MIRROR_URL}" ]]; then \
            if [[ -z "${DEADSNAKES_GPGKEY_URL}" ]]; then \
                echo "DEADSNAKES_GPGKEY_URL is required with DEADSNAKES_MIRROR_URL" >&2; \
                exit 1; \
            fi && \
            install -d -m 0755 /etc/apt/keyrings && \
            curl -fsSL "${DEADSNAKES_GPGKEY_URL}" | gpg --dearmor -o /etc/apt/keyrings/deadsnakes.gpg && \
            chmod 0644 /etc/apt/keyrings/deadsnakes.gpg && \
            printf 'deb [signed-by=/etc/apt/keyrings/deadsnakes.gpg] %s jammy main\n' \
                "${DEADSNAKES_MIRROR_URL}" > /etc/apt/sources.list.d/deadsnakes.list; \
        else \
            env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY \
                add-apt-repository -y ppa:deadsnakes/ppa; \
        fi && \
        apt-get update && \
        apt-get install -y --no-install-recommends \
            python${PYTHON_VERSION} \
            python${PYTHON_VERSION}-dev && \
        update-alternatives --install /usr/bin/python3 python3 \
            /usr/bin/python${PYTHON_VERSION} 100 && \
        update-alternatives --set python3 /usr/bin/python${PYTHON_VERSION} && \
        ln -sfn /usr/bin/python${PYTHON_VERSION}-config /usr/bin/python3-config && \
        rm -f /usr/lib/python${PYTHON_VERSION}/EXTERNALLY-MANAGED && \
        curl -fsSL --retry 5 --retry-all-errors --connect-timeout 10 \
            "${GET_PIP_URL}" -o /tmp/get-pip.py && \
        /usr/bin/python${PYTHON_VERSION} /tmp/get-pip.py \
            --index-url "${PIP_BOOTSTRAP_INDEX_URL}" && \
        rm -f /tmp/get-pip.py && \
        ln -sfn /usr/local/bin/pip${PYTHON_VERSION} /usr/local/bin/pip && \
        ln -sfn /usr/local/bin/pip${PYTHON_VERSION} /usr/local/bin/pip3; \
    fi && \
    python --version && \
    python3 --version && \
    pip --version && \
    python -c 'import sys; assert sys.version_info[:2] == (3, 12); assert sys.prefix == sys.base_prefix; print("PASS system-python", sys.executable)' && \
    rm -rf /var/lib/apt/lists/*

# The MUSA PyTorch wheel links MKL with .so.2 sonames. Ubuntu 22.04 apt
# ships the same logical MKL components without that suffix.
RUN ln -sf /usr/lib/x86_64-linux-gnu/libmkl_intel_lp64.so \
        /usr/lib/x86_64-linux-gnu/libmkl_intel_lp64.so.2 && \
    ln -sf /usr/lib/x86_64-linux-gnu/libmkl_gnu_thread.so \
        /usr/lib/x86_64-linux-gnu/libmkl_gnu_thread.so.2 && \
    ln -sf /usr/lib/x86_64-linux-gnu/libmkl_core.so \
        /usr/lib/x86_64-linux-gnu/libmkl_core.so.2 && \
    ldconfig

FROM apt_base AS devel

ARG MUSA_APT_SOURCE=https://dl.mthreads.com/repo/repository/ubuntu2204/
ARG INSTALL_MUSA_STACK=auto
ARG MUSA_RUNTIME_VERSION=5.2
ARG MCCL_VERSION=2.4.0
# mthreads-mtml lacks a runtime-suffixed package, so pin it by version.
ARG MUSA_MTML_VERSION=2.4.1
# mtshmem ships the NVSHMEM bootstrap and transport plugins (uid, ibrc, ibgda)
# that DeepEP dlopens by name from /usr/local/mtshmem/lib. Pinned by version for
# the same reason as mthreads-mtml.
ARG MTSHMEM_VERSION=3.2.5.1

ENV MUSA_HOME=/usr/local/musa
ENV PATH=/usr/local/mtshmem/bin:${MUSA_HOME}/bin:${MUSA_HOME}/mudnn/bin:${PATH}
ENV LD_LIBRARY_PATH=/usr/local/mtshmem/lib:${MUSA_HOME}/lib:${MUSA_HOME}/mudnn/lib:/usr/local/lib

# Install the MUSA stack from the apt source. MUSA_RUNTIME_VERSION (major.minor,
# e.g. 5.2) is the single version selector and derives the "-5-2" package suffix.
RUN printf 'deb [trusted=true] %s jammy main\n' "${MUSA_APT_SOURCE}" \
        > /etc/apt/sources.list.d/musa.list && \
    if [[ "${INSTALL_MUSA_STACK}" == "0" ]]; then \
        echo "Skipping MUSA apt stack install because INSTALL_MUSA_STACK=0"; \
        exit 0; \
    fi && \
    if [[ "${INSTALL_MUSA_STACK}" == "auto" ]] && command -v mcc >/dev/null 2>&1; then \
        echo "Keeping MUSA stack from BASE_IMAGE"; \
        mcc --version || true; \
        exit 0; \
    fi && \
    apt-get update && \
    if [[ "${MUSA_RUNTIME_VERSION}" =~ ^([0-9]+)\.([0-9]+)(\.|$) ]]; then \
        runtime_major="${BASH_REMATCH[1]}"; \
        runtime_minor="${BASH_REMATCH[2]}"; \
        runtime_suffix="${runtime_major}-${runtime_minor}"; \
    else \
        echo "MUSA_RUNTIME_VERSION must start with <major>.<minor>, got ${MUSA_RUNTIME_VERSION}" >&2; \
        exit 1; \
    fi && \
    resolve_apt_package() { \
        local logical="$1"; \
        local versions="$2"; \
        local allow_unversioned="$3"; \
        shift 3; \
        local spec=""; \
        local version pkg found_version; \
        for version in ${versions}; do \
            for pkg in "$@"; do \
                if ! apt-cache show "${pkg}" >/dev/null 2>&1; then \
                    continue; \
                fi; \
                found_version="$(apt-cache madison "${pkg}" | awk -v w="${version}" '$3 ~ "^" w "([-+~:]|$)" && ex=="" {ex=$3} $3 ~ "^" w "[.]" && pf=="" {pf=$3} END {print (ex!="" ? ex : pf)}')"; \
                if [[ -n "${found_version}" ]]; then \
                    spec="${pkg}=${found_version}"; \
                    break 2; \
                fi; \
            done; \
        done; \
        if [[ -z "${spec}" && "${allow_unversioned}" == "1" ]]; then \
            for pkg in "$@"; do \
                if apt-cache show "${pkg}" >/dev/null 2>&1; then \
                    spec="${pkg}"; \
                    break; \
                fi; \
            done; \
        fi; \
        if [[ -z "${spec}" ]]; then \
            echo "No apt package found for ${logical} with versions [${versions}]; checked: $*" >&2; \
            return 1; \
        fi; \
        echo "${spec}"; \
    } && \
    # Pin the whole MUSA stack to the runtime line and install it in ONE apt
    # transaction: the source now mixes 5.1.0/5.2.0 builds, so an unversioned or
    # per-package install can split it across /usr/local/musa-5.1 and -5.2. The
    # runtime suffix pins most packages; the rest are pinned by version. Entry
    # format: "logical|version-prefixes|candidate,packages" (empty prefixes take
    # the name as-is, else matched against apt-cache madison -- an exact version
    # match wins over a longer one, while a line prefix like 5.1 matches 5.1.0).
    # TODO: replace mccl-s5000 with generic mccl once MCCL ships a unified package.
    musa_pkg_defs=( \
        "musa-toolkit||musa-toolkit-${runtime_suffix}" \
        "musa-toolkit-config||musa-toolkit-${runtime_suffix}-config-common" \
        "mtcc||mtcc-${runtime_suffix}" \
        "musa-musart||musa-musart-${runtime_suffix}" \
        "musa-mupti||musa-mupti-${runtime_suffix}" \
        "musa-mualg||musa-mualg-${runtime_suffix}" \
        "musa-muthrust||musa-muthrust-${runtime_suffix}" \
        "libmublas||libmublas-${runtime_suffix}" \
        "libmufft||libmufft-${runtime_suffix}" \
        "libmupp||libmupp-${runtime_suffix}" \
        "libmurand||libmurand-${runtime_suffix}" \
        "libmusparse||libmusparse-${runtime_suffix}" \
        "libmusolver||libmusolver-${runtime_suffix}" \
        "libmublaslt||libmublaslt-${runtime_suffix}" \
        "libmthreads-compute|${MUSA_RUNTIME_VERSION}|libmthreads-compute" \
        "libmudnn3||libmudnn3-musa-${runtime_suffix},libmudnn3-musa-${runtime_major}" \
        "libmudnn3-dev||libmudnn3-dev-musa-${runtime_suffix},libmudnn3-musa-${runtime_major}-dev" \
        "libmthreads-mtml|${MUSA_MTML_VERSION}|libmthreads-mtml" \
        "mccl-s5000|${MCCL_VERSION}|mccl-s5000" \
        "mtshmem|${MTSHMEM_VERSION}|mtshmem" \
    ) && \
    musa_specs=() && \
    for musa_def in "${musa_pkg_defs[@]}"; do \
        IFS='|' read -r musa_logical musa_versions musa_pkgs <<< "${musa_def}"; \
        IFS=',' read -r -a musa_pkg_arr <<< "${musa_pkgs}"; \
        if [[ -n "${musa_versions}" ]]; then musa_allow_unv=0; else musa_allow_unv=1; fi; \
        musa_spec="$(resolve_apt_package "${musa_logical}" "${musa_versions}" "${musa_allow_unv}" "${musa_pkg_arr[@]}")" || exit 1; \
        echo "Pinning ${musa_logical}: ${musa_spec}"; \
        musa_specs+=("${musa_spec}"); \
    done && \
    apt-get install -y --allow-downgrades --no-install-recommends "${musa_specs[@]}" && \
    printf '%s\n' \
        "${MUSA_HOME}/lib" \
        "${MUSA_HOME}/mudnn/lib" \
        "/usr/local/mtshmem/lib" \
        "/usr/lib/x86_64-linux-gnu" \
        > /etc/ld.so.conf.d/musa-runtime.conf && \
    ldconfig && \
    rm -rf /var/lib/apt/lists/*

# Point /usr/local/musa at whichever /usr/local/musa-* dir actually holds the
# runtime library (libmusart.so.5.*) and register the MUSA lib dirs, in case a
# base image aimed the symlink at a toolkit-less dir. This is a no-op on a
# correctly set-up base.
RUN real_lib="$(ls /usr/local/musa-*/lib/libmusart.so.5.* 2>/dev/null | sort -V | tail -1)"; \
    if [ -n "${real_lib}" ]; then \
        musa_dir="$(readlink -f "$(dirname "${real_lib}")/..")"; \
        if [ "$(readlink -f /usr/local/musa 2>/dev/null)" != "${musa_dir}" ]; then \
            ln -sfn "${musa_dir}" /usr/local/musa; \
            echo "musa-path: repointed /usr/local/musa -> ${musa_dir}"; \
        fi; \
    fi; \
    { echo "${MUSA_HOME}/lib"; \
      echo "${MUSA_HOME}/mudnn/lib"; \
      for d in /usr/local/musa-*/lib /usr/local/musa-*/mudnn/lib; do \
          [ -d "$d" ] && echo "$d"; \
      done; \
      echo /usr/local/mtshmem/lib; \
      echo /usr/lib/x86_64-linux-gnu; } \
      > /etc/ld.so.conf.d/musa-runtime.conf; \
    ldconfig

FROM devel AS vllm_musa_deps

# These architecture selectors are consumed only after the MUSA Python stack
# is installed. Keep them out of base/apt/devel, but retain them in the final
# image because the vllm-musa JIT uses MATE_MUSA_ARCH_LIST at runtime.
# torch_musa uses "31"; MATE parses dotted arch tokens such as "3.1".
ENV MTGPU_TARGET=mp_31 \
    TORCH_MUSA_ARCH_LIST=31 \
    MATE_MUSA_ARCH_LIST=3.1

# vllm-musa Python deps, installed before the source copy so the layers cache.
# Split across two indexes (per the MUSA release_5.2.0 wheel guide):
#   * PYPI_INDEX_URL (public PyPI): build tools, common.txt runtime deps,
#     transformers, and the MUSA wheels' ordinary deps.
#   * MUSA_PIP_INDEX_URL (internal MT index): the binary MUSA/MT wheels pinned
#     in requirements/musa_private.txt (torch, torch_musa, ...).
#     MATE, MUBIN, and all compatibility wrappers are built from the pinned
#     source checkout in the next stage.
# Some MUSA names (torch, mate, apache-tvm-ffi) also exist on public PyPI, so the
# two indexes must never be merged into one resolve or pip may pick the wrong
# (CUDA/CPU) wheel. URLs live only in docker/build_image.sh and come in as build
# args; a bare `docker build` must supply --build-arg PYPI_INDEX_URL and
# MUSA_PIP_INDEX_URL.
ARG PYPI_INDEX_URL
ARG MUSA_PIP_INDEX_URL

ENV PIP_CACHE_DIR=/root/.cache/pip \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# A prebuilt serving image can carry an editable checkout and overlapping
# distribution records. Uninstall both before copying the current sources.
RUN cd /tmp && python -m pip uninstall -y vllm vllm-musa && \
    rm -rf /vllm-workspace

COPY requirements/ /tmp/vllm-runtime-requirements/requirements/
WORKDIR /tmp/vllm-runtime-requirements

# 1. MUSA/MT wheels from the internal index only, FIRST and --no-deps (their
#    ordinary deps come in steps 2-3). MUSA torch must land before the public
#    phase: torchada/transformers declare an unpinned `torch`, so a public-first
#    resolve would pull public CUDA torch and the multi-GB nvidia-cuda-* stack.
RUN python -m pip install \
        --no-deps \
        --only-binary=:all: \
        --index-url "${MUSA_PIP_INDEX_URL}" \
        -r requirements/musa_private.txt

# 2. Ordinary third-party wheels from public PyPI: build tools, common.txt, and
#    musa.txt's direct pins (transformers). Pycairo satisfies apt's PyGObject.
RUN musa_public_extras="$(grep -vE '^[[:space:]]*(#|-r[[:space:]]|--|$)' requirements/musa.txt || true)" && \
    PIP_INDEX_URL="${PYPI_INDEX_URL}" python -m pip install \
        -r requirements/build.txt \
        -r requirements/common.txt \
        -r requirements/test.txt \
        pycairo \
        ${musa_public_extras}

# 3. Fill in the MUSA wheels' ordinary deps (sympy, networkx, ...) from public
#    PyPI. Step 1 already pinned every MUSA wheel, so none are re-resolved here.
RUN PIP_INDEX_URL="${PYPI_INDEX_URL}" python -m pip install \
        -r requirements/musa_private.txt

# Build every MATE wheel, including MUBIN, from the exact source commit
# recorded in third_party/PINS. MATE's own backend downloads and verifies
# pre-generated MUBIN artifacts, or reads them from MATE_MUBIN_SOURCE_DIR.
# This stage keeps the source checkout out of the runtime source tree.
FROM vllm_musa_deps AS mate_packages

ARG MATE_REPOSITORY=https://github.com/MooreThreads/mate.git
ARG VLLM_MUSA_GIT_PROXY
ARG PYPI_INDEX_URL
ARG MUSA_PIP_INDEX_URL

COPY third_party/PINS /tmp/vllm-musa-pins/PINS
COPY docker/build_mate_packages.py docker/install_mate_dependencies.py \
     build_utils/git_proxy.py /tmp/vllm-musa-mate-build/
RUN MATE_REPOSITORY="${MATE_REPOSITORY}" \
    VLLM_MUSA_GIT_PROXY="${VLLM_MUSA_GIT_PROXY}" \
    python /tmp/vllm-musa-mate-build/build_mate_packages.py \
        --pins /tmp/vllm-musa-pins/PINS \
        --requirements /tmp/mate-built-requirements.txt \
        --wheel-requirements /tmp/mate-built-wheel-requirements.txt \
        --private-requirements /tmp/vllm-runtime-requirements/requirements/musa_private.txt \
        --source-dir /tmp/mate-source \
        --wheel-dir /tmp/mate-wheels && \
    python -m pip install \
        --no-deps \
        --only-binary=:all: \
        --index-url "${MUSA_PIP_INDEX_URL}" \
        -c /tmp/vllm-runtime-requirements/requirements/musa_private.txt \
        -r /tmp/mate-build-private-dependencies.txt && \
    if [ ! -s /tmp/mate-build-tilelang-dependencies.txt ]; then \
        echo "MATE metadata has no tilelang-musa dependency"; \
    else \
        python -m pip install \
            --no-deps \
            --only-binary=:all: \
            --index-url "${MUSA_PIP_INDEX_URL}" \
            -r /tmp/mate-build-tilelang-dependencies.txt && \
        python /tmp/vllm-musa-mate-build/install_mate_dependencies.py \
            --distribution tilelang-musa \
            --private-requirements /tmp/vllm-runtime-requirements/requirements/musa_private.txt \
            --output /tmp/mate-tilelang-public-dependencies.txt && \
        PIP_INDEX_URL="${PYPI_INDEX_URL}" python -m pip install \
            --only-binary=:all: \
            -r /tmp/mate-tilelang-public-dependencies.txt; \
    fi && \
    PIP_INDEX_URL="${PYPI_INDEX_URL}" python -m pip install \
        --only-binary=:all: \
        -r /tmp/mate-build-public-dependencies.txt && \
    python -m pip install --no-deps --no-cache-dir /tmp/mate-wheels/*.whl

# MATE <0.2.6 emits invalid FX code for boolean augmented assignment.
COPY docker/patches/apply_mate_dynamo_bool_patch.py \
     docker/patches/mate-dynamo-bool-augassign.patch \
     /tmp/vllm-musa-mate-patch/
RUN python /tmp/vllm-musa-mate-patch/apply_mate_dynamo_bool_patch.py && \
    rm -rf /tmp/vllm-musa-mate-patch

FROM mate_packages AS vllm_musa_installed

# setup.py installs the vendored vLLM editable with --no-deps. The outer
# vllm-musa distribution supplies the shared runtime requirements.
ARG PYPI_INDEX_URL
# The vendored vLLM/FlashInfer fetch goes through a GitHub mirror by default.
# An empty value keeps that default; pass 0 to fetch from github.com directly.
ARG VLLM_MUSA_GIT_PROXY
ENV PIP_INDEX_URL=${PYPI_INDEX_URL}
ENV VLLM_MUSA_GIT_PROXY=${VLLM_MUSA_GIT_PROXY}
ENV MATE_WHEEL_REQUIREMENTS_FILE=/tmp/mate-built-wheel-requirements.txt

WORKDIR /vllm-workspace
COPY . /vllm-workspace
# Before the native build: the arch variables above must name one arch from
# torchada's table, each spelled for its reader.
RUN python docker/check_musa_arch_env.py
RUN python -m pip install \
        -e . --no-build-isolation \
        -c requirements/musa_private.txt \
        -c /tmp/mate-built-requirements.txt -v

RUN python docker/verify_installed_dependencies.py && python -m pip check && \
    cd /tmp && \
    python /vllm-workspace/tests/packaging/verify_install.py --mode editable

# Build vllm-rs from the vLLM tree cloned and patched by vllm-musa setup.py,
# while keeping the Rust toolchain out of the runtime image.
FROM vllm_musa_installed AS vllm_rs_build

ARG BUILD_VLLM_RS=1

RUN if [[ "${BUILD_VLLM_RS}" == "1" ]]; then \
        curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | \
            sh -s -- -y --profile minimal --default-toolchain none; \
    elif [[ "${BUILD_VLLM_RS}" == "0" ]]; then \
        echo "Skipping Rust toolchain install because BUILD_VLLM_RS=0"; \
    else \
        echo "Unsupported BUILD_VLLM_RS=${BUILD_VLLM_RS}" >&2; \
        exit 1; \
    fi

ENV PATH=/root/.cargo/bin:${PATH}
ENV CARGO_BUILD_JOBS=4
ENV CARGO_NET_GIT_FETCH_WITH_CLI=true \
    CARGO_NET_RETRY=10

COPY docker/cargo-config.toml /root/.cargo/config.toml

RUN mkdir -p /tmp/vllm-rs-artifacts && \
    printf '%s\n' "${BUILD_VLLM_RS}" > /tmp/vllm-rs-artifacts/build-mode && \
    if [[ "${BUILD_VLLM_RS}" == "1" ]]; then \
        cd /vllm-workspace/third_party/vllm && \
        bash tools/build_rust.sh && \
        install -Dm755 vllm/vllm-rs /tmp/vllm-rs-artifacts/vllm-rs; \
    else \
        echo "Skipping vllm-rs build because BUILD_VLLM_RS=0"; \
    fi

# Turn the patched, compiled source tree into one self-contained wheel. The
# Rust artifacts are copied into the vendored vLLM package before the wheel is
# built, so the runtime stage does not need the source checkout. The source
# stage has already built the native extension modules. The build hook
# reuses those files instead of compiling them a second time.
FROM vllm_rs_build AS vllm_wheel

RUN mkdir -p /tmp/vllm-wheel && \
    mkdir -p /vllm-workspace/third_party/vllm/vllm /vllm-workspace/vllm_musa && \
    test -n "$(find /vllm-workspace/third_party/vllm/vllm -maxdepth 1 -name '_C*.so' -print -quit)" && \
    test -n "$(find /vllm-workspace/vllm_musa -maxdepth 1 -name '_C*.so' -print -quit)" && \
    if [[ "${BUILD_VLLM_RS}" == "1" ]]; then \
        install -Dm755 /tmp/vllm-rs-artifacts/vllm-rs \
            /vllm-workspace/third_party/vllm/vllm/vllm-rs; \
    fi && \
    VLLM_MUSA_REUSE_PREBUILT=1 \
        python -m build --wheel --no-isolation --outdir /tmp/vllm-wheel && \
    rust_check=() && \
    if [[ "${BUILD_VLLM_RS}" == "1" ]]; then rust_check+=(--require-rust); fi && \
    python tests/packaging/verify_bundled_wheel.py "${rust_check[@]}" /tmp/vllm-wheel/*.whl

# Install the prebuilt MUSA wheel after torch/vllm-musa so Mooncake integrations
# can import the installed accelerator stack. The wheel provides both the
# Transfer Engine and the Store bindings, so the stage check imports both.
# Device visibility remains unset; the final image enables it below.
FROM vllm_musa_deps AS vllm_runtime

ARG PYPI_INDEX_URL

WORKDIR /vllm-workspace
COPY --from=mate_packages /tmp/mate-wheels/ /tmp/mate-wheels/
COPY --from=mate_packages /tmp/mate-built-requirements.txt /tmp/mate-built-requirements.txt
COPY --from=mate_packages /tmp/mate-built-wheel-requirements.txt /tmp/mate-built-wheel-requirements.txt
ENV MATE_WHEEL_REQUIREMENTS_FILE=/tmp/mate-built-wheel-requirements.txt
COPY --from=mate_packages /tmp/mate-build-private-dependencies.txt /tmp/mate-build-private-dependencies.txt
COPY --from=mate_packages /tmp/mate-build-tilelang-dependencies.txt /tmp/mate-build-tilelang-dependencies.txt
COPY --from=mate_packages /tmp/mate-build-public-dependencies.txt /tmp/mate-build-public-dependencies.txt
COPY docker/install_mate_dependencies.py /tmp/install_mate_dependencies.py
RUN python -m pip install --no-deps --no-cache-dir /tmp/mate-wheels/*.whl && \
    python -m pip install \
        --no-deps \
        --only-binary=:all: \
        --index-url "${MUSA_PIP_INDEX_URL}" \
        -c /tmp/vllm-runtime-requirements/requirements/musa_private.txt \
        -r /tmp/mate-build-private-dependencies.txt && \
    if [ ! -s /tmp/mate-build-tilelang-dependencies.txt ]; then \
        echo "MATE metadata has no tilelang-musa dependency"; \
    else \
        python -m pip install \
            --no-deps \
            --only-binary=:all: \
            --index-url "${MUSA_PIP_INDEX_URL}" \
            -r /tmp/mate-build-tilelang-dependencies.txt && \
        python /tmp/install_mate_dependencies.py \
            --distribution tilelang-musa \
            --private-requirements /tmp/vllm-runtime-requirements/requirements/musa_private.txt \
            --output /tmp/mate-tilelang-public-dependencies.txt && \
        PIP_INDEX_URL="${PYPI_INDEX_URL}" python -m pip install \
            --only-binary=:all: \
            -r /tmp/mate-tilelang-public-dependencies.txt; \
    fi && \
    PIP_INDEX_URL="${PYPI_INDEX_URL}" python -m pip install \
        --only-binary=:all: \
        -r /tmp/mate-build-public-dependencies.txt && \
    rm -rf /tmp/mate-wheels /tmp/mate-build-private-dependencies.txt \
        /tmp/mate-build-tilelang-dependencies.txt /tmp/mate-tilelang-public-dependencies.txt \
        /tmp/mate-build-public-dependencies.txt /tmp/mate-build-dependencies.txt
COPY docker/patches/apply_mate_dynamo_bool_patch.py \
     docker/patches/mate-dynamo-bool-augassign.patch \
     /tmp/vllm-musa-mate-patch/
RUN python /tmp/vllm-musa-mate-patch/apply_mate_dynamo_bool_patch.py && \
    rm -rf /tmp/vllm-musa-mate-patch
COPY --from=vllm_wheel /tmp/vllm-wheel/ /tmp/vllm-wheel/
COPY docker/verify_installed_dependencies.py /tmp/verify_installed_dependencies.py

RUN python -m pip install \
        --no-cache-dir \
        --index-url "${PYPI_INDEX_URL}" \
        -c /tmp/vllm-runtime-requirements/requirements/musa_private.txt \
        -c /tmp/mate-built-requirements.txt \
        /tmp/vllm-wheel/*.whl && \
    VLLM_MUSA_REQUIREMENTS_ROOT=/tmp/vllm-runtime-requirements \
        python /tmp/verify_installed_dependencies.py && \
    rm -rf /tmp/vllm-wheel /tmp/verify_installed_dependencies.py /tmp/vllm-runtime-requirements

# Use the upstream runtime layout for the examples and benchmarks maintained
# in this repository. The root helper includes MUSA driver and SDK diagnostics.
COPY examples/ /vllm-workspace/examples/
# Both Mooncake launchers use this proxy from the pinned upstream checkout.
COPY --from=vllm_musa_installed \
     /vllm-workspace/third_party/vllm/examples/disaggregated/mooncake_connector/mooncake_connector_proxy.py \
     /vllm-workspace/examples/disaggregated/mooncake_connector/mooncake_connector_proxy.py
COPY benchmarks/ /vllm-workspace/benchmarks/
COPY --from=vllm_musa_installed /vllm-workspace/vllm_musa/collect_env.py \
     /vllm-workspace/collect_env.py
RUN python -c 'import importlib.metadata as m; from pathlib import Path; names=("torch", "torchvision", "torchaudio"); available={d.metadata["Name"].lower() for d in m.distributions()}; lines=[f"{name}=={m.version(name)}" for name in names if name in available]; Path("/vllm-workspace/torch_lib_versions.txt").write_text(chr(10).join(lines)+chr(10))'

# Keep the source-bearing target available for CI and debugging without making
# it the implicit target of `docker build`. Docker uses the last stage as its
# default, so the serving target must remain last.
FROM vllm_musa_installed AS test

WORKDIR /vllm-workspace
ENV MTHREADS_VISIBLE_DEVICES=all

CMD ["/bin/bash"]

FROM vllm_runtime AS mooncake

ARG MOONCAKE_VERSION=0.3.14
ARG PYPI_INDEX_URL

RUN python -m pip install \
        --no-cache-dir \
        --only-binary=:all: \
        --index-url "${PYPI_INDEX_URL}" \
        "mooncake-transfer-engine-musa==${MOONCAKE_VERSION}" && \
    MOONCAKE_VERSION="${MOONCAKE_VERSION}" python -c 'import os; from importlib.metadata import version; from mooncake.engine import TransferEngine; from mooncake.store import MooncakeDistributedStore; actual = version("mooncake-transfer-engine-musa"); expected = os.environ["MOONCAKE_VERSION"]; assert actual == expected, (actual, expected); print(f"PASS mooncake-transfer-engine-musa version={actual} transfer_engine={TransferEngine.__name__} store={MooncakeDistributedStore.__name__}")'

FROM mooncake AS final

ARG BUILD_VLLM_RS=1
ARG MOONCAKE_VERSION=0.3.14

# Match the upstream vLLM runtime-image workspace contract. Python packages
# are installed in site-packages, so this directory contains no editable
# source checkout in the production image.
WORKDIR /vllm-workspace

COPY tests/packaging/verify_install.py /tmp/verify_vllm_install.py
RUN python -m pip check && \
    python /tmp/verify_vllm_install.py --mode bundled && \
    rm /tmp/verify_vllm_install.py && \
    if [[ "${BUILD_VLLM_RS}" == "1" ]]; then \
        VLLM_USE_RUST_FRONTEND=1 python -c 'from pathlib import Path; from vllm import envs; path = Path(envs.VLLM_RUST_FRONTEND_PATH); assert path.is_file(), f"missing vllm-rs binary: {path}"; print(f"PASS packaged vllm-rs path={path}")'; \
    fi

RUN rm -rf \
        /root/.cache/pip \
        /root/.cache/vllm-musa \
        /tmp/pip-*

ARG VLLM_MUSA_COMMIT
ARG VLLM_MUSA_REF
ARG VLLM_TAG

LABEL org.opencontainers.image.source="https://github.com/MooreThreads/vllm-musa" \
      org.opencontainers.image.revision="${VLLM_MUSA_COMMIT}" \
      org.opencontainers.image.version="${VLLM_MUSA_REF}" \
      com.mthreads.vllm.version="${VLLM_TAG}" \
      com.mthreads.vllm-musa.mooncake-version="${MOONCAKE_VERSION}"

ENV MTHREADS_VISIBLE_DEVICES=all
CMD ["/bin/bash"]

FROM final AS vllm-openai

ENTRYPOINT ["vllm", "serve"]
