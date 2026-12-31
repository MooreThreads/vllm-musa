# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import importlib.util
import os
import platform
import shutil
import subprocess
import sys
import time
import types
from pathlib import Path

root = Path(__file__).parent.resolve()
sys.path.insert(0, str(root))

from setuptools import setup  # noqa: E402
from setuptools.command.build_py import build_py  # noqa: E402

from build_utils.build_info import write_build_info  # noqa: E402
from build_utils.bundle_vllm import (  # noqa: E402
    bundle_vllm_package,
    find_prebuilt_extensions,
)
from build_utils.ccache import configure_compiler_cache  # noqa: E402
from build_utils.git_proxy import (  # noqa: E402
    PROXY_ENV,
    candidate_commands,
    resolve_proxy,
    resolve_stall_s,
)

third_party = Path("third_party")
arch = platform.machine().lower()


def _read_pins():
    """Read third_party/PINS (KEY=VALUE, no parser dependency). Shared with
    Makefile.sync so the build and patch-gen pins can't desync."""
    pins = {}
    pins_path = root / "third_party" / "PINS"
    for line in pins_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        pins[key.strip()] = value.split("#", 1)[0].strip()
    return pins


_PINS = _read_pins()


def _read_requirements(filename, seen=None):
    """Read pip requirements files with local -r includes."""
    requirements_dir = root / "requirements"
    path = requirements_dir / filename
    seen = set() if seen is None else seen
    if path in seen:
        return []
    seen.add(path)

    requirements = []
    for raw_line in path.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if " #" in line:
            line = line.split(" #", 1)[0].strip()
        if line.startswith("--"):
            continue
        if line.startswith("-r "):
            requirements.extend(_read_requirements(line.split(maxsplit=1)[1], seen))
        else:
            requirements.append(line)
    return requirements


def _runtime_requirements() -> list[str]:
    return _read_requirements("common.txt") + _read_requirements(
        "vllm_runtime_transitive.txt"
    )


def _musa_requirements() -> list[str]:
    """Return MUSA pins plus the image-local MATE wheel cohort.

    The MATE cohort is generated from the pinned checkout by the Docker build
    and passed through ``MATE_WHEEL_REQUIREMENTS_FILE``. A normal source build
    keeps the public wheel independent of a MATE checkout.
    """
    requirements = _read_requirements("musa_private.txt")
    generated_path = os.environ.get("MATE_WHEEL_REQUIREMENTS_FILE")
    if generated_path:
        generated_file = Path(generated_path)
        if not generated_file.is_file():
            raise FileNotFoundError(generated_file)
        requirements.extend(
            line.strip()
            for line in generated_file.read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    return list(dict.fromkeys(requirements))


# The sdist frontend runs egg_info before sdist. Both commands can use the
# public build-system dependencies and MANIFEST.in without loading Torch.
if sys.argv[1:2] in (["egg_info"], ["sdist"]) and not {
    "build",
    "build_ext",
    "bdist_wheel",
    "editable_wheel",
    "install",
    "develop",
}.intersection(sys.argv[2:]):
    setup(include_package_data=False, install_requires=_runtime_requirements())
    sys.exit(0)

# isort: off
_musa_spec = importlib.util.find_spec("torch_musa")
if _musa_spec and _musa_spec.origin:
    os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    os.environ["TORCHADA_PLATFORM"] = "cpu"

import torchada  # noqa: E402
import torch  # noqa: E402

if _musa_spec and _musa_spec.origin:
    torch.version.musa = torch.__version__.partition("+musa")[2] or "unknown"
    torch.musa = types.SimpleNamespace(is_available=lambda: False)
    os.environ["TORCHADA_PLATFORM"] = "musa"
    shim = types.ModuleType("torch_musa")
    shim.__file__ = _musa_spec.origin
    shim.__path__ = _musa_spec.submodule_search_locations
    sys.modules["torch_musa"] = shim
    torchada.detect_platform.cache_clear()
    from torchada.utils.cpp_extension import (  # noqa: E402
        _apply_musa_patches,
        _create_musa_extension,
        _get_build_extension_class,
    )

    _apply_musa_patches()
    CUDAExtension = _create_musa_extension
    BuildExtension = _get_build_extension_class()
else:
    from torch.utils.cpp_extension import BuildExtension, CUDAExtension  # noqa: E402

# isort: on
configure_compiler_cache(root)

# pip runs an editable install (pip install -e .) through one of these commands.
_is_editable_install = bool({"develop", "editable_wheel"}.intersection(sys.argv[1:]))

if _is_editable_install:
    Path("vllm").mkdir(exist_ok=True)


def copy_vllm_extensions_to_clone(target_dir):
    """Copy the built vllm.* .so into the editable vLLM clone -- setuptools writes
    them to repo/vllm/ or build/lib*/vllm/, not the clone, so without this
    `import vllm._C` breaks. No-op until the clone + .so exist."""
    target_dir = Path(target_dir)
    if not target_dir.is_dir():
        return
    candidates = sorted(
        (
            d
            for d in (Path("vllm"), *Path().glob("build/lib*/vllm"))
            if d.is_dir() and d.resolve() != target_dir.resolve()
        ),
        key=lambda d: d.stat().st_mtime,
        reverse=True,
    )
    for src in candidates:
        sos = list(src.glob("*.so"))
        if sos:
            for so in sos:
                shutil.copy2(so, target_dir)
            break


class _RepoInfo:
    """Configuration for a third-party git repository."""

    def __init__(self, name, git_repository, git_tag):
        self.name = name
        self.git_repository = git_repository
        self.git_tag = git_tag
        self.source_dir = third_party / name


_VLLM_REPO = _RepoInfo(
    name="vllm",
    git_repository="https://github.com/vllm-project/vllm.git",
    git_tag=_PINS.get("VLLM_COMMIT", _PINS["VLLM_TAG"]),
)

_FLASHINFER_REPO = _RepoInfo(
    name="flashinfer",
    git_repository="https://github.com/flashinfer-ai/flashinfer.git",
    git_tag=_PINS["FLASHINFER_COMMIT"],
)

_DEEPSELECT_REPO = _RepoInfo(
    name="deepselect",
    git_repository="https://github.com/MooreThreads/DeepSelect.git",
    git_tag=_PINS["DEEPSELECT_COMMIT"],
)

# The mutlass headers DeepSelect's kernels include come from its own submodule,
# so DEEPSELECT_COMMIT pins them too.
_MUTLASS_SUBMODULE = Path("csrc/3rdparty/mutlass")

_THIRD_PARTY_REPOS = (_VLLM_REPO, _FLASHINFER_REPO, _DEEPSELECT_REPO)

INCLUDE_DIRS = [
    root / "csrc",
    root / _VLLM_REPO.source_dir / "csrc",
    root / _FLASHINFER_REPO.source_dir / "include",
    root / _FLASHINFER_REPO.source_dir / "csrc",
]

# =============================================================================
# C/C++ Source Files for Extension Modules
# =============================================================================

VLLM_CSRC_SOURCES = [
    # vllm._C carries the regular-ABI CPU-to-device view op; the other _C ops
    # are registered by _C_stable_libtorch.
    str(_VLLM_REPO.source_dir / "csrc/musa_cuda_view.cu"),
    str(_VLLM_REPO.source_dir / "csrc/musa_torch_bindings.cpp"),
]

VLLM_STABLE_CSRC_SOURCES = [
    str(_VLLM_REPO.source_dir / "csrc/torch_bindings.cpp"),
    # The stable bindings register _C_cuda_utils, so its implementation is
    # linked into _C_stable_libtorch as upstream does.
    str(_VLLM_REPO.source_dir / "csrc/cuda_utils_kernels.cu"),
    # gptq q_gemm is not built: the bindings leave gptq_gemm and gptq_shuffle
    # unimplemented on MUSA, and no model in the FP8/bf16 matrix calls them.
    str(_VLLM_REPO.source_dir / "csrc/activation_kernels.cu"),
    str(_VLLM_REPO.source_dir / "csrc/layernorm_kernels.cu"),
    str(_VLLM_REPO.source_dir / "csrc/pos_encoding_kernels.cu"),
    # FP8 and INT8 per-token-group quant kernels.
    str(_VLLM_REPO.source_dir / "csrc/quantization/w8a8/fp8/per_token_group_quant.cu"),
    # Scaled FP8/INT8 quant kernels (dynamic_scaled_fp8_quant,
    # dynamic_per_token_scaled_fp8_quant, static/dynamic_scaled_int8_quant): the
    # dynamic paths back _custom_ops.scaled_fp8_quant / scaled_int8_quant, used by
    # FP8/INT8 activation quantization. static_scaled_fp8_quant compiles here too,
    # but the bindings leave it unimplemented on MUSA.
    str(_VLLM_REPO.source_dir / "csrc/quantization/w8a8/fp8/common.cu"),
    str(_VLLM_REPO.source_dir / "csrc/quantization/w8a8/int8/scaled_quant.cu"),
    str(_VLLM_REPO.source_dir / "csrc/cache_kernels.cu"),
    str(_VLLM_REPO.source_dir / "csrc/cache_kernels_fused.cu"),
    str(_VLLM_REPO.source_dir / "csrc/musa_cache_ops_reg.cu"),
    str(_VLLM_REPO.source_dir / "csrc/attention/merge_attn_states.cu"),
    str(_VLLM_REPO.source_dir / "csrc/sampler.cu"),
    str(
        _VLLM_REPO.source_dir
        / "csrc/quantization/fused_kernels/fused_silu_mul_block_quant.cu"
    ),
    # Layernorm+quant fusion kernels (rms_norm_static_fp8_quant,
    # fused_add_rms_norm_static_fp8_quant, rms_norm_dynamic_per_token_quant,
    # rms_norm_per_block_quant): emitted by the rms_quant_fusion compile pass.
    str(_VLLM_REPO.source_dir / "csrc/layernorm_quant_kernels.cu"),
    str(
        _VLLM_REPO.source_dir
        / "csrc/quantization/fused_kernels/fused_layernorm_dynamic_per_token_quant.cu"
    ),
    str(_VLLM_REPO.source_dir / "csrc/quantization/activation_kernels.cu"),
    str(_VLLM_REPO.source_dir / "csrc/custom_all_reduce.cu"),
    str(_VLLM_REPO.source_dir / "csrc/minimax_reduce_rms_kernel.cu"),
]

VLLM_MUSA_CSRC_SOURCES = [
    "csrc/musa/torch_bindings.cpp",
    "csrc/musa/gemv.mu",
    "csrc/musa/fused_add_rmsnorm.mu",
    "csrc/musa/cache_kernels.mu",
    "csrc/musa/attention/deepseek_v4_cache_store.mu",
    "csrc/musa/attention/deepseek_v4_c4_indexer_compressor.mu",
    "csrc/musa/attention/deepseek_v4_sparse_compressor.mu",
    "csrc/musa/attention/deepseek_v4_indexer_topk.mu",
    "csrc/musa/attention/deepseek_v4_sparse_indexer_topk.mu",
    "csrc/musa/attention/glm52_indexer_topk.mu",
    "csrc/musa/attention/deepseek_v4_inv_rope_fp8_quant.mu",
    "csrc/musa/mhc/deepseek_v4_mhc_pre.mu",
    "csrc/musa/quantization/silu_and_mul_per_token_group_fp8_quant.cu",
    "csrc/musa/quantization/fused_add_rms_norm_per_token_group_fp8_quant.cu",
    "csrc/musa/quantization/per_token_group_quant_8bit_vec.cu",
    "csrc/musa/sampler.mu",
    "csrc/musa/min_p_sampler.mu",
    "csrc/musa/top_k_renorm.mu",
    "csrc/musa/top_k_mask_logits.mu",
    "csrc/musa/top_p_mask_logits.mu",
    str(_FLASHINFER_REPO.source_dir / "csrc/norm.cu"),
    str(_FLASHINFER_REPO.source_dir / "csrc/renorm.cu"),
    str(_FLASHINFER_REPO.source_dir / "csrc/sampling.cu"),
]

VLLM_MOE_CSRC_SOURCES = [
    # Upstream MoE kernels and libtorch-stable bindings built into vllm._moe_C.
    str(_VLLM_REPO.source_dir / "csrc/moe/moe_align_sum_kernels.cu"),
    str(_VLLM_REPO.source_dir / "csrc/moe/topk_softmax_kernels.cu"),
    str(_VLLM_REPO.source_dir / "csrc/moe/topk_softplus_sqrt.cu"),
    *(
        str(_VLLM_REPO.source_dir / f"csrc/moe/topk_softplus_sqrt_{dtype}_{index}.cu")
        for dtype in ("f32", "f16", "bf16")
        for index in ("int32", "uint32", "int64")
    ),
    str(_VLLM_REPO.source_dir / "csrc/moe/torch_bindings.cpp"),
]

# One translation unit: it includes the MUSA top-k kernels and registers
# torch.ops.deep_select, which vLLM reaches by importing vllm._deepselect_C.
DEEPSELECT_CSRC_SOURCES = [
    str(_DEEPSELECT_REPO.source_dir / "csrc/musa_api.mu"),
]
DEEPSELECT_INCLUDE_DIRS = [
    root / _DEEPSELECT_REPO.source_dir / "csrc",
    root / _DEEPSELECT_REPO.source_dir / _MUTLASS_SUBMODULE / "include",
]

# =============================================================================
# Compiler and Linker Configuration
# =============================================================================

CXX_FLAGS = ["force_mcc"]
LINK_LIBRARIES = ["c10", "torch", "torch_python", "musart"]
EXTRA_LINK_ARGS = [
    "-Wl,-rpath,$ORIGIN/../../torch/lib",
    f"-L/usr/lib/{arch}-linux-gnu",
    "-lmublasLt",
]

# `arch` is the host CPU architecture in this file.
from torchada import arch as musa_arch  # noqa: E402

# MTGPU_TARGET, then TORCH_MUSA_ARCH_LIST, then the visible devices, then mp_31.
# No device check: a build may target an arch other than the build host's.
MUSA_ARCHS = musa_arch.target_archs(env=("MTGPU_TARGET", "TORCH_MUSA_ARCH_LIST"))
if len(MUSA_ARCHS) != 1:
    print(
        "vllm-musa builds for one MUSA arch per build; "
        f"got {[a.name for a in MUSA_ARCHS]}"
    )
    sys.exit(1)
MUSA_ARCH = MUSA_ARCHS[0]
if MUSA_ARCH not in musa_arch.ARCHS:
    print(
        f"Unsupported GPU architecture '{MUSA_ARCH.name}'. "
        f"Expected one of: {[a.name for a in musa_arch.ARCHS]}"
    )
    sys.exit(1)
print(f"Building for MUSA arch {MUSA_ARCH.name}")
# torch_musa's MUSAExtension takes --offload-arch from TORCH_MUSA_ARCH_LIST.
os.environ["TORCH_MUSA_ARCH_LIST"] = musa_arch.torch_arch_list(MUSA_ARCHS)

MCC_FLAGS = [
    "-DNDEBUG",
    "-O3",
    "-fPIC",
    "-std=c++17",
    "-x",
    "musa",
    "-mtgpu",
    "-Od3",
    "-ffast-math",
    "-fmusa-flush-denormals-to-zero",
    "-fno-strict-aliasing",
    "-fno-signed-zeros",
    "-DUSE_MUSA",
]

if MUSA_ARCH.fp8:
    MCC_FLAGS.append("-DENABLE_FP8")

COMPILE_ARGS = {
    "mcc": MCC_FLAGS,
    "cxx": CXX_FLAGS,
}

# DeepSelect's own MUSA build flags, minus its hardcoded --offload-arch: the
# target arch comes from TORCH_MUSA_ARCH_LIST like every other extension. Four
# of them match MCC_FLAGS; -Od3 there would override -mtgpu-opt-level=1 here.
DEEPSELECT_COMPILE_ARGS = {
    "mcc": [
        "-O3",
        "-ffast-math",
        "-Wno-error=address-of-temporary",
        "-fmusa-flush-denormals-to-zero",
        "-fno-signed-zeros",
        "-mllvm",
        "-mtgpu-opt-level=1",
        "-mllvm",
        "-mtgpu-load-store-opt=1",
        "-mllvm",
        "-mtgpu-fold-global-ldst=1",
    ],
    "cxx": ["-O3"],
}

# The libtorch-stable kernels need torchada's stable-ABI compat: force-include
# the TORCH_BOX boxer header, define CUDA_VERSION=0 (the sm100/Blackwell fast
# paths compile out on MUSA), and link torch_cpu (the AOTI stable-ABI shims live
# in libtorch_cpu.so). Importing torchada patches torch_musa's stable::Tensor
# accessors.
from torchada.utils.cpp_extension import (  # noqa: E402
    stable_compat_box_header as _ta_stable_box,
)
from torchada.utils.cpp_extension import (  # noqa: E402
    stable_compat_include_dir as _ta_stable_inc,
)

# torchada's stable_compat header. On this torch it supplies CUDA_VERSION=0 and
# the STD_CUDA_CHECK wrapper; its pre-2.11 boxer and ArrayRef backports are
# version-gated off.
_STABLE_BOX_HEADER = _ta_stable_box()
# torchada's include_paths() does not reach the torch_musa MUSAExtension compile
# path, so its stable_compat include dir is added here.
STABLE_INCLUDE_DIRS = INCLUDE_DIRS + [_ta_stable_inc()]
# The shared quantization headers call TORCH_CHECK; STD_TORCH_CHECK is its
# stable-ABI spelling.
_STABLE_TORCH_CHECK = "-DTORCH_CHECK=STD_TORCH_CHECK"
STABLE_COMPILE_ARGS = {
    "mcc": MCC_FLAGS
    + ["-DCUDA_VERSION=0", _STABLE_TORCH_CHECK, "-include", _STABLE_BOX_HEADER],
    "cxx": CXX_FLAGS + [_STABLE_TORCH_CHECK, "-include", _STABLE_BOX_HEADER],
}
STABLE_LINK_LIBRARIES = LINK_LIBRARIES + ["torch_cpu"]

# =============================================================================
# Extension Modules
# =============================================================================

EXT_MODULES = [
    CUDAExtension(
        name="vllm._C",
        sources=VLLM_CSRC_SOURCES,
        include_dirs=INCLUDE_DIRS,
        extra_compile_args=COMPILE_ARGS,
        libraries=LINK_LIBRARIES,
        extra_link_args=EXTRA_LINK_ARGS,
        py_limited_api=False,
    ),
    CUDAExtension(
        name="vllm._C_stable_libtorch",
        sources=VLLM_STABLE_CSRC_SOURCES,
        include_dirs=STABLE_INCLUDE_DIRS,
        extra_compile_args=STABLE_COMPILE_ARGS,
        libraries=STABLE_LINK_LIBRARIES,
        extra_link_args=EXTRA_LINK_ARGS,
        py_limited_api=False,
    ),
    CUDAExtension(
        name="vllm_musa._C",
        sources=VLLM_MUSA_CSRC_SOURCES,
        include_dirs=INCLUDE_DIRS,
        extra_compile_args=COMPILE_ARGS,
        libraries=LINK_LIBRARIES,
        extra_link_args=EXTRA_LINK_ARGS,
        py_limited_api=False,
    ),
    CUDAExtension(
        name="vllm._moe_C",
        sources=VLLM_MOE_CSRC_SOURCES,
        include_dirs=STABLE_INCLUDE_DIRS,
        extra_compile_args=STABLE_COMPILE_ARGS,
        libraries=STABLE_LINK_LIBRARIES,
        extra_link_args=EXTRA_LINK_ARGS,
        py_limited_api=False,
    ),
    CUDAExtension(
        name="vllm._deepselect_C",
        sources=DEEPSELECT_CSRC_SOURCES,
        include_dirs=DEEPSELECT_INCLUDE_DIRS,
        extra_compile_args=DEEPSELECT_COMPILE_ARGS,
        libraries=LINK_LIBRARIES,
        extra_link_args=EXTRA_LINK_ARGS,
        py_limited_api=False,
    ),
]


class _CustomBuildExt(BuildExtension):
    """Custom build extension that clones third-party repositories before building."""

    _SLOW_CONNECT_FAIL_S = 120
    _third_party_prepared = False
    _owned_patched_vllm_tree = False

    def build_extensions(self):
        if os.environ.get("VLLM_MUSA_REUSE_PREBUILT") == "1":
            build_lib = Path(self.build_lib)
            extension_paths = [
                Path(self.get_ext_fullpath(extension.name)).relative_to(build_lib)
                for extension in self.extensions
            ]
            sources = find_prebuilt_extensions(
                extension_paths, (root / _VLLM_REPO.source_dir, root)
            )
            print("Reusing native extensions from the prepared source tree")
            for extension_path, source in sources.items():
                output = build_lib / extension_path
                output.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, output)
        else:
            super().build_extensions()
        package_dirs = {root / "vllm_musa"}
        if self.build_lib and (Path(self.build_lib) / "vllm_musa").is_dir():
            package_dirs.add(Path(self.build_lib) / "vllm_musa")
        for package_dir in package_dirs:
            path = write_build_info(
                package_dir, [a.capability for a in MUSA_ARCHS], _PINS
            )
            print(f"Recorded MUSA arch {MUSA_ARCH.name} in {path}")

    @staticmethod
    def _git_dir_bytes(cwd):
        """Bytes held by the checkout's git directory, 0 without one."""
        total = 0
        for dirpath, _dirnames, filenames in os.walk(Path(cwd or ".") / ".git"):
            for name in filenames:
                try:
                    total += os.path.getsize(os.path.join(dirpath, name))
                except OSError:
                    continue
        return total

    @staticmethod
    def _retry_git_call(cmd, cwd, attempts, delay_s, slow_fail_s=None):
        """Run one git command variant, retrying transient failures."""
        if slow_fail_s is None:
            slow_fail_s = _CustomBuildExt._SLOW_CONNECT_FAIL_S
        for attempt in range(1, attempts + 1):
            started = time.monotonic()
            received = _CustomBuildExt._git_dir_bytes(cwd)
            try:
                subprocess.check_call(cmd, cwd=cwd)
                return
            except subprocess.CalledProcessError:
                if attempt == attempts:
                    raise
                if (
                    time.monotonic() - started >= slow_fail_s
                    and _CustomBuildExt._git_dir_bytes(cwd) == received
                ):
                    raise
                sleep_s = delay_s * attempt
                print(
                    f"Git command failed (attempt {attempt}/{attempts}); "
                    f"retrying in {sleep_s}s: {' '.join(map(str, cmd))}",
                    flush=True,
                )
                time.sleep(sleep_s)

    @staticmethod
    def _mirror_attempts(attempts):
        """Attempts the mirror gets before the direct fallback runs."""
        # Enough to ride out a flaky link (a handshake that fails now may work on
        # the next try), but not the whole budget: a mirror that is really down
        # must not delay the direct fetch for the entire retry schedule.
        return max(2, attempts // 2)

    @staticmethod
    def _git_check_call_with_retries(cmd, cwd=None):
        """Run a network git command, through the GitHub mirror when enabled.

        The mirror is tried first and a direct connection last, so a mirror that
        fails costs time instead of breaking the build. Set
        ``VLLM_MUSA_GIT_PROXY=0`` to skip the mirror. A mirrored attempt carries
        git's low-speed guard (``VLLM_MUSA_GIT_PROXY_STALL_S``), so a mirror that
        accepts the connection and then stops transferring fails the attempt
        instead of hanging the build; the direct attempt keeps no guard, like any
        plain ``git fetch``. The mirror gets half of the retry budget, because a
        link that drops one connection often serves the next one. An attempt that
        fails after the whole stall window without receiving anything is not
        retried: an unreachable host answers nothing the second time either.
        """
        attempts = max(1, int(os.environ.get("VLLM_MUSA_GIT_RETRY_ATTEMPTS") or "8"))
        delay_s = max(0, int(os.environ.get("VLLM_MUSA_GIT_RETRY_DELAY_S") or "10"))
        stall_s = resolve_stall_s()
        candidates = candidate_commands(cmd, stall_s=str(stall_s))
        for candidate in candidates[:-1]:
            try:
                _CustomBuildExt._retry_git_call(
                    candidate,
                    cwd,
                    _CustomBuildExt._mirror_attempts(attempts),
                    delay_s,
                    slow_fail_s=stall_s or _CustomBuildExt._SLOW_CONNECT_FAIL_S,
                )
                return
            except subprocess.CalledProcessError:
                print(
                    f"Git command failed through {resolve_proxy()}; retrying "
                    f"directly (set {PROXY_ENV}=0 to skip the mirror).",
                    flush=True,
                )
        _CustomBuildExt._retry_git_call(candidates[-1], cwd, attempts, delay_s)

    @staticmethod
    def _load_build_apply():
        import importlib.util as _ilu

        repo_root = Path(globals().get("root") or Path(__file__).resolve().parent)
        ba_path = repo_root / "vllm_musa" / "patches" / "build_apply.py"
        spec = _ilu.spec_from_file_location("_musa_build_apply", ba_path)
        ba = _ilu.module_from_spec(spec)
        spec.loader.exec_module(ba)
        return ba

    @staticmethod
    def _ensure_clean_checkout(repo_path: Path, git_tag: str) -> None:
        """Refuse to wipe local edits unless explicitly forced."""
        if os.environ.get("VLLM_MUSA_FORCE_CLEAN_THIRD_PARTY", "0") == "1":
            return
        if _CustomBuildExt._load_build_apply().stamp_describes_worktree(repo_path):
            return
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=repo_path,
            capture_output=True,
            text=True,
            check=False,
        )
        head = subprocess.run(
            ["git", "rev-parse", "--verify", "--quiet", "HEAD"],
            cwd=repo_path,
            capture_output=True,
            text=True,
            check=False,
        )
        head_sha = head.stdout.strip() if head.returncode == 0 else ""
        is_dirty = bool(status.stdout.strip())
        head_drifted = bool(head_sha and head_sha != git_tag)
        if is_dirty or head_drifted:
            raise RuntimeError(
                f"{repo_path} has local modifications or commits "
                f"(HEAD={head_sha[:12] or 'none'}, expected={git_tag[:12]}). "
                "Refusing to overwrite; build with SKIP_THIRD_PARTY=1 to keep "
                "your tree or set VLLM_MUSA_FORCE_CLEAN_THIRD_PARTY=1 to "
                "discard changes."
            )

    @staticmethod
    def _clone_and_checkout(repo_path, repo_url, git_tag):
        """Materialize a repository at exactly ``git_tag``, without its history.

        Every pin is an immutable commit, so fetching that one commit is all the
        build needs. A full clone transfers the whole history -- several times
        the size of the commit being built -- and that transfer is what stalls or
        dies first on a slow link.
        """
        repo_path.parent.mkdir(exist_ok=True)
        if not (repo_path / ".git").exists():
            if repo_path.exists():
                # git init in a populated directory would make every file
                # untracked, and the `git clean -fdx` below would delete them.
                raise RuntimeError(
                    f"{repo_path} exists but is not a git checkout: remove it, or "
                    "stage the pinned tree and build with SKIP_THIRD_PARTY=1"
                )
            repo_path.mkdir()
            subprocess.check_call(["git", "init", "-q", str(repo_path)])
            subprocess.check_call(
                ["git", "remote", "add", "origin", repo_url], cwd=repo_path
            )
        else:
            _CustomBuildExt._ensure_clean_checkout(Path(repo_path), git_tag)
        # Skip the network entirely when the pin is already in the object store.
        if subprocess.call(
            ["git", "cat-file", "-e", f"{git_tag}^{{commit}}"],
            cwd=repo_path,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ):
            _CustomBuildExt._git_check_call_with_retries(
                ["git", "fetch", "--depth", "1", "origin", git_tag],
                cwd=repo_path,
            )
        subprocess.check_call(
            ["git", "checkout", "-f", "--detach", git_tag], cwd=repo_path
        )
        subprocess.check_call(["git", "reset", "--hard", git_tag], cwd=repo_path)
        subprocess.check_call(["git", "clean", "-fdx"], cwd=repo_path)
        _CustomBuildExt._load_build_apply().unlink_stamp(Path(repo_path))

    @staticmethod
    def _install_vllm(repo_path):
        """Install the cloned + patched vLLM (editable) against the existing torch."""
        source_dir = Path(repo_path)
        subprocess.check_call(
            [sys.executable, "tools/use_existing_torch.py"], cwd=source_dir
        )
        # Keep the editable distribution on the same dependency policy as the wheel.
        (source_dir / "requirements" / "common.txt").write_text(
            "\n".join(_runtime_requirements()) + "\n", encoding="utf-8"
        )

        env = os.environ.copy()
        env["VLLM_TARGET_DEVICE"] = "empty"

        # The exact upstream release commit is pinned in third_party/PINS, but
        # its local Git object set may not contain the corresponding tag.
        # Always provide the pinned release version so setuptools-scm does not
        # derive a stale development version from the nearest available tag.
        env.setdefault("VLLM_VERSION_OVERRIDE", _PINS["VLLM_TAG"].lstrip("v"))

        # always editable; compat (path-based .pth) -- the default PEP 660 finder
        # mis-resolves vLLM's submodules and loses to a system vLLM.
        vllm_install_cmd = [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-e",
            str(source_dir),
            "--config-settings",
            "editable_mode=compat",
            "--no-build-isolation",
            # MUSA: install against the in-container torch_musa. Without --no-deps
            # pip resolves transitive deps (compressed-tensors -> torch>=2.10) and
            # downloads the CUDA torch wheel, clobbering torch_musa.
            "--no-deps",
            "-v",
        ]

        subprocess.check_call(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-r",
                str(source_dir / "requirements" / "build" / "cuda.txt"),
            ]
        )
        subprocess.check_call(vllm_install_cmd, env=env)
        ba = _CustomBuildExt._load_build_apply()
        if _CustomBuildExt._owned_patched_vllm_tree:
            series = Path(root) / "vllm_musa" / "patches" / "series"
            ba.refresh_stamp(source_dir, series)
        elif (
            os.environ.get("SKIP_THIRD_PARTY") == "1"
            or os.environ.get("VLLM_MUSA_NO_BUILD_PATCH", "0") == "1"
        ):
            ba.unlink_stamp(source_dir)

    @staticmethod
    def _apply_musa_patch_series(repo_path, *, write_stamp: bool = True) -> bool:
        """Apply the vLLM-MUSA diff series to the clone at build time (the only
        source-patch mechanism). ``strict`` fails loudly on drift -- regenerate
        via ``make -f Makefile.sync``."""
        repo = Path(repo_path)
        ba = _CustomBuildExt._load_build_apply()
        if os.environ.get("VLLM_MUSA_NO_BUILD_PATCH", "0") == "1":
            ba.unlink_stamp(repo)
            return False
        repo_root = Path(globals().get("root") or Path(__file__).resolve().parent)
        series = repo_root / "vllm_musa" / "patches" / "series"
        if not repo.is_dir() or not series.is_dir():
            return False
        for name, status in ba.apply_patch_series(
            repo, series, strict=True, write_stamp=write_stamp
        ):
            print(f"MUSA build patch: {status:16} {name}")
        return True

    @staticmethod
    def _init_deepselect_mutlass():
        """Check out the mutlass submodule at the commit DeepSelect vendors.

        Only that one: DeepSelect also vendors NVIDIA cutlass, which its MUSA
        kernels never include. ``git -c`` reaches the clone this spawns, so the
        mirror and the retry budget apply here as to every other fetch.
        """
        _CustomBuildExt._git_check_call_with_retries(
            [
                "git",
                "submodule",
                "update",
                "--init",
                "--depth",
                "1",
                "--",
                str(_MUTLASS_SUBMODULE),
            ],
            cwd=_DEEPSELECT_REPO.source_dir,
        )

    @staticmethod
    def _require_prepared_trees():
        for repo in _THIRD_PARTY_REPOS:
            if not repo.source_dir.is_dir():
                raise RuntimeError(f"missing prepared source tree: {repo.source_dir}")
        headers = _DEEPSELECT_REPO.source_dir / _MUTLASS_SUBMODULE / "include"
        if not headers.is_dir():
            raise RuntimeError(
                f"missing prepared source tree: {headers} (check out DeepSelect's "
                f"{_MUTLASS_SUBMODULE} submodule)"
            )

    @classmethod
    def prepare_third_party(cls):
        """Materialize the exact patched sources consumed by every build path."""
        if cls._third_party_prepared:
            return
        cls._owned_patched_vllm_tree = False

        if os.environ.get("VLLM_MUSA_REUSE_PREBUILT") == "1":
            # This tree was already patched and compiled by the source stage.
            # Later patches can overlap earlier hunks, so replaying the series
            # on the final tree is not a valid substitute for preparing it once.
            cls._require_prepared_trees()
            cls._third_party_prepared = True
            return
        skip_third_party = os.environ.get("SKIP_THIRD_PARTY") == "1"
        if skip_third_party:
            print("Using prepared third-party source trees")
            cls._require_prepared_trees()
        else:
            proxy = resolve_proxy()
            via = f" through {proxy}" if proxy else ""
            print(f"Fetching pinned third-party sources{via}...")
            for repo in _THIRD_PARTY_REPOS:
                cls._clone_and_checkout(
                    repo.source_dir, repo.git_repository, repo.git_tag
                )
            cls._init_deepselect_mutlass()
            print("Third-party repositories ready.")

        # Patch the clone before either copying it into a wheel or exposing it
        # through the existing editable development install. Never stamp a
        # caller-supplied SKIP_THIRD_PARTY tree, so a later ordinary build still
        # refuses to wipe uncommitted developer edits.
        patched = cls._apply_musa_patch_series(
            _VLLM_REPO.source_dir, write_stamp=not skip_third_party
        )
        if skip_third_party:
            cls._load_build_apply().unlink_stamp(Path(_VLLM_REPO.source_dir))
        else:
            cls._owned_patched_vllm_tree = patched
        cls._third_party_prepared = True

    def run(self):
        self.prepare_third_party()

        if _is_editable_install:
            self._install_vllm(_VLLM_REPO.source_dir)

        super().run()


class _CustomBuildPy(build_py):
    """Bundle the pinned, patched upstream vLLM package in non-editable wheels."""

    def run(self):
        super().run()
        if _is_editable_install:
            return

        _CustomBuildExt.prepare_third_party()
        repo = root / _VLLM_REPO.source_dir
        source = repo / "vllm"
        destination = Path(self.build_lib) / "vllm"
        result = bundle_vllm_package(
            source, destination, tag=_PINS["VLLM_TAG"], revision=_PINS["VLLM_COMMIT"]
        )
        print(
            "Bundled patched vLLM package: "
            f"files={result.files} metadata_rewrites={result.metadata_rewrites}"
        )


setup(
    ext_modules=EXT_MODULES,
    cmdclass={
        "build_ext": _CustomBuildExt.with_options(use_ninja=True),
        "build_py": _CustomBuildPy,
    },
    include_package_data=False,
    # Keep the default wheel installable from public indexes. Hardware-private
    # wheels are an explicit extra because torch_musa and the image-local MATE
    # cohort must come from the matching MUSA build.
    install_requires=_runtime_requirements(),
    extras_require={
        "dev": _read_requirements("dev.txt"),
        "musa": _musa_requirements(),
    },
)

# Place built vllm.* extensions into the editable vLLM checkout.
if _is_editable_install:
    copy_vllm_extensions_to_clone(_VLLM_REPO.source_dir / "vllm")
