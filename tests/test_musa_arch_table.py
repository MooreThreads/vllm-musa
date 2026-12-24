"""Guard native build targets and their torchada features."""

import re
import runpy
from pathlib import Path

from torchada import arch as musa_arch

ROOT = Path(__file__).resolve().parents[1]
MP31_ONLY_DEVICE_CODE = (
    "csrc/musa/gemv.mu",
    "csrc/musa/vec_utils.muh",
    "csrc/musa/common.muh",
    "vllm_musa/jit_kernel/csrc/device_utils.h",
    "vllm_musa/jit_kernel/csrc/norm/common.mu",
    "vllm_musa/jit_kernel/csrc/norm/rmsnorm.mu",
    "vllm_musa/jit_kernel/csrc/rope/rotary_embedding.mu",
    "vllm_musa/jit_kernel/csrc/distributed/custom_all_reduce.mu",
)
MP31_BRANCH = re.compile(r"(__MUSA_ARCH__|VLLM_MUSA_ARCH)\s*==\s*310")
DEVICE_SOURCE_SUFFIXES = {".mu", ".muh", ".cu", ".cuh", ".h", ".hpp", ".cc", ".cpp"}


def test_native_build_targets():
    targets = runpy.run_path(str(ROOT / "vllm_musa/_build_targets.py"))["BUILD_TARGETS"]
    assert targets == (musa_arch.MusaArch(3, 1), musa_arch.MusaArch(2, 2))
    assert [(a.fp8, a.fp4) for a in targets] == [(True, False), (False, False)]
    # Review new feature rows before relying on them in platform.supports_fp8().
    assert set(musa_arch.ARCHS) <= set(targets)


def test_mp31_only_device_code_list_is_current():
    found = {
        path.relative_to(ROOT).as_posix()
        for top in ("csrc", "vllm_musa")
        for path in (ROOT / top).rglob("*")
        if path.suffix in DEVICE_SOURCE_SUFFIXES
        and path.is_file()
        and MP31_BRANCH.search(path.read_text(errors="replace"))
    }
    assert found == set(MP31_ONLY_DEVICE_CODE)
