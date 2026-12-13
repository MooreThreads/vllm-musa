# SPDX-License-Identifier: Apache-2.0
"""Offline source and runtime regression tests for P0/P1 scan bugfixes."""

from __future__ import annotations

import ast
import concurrent.futures
import importlib.util
import os
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_mtml_zero_capability_device_name_fallback_ast() -> None:
    platform_path = ROOT / "vllm_musa/platform.py"
    source = platform_path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    fn_node = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "_capability_from_device_name"
    )
    ns = {"DeviceCapability": lambda major, minor: (major, minor)}
    exec(
        compile(
            ast.Module(body=[fn_node], type_ignores=[]), str(platform_path), "exec"
        ),
        ns,
    )
    infer = ns["_capability_from_device_name"]
    assert infer("MTT S5000") == (3, 1)
    assert infer(b"MTT S5000 80GB") == (3, 1)
    assert infer("MTT S4000") == (2, 2)
    assert infer("MTT S80") == (2, 1)
    assert infer("MTT S3000") == (2, 1)
    assert infer("Unknown GPU") is None
    assert infer(None) is None
    assert "_capability_from_device_name(pynvml.nvmlDeviceGetName(handle))" in source


def test_rotary_embedding_oot_guards_non_musa_device() -> None:
    rope_base = (
        ROOT / "vllm_musa/model_executor/layers/rotary_embedding/base.py"
    ).read_text(encoding="utf-8")
    assert 'query.device.type != "musa"' in rope_base
    assert "return self.forward_native(positions, query, key)" in rope_base


def test_dtype_muh_ld_byp_slc_loads_data_on_mp31() -> None:
    dtype_muh = (ROOT / "csrc/musa/dtype.muh").read_text(encoding="utf-8")
    start = dtype_muh.index("#define LD_BYP_SLC")
    snippet = dtype_muh[start : start + 1400]
    assert "LSU.LD.B128" in snippet
    assert "*(const VecType *)addr" in snippet


def test_gemv_mu_rejects_rms_norm_and_caches_mp_count() -> None:
    gemv_mu = (ROOT / "csrc/musa/gemv.mu").read_text(encoding="utf-8")
    assert "int get_cached_musa_mp_count()" in gemv_mu
    assert "musa_fused_gemv does not support fused use_rms_norm=true" in gemv_mu
    assert gemv_mu.count("musaGetDeviceProperties(") == 2  # both inside cached helper


def test_sampler_mu_uses_philox_unpack() -> None:
    sampler_mu = (ROOT / "csrc/musa/sampler.mu").read_text(encoding="utf-8")
    assert "at::musa::philox::unpack(philox_args)" in sampler_mu
    assert "!philox_args.captured_" in sampler_mu


def test_rotary_embedding_mu_uses_64bit_stride_offsets() -> None:
    rope_mu = (ROOT / "vllm_musa/jit_kernel/csrc/rope/rotary_embedding.mu").read_text(
        encoding="utf-8"
    )
    assert "int q_token_base" not in rope_mu
    assert "int k_token_base" not in rope_mu
    assert "static_cast<int>(query_stride)" not in rope_mu
    assert "static_cast<int>(key_stride)" not in rope_mu
    assert "int64_t q_token_base" in rope_mu


def test_flashmla_batch_invariant_and_flash_attn_cascade_guards() -> None:
    flashmla_py = (ROOT / "vllm_musa/v1/attention/backends/mla/flashmla.py").read_text(
        encoding="utf-8"
    )
    assert "topk = attn_metadata.decode.block_table.shape[-1]" not in flashmla_py
    assert "torch.arange(B + 1, dtype=dtype, device=device)" in flashmla_py

    flash_attn_py = (ROOT / "vllm_musa/v1/attention/backends/flash_attn.py").read_text(
        encoding="utf-8"
    )
    idx = flash_attn_py.index("def use_cascade_attention(")
    method_body = flash_attn_py[idx : idx + 320]
    assert "return False" in method_body


def test_collect_env_guards_empty_minidump_dir() -> None:
    collect_env = (ROOT / "vllm_musa/collect_env.py").read_text(encoding="utf-8")
    idx = collect_env.index("DEFAULT_MINIDUMP_DIR")
    tail = collect_env[idx:]
    assert "if dumps:" in tail


def test_draft_tp1_evaluates_env_dynamically_and_guards_compile_cache(
    monkeypatch,
) -> None:
    patch_path = ROOT / "vllm_musa/patches/vllm__distributed__parallel_state.patch.py"
    spec = importlib.util.spec_from_file_location("_test_draft_tp1_patch", patch_path)
    assert spec is not None and spec.loader is not None
    monkeypatch.setenv("VLLM_MUSA_DRAFT_TP1", "0")
    monkeypatch.delenv("VLLM_DISABLE_COMPILE_CACHE", raising=False)
    monkeypatch.delenv("VLLM_CACHE_ROOT", raising=False)

    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod._is_enabled() is False

    # Toggling VLLM_MUSA_DRAFT_TP1 after module import is honored dynamically.
    monkeypatch.setenv("VLLM_MUSA_DRAFT_TP1", "1")
    assert mod._is_enabled() is True

    mod._ensure_per_rank_compile_cache()
    assert os.environ.get("VLLM_DISABLE_COMPILE_CACHE") == "1"


def test_flashmla_decode_writes_into_is_thread_safe() -> None:
    pytest.importorskip("torch")
    import torch

    import vllm_musa.v1.attention.ops.flashmla as mla_ops

    def base_allocate(shape):
        return (
            torch.zeros(1),
            torch.zeros(1),
            torch.empty(shape, dtype=torch.bfloat16),
            torch.zeros(1),
        )

    fake_common = SimpleNamespace(allocate_scheduled_decode_outputs=base_allocate)
    orig_common = mla_ops._mate_decode_common
    orig_saved = mla_ops._ORIG_ALLOCATE_SCHEDULED_DECODE_OUTPUTS
    mla_ops._mate_decode_common = fake_common
    mla_ops._ORIG_ALLOCATE_SCHEDULED_DECODE_OUTPUTS = None
    try:
        barrier = threading.Barrier(4)

        def worker(idx: int) -> bool:
            target = torch.full((idx + 1, 8), float(idx), dtype=torch.bfloat16)
            barrier.wait()
            with mla_ops._decode_writes_into(target):
                _, _, chosen, _ = fake_common.allocate_scheduled_decode_outputs(
                    target.shape
                )
                return chosen.data_ptr() == target.data_ptr()

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(worker, range(4)))
        assert results == [True, True, True, True]

        # Outside the context manager, base allocation is untouched.
        _, _, plain, _ = fake_common.allocate_scheduled_decode_outputs((2, 8))
        assert plain.shape == (2, 8)
    finally:
        mla_ops._mate_decode_common = orig_common
        mla_ops._ORIG_ALLOCATE_SCHEDULED_DECODE_OUTPUTS = orig_saved
