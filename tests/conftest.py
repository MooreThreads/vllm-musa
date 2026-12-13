# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pytest configuration and fixtures for MUSA platform tests."""

from __future__ import annotations

import importlib
import os
import sys
from collections.abc import Callable
from types import ModuleType
from unittest.mock import MagicMock

import pytest


@pytest.fixture
def offline_torchada_stub(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stub torchada for one test when importing MUSA platform helpers on CPU CI."""
    try:
        import torchada  # noqa: F401
    except ModuleNotFoundError:
        ta = ModuleType("torchada")
        ta.is_musa_platform = lambda: False  # type: ignore[attr-defined]
        ta_arch = ModuleType("torchada.arch")
        ta_arch.ARCHS = {}  # type: ignore[attr-defined]
        ta.arch = ta_arch  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "torchada", ta)
        monkeypatch.setitem(sys.modules, "torchada.arch", ta_arch)


@pytest.fixture
def offline_vllm_imports(
    monkeypatch: pytest.MonkeyPatch,
) -> Callable[..., None]:
    """Install scoped offline stubs via monkeypatch and restore them on teardown."""
    vllm = pytest.importorskip("vllm")
    from vllm.platforms.interface import Platform

    before_modules = set(sys.modules)

    def _install(*, stub_model_executor_pkg: bool = False) -> None:
        if "is_musa" not in Platform.__dict__:
            monkeypatch.setattr(Platform, "is_musa", lambda self: False, raising=False)

        try:
            importlib.import_module("vllm.config")
            return
        except ModuleNotFoundError:
            pass

        vllm_root = os.path.dirname(vllm.__file__)
        cfg_pkg = ModuleType("vllm.config")
        cfg_pkg.__path__ = [os.path.join(vllm_root, "config")]
        cfg_pkg.__package__ = "vllm.config"
        monkeypatch.setitem(sys.modules, "vllm.config", cfg_pkg)
        monkeypatch.setattr(vllm, "config", cfg_pkg, raising=False)
        for sub in (
            "cache",
            "compilation",
            "device",
            "kernel",
            "load",
            "parallel",
            "scheduler",
            "speculative",
            "utils",
        ):
            try:
                mod = importlib.import_module(f"vllm.config.{sub}")
                setattr(cfg_pkg, sub, mod)
                for attr in dir(mod):
                    if not attr.startswith("_"):
                        setattr(cfg_pkg, attr, getattr(mod, attr))
            except ModuleNotFoundError:
                pass

        vllm_cfg_mod = ModuleType("vllm.config.vllm")
        vllm_cfg_mod.VllmConfig = type("VllmConfig", (), {})  # type: ignore[attr-defined]
        vllm_cfg_mod.get_current_vllm_config = lambda: None  # type: ignore[attr-defined]
        vllm_cfg_mod.get_current_vllm_config_or_none = lambda: None  # type: ignore[attr-defined]
        vllm_cfg_mod.get_layers_from_vllm_config = lambda *a, **kw: {}  # type: ignore[attr-defined]
        vllm_cfg_mod.set_current_vllm_config = lambda *a, **kw: None  # type: ignore[attr-defined]
        vllm_cfg_mod.get_cached_compilation_config = lambda: None  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "vllm.config.vllm", vllm_cfg_mod)
        cfg_pkg.vllm = vllm_cfg_mod  # type: ignore[attr-defined]
        for attr in dir(vllm_cfg_mod):
            if not attr.startswith("_"):
                setattr(cfg_pkg, attr, getattr(vllm_cfg_mod, attr))
        for placeholder in (
            "ModelConfig",
            "SchedulerConfig",
            "SpeculativeConfig",
            "MultiModalConfig",
        ):
            if not hasattr(cfg_pkg, placeholder):
                setattr(cfg_pkg, placeholder, type(placeholder, (), {}))

        if "vllm.model_executor.layers.attention" not in sys.modules:
            attn_mod = ModuleType("vllm.model_executor.layers.attention")
            attn_mod.__path__ = [
                os.path.join(vllm_root, "model_executor", "layers", "attention")
            ]
            attn_mod.__package__ = "vllm.model_executor.layers.attention"
            attn_mod.Attention = type("Attention", (), {})  # type: ignore[attr-defined]
            attn_mod.MLAAttention = type("MLAAttention", (), {})  # type: ignore[attr-defined]
            monkeypatch.setitem(
                sys.modules, "vllm.model_executor.layers.attention", attn_mod
            )

        if "vllm.distributed.kv_transfer" not in sys.modules:
            kvt_pkg = ModuleType("vllm.distributed.kv_transfer")
            kvt_pkg.__path__ = []
            kvt_pkg.get_kv_transfer_group = lambda: None  # type: ignore[attr-defined]
            kvt_pkg.has_kv_transfer_group = lambda: False  # type: ignore[attr-defined]
            kvt_pkg.is_v1_kv_transfer_group = lambda *a, **kw: False  # type: ignore[attr-defined]
            monkeypatch.setitem(sys.modules, "vllm.distributed.kv_transfer", kvt_pkg)
            kvt_conn = ModuleType("vllm.distributed.kv_transfer.kv_connector")
            kvt_conn.__path__ = []
            monkeypatch.setitem(
                sys.modules, "vllm.distributed.kv_transfer.kv_connector", kvt_conn
            )
            kvt_utils = ModuleType("vllm.distributed.kv_transfer.kv_connector.utils")
            kvt_utils.get_kv_connector_cache_layout = lambda: "NHD"  # type: ignore[attr-defined]
            kvt_utils.kv_sharing_fast_prefill = lambda *a, **kw: None  # type: ignore[attr-defined]
            monkeypatch.setitem(
                sys.modules,
                "vllm.distributed.kv_transfer.kv_connector.utils",
                kvt_utils,
            )

        if "vllm.v1.core.sched.output" not in sys.modules:
            for parent in ("vllm.v1.core", "vllm.v1.core.sched"):
                if parent not in sys.modules:
                    pkg = ModuleType(parent)
                    pkg.__path__ = [os.path.join(vllm_root, *parent.split(".")[1:])]
                    pkg.__package__ = parent
                    monkeypatch.setitem(sys.modules, parent, pkg)
            sched_out = ModuleType("vllm.v1.core.sched.output")
            sched_out.SchedulerOutput = type("SchedulerOutput", (), {})  # type: ignore[attr-defined]
            monkeypatch.setitem(sys.modules, "vllm.v1.core.sched.output", sched_out)

        if "vllm_musa.jit_kernel" not in sys.modules:
            try:
                import tvm_ffi  # noqa: F401
            except ModuleNotFoundError:
                import vllm_musa

                musa_root = os.path.dirname(vllm_musa.__file__)
                jit_pkg = ModuleType("vllm_musa.jit_kernel")
                jit_pkg.__path__ = [os.path.join(musa_root, "jit_kernel")]
                jit_pkg.__package__ = "vllm_musa.jit_kernel"
                jit_pkg.rotary_embedding = lambda *a, **kw: None  # type: ignore[attr-defined]
                monkeypatch.setitem(sys.modules, "vllm_musa.jit_kernel", jit_pkg)
                monkeypatch.setattr(vllm_musa, "jit_kernel", jit_pkg, raising=False)
                if (
                    stub_model_executor_pkg
                    and "vllm_musa.model_executor" not in sys.modules
                ):
                    me_pkg = ModuleType("vllm_musa.model_executor")
                    me_pkg.__path__ = [os.path.join(musa_root, "model_executor")]
                    me_pkg.__package__ = "vllm_musa.model_executor"
                    monkeypatch.setitem(sys.modules, "vllm_musa.model_executor", me_pkg)
                    monkeypatch.setattr(
                        vllm_musa, "model_executor", me_pkg, raising=False
                    )

        for opt_mod in ("requests", "cachetools", "einops", "uvloop", "cpuinfo"):
            if opt_mod not in sys.modules:
                try:
                    importlib.import_module(opt_mod)
                except ModuleNotFoundError:
                    monkeypatch.setitem(sys.modules, opt_mod, ModuleType(opt_mod))

    yield _install

    # Purge any modules loaded while stubs were active so subsequent tests start clean.
    for mod_name in list(sys.modules):
        if mod_name not in before_modules and (
            mod_name.startswith(
                ("vllm.config", "vllm.model_executor", "vllm.v1", "vllm_musa.")
            )
        ):
            sys.modules.pop(mod_name, None)


@pytest.fixture
def mock_pymtml():
    """Fixture that mocks the pymtml module with pynvml-compatible API.

    This allows testing musa.py functionality without requiring
    actual MUSA hardware or the pymtml library.
    """
    mock_module = MagicMock()

    # Mock device handle
    mock_handle = MagicMock()

    # Mock memory info (pynvml-compatible)
    mock_memory_info = MagicMock()
    mock_memory_info.total = 80 * 1024 * 1024 * 1024  # 80GB

    # Configure pynvml-compatible mock functions
    mock_module.nvmlInit.return_value = None
    mock_module.nvmlShutdown.return_value = None
    mock_module.nvmlDeviceGetCount.return_value = 2
    mock_module.nvmlDeviceGetHandleByIndex.return_value = mock_handle
    mock_module.nvmlDeviceGetName.return_value = "MTT S80"
    mock_module.nvmlDeviceGetUUID.return_value = (
        "GPU-12345678-1234-1234-1234-123456789abc"
    )
    mock_module.nvmlDeviceGetMemoryInfo.return_value = mock_memory_info
    mock_module.nvmlDeviceGetCudaComputeCapability.return_value = (3, 1)
    mock_module.nvmlDeviceGetP2PStatus.return_value = 0  # NVML_P2P_STATUS_OK

    # Constants
    mock_module.NVML_P2P_CAPS_INDEX_NVLINK = 0
    mock_module.NVML_P2P_STATUS_OK = 0
    mock_module.NVMLError = Exception

    # Inject mock into sys.modules before importing musa
    original_pymtml = sys.modules.get("pymtml")
    sys.modules["pymtml"] = mock_module

    yield mock_module

    # Restore original (or remove if it wasn't present)
    if original_pymtml is not None:
        sys.modules["pymtml"] = original_pymtml
    else:
        sys.modules.pop("pymtml", None)


@pytest.fixture
def mock_torch():
    """Fixture that provides a mock torch module for testing.

    This is useful for testing code that depends on torch.cuda/torch.musa
    without requiring actual GPU hardware.
    """
    mock_module = MagicMock()

    # Mock device properties
    mock_props = MagicMock()
    mock_props.total_memory = 80 * 1024 * 1024 * 1024  # 80GB
    mock_props.name = "MTT S80"

    # Mock CUDA (which torchada redirects to MUSA)
    mock_module.cuda.device_count.return_value = 2
    mock_module.cuda.get_device_capability.return_value = (3, 1)
    mock_module.cuda.get_device_name.return_value = "MTT S80"
    mock_module.cuda.get_device_properties.return_value = mock_props
    mock_module.cuda.empty_cache.return_value = None
    mock_module.cuda.reset_peak_memory_stats.return_value = None
    mock_module.cuda.max_memory_allocated.return_value = 1024 * 1024 * 1024  # 1GB

    # Mock MUSA
    mock_module.musa = MagicMock()
    mock_module.musa.set_device.return_value = None

    # Mock device creation
    mock_module.device.return_value = MagicMock(index=0, type="musa")
    mock_module.zeros.return_value = MagicMock()

    # Mock dtypes
    mock_module.bfloat16 = "bfloat16"
    mock_module.float16 = "float16"
    mock_module.float32 = "float32"

    return mock_module


@pytest.fixture
def reset_musa_state():
    """Fixture to reset global MUSA platform state between tests."""
    import vllm_musa.platform as musa_module

    # Store original values
    original_cache_ops = musa_module._musa_cache_ops_registered

    yield

    # Restore original values
    musa_module._musa_cache_ops_registered = original_cache_ops


@pytest.fixture
def use_forward_context(
    monkeypatch: pytest.MonkeyPatch,
) -> Callable[[object | None], None]:
    vllm = pytest.importorskip("vllm")
    from vllm.platforms import current_platform
    from vllm.platforms.interface import Platform

    if not hasattr(current_platform, "is_musa"):
        monkeypatch.setattr(Platform, "is_musa", lambda self: False, raising=False)
    try:
        from vllm import forward_context
    except Exception:
        forward_context = ModuleType("vllm.forward_context")
        forward_context.ForwardContext = object  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "vllm.forward_context", forward_context)
        monkeypatch.setattr(vllm, "forward_context", forward_context, raising=False)

    def use_context(context: object | None) -> None:
        monkeypatch.setattr(
            forward_context,
            "is_forward_context_available",
            lambda: context is not None,
            raising=False,
        )
        monkeypatch.setattr(
            forward_context, "get_forward_context", lambda: context, raising=False
        )

    return use_context
