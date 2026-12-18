# SPDX-License-Identifier: Apache-2.0
"""Tests for physical GPU capability mapping, DFlash piecewise routing, and QKV."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
PLATFORM = ROOT / "vllm_musa/platform.py"
POLICY = ROOT / "vllm_musa/optimization_contract/policy.py"
GATED_QKV = ROOT / "vllm_musa/ir/gated_qkv.py"


def test_mtml_platform_maps_logical_device_id_to_physical() -> None:
    source = PLATFORM.read_text(encoding="utf-8")
    assert "physical_device_id = cls.device_id_to_physical_device_id(device_id)" in (
        source
    )
    assert "pynvml.nvmlDeviceGetHandleByIndex(physical_device_id)" in source
    assert "except (RuntimeError, pynvml.NVMLError):" in source

    non_mtml = source[source.index("class NonMtmlMUSAPlatform") :]
    assert "logger.exception(" not in non_mtml
    assert "logger.warning(" in non_mtml


def test_dflash_draft_keeps_target_piecewise_policy() -> None:
    tree = ast.parse(POLICY.read_text(encoding="utf-8"))
    fn_node = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "will_capture_piecewise_cudagraph"
    )
    ns = {"Any": object}
    exec(
        compile(ast.Module(body=[fn_node], type_ignores=[]), str(POLICY), "exec"),
        ns,
    )
    will_capture = ns["will_capture_piecewise_cudagraph"]

    base_cfg = SimpleNamespace(
        model_config=SimpleNamespace(enforce_eager=False),
        compilation_config=SimpleNamespace(mode=None, cudagraph_mode=None),
        speculative_config=None,
    )
    assert will_capture(base_cfg) is True

    dflash_cfg = SimpleNamespace(
        model_config=SimpleNamespace(enforce_eager=False),
        compilation_config=SimpleNamespace(mode=None, cudagraph_mode=None),
        speculative_config=SimpleNamespace(
            use_dflash=lambda: True, num_speculative_tokens=8
        ),
    )
    assert will_capture(dflash_cfg) is True
    for piecewise in (True, False):
        dflash_cfg.compilation_config.cudagraph_mode = SimpleNamespace(
            has_piecewise_cudagraphs=lambda enabled=piecewise: enabled
        )
        assert will_capture(dflash_cfg) is piecewise
    assert "VLLM_MUSA_DFLASH_FULL_WRAP" not in PLATFORM.read_text()


def test_gated_qkv_uses_current_device_when_index_is_none() -> None:
    source = GATED_QKV.read_text(encoding="utf-8")
    assert "packed_qkv.device.index or 0" not in source
    assert "torch.musa.current_device()" in source


def test_resolver_normalizes_int_enum_by_member_name() -> None:
    from enum import IntEnum

    resolver_path = ROOT / "vllm_musa/optimization_contract/resolver.py"
    tree = ast.parse(resolver_path.read_text(encoding="utf-8"))
    fn_node = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_normalize_name"
    )
    ns = {"Any": object, "Enum": IntEnum.__mro__[2]}
    exec(
        compile(
            ast.Module(body=[fn_node], type_ignores=[]), str(resolver_path), "exec"
        ),
        ns,
    )
    normalize_name = ns["_normalize_name"]

    class DummyMode(IntEnum):
        NONE = 0
        VLLM_COMPILE = 3

    assert normalize_name(DummyMode.NONE) == "none"
    assert normalize_name(DummyMode.VLLM_COMPILE) == "vllm_compile"


def test_mtml_get_device_capability_with_musa_visible_devices(
    monkeypatch, mock_pymtml, offline_torchada_stub
) -> None:
    pytest.importorskip("torch")
    import sys

    import vllm_musa.platform as musa_platform
    from vllm_musa.platform import MtmlMUSAPlatform

    class CustomNVMLError(Exception):
        pass

    queried_indices: list[int] = []
    caps_by_phys = {0: (2, 1), 1: (2, 2), 3: (3, 1)}

    fake_pymtml = SimpleNamespace(
        NVMLError=CustomNVMLError,
        NVML_P2P_CAPS_INDEX_NVLINK=0,
        NVML_P2P_STATUS_OK=0,
        nvmlInit=lambda: None,
        nvmlShutdown=lambda: None,
        nvmlDeviceGetCount=lambda: 4,
        nvmlDeviceGetName=lambda h: f"MTT-{h}",
        nvmlDeviceGetHandleByIndex=lambda idx: (queried_indices.append(idx), idx)[1],
        nvmlDeviceGetCudaComputeCapability=lambda h: (
            (_ for _ in ()).throw(CustomNVMLError("bad gpu"))
            if h not in caps_by_phys
            else caps_by_phys[h]
        ),
    )
    monkeypatch.setattr(musa_platform, "pynvml", fake_pymtml)

    MtmlMUSAPlatform.get_device_capability.cache_clear()
    try:
        monkeypatch.setenv("MUSA_VISIBLE_DEVICES", "3,1")
        cap0 = MtmlMUSAPlatform.get_device_capability(0)
        cap1 = MtmlMUSAPlatform.get_device_capability(1)
        assert (cap0.major, cap0.minor) == (3, 1)
        assert (cap1.major, cap1.minor) == (2, 2)
        assert queried_indices == [3, 1]

        # Remapping MUSA_VISIBLE_DEVICES in tests clears the classmethod cache.
        monkeypatch.setenv("MUSA_VISIBLE_DEVICES", "1,3")
        MtmlMUSAPlatform.get_device_capability.cache_clear()
        cap0_after = MtmlMUSAPlatform.get_device_capability(0)
        assert (cap0_after.major, cap0_after.minor) == (2, 2)
        assert queried_indices == [3, 1, 1]

        # Unmapped physical GPU raising NVMLError returns None cleanly.
        monkeypatch.setenv("MUSA_VISIBLE_DEVICES", "2")
        MtmlMUSAPlatform.get_device_capability.cache_clear()
        assert MtmlMUSAPlatform.get_device_capability(0) is None

        # MTML returning (0, 0) on physical GPUs 4..7 falls back to device name.
        caps_by_phys[4] = (0, 0)
        caps_by_phys[5] = (0, 0)
        caps_by_phys[6] = (0, 0)
        caps_by_phys[7] = (0, 0)
        names_by_phys = {
            4: "MTT S80",
            5: "MTT S5000",
            6: b"MTT S4000",
            7: "Unknown Device",
        }
        fake_pymtml.nvmlDeviceGetName = lambda h: names_by_phys.get(h, f"MTT-{h}")
        monkeypatch.setenv("MUSA_VISIBLE_DEVICES", "4,5,6,7")
        MtmlMUSAPlatform.get_device_capability.cache_clear()
        assert MtmlMUSAPlatform.get_device_capability(0) == (2, 1)
        assert MtmlMUSAPlatform.get_device_capability(1) == (3, 1)
        assert MtmlMUSAPlatform.get_device_capability(2) == (2, 2)
        assert MtmlMUSAPlatform.get_device_capability(3) is None
    finally:
        MtmlMUSAPlatform.get_device_capability.cache_clear()
        if "pymtml" not in sys.modules or isinstance(
            sys.modules["pymtml"], type(mock_pymtml)
        ):
            sys.modules.pop("vllm_musa.platform", None)
