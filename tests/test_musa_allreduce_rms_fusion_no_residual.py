# SPDX-License-Identifier: Apache-2.0
"""Tests for no-residual CAR+RMSNorm Inductor fusion and runtime collective fallback."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
FUSION_PASS = ROOT / "vllm_musa/_inductor/musa_allreduce_rms_fusion.py"
FUSED_OPS = ROOT / "vllm_musa/fused_allreduce_rmsnorm_ops.py"


def test_no_residual_pattern_matches_musa_jit_car_and_call_does_not_return_early() -> (
    None
):
    source = FUSION_PASS.read_text(encoding="utf-8")
    tree = ast.parse(source)

    no_res_cls = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "MusaAllReduceRMSNormPattern"
    )
    no_res_src = ast.get_source_segment(source, no_res_cls)
    assert no_res_src is not None
    assert "torch.ops.vllm.musa_jit_custom_all_reduce.default(" in no_res_src
    assert "torch.ops.vllm.all_reduce.default(" in no_res_src
    assert "first_return_only" in no_res_src

    pass_cls = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef)
        and node.name == "MusaAllReduceRMSNormFusionPass"
    )
    call_fn = next(
        node
        for node in pass_cls.body
        if isinstance(node, ast.FunctionDef) and node.name == "__call__"
    )
    call_src = ast.get_source_segment(source, call_fn)
    assert call_src is not None
    assert "if manual_count:" not in call_src
    assert "pattern_count = self.patterns.apply(graph)" in call_src
    assert "self.matched_count = manual_count + pattern_count" in call_src


def test_fused_ops_runtime_falls_back_to_collective_when_comm_rejects(
    monkeypatch,
) -> None:
    import sys

    source = FUSED_OPS.read_text(encoding="utf-8")
    tree = ast.parse(source)
    helper_names = {
        "_collective_all_reduce_fallback",
        "_musa_fused_allreduce_rms_norm_impl",
        "_musa_fused_allreduce_residual_rms_norm_impl",
        "_musa_fused_allreduce_residual_rms_norm_no_raw_impl",
    }
    funcs = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in helper_names
    ]
    assert {f.name for f in funcs} == helper_names

    class FakeTensor:
        def __init__(self, val: float):
            self.val = val

        def contiguous(self):
            return self

        def clone(self):
            return FakeTensor(self.val)

    fake_comms: dict[int, object] = {}
    tp_reduced: list[FakeTensor] = []
    mp_state = {"initialized": True, "raise_err": False}

    def fake_tp_all_reduce(tensor: FakeTensor) -> FakeTensor:
        if mp_state["raise_err"]:
            raise RuntimeError("collective transport failure")
        tp_reduced.append(tensor)
        return FakeTensor(tensor.val * 2.0)

    fake_comm_op_mod = SimpleNamespace(
        tensor_model_parallel_all_reduce=fake_tp_all_reduce
    )
    fake_pstate_mod = SimpleNamespace(
        model_parallel_is_initialized=lambda: mp_state["initialized"]
    )
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "vllm.distributed", SimpleNamespace())
    monkeypatch.setitem(
        sys.modules, "vllm.distributed.communication_op", fake_comm_op_mod
    )
    monkeypatch.setitem(sys.modules, "vllm.distributed.parallel_state", fake_pstate_mod)

    fake_vllm = SimpleNamespace(
        ir=SimpleNamespace(
            ops=SimpleNamespace(
                rms_norm=lambda x, w, eps: FakeTensor(x.val * w.val + eps),
                fused_add_rms_norm=lambda x, res, w, eps: (
                    FakeTensor((x.val + res.val) * w.val + eps),
                    FakeTensor(x.val + res.val),
                ),
            )
        )
    )
    ns = {
        "Any": object,
        "torch": SimpleNamespace(Tensor=FakeTensor),
        "vllm": fake_vllm,
        "get_musa_jit_custom_allreduce_comm": lambda cid: fake_comms[cid],
    }
    exec(
        compile(ast.Module(body=funcs, type_ignores=[]), str(FUSED_OPS), "exec"),
        ns,
    )

    fake_comms[1] = SimpleNamespace(
        custom_all_reduce=lambda _t: None,
        fused_allreduce_rmsnorm=lambda *_a: None,
        fused_allreduce_residual_rmsnorm=lambda *_a: None,
        fused_allreduce_residual_rmsnorm_no_raw=lambda *_a: None,
    )

    rms, raw = ns["_musa_fused_allreduce_rms_norm_impl"](
        FakeTensor(3.0), FakeTensor(2.0), 0.5, 1
    )
    assert raw.val == 6.0
    assert rms.val == 12.5

    rms_r, res_r, raw_r = ns["_musa_fused_allreduce_residual_rms_norm_impl"](
        FakeTensor(3.0), FakeTensor(1.0), FakeTensor(2.0), 0.5, 1
    )
    assert raw_r.val == 6.0
    assert res_r.val == 7.0
    assert rms_r.val == 14.5

    rms_nr, res_nr = ns["_musa_fused_allreduce_residual_rms_norm_no_raw_impl"](
        FakeTensor(3.0), FakeTensor(1.0), FakeTensor(2.0), 0.5, 1
    )
    assert res_nr.val == 7.0
    assert rms_nr.val == 14.5
    assert len(tp_reduced) == 3

    # Collective errors must propagate directly instead of being swallowed.
    mp_state["raise_err"] = True
    with pytest.raises(RuntimeError, match="collective transport failure"):
        ns["_musa_fused_allreduce_rms_norm_impl"](
            FakeTensor(3.0), FakeTensor(2.0), 0.5, 1
        )
    mp_state["raise_err"] = False

    # Uninitialized model parallel or graph capture raises rejection RuntimeError.
    mp_state["initialized"] = False
    with pytest.raises(RuntimeError, match="requires the registered communicator"):
        ns["_musa_fused_allreduce_rms_norm_impl"](
            FakeTensor(3.0), FakeTensor(2.0), 0.5, 1
        )

    mp_state["initialized"] = True
    fake_comms[3] = SimpleNamespace(
        _IS_CAPTURING=True,
        fused_allreduce_rmsnorm=lambda *_a: None,
    )
    with pytest.raises(RuntimeError, match="requires the registered communicator"):
        ns["_musa_fused_allreduce_rms_norm_impl"](
            FakeTensor(3.0), FakeTensor(2.0), 0.5, 3
        )


def test_mixed_residual_and_no_residual_fx_graph_fuses_both_on_torch(
    monkeypatch,
) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("vllm")
    import vllm.ir.ops
    from torch._inductor.pattern_matcher import PatternMatcherPass
    from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode

    from vllm_musa._inductor.musa_allreduce_rms_fusion import (
        MusaAllReduceRMSNormFusionPass,
        MusaAllReduceRMSNormPattern,
    )

    device = "musa" if (hasattr(torch, "musa") and torch.musa.is_available()) else "cpu"
    pm_pass = PatternMatcherPass(pass_name="test_no_res_musa_car")

    with FakeTensorMode():
        torch._inductor.pattern_matcher._seen_patterns.clear()
        MusaAllReduceRMSNormPattern(
            epsilon=1e-6,
            dtype=torch.bfloat16,
            device=device,
            group_name="tp:0",
            comm_id=7,
            jit_comm_id=7,
        ).register(pm_pass)

        def fn(x: torch.Tensor, res: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor):
            car0 = torch.ops.vllm.musa_jit_custom_all_reduce.default(x, 7)
            norm0 = vllm.ir.ops.rms_norm(car0, w1, 1e-6)
            car1 = torch.ops.vllm.musa_jit_custom_all_reduce.default(norm0, 7)
            add1 = torch.add(car1, res)
            norm1 = vllm.ir.ops.rms_norm(add1, w2, 1e-6)
            return norm1, add1

        from torch.fx.experimental.proxy_tensor import make_fx

        gm = make_fx(fn)(
            torch.empty((4, 16), dtype=torch.bfloat16, device=device),
            torch.empty((4, 16), dtype=torch.bfloat16, device=device),
            torch.empty((16,), dtype=torch.bfloat16, device=device),
            torch.empty((16,), dtype=torch.bfloat16, device=device),
        )

        dummy_pass = object.__new__(MusaAllReduceRMSNormFusionPass)
        dummy_pass.pass_name = "musa_allreduce_rmsnorm_fusion"
        dummy_pass.disabled = False
        dummy_pass.jit_comm_id = 7
        dummy_pass.comm_id = 7
        dummy_pass.hidden_dim = 16
        dummy_pass.patterns = pm_pass
        if device == "cpu":
            monkeypatch.setattr(
                dummy_pass,
                "_manual_residual_inputs_supported",
                lambda car, residual, weight: all(
                    isinstance(dummy_pass._node_tensor_meta(n), FakeTensor)
                    for n in (car.args[0], car, residual, weight)
                ),
            )

        dummy_pass(gm.graph)

    targets = [str(n.target) for n in gm.graph.nodes if n.op == "call_function"]
    assert dummy_pass.matched_count == 2
    assert any("musa_fused_allreduce_rms_norm" in t for t in targets), targets
    assert any("musa_fused_allreduce_residual_rms_norm_no_raw" in t for t in targets), (
        targets
    )
