# SPDX-License-Identifier: Apache-2.0
"""Exercise PPHandler + PPCPUBroadcastRelay composition, env toggle, and shutdown."""

import ast
import os
import queue
import threading
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any
from unittest.mock import MagicMock

import pytest

ROOT = Path(__file__).resolve().parents[1]
PP_UTILS = ROOT / "third_party/vllm/vllm/v1/worker/gpu/pp_utils.py"
PP_RELAY = ROOT / "third_party/vllm/vllm/v1/worker/gpu/pp_cpu_broadcast.py"
MODEL_RUNNER = ROOT / "third_party/vllm/vllm/v1/worker/gpu/model_runner.py"


class _Arr(list):
    def _bin(self, o, fn):
        rhs = o if isinstance(o, list) else [o] * len(self)
        return _Arr(fn(a, b) for a, b in zip(self, rhs))

    __add__ = lambda s, o: s._bin(o, lambda a, b: a + b)  # noqa: E731
    __ge__ = lambda s, o: s._bin(o, lambda a, b: a >= b)  # noqa: E731
    __ne__ = lambda s, o: s._bin(o, lambda a, b: a != b)  # noqa: E731
    __and__ = lambda s, o: s._bin(o, lambda a, b: a and b)  # noqa: E731
    __or__ = lambda s, o: s._bin(o, lambda a, b: a or b)  # noqa: E731
    __invert__ = lambda s: _Arr(not v for v in s)  # noqa: E731
    any = lambda s: any(s)  # noqa: E731
    all = lambda s: all(s)  # noqa: E731

    def __getitem__(self, idx):
        if isinstance(idx, _Arr):
            if idx and isinstance(idx[0], bool):
                return _Arr(v for v, k in zip(self, idx) if k)
            return _Arr(self[i] for i in idx)
        return super().__getitem__(idx)


class _Buf:
    def __init__(
        self, flat, shape, dtype="int64", device="cpu", pin_memory=False, off=0
    ):
        self._s, self._o, self.shape = flat, off, shape
        self.dtype, self.device, self.pin_memory = dtype, device, pin_memory
        self.on_copy = None

    def numel(self):
        return self.shape[0] * (self.shape[1] if len(self.shape) == 2 else 1)

    def _vals(self):
        return self._s[self._o : self._o + self.numel()]

    @property
    def data(self):
        v = self._vals()
        if len(self.shape) == 2:
            c = self.shape[1]
            return [v[r * c : (r + 1) * c] for r in range(self.shape[0])]
        return v

    def contiguous(self):
        return self

    def record_stream(self, _):
        pass

    def reshape(self, _):
        out = _Buf(
            self._s, (self.numel(),), self.dtype, self.device, self.pin_memory, self._o
        )
        out.on_copy = self.on_copy
        return out

    def copy_(self, other, non_blocking=False):
        if self.on_copy is not None:
            self.on_copy(other, non_blocking)
        v = other._vals()
        self._s[self._o : self._o + len(v)] = v
        return self

    def view(self, *args):
        v = self._vals()
        if args == ("int32",):
            return _Buf(
                [w for x in v for w in (x & 0xFFFFFFFF, x >> 32)],
                (len(v) * 2,),
                "int32",
                self.device,
            )
        if args == ("int64",):
            return _Buf(
                [(v[i + 1] << 32) | (v[i] & 0xFFFFFFFF) for i in range(0, len(v), 2)],
                (len(v) // 2,),
                "int64",
                self.device,
            )
        out = _Buf(
            self._s, tuple(args), self.dtype, self.device, self.pin_memory, self._o
        )
        out.on_copy = self.on_copy
        return out

    def __getitem__(self, idx):
        if isinstance(idx, slice):
            a, b, _ = idx.indices(self.shape[0])
            step = self.shape[1] if len(self.shape) == 2 else 1
            sh = (b - a, self.shape[1]) if len(self.shape) == 2 else (b - a,)
            out = _Buf(
                self._s,
                sh,
                self.dtype,
                self.device,
                self.pin_memory,
                self._o + a * step,
            )
            out.on_copy = self.on_copy
            return out
        rows = (
            [r for r, k in zip(self.data, idx.data) if k]
            if idx.dtype == "bool"
            else [self.data[i] for i in idx.data]
        )
        out = _Buf(
            [x for r in rows for x in r],
            (len(rows), len(rows[0])),
            self.dtype,
            self.device,
        )
        out.on_copy = self.on_copy
        return out

    def __setitem__(self, idx, val):
        c = self.shape[1]
        for p, dst in enumerate(idx.data):
            self._s[self._o + dst * c : self._o + (dst + 1) * c] = val.data[p]


def _make_tensor(rows, dtype="int64", device="musa:0"):
    if rows and isinstance(rows[0], list):
        return _Buf(
            [x for r in rows for x in r], (len(rows), len(rows[0])), dtype, device
        )
    return _Buf(list(rows), (len(rows),), dtype, device)


def _exec_defs(path: Path, bindings: dict) -> dict:
    tree = ast.parse(path.read_text())
    tree.body = [
        n
        for n in tree.body
        if isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.Assign))
        or (isinstance(n, ast.ImportFrom) and n.module == "__future__")
    ]
    tree.body = [
        n
        for n in tree.body
        if not (
            isinstance(n, ast.Assign)
            and any(getattr(t, "id", None) == "logger" for t in n.targets)
        )
    ]
    ns = dict(bindings)
    source = "from __future__ import annotations\n" + ast.unparse(tree)
    exec(compile(source, str(path), "exec"), ns)
    return ns


def _build_env(*, is_musa=True, world_size=2, rank=0, group_ranks=None, ev_fn=None):
    group_ranks = group_ranks or [list(range(world_size))]
    my = next(g for g in group_ranks if rank in g)
    pp_group = NS(
        world_size=len(my),
        rank=rank,
        last_rank=my[-1],
        is_last_rank=(rank == my[-1]),
        group_ranks=group_ranks,
        make_sibling_device_group=MagicMock(return_value="dev_pg"),
    )
    wire, groups, waited = queue.SimpleQueue(), [], []

    def new_group(ranks, backend=None, group_desc=None, timeout=None):
        g = ("gloo", tuple(ranks), backend, group_desc, timeout)
        groups.append(g)
        return g

    def bcast(t, src=None, group=None, async_op=False):
        if async_op:
            return NS(
                wait=lambda: (t.copy_(wire.get(timeout=5.0)), waited.append(t.shape))
            )
        if pp_group.is_last_rank:
            wire.put(_Buf(list(t._vals()), t.shape, t.dtype, t.device))

    stream_state = {"current": None}
    copy_streams = []
    event_streams = []

    def empty(*sh, dtype="int64", device="cpu", pin_memory=False):
        sh = sh[0] if len(sh) == 1 and isinstance(sh[0], tuple) else sh
        n = sh[0] * (sh[1] if len(sh) == 2 else 1)
        buf = _Buf([0] * n, sh, dtype, device, pin_memory)
        if device == "cpu":
            buf.on_copy = lambda *_: copy_streams.append(stream_state["current"])
        return buf

    ev_fn = ev_fn or (lambda: NS(synchronize=MagicMock()))

    def make_stream(name):
        stream = NS(
            name=name,
            wait_event=MagicMock(),
            wait_stream=MagicMock(),
            synchronize=MagicMock(),
        )
        stream.record_event = MagicMock(
            side_effect=lambda: (event_streams.append(stream), ev_fn())[1]
        )
        return stream

    stream_state["current"] = make_stream("main")

    class _StreamContext:
        def __init__(self, target):
            self.target = target

        def __enter__(self):
            self.prev = stream_state["current"]
            stream_state["current"] = self.target
            return self.target

        def __exit__(self, *exc):
            stream_state["current"] = self.prev

    torch_mod = NS(
        Tensor=object,
        device=object,
        int64="int64",
        int32="int32",
        empty=empty,
        cat=lambda ts: _Buf(
            [x for t in ts for x in t._vals()],
            (sum(t.numel() for t in ts),),
            ts[0].dtype,
            ts[0].device,
        ),
        stack=lambda ts, dim=0: _make_tensor(
            [t.data for t in ts], ts[0].dtype, ts[0].device
        ),
        as_tensor=lambda a, device=None: _make_tensor(list(a), "bool", device),
        nn=NS(
            Module=object,
            functional=NS(
                pad=lambda t, p: _make_tensor(
                    [r + [0] * p[1] for r in t.data], t.dtype, t.device
                )
            ),
        ),
        cuda=NS(
            Event=object,
            current_stream=lambda d=None: stream_state["current"],
            Stream=lambda d=None: make_stream("stream"),
            stream=_StreamContext,
            set_device=MagicMock(),
            copy_streams=copy_streams,
            event_streams=event_streams,
        ),
        distributed=NS(new_group=new_group, broadcast=MagicMock(side_effect=bcast)),
    )
    np_mod = NS(
        ndarray=object,
        array=_Arr,
        zeros=lambda n, dtype: _Arr([0] * n),
        int32="int32",
        where=lambda m, x, y: _Arr(x if f else v for f, v in zip(m, y)),
    )
    platform = NS(
        is_musa=lambda: is_musa,
        is_xpu=lambda: False,
        is_pin_memory_available=lambda: True,
    )

    def async_h2d(d, device=None):
        if isinstance(d, _Buf):
            return _Buf(list(d._vals()), d.shape, d.dtype, device)
        return _make_tensor(list(d), "int32", device)

    common = dict(
        Any=Any,
        os=os,
        dataclass=dataclass,
        deque=deque,
        queue=queue,
        threading=threading,
        Iterable=Iterable,
        np=np_mod,
        envs=NS(VLLM_XPU_PP_MICROBATCH=True),
        logger=MagicMock(),
        torch=torch_mod,
        get_pp_group=lambda: pp_group,
        get_cpu_distributed_timeout_or_none=lambda: 60,
        current_platform=platform,
        NcclBroadcast=MagicMock(),
        async_tensor_h2d=async_h2d,
        InputBatch=object,
        IntermediateTensors=object,
        TYPE_CHECKING=False,
    )
    relay_ns = _exec_defs(PP_RELAY, common)
    pp_ns = _exec_defs(
        PP_UTILS,
        {
            **common,
            "PendingCPURecv": relay_ns["PendingCPURecv"],
            "PPCPUBroadcastRelay": relay_ns["PPCPUBroadcastRelay"],
            "maybe_create_pp_cpu_relay": relay_ns["maybe_create_pp_cpu_relay"],
        },
    )
    return (
        pp_ns["PPHandler"],
        relay_ns["PPCPUBroadcastRelay"],
        np_mod,
        pp_group,
        torch_mod,
        wire,
        groups,
        waited,
    )


def _batch(np_mod, idxs=(0, 1), num_draft_tokens=0):
    n = len(idxs)
    return NS(
        num_reqs=n,
        idx_mapping=_make_tensor(list(idxs), "int32"),
        idx_mapping_np=np_mod.array(idxs),
        num_computed_tokens_np=np_mod.array([1] * n),
        prefill_len_np=np_mod.array([1] * n),
        num_scheduled_tokens=1,
        num_draft_tokens=num_draft_tokens,
        max_seq_len_np=None,
        is_prefilling_np=np_mod.array([False] * n),
    )


def test_generic_naming_and_pp_cpu_broadcast_env_toggle(monkeypatch):
    assert "vllm_musa" not in PP_UTILS.read_text()
    assert "vllm_musa" not in PP_RELAY.read_text()

    monkeypatch.delenv("VLLM_PP_CPU_BROADCAST", raising=False)
    cls_m, relay_cls, _, pp_m, _, _, groups_m, _ = _build_env(
        is_musa=True, rank=2, group_ranks=[[0, 2, 4], [1, 3, 5]]
    )
    h_m = cls_m(4, 0, "musa:0")
    try:
        pp_m.make_sibling_device_group.assert_not_called()
        assert isinstance(h_m._cpu_relay, relay_cls)
        assert not isinstance(h_m, relay_cls)
        assert h_m.broadcasts == {} and h_m.broadcast_specs == {}
        assert h_m._cpu_relay.broadcast_group == (
            "gloo",
            (0, 2, 4),
            "gloo",
            "pp_broadcast",
            60,
        )
        assert len(groups_m) == 2 and h_m._cpu_relay._cpu_ring[0].pin_memory
    finally:
        h_m.shutdown()

    # VLLM_PP_CPU_BROADCAST=0 switches MUSA back to the device subgroup for MCCL tests.
    monkeypatch.setenv("VLLM_PP_CPU_BROADCAST", "0")
    cls_off, _, _, pp_off, _, _, groups_off, _ = _build_env(is_musa=True)
    h_off = cls_off(4, 0, "musa:0")
    pp_off.make_sibling_device_group.assert_called_once_with(group_desc="pp_broadcast")
    assert groups_off == [] and h_off._cpu_relay is None

    # Default on non-MUSA uses device subgroup; VLLM_PP_CPU_BROADCAST=1 forces Gloo.
    monkeypatch.delenv("VLLM_PP_CPU_BROADCAST", raising=False)
    cls_c, _, _, pp_c, _, _, groups_c, _ = _build_env(is_musa=False)
    h_c = cls_c(4, 0, "cuda:0")
    pp_c.make_sibling_device_group.assert_called_once_with(group_desc="pp_broadcast")
    assert groups_c == [] and h_c._cpu_relay is None

    monkeypatch.setenv("VLLM_PP_CPU_BROADCAST", "1")
    cls_on, relay_on, _, pp_on, _, _, groups_on, _ = _build_env(is_musa=False)
    h_on = cls_on(4, 0, "cuda:0")
    try:
        pp_on.make_sibling_device_group.assert_not_called()
        assert isinstance(h_on._cpu_relay, relay_on) and len(groups_on) == 1
    finally:
        h_on.shutdown()

    monkeypatch.setenv("VLLM_PP_CPU_BROADCAST", "invalid")
    cls_bad, *_ = _build_env(is_musa=True)
    with pytest.raises(ValueError, match="VLLM_PP_CPU_BROADCAST"):
        cls_bad(4, 0, "musa:0")


def test_pp3_packed_gloo_broadcast_spec_drafts_and_freed_masking(monkeypatch):
    monkeypatch.delenv("VLLM_PP_CPU_BROADCAST", raising=False)
    ev_sync = MagicMock()
    s_cls, _, np_s, _, torch_s, wire, _, _ = _build_env(
        world_size=3,
        rank=2,
        ev_fn=lambda: NS(synchronize=ev_sync),
    )
    sender = s_cls(4, 2, "musa:2")
    r_cls, _, np_r, _, torch_r, _, _, waited = _build_env(world_size=3, rank=1)
    torch_r.distributed.broadcast.side_effect = lambda t, **kw: NS(
        wait=lambda: (t.copy_(wire.get(timeout=5.0)), waited.append(t.shape))
    )
    receiver = r_cls(4, 2, "musa:1")
    try:
        assert receiver.get_prev_sampled_outputs() is None
        assert receiver.receive(_batch(np_r, num_draft_tokens=4), recv_drafts=True)
        sender.broadcast(
            _make_tensor([[11, 12, 0], [21, 22, 0]]),
            _make_tensor([2, 1], "int32"),
            _make_tensor([0, 1], "int32"),
            _batch(np_s, num_draft_tokens=4),
        )
        assert torch_s.cuda.copy_streams == [sender.broadcast_stream]
        assert torch_s.cuda.event_streams == [sender.broadcast_stream]

        # Pin the draft D2H copy and completion event to main_stream even when
        # the caller's current stream differs.
        with torch_s.cuda.stream(sender.broadcast_stream):
            sender.broadcast_drafts(_make_tensor([[101, 102], [201, 202]]))
        assert torch_s.cuda.copy_streams == [
            sender.broadcast_stream,
            sender.main_stream,
        ]
        assert torch_s.cuda.event_streams == [
            sender.broadcast_stream,
            sender.main_stream,
        ]
        sender.broadcast_stream.record_event.assert_called_once_with()
        sender.main_stream.record_event.assert_called_once_with()
        assert receiver.get_prev_sampled_outputs() is None
        assert receiver.get_prev_sampled_outputs() is None

        receiver.on_req_idx_freed(0)
        out = receiver.get_prev_sampled_outputs()
        assert waited == [(16,), (2, 2)]
        assert out["sampled_tokens"].data == [[11, 12, 0], [21, 22, 0]]
        assert out["num_sampled"].data == [2, 1] and out["num_rejected"].data == [0, 1]
        assert out["idx_mapping"].data == [-1, 1]
        assert out["draft_tokens"].data == [[101, 102], [201, 202]]
        assert ev_sync.call_count == 2
        torch_s.cuda.set_device.assert_called_once_with("musa:2")
    finally:
        sender.shutdown()
        receiver.shutdown()


def test_all_excluded_slot_waits_and_shutdown_drains_and_surfaces_errors(monkeypatch):
    monkeypatch.delenv("VLLM_PP_CPU_BROADCAST", raising=False)
    s_cls, _, np_s, _, _, wire, _, _ = _build_env(world_size=2, rank=1)
    sender = s_cls(4, 0, "musa:1")
    r_cls, _, np_r, _, torch_r, _, _, waited = _build_env(world_size=2, rank=0)
    torch_r.distributed.broadcast.side_effect = lambda t, **kw: NS(
        wait=lambda: (t.copy_(wire.get(timeout=5.0)), waited.append(t.shape))
    )
    receiver = r_cls(4, 0, "musa:0")
    try:
        for tok in (7, 8):
            assert receiver.get_prev_sampled_outputs() is None
            receiver.receive(_batch(np_r, (0,)), recv_drafts=False)
            sender.broadcast(
                _make_tensor([[tok]]),
                _make_tensor([1], "int32"),
                _make_tensor([0], "int32"),
                _batch(np_s, (0,)),
            )
            if tok == 7:
                receiver.on_req_idx_freed(0)
        assert receiver.get_prev_sampled_outputs() is None
        assert waited == [(4,)]
        sender.shutdown()
        receiver.shutdown()
        assert waited == [(4,), (4,)]
    finally:
        sender.shutdown()
        receiver.shutdown()

    # Worker thread exceptions surface on shutdown.
    bad_cls, _, np_b, _, _, _, _, _ = _build_env(
        world_size=2,
        rank=1,
        ev_fn=lambda: NS(
            synchronize=MagicMock(side_effect=RuntimeError("musa event boom"))
        ),
    )
    bad_sender = bad_cls(2, 0, "musa:1")
    bad_sender.broadcast(
        _make_tensor([[3]]),
        _make_tensor([1], "int32"),
        _make_tensor([0], "int32"),
        _batch(np_b, (0,)),
    )
    with pytest.raises(RuntimeError, match="PP CPU broadcast worker failed"):
        bad_sender.shutdown()


def test_model_runner_shutdown_calls_pp_handler_shutdown():
    cls = next(
        n
        for n in ast.parse(MODEL_RUNNER.read_text()).body
        if getattr(n, "name", None) == "GPUModelRunner"
    )
    fn = next(n for n in cls.body if getattr(n, "name", None) == "shutdown")
    events, scope = (
        [],
        dict(
            torch=NS(
                accelerator=NS(
                    synchronize=lambda: events.append("sync"), empty_cache=lambda: None
                )
            ),
            set_offloader=lambda _: None,
            current_platform=NS(is_rocm=lambda: False, is_cuda=lambda: False),
            free_before_shutdown=lambda _: None,
            clear_layer_kv_caches=lambda _: None,
            gc=NS(collect=lambda: None),
            logger=MagicMock(),
        ),
    )
    exec("from __future__ import annotations\n" + ast.unparse(fn), scope)
    scope["shutdown"](
        NS(
            pp_handler=NS(shutdown=lambda: events.append("pp")),
            eplb_state=NS(stop_async_loop=lambda: events.append("eplb")),
            aux_output_connector=None,
            vllm_config=object(),
        )
    )
    assert events == ["eplb", "pp", "sync"]
