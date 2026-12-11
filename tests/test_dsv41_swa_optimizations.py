# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from vllm_musa import _custom_ops as musa_ops
from vllm_musa.kernels import deepseek_v4_rope_kv_insert as rk
from vllm_musa.v1.attention.ops import flashmla

ROOT = Path(__file__).resolve().parents[1]
SERIES = ROOT / "vllm_musa" / "patches" / "series"


def test_shared_prefill_compressed_kv_reuses_chunks_for_current_source(
    use_forward_context,
) -> None:
    use_forward_context(SimpleNamespace())
    workspace = torch.empty((2, 6, 4))
    populate = Mock()

    def gather(source, start, width, value):
        key = (source, 4, start, start + 2, width)
        prefix = workspace[:, :width]
        workspace.fill_(-1)
        populate.side_effect = lambda view: view.fill_(value)
        flashmla.shared_prefill_compressed_kv_gather(key, prefix, populate)
        return prefix

    # The source and each consumer visit both chunks using the same workspace.
    for _ in range(3):
        assert torch.all(gather("src", 0, 2, 1) == 1)
        assert torch.all(gather("src", 2, 3, 2) == 2)
    assert populate.call_count == 2

    assert torch.all(gather("new_src", 0, 2, 3) == 3)
    assert torch.all(gather("src", 0, 2, 4) == 4)
    assert populate.call_count == 4

    use_forward_context(SimpleNamespace())
    assert torch.all(gather("src", 0, 2, 5) == 5)
    assert populate.call_count == 5


def test_shared_prefill_compressed_kv_caps_retained_bytes(
    use_forward_context, monkeypatch: pytest.MonkeyPatch
) -> None:
    use_forward_context(SimpleNamespace())
    workspace = torch.empty((2, 8), dtype=torch.bfloat16)
    monkeypatch.setattr(flashmla, "_PREFILL_COMPRESSED_KV_CACHE_BYTES", 24)
    populate = Mock()

    def gather(source, start, width, value):
        prefix = workspace[:, :width]
        workspace.fill_(-1)
        populate.side_effect = lambda view: view.fill_(value)
        key = (source, 1, start, start + 2, width)
        flashmla.shared_prefill_compressed_kv_gather(key, prefix, populate)
        return prefix

    # A 32-byte chunk cannot fit even when the cache is empty.
    with patch.object(torch.Tensor, "clone", side_effect=AssertionError):
        assert torch.all(gather("src", 0, 8, 1) == 1)
    assert torch.all(gather("src", 2, 4, 2) == 2)  # 16 bytes
    assert torch.all(gather("src", 4, 2, 3) == 3)  # 8 bytes, exact fit
    with patch.object(torch.Tensor, "clone", side_effect=AssertionError):
        assert torch.all(gather("src", 2, 4, 0) == 2)
        assert torch.all(gather("src", 4, 2, 0) == 3)
        for value in (4, 5):
            assert torch.all(gather("src", 6, 1, value) == value)
    assert populate.call_count == 5

    assert torch.all(gather("next_src", 0, 6, 6) == 6)
    assert torch.all(gather("next_src", 0, 6, 0) == 6)
    assert populate.call_count == 6


def test_shared_prefill_compressed_kv_in_place_lease_reuses_without_cloning(
    use_forward_context, monkeypatch: pytest.MonkeyPatch
) -> None:
    use_forward_context(SimpleNamespace())
    monkeypatch.setattr(flashmla, "is_current_stream_capturing", lambda: False)
    workspace = torch.full((1, 8, 4), -1.0, dtype=torch.bfloat16)
    populate = Mock()

    def gather(
        source: str,
        width: int,
        value: float,
        *,
        source_written: bool,
        swa_value: float,
        prefix_start_offset: int | None = None,
        intervening_high_water: int = 0,
    ) -> torch.Tensor:
        key = (source, 1, 0, 1, width)
        prefix = workspace[:, :width]
        populate.side_effect = lambda view: view.fill_(value)
        with patch.object(torch.Tensor, "clone", side_effect=AssertionError):
            flashmla.shared_prefill_compressed_kv_gather(
                key,
                prefix,
                populate,
                in_place_reuse=True,
                source_written=source_written,
                prefix_start_offset=prefix_start_offset,
                intervening_high_water=intervening_high_water,
            )
        # Disjoint SWA suffix write must not disturb the compressed prefix.
        workspace[:, width:].fill_(swa_value)
        return prefix

    assert torch.all(
        gather(
            "src",
            5,
            1.0,
            source_written=True,
            swa_value=10.0,
            prefix_start_offset=1024,
            intervening_high_water=0,
        )
        == 1.0
    )
    assert populate.call_count == 1
    assert torch.all(workspace[:, 5:] == 10.0)

    # Consumer layers reuse in place even when an intervening caller (e.g. W4AFP8 MoE)
    # writes up to 1024 bytes below the tail-aligned prefix_start_offset.
    assert torch.all(
        gather(
            "src",
            5,
            9.0,
            source_written=False,
            swa_value=20.0,
            prefix_start_offset=1024,
            intervening_high_water=512,
        )
        == 1.0
    )
    assert torch.all(
        gather(
            "src",
            5,
            8.0,
            source_written=False,
            swa_value=30.0,
            prefix_start_offset=1024,
            intervening_high_water=1024,
        )
        == 1.0
    )
    assert populate.call_count == 1
    assert torch.all(workspace[:, 5:] == 30.0)

    # An intervening caller whose high-water mark overlaps prefix_start_offset
    # (> 1024) automatically forces repopulation.
    assert torch.all(
        gather(
            "src",
            5,
            1.5,
            source_written=False,
            swa_value=35.0,
            prefix_start_offset=1024,
            intervening_high_water=1280,
        )
        == 1.5
    )
    assert populate.call_count == 2

    # An intervening SWA-only layer invalidates the lease so consumers repopulate.
    flashmla.invalidate_prefill_compressed_kv_lease()
    assert torch.all(
        gather(
            "src",
            5,
            2.0,
            source_written=False,
            swa_value=40.0,
            prefix_start_offset=1024,
            intervening_high_water=0,
        )
        == 2.0
    )
    assert populate.call_count == 3

    # Missing workspace introspection (prefix_start_offset=None) fails closed
    # and repopulates instead of trusting an unchecked data_ptr().
    assert torch.all(
        gather(
            "src",
            5,
            2.5,
            source_written=False,
            swa_value=45.0,
            prefix_start_offset=None,
            intervening_high_water=0,
        )
        == 2.5
    )
    assert populate.call_count == 4

    # A new KV-source layer refreshes the prefix even if key/shape and offset match.
    assert torch.all(
        gather(
            "src",
            5,
            3.0,
            source_written=True,
            swa_value=50.0,
            prefix_start_offset=1024,
            intervening_high_water=0,
        )
        == 3.0
    )
    assert populate.call_count == 5

    # Stream capture always records the dequantize write and invalidates the lease.
    monkeypatch.setattr(flashmla, "is_current_stream_capturing", lambda: True)
    assert torch.all(
        gather(
            "src",
            5,
            4.0,
            source_written=False,
            swa_value=60.0,
            prefix_start_offset=1024,
            intervening_high_water=0,
        )
        == 4.0
    )
    assert populate.call_count == 6


def test_shared_prefill_compressed_kv_queries_workspace_manager_high_water(
    use_forward_context, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vllm.v1.worker.workspace import (
        current_workspace_manager,
        init_workspace_manager,
        reset_workspace_manager,
    )

    if hasattr(torch, "accelerator") and not torch.accelerator.is_available():
        monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)

    reset_workspace_manager()
    init_workspace_manager(torch.device("cpu"))
    try:
        use_forward_context(SimpleNamespace())
        monkeypatch.setattr(flashmla, "is_current_stream_capturing", lambda: False)
        mgr = current_workspace_manager()
        # Reserve 2048 bytes in the workspace slot.
        mgr.get_simultaneous(((2048,), torch.uint8))
        mgr.lock()
        populate = Mock()
        key = ("src", 1, 0, 1, 4)

        def step(source_written: bool, fill_value: float) -> torch.Tensor:
            indices, lens, kv = flashmla.get_prefill_workspace(
                mgr, max_num_batched_tokens=3, combined_topk=23, kv_shape=(1, 7, 16)
            )
            # Aligned sizes are 512 B for indices, 256 B for lens and 256 B for KV.
            assert lens.data_ptr() - indices.data_ptr() == 512
            assert kv.data_ptr() - indices.data_ptr() == 1792
            prefix = kv[:, :4]
            populate.side_effect = lambda view: view.fill_(fill_value)
            flashmla.shared_prefill_compressed_kv_gather(
                key,
                prefix,
                populate,
                in_place_reuse=True,
                source_written=source_written,
            )
            kv[:, 4:].fill_(-9.0)
            return prefix

        # Source layer populates tail-aligned prefix at offset 1792.
        assert torch.all(step(True, 1.0) == 1.0)
        assert populate.call_count == 1

        # Intervening head-aligned scratch (1024 B <= 1792 B) preserves reuse.
        (moe_scratch,) = mgr.get_simultaneous(((1024,), torch.uint8))
        moe_scratch.fill_(7)
        assert torch.all(step(False, 2.0) == 1.0)
        assert populate.call_count == 1

        # Overlapping intervening scratch (2048 B > 1792 B) forces repopulation.
        (big_scratch,) = mgr.get_simultaneous(((2048,), torch.uint8))
        big_scratch.fill_(9)
        assert torch.all(step(False, 3.0) == 3.0)
        assert populate.call_count == 2

        # A tensor outside WorkspaceManager returns (None, 0) and fails closed.
        outside = torch.full((1, 4, 16), -1.0, dtype=torch.bfloat16)
        populate.side_effect = lambda view: view.fill_(4.0)
        flashmla.shared_prefill_compressed_kv_gather(
            key,
            outside,
            populate,
            in_place_reuse=True,
            source_written=False,
        )
        assert torch.all(outside == 4.0)
        assert populate.call_count == 3
        flashmla.shared_prefill_compressed_kv_gather(
            key,
            outside,
            populate,
            in_place_reuse=True,
            source_written=False,
        )
        assert populate.call_count == 4
    finally:
        reset_workspace_manager()


def test_swa_only_pack8_routes_aligned_single_request_to_mate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[dict[str, object]] = []

    def fake_pack8(**kwargs):
        seen.append(kwargs)
        q_in = kwargs["q"]
        out = torch.full_like(q_in, 4.0)
        aux = torch.zeros((q_in.shape[0], q_in.shape[1]), dtype=torch.float32)
        return out, aux, aux

    monkeypatch.setattr(flashmla, "_mate_sparse_pack8_fwd", fake_pack8)
    monkeypatch.setattr(flashmla, "_is_musa_tensor", lambda tensor: True)
    monkeypatch.setattr(flashmla, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(flashmla.logger, "info_once", lambda *args, **kwargs: None)

    q = torch.ones((16, 64, 512), dtype=torch.bfloat16)
    kv = torch.full((16, 1, 512), 2.0, dtype=torch.bfloat16)
    sink = torch.arange(64, dtype=torch.float32)
    out = torch.full((16, 64, 512), -5.0, dtype=torch.bfloat16)

    used = flashmla.maybe_flash_mla_swa_only_prefill_pack8(
        q=q,
        kv=kv,
        sm_scale=0.125,
        attn_sink=sink,
        out=out,
        local_heads=8,
        causal_window=128,
    )
    assert used is True
    assert len(seen) == 1
    assert seen[0]["q"].shape == (16, 8, 512)
    assert seen[0]["attn_sink"].shape == (8,)
    assert seen[0]["causal_window"] == 128
    assert torch.all(out[:, :8, :] == 4.0)
    assert torch.all(out[:, 8:, :] == -5.0)

    # Unaligned sequence lengths or prefix-cached chunks (kv.shape[0] != q.shape[0])
    # fail closed so the caller falls through to MATE direct-out sparse prefill.
    assert not flashmla.maybe_flash_mla_swa_only_prefill_pack8(
        q=torch.ones((12, 64, 512), dtype=torch.bfloat16),
        kv=torch.ones((12, 1, 512), dtype=torch.bfloat16),
        sm_scale=0.125,
        attn_sink=sink,
        out=torch.empty((12, 64, 512), dtype=torch.bfloat16),
        local_heads=8,
        causal_window=128,
    )
    assert not flashmla.maybe_flash_mla_swa_only_prefill_pack8(
        q=q,
        kv=torch.ones((24, 1, 512), dtype=torch.bfloat16),
        sm_scale=0.125,
        attn_sink=sink,
        out=out,
        local_heads=8,
        causal_window=128,
    )


def test_pack8_import_error_warns_on_eligible_fallback(monkeypatch) -> None:
    error = ImportError("missing flash_mla_sparse_fwd_pack8")
    monkeypatch.setattr(flashmla, "_mate_sparse_pack8_fwd", None)
    monkeypatch.setattr(flashmla, "_MATE_SPARSE_PACK8_IMPORT_ERROR", error)
    monkeypatch.setattr(flashmla, "_is_musa_tensor", lambda tensor: True)
    monkeypatch.setattr(flashmla, "is_current_stream_capturing", lambda: False)
    q = torch.empty((8, 8, 512), dtype=torch.bfloat16)
    kv = torch.empty((8, 1, 512), dtype=q.dtype)
    out = torch.empty_like(q)
    with patch.object(flashmla.logger, "warning_once") as warn:
        assert not flashmla.maybe_flash_mla_swa_only_prefill_pack8(
            q, kv, 0.125, None, out, local_heads=4, causal_window=128
        )
        warn.assert_not_called()
        assert not flashmla.maybe_flash_mla_swa_only_prefill_pack8(
            q, kv, 0.125, None, out, local_heads=8, causal_window=128
        )
        warn.assert_called_once()
        assert warn.call_args.args[1] is error


@pytest.mark.parametrize("use_persistence", [False, True])
def test_direct_out_uses_mate_persistence_policy(use_persistence: bool) -> None:
    mate_policy = Mock(return_value=use_persistence)
    captured_kwargs: list[dict[str, object]] = []
    captured_exec_args: list[tuple[object, ...]] = []

    class _Adapter:
        result_idx = [3, 4, 5]

        def executable(self, *args):
            captured_exec_args.append(args)

    def fake_factory(*args, **kwargs):
        captured_kwargs.append(kwargs)
        return SimpleNamespace(
            execution_backend="tvm_ffi",
            adapter=_Adapter(),
            prim_func=SimpleNamespace(
                params=[
                    SimpleNamespace(name=n)
                    for n in flashmla._MATE_SPARSE_DIRECT_OUT_NOSINK_PARAM_NAMES
                ]
            ),
        )

    # Expand without allocating the full long-query tensors.
    seq_len = 65536
    q = torch.zeros((1, 64, 512), dtype=torch.bfloat16).expand(seq_len, 64, 512)
    kv = torch.zeros((1, 1, 512), dtype=torch.bfloat16)
    indices = torch.zeros((1, 1, 64), dtype=torch.int32).expand(seq_len, 1, 64)
    topk_length = torch.zeros((1,), dtype=torch.int32).expand(seq_len)
    out = torch.zeros((1, 64, 512), dtype=torch.bfloat16).expand(seq_len, 64, 512)

    with (
        patch.multiple(
            flashmla,
            _mate_resolve_num_mps=lambda device, requested: 60,
            _mate_sparse_model1_kernel=object(),
            _mate_skip_kernel_launch_if_dry_run=lambda: False,
            _mate_prep_strided_tensor=lambda name, t, multiple: (t, tuple(t.shape)),
            _mate_validate_prefill_attn_sink=lambda sink, heads: sink,
            _mate_validate_token_lengths=lambda lengths, n, name: lengths,
            _mate_jit_for_tensor_addressing=lambda fn, q_t, kv_t, idx_t: fake_factory,
            _mate_tensor_byte_span=lambda t: 1024,
            _mate_use_model1_persistence=mate_policy,
        ),
        patch.object(flashmla.logger, "info_once", lambda *a, **k: None),
    ):
        res = flashmla._flash_mla_sparse_fwd_direct_out(
            q, kv, indices, 1.0, None, topk_length, out
        )

    assert res is not None

    # Returning None from direct_executable and populating lazy _get_executable
    # verifies cold first-compile TileLang TVMFFIKernelAdapter resolution.
    class _LazyAdapter:
        executable = None
        result_idx = [3, 4, 5]

        def _get_executable(self, device):
            return _Adapter().executable

    lazy_kernel = SimpleNamespace(
        execution_backend="tvm_ffi",
        adapter=_LazyAdapter(),
        prim_func=SimpleNamespace(
            params=[
                SimpleNamespace(name=n)
                for n in flashmla._MATE_SPARSE_DIRECT_OUT_NOSINK_PARAM_NAMES
            ]
        ),
    )
    assert flashmla._has_expected_mate_sparse_direct_out_abi(
        lazy_kernel, has_attn_sink=False, device=q.device
    )
    mate_policy.assert_called_once_with(seq_len, 64, topk_length)
    assert captured_kwargs[0]["is_persistence"] is use_persistence
    # persistent_blocks is the second-to-last scalar argument before kv_span_bytes.
    assert captured_exec_args[0][-2] == (60 if use_persistence else 0)


def test_kv_rope_insert_only_trims_padded_slots_without_dummy_q(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kv = torch.zeros((5, 512), dtype=torch.bfloat16)
    kv_cache = torch.zeros((2, 32, 584), dtype=torch.uint8)
    slots = torch.arange(8, dtype=torch.int64)
    positions = torch.arange(5, dtype=torch.int64)
    cos_sin = torch.zeros((16, 64), dtype=torch.float32)
    assert rk.kv_rope_insert_only_supported(
        kv, kv_cache, slots[:5], positions, cos_sin, 32
    )

    seen_grids: list[tuple[int, int]] = []
    seen_kwargs: list[dict[str, object]] = []

    class _FakeKernel:
        def __getitem__(self, grid):
            seen_grids.append(grid)

            def _launch(*args, **kwargs):
                seen_kwargs.append(kwargs)

            return _launch

    monkeypatch.setattr(rk, "_dsv4_rope_kv_insert_kernel", _FakeKernel())
    musa_ops.deepseek_v4_kv_rope_insert(
        kv, kv_cache, slots, positions, cos_sin, 1e-6, 32
    )
    assert seen_grids == [(5, 1)]
    assert seen_kwargs[0]["IN_HEADS"] == 0
    assert seen_kwargs[0]["OUT_HEADS"] == 0
    assert seen_kwargs[0]["KV_BLOCK"] == 0


def test_rope_kv_insert_eager_prefill_writes_only_real_heads_into_zero_buffer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(rk, "_ZERO_PADDED_Q_BUFFERS", {})
    stream = SimpleNamespace(musa_stream=1)
    monkeypatch.setattr(
        torch,
        "musa",
        SimpleNamespace(current_stream=lambda device: stream),
        raising=False,
    )
    monkeypatch.setattr(rk, "is_current_stream_capturing", lambda: False)

    seen_grids: list[tuple[int, int]] = []

    class _FakeKernel:
        def __getitem__(self, grid):
            seen_grids.append(grid)
            return lambda *args, **kwargs: None

    monkeypatch.setattr(rk, "_dsv4_rope_kv_insert_kernel", _FakeKernel())

    q = torch.ones((64, 8, 512), dtype=torch.bfloat16)
    kv = torch.ones((64, 512), dtype=torch.bfloat16)
    kv_cache = torch.zeros((4, 32, 584), dtype=torch.uint8)
    slots = torch.arange(64, dtype=torch.int64)
    positions = torch.arange(64, dtype=torch.int64)
    cos_sin = torch.zeros((128, 64), dtype=torch.float32)

    args = (q, kv, kv_cache, slots, positions, cos_sin, 1e-6, 32, 64, False)
    out = rk.rope_kv_insert(*args)
    assert out.shape == (64, 64, 512)
    assert torch.all(out[:, 8:, :] == 0)
    # 8 real heads (HEADS=1 for N=64) + 1 KV block = 9 blocks/token instead of 65!
    assert seen_grids == [(64, 9)]

    stream.musa_stream = 2
    out_second_stream = rk.rope_kv_insert(*args)
    assert out_second_stream.data_ptr() != out.data_ptr()
    stream.musa_stream = 1
    assert rk.rope_kv_insert(*args).data_ptr() == out.data_ptr()

    # During graph capture, fall back to fresh per-call output and full 64-head write.
    seen_grids.clear()
    monkeypatch.setattr(rk, "is_current_stream_capturing", lambda: True)
    out_captured = rk.rope_kv_insert(*args)
    assert out_captured.data_ptr() != out.data_ptr()
    assert seen_grids == [(64, 65)]


def test_v41_swa_patches_wire_direct_out_one_pass_gather_and_kv_only_insert() -> None:
    prefill_text = (
        (
            SERIES / "02-models/vllm/models/deepseek_v41/nvidia/flashmla.py.patch"
        ).read_text(encoding="utf-8")
        + "\n"
        + (SERIES / "02-models/vllm/models/deepseek_v41/attention.py.patch").read_text(
            encoding="utf-8"
        )
        + "\n"
        + (
            SERIES
            / "01-components/vllm/v1/attention/backends/mla/flashmla_sparse.py.patch"
        ).read_text(encoding="utf-8")
        + "\n"
        + (
            SERIES
            / "01-components/vllm/v1/attention/backends/mla"
            / "sparse_swa.py.patch"
        ).read_text(encoding="utf-8")
        + "\n"
        + (
            SERIES
            / "02-models/vllm/models/deepseek_v41/common/ops"
            / "cache_utils.py.patch"
        ).read_text(encoding="utf-8")
    )
    assert "allow_sparse_direct_out=self._allow_sparse_direct_out" in prefill_text
    assert "shared_prefill_compressed_kv_gather(" in prefill_text
    assert "in_place_reuse=single_chunk_prefill" in prefill_text
    assert (
        "self._effective_prefill_chunk_size = min(" in prefill_text
        and "self.PREFILL_CHUNK_SIZE, vllm_config.scheduler_config.max_num_seqs"
        in prefill_text
    )
    assert "maybe_flash_mla_swa_only_prefill_pack8(" in prefill_text
    assert "combined_lens_out, kv = get_prefill_workspace(" in prefill_text
    assert "needs_paged_prefill_swa_indices: ClassVar[bool] = False" in prefill_text
    assert "if current_platform.is_rocm() or current_platform.is_musa()" in prefill_text

    ws_text = (SERIES / "00-foundation/vllm/v1/worker/workspace.py.patch").read_text(
        encoding="utf-8"
    )
    assert "def current_workspace_usable_bytes(" in ws_text
    assert "def consume_intervening_high_water(" in ws_text

    kv_text = (
        SERIES / "02-models/vllm/models/deepseek_v4/nvidia/dspark.py.patch"
    ).read_text(encoding="utf-8")
    assert "_musa_custom_ops.deepseek_v4_kv_rope_insert(" in kv_text
    assert "+    dummy_q = torch.zeros(" not in kv_text
    assert kv_text.index(
        "_musa_custom_ops.deepseek_v4_kv_rope_insert("
    ) < kv_text.index("dummy_q = torch.zeros(")


_REQUIRES_MP31 = pytest.mark.skipif(
    not hasattr(torch, "musa")
    or not torch.musa.is_available()
    or tuple(torch.musa.get_device_capability()) != (3, 1),
    reason="requires an mp31 MUSA device",
)


@_REQUIRES_MP31
@pytest.mark.parametrize("seq_len", [16, 256, 1024])
@pytest.mark.parametrize("with_sink", [True, False])
def test_swa_only_pack8_matches_sparse_fwd_on_musa(
    seq_len: int,
    with_sink: bool,
) -> None:
    from vllm.models.deepseek_v41.common.ops.cache_utils import (
        combine_topk_swa_indices,
    )

    torch.manual_seed(seq_len + int(with_sink))
    device = torch.device("musa")
    window = 128
    q = torch.zeros((seq_len, 64, 512), dtype=torch.bfloat16, device=device)
    q[:, :8, :] = torch.randn((seq_len, 8, 512), dtype=torch.bfloat16, device=device)
    kv = torch.randn((seq_len, 1, 512), dtype=torch.bfloat16, device=device)
    sink = (
        torch.linspace(-1.0, 1.0, 64, dtype=torch.float32, device=device)
        if with_sink
        else None
    )
    sm_scale = 512**-0.5

    topk_dummy = torch.empty((seq_len, 0), dtype=torch.int32, device=device)
    combined_indices, topk_lens = combine_topk_swa_indices(
        topk_indices=topk_dummy,
        query_start_loc=torch.tensor([0, seq_len], dtype=torch.int32, device=device),
        seq_lens=torch.tensor([seq_len], dtype=torch.int32, device=device),
        gather_lens=torch.tensor([seq_len], dtype=torch.int32, device=device),
        window_size=window,
        compress_ratio=0,
        topk=0,
        M=0,
        N=0,
    )
    ref_out = torch.empty_like(q)
    flashmla.flash_mla_sparse_fwd(
        q,
        kv,
        combined_indices.unsqueeze(1),
        sm_scale,
        d_v=512,
        attn_sink=sink,
        topk_length=topk_lens,
        out=ref_out,
        allow_sparse_direct_out=True,
    )

    pack8_out = torch.full_like(q, -7.0)
    used = flashmla.maybe_flash_mla_swa_only_prefill_pack8(
        q=q,
        kv=kv,
        sm_scale=sm_scale,
        attn_sink=sink,
        out=pack8_out,
        local_heads=8,
        causal_window=window,
    )
    assert used is True
    torch.testing.assert_close(
        pack8_out[:, :8, :], ref_out[:, :8, :], rtol=2e-2, atol=2e-2
    )


@_REQUIRES_MP31
def test_kv_rope_insert_only_and_one_pass_gather_match_reference_on_musa() -> None:
    from vllm.models.deepseek_v41.common.ops import cache_utils

    import vllm_musa._custom_ops  # noqa: F401

    torch.manual_seed(41)
    device = torch.device("musa")
    tokens, block_size, num_blocks = 161, 64, 8
    kv = (torch.randn(tokens, 512) * 3).to(torch.bfloat16).to(device)
    positions = torch.arange(tokens, dtype=torch.int64, device=device)
    slots = torch.arange(tokens + 15, dtype=torch.int64, device=device)
    inv = 1.0 / (10000 ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64))
    angles = torch.arange(512, dtype=torch.float32)[:, None] * inv[None, :]
    cos_sin = torch.cat([angles.cos(), angles.sin()], dim=1).to(device)

    cache_only = torch.randint(
        0, 256, (num_blocks, block_size, 584), dtype=torch.uint8, device=device
    )
    cache_ref = cache_only.clone()
    dummy_q = torch.zeros((tokens, 1, 512), dtype=torch.bfloat16, device=device)

    musa_ops.deepseek_v4_kv_rope_insert(
        kv, cache_only, slots, positions, cos_sin, 1e-6, block_size
    )
    torch.ops._C_musa_ops.deepseek_v4_qnorm_rope_kv_insert(
        dummy_q,
        kv,
        cache_ref,
        slots[:tokens],
        positions,
        cos_sin,
        1e-6,
        block_size,
        0,
        False,
    )
    assert torch.equal(cache_only, cache_ref)

    # Verify one-pass MUSA gather matches original multi-pass gather bitwise.
    block_table = torch.arange(4, dtype=torch.int32, device=device).view(1, 4)
    seq_lens = torch.tensor([tokens], dtype=torch.int32, device=device)
    gather_lens = torch.tensor([tokens - 16], dtype=torch.int32, device=device)
    offset = 16
    out_one_pass = (
        torch.zeros((1, tokens), dtype=torch.bfloat16, device=device)
        .unsqueeze(-1)
        .expand(1, tokens, 512)
        .contiguous()
    )
    out_two_pass = torch.zeros_like(out_one_pass)

    workers = cache_utils.gather_num_workers(tokens - 16)
    common_args = (
        cache_only,
        seq_lens,
        block_table,
        offset,
        gather_lens,
    )
    common_kwargs = dict(
        max_blocks_per_seq=block_table.shape[-1],
        fp8_dim=448,
        bf16_dim=64,
        scale_dim=8,
        quant_block=64,
        cache_block_size=block_size,
        token_data_size=576,
        block_stride=cache_only.stride(0),
        output_dim=512,
        fp8_max=448.0,
        n_quant_blocks=7,
        use_fnuz=False,
    )
    cache_utils._dequantize_and_gather_k_one_pass_kernel[(1, workers)](
        out_one_pass,
        out_one_pass.stride(0),
        out_one_pass.stride(1),
        *common_args,
        **common_kwargs,
    )
    cache_utils._dequantize_and_gather_k_kernel[(1, workers)](
        out_two_pass,
        out_two_pass.stride(0),
        out_two_pass.stride(1),
        *common_args,
        **common_kwargs,
    )
    assert torch.equal(out_one_pass, out_two_pass)
