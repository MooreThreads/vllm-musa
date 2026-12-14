# SPDX-License-Identifier: Apache-2.0
"""Behavioral offline and MUSA-device regression tests for P0/P1 bugfixes."""

from __future__ import annotations

import concurrent.futures
import importlib.util
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _has_musa_device() -> bool:
    try:
        import torch
        import torch_musa  # noqa: F401

        return bool(torch.musa.is_available() and torch.musa.device_count() > 0)
    except Exception:
        return False


def test_draft_tp1_evaluates_env_dynamically_without_touching_compile_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patch_path = ROOT / "vllm_musa/patches/vllm__distributed__parallel_state.patch.py"
    spec = importlib.util.spec_from_file_location("_test_draft_tp1_patch", patch_path)
    assert spec is not None and spec.loader is not None
    monkeypatch.setenv("VLLM_MUSA_DRAFT_TP1", "0")
    monkeypatch.delenv("VLLM_DISABLE_COMPILE_CACHE", raising=False)

    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod._is_enabled() is False
    mod.apply()
    assert "VLLM_DISABLE_COMPILE_CACHE" not in mod.os.environ

    # Toggling VLLM_MUSA_DRAFT_TP1 after module import is honored dynamically.
    monkeypatch.setenv("VLLM_MUSA_DRAFT_TP1", "1")
    assert mod._is_enabled() is True


def test_collect_env_handles_empty_minidump_dir(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import vllm_musa.collect_env as collect_env

    empty_dir = tmp_path / "minidumps"
    empty_dir.mkdir()

    fake_torch = SimpleNamespace(
        utils=SimpleNamespace(
            _crash_handler=SimpleNamespace(DEFAULT_MINIDUMP_DIR=str(empty_dir))
        )
    )
    monkeypatch.setattr(collect_env, "TORCH_AVAILABLE", True)
    monkeypatch.setattr(collect_env, "torch", fake_torch, raising=False)
    monkeypatch.setattr(collect_env, "get_pretty_env_info", lambda: "ENV_OK")
    monkeypatch.setattr(collect_env.sys, "platform", "linux")

    collect_env.main()
    captured = capsys.readouterr()
    assert "ENV_OK" in captured.out
    assert "Detected a minidump" not in captured.err

    # When a minidump file is present, main() reports its path on stderr.
    dump_file = empty_dir / "core.1234.dmp"
    dump_file.write_bytes(b"minidump")
    collect_env.main()
    captured_with_dump = capsys.readouterr()
    assert str(dump_file) in captured_with_dump.err


def test_rotary_embedding_oot_falls_back_to_native_on_cpu(
    monkeypatch: pytest.MonkeyPatch,
    offline_vllm_imports,
) -> None:
    pytest.importorskip("torch")
    import torch

    offline_vllm_imports()
    from vllm.model_executor.layers.rotary_embedding.base import RotaryEmbedding

    # Import only the implementation under test, without registering OOT layers.
    monkeypatch.setattr(RotaryEmbedding, "register_oot", lambda cls: cls)
    path = ROOT / "vllm_musa/model_executor/layers/rotary_embedding/base.py"
    spec = importlib.util.spec_from_file_location("_test_musa_rope", path)
    assert spec is not None and spec.loader is not None
    rope = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rope)

    layer = object.__new__(rope.MusaRotaryEmbedding)
    layer._musa_quant_piecewise_native = False
    called: dict[str, object] = {}

    def fake_forward_native(positions, query, key=None):
        called["device"] = query.device.type
        return query + 1, (key + 1 if key is not None else None)

    layer.forward_native = fake_forward_native  # type: ignore[method-assign]
    positions = torch.arange(4, dtype=torch.int64)
    query = torch.zeros((4, 8), dtype=torch.float32)
    key = torch.ones((4, 8), dtype=torch.float32)

    q_out, k_out = layer.forward_oot(positions, query, key)
    assert called["device"] == "cpu"
    assert torch.equal(q_out, torch.ones_like(query))
    assert k_out is not None and torch.equal(k_out, torch.full_like(key, 2.0))


def test_flash_attn_builder_disables_cascade_attention(
    offline_vllm_imports,
) -> None:
    pytest.importorskip("torch")
    offline_vllm_imports()
    from vllm_musa.v1.attention.backends.flash_attn import (
        FlashAttentionMetadataBuilder,
    )

    builder = object.__new__(FlashAttentionMetadataBuilder)
    assert (
        builder.use_cascade_attention(
            common_prefix_len=1024,
            query_lens=[1] * 16,
            num_query_heads=32,
            num_kv_heads=8,
            use_alibi=False,
            use_sliding_window=False,
            use_local_attention=False,
            num_sms=60,
            dcp_world_size=1,
        )
        is False
    )


def test_flashmla_batch_invariant_builds_single_split_schedule(
    monkeypatch: pytest.MonkeyPatch,
    offline_vllm_imports,
) -> None:
    pytest.importorskip("torch")
    import torch

    offline_vllm_imports()
    import vllm_musa.v1.attention.backends.mla.flashmla as flashmla_mod

    captured: dict[str, object] = {}

    def fake_flash_mla_with_kvcache(
        *,
        q,
        k_cache,
        block_table,
        cache_seqlens,
        head_dim_v,
        tile_scheduler_metadata,
        softmax_scale,
        causal,
    ):
        captured["sched"] = tile_scheduler_metadata
        captured["q_shape"] = tuple(q.shape)
        return (
            torch.zeros(
                (q.shape[0], q.shape[1], q.shape[2], head_dim_v), dtype=q.dtype
            ),
            torch.zeros((q.shape[0], q.shape[1], q.shape[2]), dtype=torch.float32),
        )

    monkeypatch.setattr(
        flashmla_mod, "flash_mla_with_kvcache", fake_flash_mla_with_kvcache
    )
    monkeypatch.setattr(
        flashmla_mod, "envs", SimpleNamespace(VLLM_BATCH_INVARIANT=True)
    )

    impl = object.__new__(flashmla_mod.FlashMLAImpl)
    impl.kv_lora_rank = 512
    impl.scale = 0.125

    batch = 3
    page_size = 64
    q = torch.zeros((batch, 16, 576), dtype=torch.bfloat16)
    kv_cache = torch.zeros((8, page_size, 576), dtype=torch.bfloat16)
    # Last request has seq_len=130 -> ceil(130 / 64) == 3 pages, while
    # block_table has padded width 8.
    decode_meta = SimpleNamespace(
        block_table=torch.zeros((batch, 8), dtype=torch.int32),
        seq_lens=torch.tensor([64, 65, 130], dtype=torch.int32),
        scheduler_metadata=None,
    )
    attn_meta = SimpleNamespace(num_decodes=batch, decode=decode_meta)

    out, _ = impl.forward_mqa(q, kv_cache, attn_meta, layer=SimpleNamespace())
    assert out.shape == (batch, 16, 512)
    sched = captured["sched"]
    assert torch.equal(
        sched.tile_scheduler_metadata,
        torch.tensor([[0, 0, batch - 1, 3, 0, 0, 0, 0]], dtype=torch.int32),
    )
    assert torch.equal(sched.num_splits, torch.arange(batch + 1, dtype=torch.int32))


def test_flashmla_decode_writes_into_is_thread_safe_and_restores_allocator() -> None:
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
    orig_target = mla_ops._DECODE_ALLOC_HOOK_TARGET
    orig_active = mla_ops._DECODE_ALLOC_ACTIVE_COUNT
    mla_ops._mate_decode_common = fake_common
    mla_ops._ORIG_ALLOCATE_SCHEDULED_DECODE_OUTPUTS = None
    mla_ops._DECODE_ALLOC_HOOK_TARGET = None
    mla_ops._DECODE_ALLOC_ACTIVE_COUNT = 0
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

        # When all active contexts exit, the original unwrapped allocator is restored.
        assert fake_common.allocate_scheduled_decode_outputs is base_allocate
        assert mla_ops._ORIG_ALLOCATE_SCHEDULED_DECODE_OUTPUTS is None
        assert mla_ops._DECODE_ALLOC_ACTIVE_COUNT == 0
    finally:
        mla_ops._mate_decode_common = orig_common
        mla_ops._ORIG_ALLOCATE_SCHEDULED_DECODE_OUTPUTS = orig_saved
        mla_ops._DECODE_ALLOC_HOOK_TARGET = orig_target
        mla_ops._DECODE_ALLOC_ACTIVE_COUNT = orig_active


@pytest.mark.parametrize("nested", ["none", "noncontiguous", "overlap", "valid"])
def test_flashmla_nested_decode_reserves_the_outer_buffer(
    monkeypatch: pytest.MonkeyPatch, nested: str
) -> None:
    torch = pytest.importorskip("torch")
    from vllm_musa.v1.attention.ops import flashmla

    outer = torch.empty((4, 4))
    inner = torch.empty_like(outer)
    inputs = ()
    if nested == "none":
        inner = None
    elif nested == "noncontiguous":
        inner = inner.T
    elif nested == "overlap":
        inputs = (inner,)

    def allocate():
        return None, None, torch.empty_like(outer), None

    common = SimpleNamespace(allocate_scheduled_decode_outputs=allocate)
    monkeypatch.setattr(flashmla, "_mate_decode_common", common)
    with flashmla._decode_writes_into(outer):
        with flashmla._decode_writes_into(inner, *inputs):
            first = common.allocate_scheduled_decode_outputs()[2]
            second = common.allocate_scheduled_decode_outputs()[2]
            assert first is not outer and second is not outer
            assert (first is inner) == (nested == "valid")
            assert second is not inner
        assert common.allocate_scheduled_decode_outputs()[2] is outer
        assert common.allocate_scheduled_decode_outputs()[2] is not outer
    assert common.allocate_scheduled_decode_outputs is allocate


@pytest.mark.skipif(not _has_musa_device(), reason="requires a MUSA device")
def test_musa_device_gemv_sampler_and_large_stride_rope() -> None:
    import torch

    from vllm_musa import _custom_ops as musa_ops
    from vllm_musa.jit_kernel import rotary_embedding

    # 1. musa_fused_gemv rejects use_rms_norm=True and runs normal GEMV cleanly.
    a = torch.randn((2, 128), device="musa", dtype=torch.bfloat16)
    b = torch.randn((64, 128), device="musa", dtype=torch.bfloat16)
    gamma = torch.ones((64,), device="musa", dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="does not support fused use_rms_norm=true"):
        musa_ops.musa_fused_gemv(a, b, use_rms_norm=True, gamma=gamma)
    out = musa_ops.musa_fused_gemv(a, b)
    torch.testing.assert_close(
        out.float(), a.float() @ b.float().t(), rtol=2e-2, atol=2e-2
    )

    # 2. musa_top_k_top_p_sampling_from_probs:
    # - Small-vocab fallback raises RuntimeError under MUSAGraph capture;
    # - Production vocab (32768) runs eagerly and inside MUSAGraph capture/replay.
    small_probs = torch.full((4, 256), 1.0 / 256, device="musa", dtype=torch.float32)
    small_out = torch.empty((4,), device="musa", dtype=torch.int32)
    with pytest.raises(RuntimeError, match="does not support CUDAGraph-captured"):
        bad_graph = torch.musa.MUSAGraph()
        with torch.musa.graph(bad_graph):
            torch.ops._C_musa_ops.musa_top_k_top_p_sampling_from_probs(
                small_probs, small_out, None, None, 16.0, None, 0.9, True, None
            )

    vocab = 32768
    probs = torch.full((8, vocab), 1.0 / vocab, device="musa", dtype=torch.float32)
    gen = torch.Generator(device="musa").manual_seed(1234)
    sampled_eager = musa_ops.top_k_top_p_sampling_from_probs(
        probs,
        64,
        0.9,
        filter_apply_order="joint",
        deterministic=True,
        generator=gen,
    )
    assert sampled_eager.shape == (8,)
    assert bool(((sampled_eager >= 0) & (sampled_eager < vocab)).all())

    torch.musa.manual_seed(4321)
    graph = torch.musa.MUSAGraph()
    static_out = torch.empty_like(sampled_eager)
    with torch.musa.graph(graph):
        torch.ops._C_musa_ops.musa_top_k_top_p_sampling_from_probs(
            probs,
            static_out,
            None,
            None,
            64.0,
            None,
            0.9,
            True,
            None,
        )
    replayed = []
    for _ in range(3):
        graph.replay()
        replayed.append(static_out.clone())
    torch.musa.synchronize()
    for samples in replayed:
        assert bool(((samples >= 0) & (samples < vocab)).all())
    assert not torch.equal(replayed[0], replayed[1])

    # 3. JIT rotary_embedding handles 64-bit token*stride offsets (> INT32_MAX elements)
    # via a non-contiguous strided view over a compact ~4.0 GiB backing buffer.
    head_size = 64
    num_heads = 2
    # > 5.36e8 elements; token 4 offset = 2.147e9 > INT32_MAX
    row_stride = (1 << 29) + 128
    total_elems = 4 * row_stride + num_heads * head_size
    slab = torch.zeros((total_elems,), device="musa", dtype=torch.bfloat16)
    q_strided = torch.as_strided(
        slab, size=(5, num_heads * head_size), stride=(row_stride, 1)
    )
    q_strided.copy_(
        torch.ones((5, num_heads * head_size), device="musa", dtype=torch.bfloat16)
    )
    q_ref = q_strided.clone().contiguous()
    positions = torch.arange(5, device="musa", dtype=torch.int64)
    cos_sin = torch.randn((16, head_size), device="musa", dtype=torch.bfloat16)

    rotary_embedding(positions, q_strided, None, head_size, cos_sin, True)
    rotary_embedding(positions, q_ref, None, head_size, cos_sin, True)
    torch.testing.assert_close(q_strided, q_ref, rtol=0, atol=0)
