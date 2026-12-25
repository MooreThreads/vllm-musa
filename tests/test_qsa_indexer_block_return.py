import sys
import types
from importlib import import_module
from importlib.machinery import ModuleSpec
from types import SimpleNamespace

import torch


def _identity_norm(x, _weight, _eps):
    return x


def _stub_flashinfer(monkeypatch):
    fake_flashinfer = types.ModuleType("flashinfer")
    fake_flashinfer.__spec__ = ModuleSpec("flashinfer", loader=None, is_package=True)
    fake_flashinfer.__path__ = []
    fake_norm_module = types.ModuleType("flashinfer.norm")
    fake_norm_module.__spec__ = ModuleSpec("flashinfer.norm", loader=None)
    fake_norm_module.gemma_rmsnorm = _identity_norm
    fake_flashinfer.norm = fake_norm_module
    monkeypatch.setitem(sys.modules, "flashinfer", fake_flashinfer)
    monkeypatch.setitem(sys.modules, "flashinfer.norm", fake_norm_module)


def _load_modules():
    import_module("vllm.models.qwen4_exp.nvidia.model")
    indexer_mod = import_module("vllm.models.qwen4_exp.nvidia.indexer_qsa")
    qsa_mod = import_module("vllm.models.qwen4_exp.nvidia.qsa")
    qsa_ops = import_module("vllm.models.qwen4_exp.nvidia.ops.qsa")
    qsa_indexer_ops = import_module("vllm.models.qwen4_exp.nvidia.ops.qsa_indexer")

    return SimpleNamespace(
        indexer_mod=indexer_mod,
        qsa_mod=qsa_mod,
        qsa_ops=qsa_ops,
        qsa_indexer_ops=qsa_indexer_ops,
        QSAIndexer=indexer_mod.QSAIndexer,
    )


def _run_forward(monkeypatch, *, skip_topk: bool):
    _stub_flashinfer(monkeypatch)
    mods = _load_modules()
    head_dim = 256
    num_tokens = 2

    def fake_compress(raw_keys, *_args, **_kwargs):
        first_positions = torch.zeros((num_tokens, 1), dtype=torch.int32)
        return raw_keys, first_positions

    monkeypatch.setattr(mods.indexer_mod, "apply_qsa_rope", lambda _rotary, _pos, x: x)
    monkeypatch.setattr(mods.qsa_ops, "qsa_compress_groups_with_ratio", fake_compress)
    monkeypatch.setattr(mods.qsa_ops, "qsa_store_cache_rows", lambda *_args: None)

    def fake_prefill(*args):
        args[-2].fill_(3)

    monkeypatch.setattr(mods.qsa_indexer_ops, "qsa_select_paged_prefill", fake_prefill)
    monkeypatch.setattr(
        mods.qsa_indexer_ops, "expand_qsa_block_indices", lambda *_args: None
    )

    raw_key_cache = SimpleNamespace(
        key_cache=torch.empty(num_tokens, 1, head_dim, dtype=torch.bfloat16),
        rope_position_cache=None,
    )
    compressed_key_cache = SimpleNamespace(kv_cache=torch.empty(1))
    raw_metadata = SimpleNamespace(
        num_actual_tokens=num_tokens,
        slot_mapping=torch.arange(num_tokens, dtype=torch.int32),
        block_table=torch.zeros((1, 1), dtype=torch.int32),
        query_start_loc=torch.tensor([0, num_tokens], dtype=torch.int32),
        logical_positions=torch.arange(num_tokens, dtype=torch.int32),
        token_to_req=torch.zeros(num_tokens, dtype=torch.int32),
    )
    compressed_metadata = SimpleNamespace(
        slot_mapping=torch.arange(num_tokens, dtype=torch.int32),
        logical_positions=torch.arange(num_tokens, dtype=torch.int32),
        num_decode_tokens=0,
        decode_query_len=0,
        num_decodes=0,
        visible_blocks=torch.zeros(num_tokens, dtype=torch.int32),
        block_table=torch.zeros((1, 1), dtype=torch.int32),
        query_start_loc=torch.tensor([0, num_tokens], dtype=torch.int32),
        max_query_len=num_tokens,
        max_seq_len=num_tokens,
    )
    norm = SimpleNamespace(
        weight=torch.ones(head_dim, dtype=torch.bfloat16),
        variance_epsilon=1e-6,
    )
    indexer = SimpleNamespace(
        index_n_heads=1,
        index_kv_heads=1,
        index_head_dim=head_dim,
        indexer_dtype=torch.bfloat16,
        token_topk=4,
        compress_ratio=4,
        rotary_emb=SimpleNamespace(mrope_section=None, cos_sin_cache=torch.empty(1)),
        q_layernorm=norm,
        k_layernorm=norm,
        raw_key_cache=raw_key_cache,
        compressed_key_cache=compressed_key_cache,
        skip_topk=skip_topk,
        _last_block_indices=(
            torch.ones(num_tokens, 1, dtype=torch.int32) if skip_topk else None
        ),
        packed_output_width=8,
        _metadata=lambda: (raw_metadata, compressed_metadata),
    )
    attn = SimpleNamespace(use_fused_qsa_prepare=False)
    projected_qk = torch.empty(num_tokens, 2 * head_dim, dtype=torch.bfloat16)
    positions = torch.arange(num_tokens, dtype=torch.int32)
    out = torch.empty(num_tokens, 8, dtype=torch.int32)

    result = mods.QSAIndexer.forward(
        indexer,
        projected_qk,
        positions,
        out=out,
        attn=attn,
    )
    return out, result, indexer


def test_forward_exposes_current_block_indices(monkeypatch, offline_vllm_imports):
    offline_vllm_imports()
    out, (selected, main_outputs), indexer = _run_forward(monkeypatch, skip_topk=False)

    assert selected is out
    assert main_outputs is None
    assert indexer._last_block_indices is not None
    assert indexer._last_block_indices.shape == (2, 1)
    assert torch.all(indexer._last_block_indices == 3)


def test_forward_drops_block_indices_when_reusing_mtp_topk(
    monkeypatch, offline_vllm_imports
):
    offline_vllm_imports()
    out, (selected, main_outputs), indexer = _run_forward(monkeypatch, skip_topk=True)

    assert selected is out
    assert main_outputs is None
    assert indexer._last_block_indices is None


def test_run_qsa_forwards_and_releases_block_indices(monkeypatch, offline_vllm_imports):
    offline_vllm_imports()
    _stub_flashinfer(monkeypatch)
    mods = _load_modules()
    block_indices = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32)
    selected = torch.empty(2, 8, dtype=torch.int32)
    captured = {}

    class FakeIndexer:
        raw_key_cache = SimpleNamespace(prefix="qsa-indexer")
        packed_output_width = 8
        _last_block_indices = block_indices

        def __call__(self, *_args, **_kwargs):
            return selected, None

    class FakeImpl:
        def do_kv_cache_update(self, *_args):
            pass

        def forward_qsa(self, *_args, **kwargs):
            captured["block_indices"] = kwargs["block_indices"]

    main_metadata = SimpleNamespace(
        num_actual_tokens=2,
        slot_mapping=torch.zeros(2, dtype=torch.int32),
        max_query_len=2,
    )
    side_metadata = SimpleNamespace(
        num_actual_tokens=2,
        token_to_req=torch.zeros(2, dtype=torch.int32),
    )
    attention = SimpleNamespace(
        layer_name="qsa",
        kv_cache=torch.empty(1),
        topk_indices_buffer=torch.empty(2, 8, dtype=torch.int32),
        indexer=FakeIndexer(),
        impl=FakeImpl(),
        _max_decode_query_len=1,
    )
    monkeypatch.setattr(
        mods.qsa_mod,
        "get_forward_context",
        lambda: SimpleNamespace(
            attn_metadata={"qsa": main_metadata, "qsa-indexer": side_metadata}
        ),
    )

    mods.qsa_mod.Qwen4ExpQSAAttention._run_qsa(
        attention,
        projected_qk=torch.empty(2, 1),
        positions=torch.zeros(2, dtype=torch.int32),
        query=torch.empty(2, 3, 256),
        key=torch.empty(2, 1, 256),
        value=torch.empty(2, 1, 256),
        output=torch.empty(2, 3, 256),
        output_gate=torch.empty(2, 3),
        qkv=torch.empty(2, 1),
    )

    assert captured["block_indices"] is block_indices
    assert attention.indexer._last_block_indices is None


def test_qsa_indexer_forward_executes_musa_fallback_without_flashinfer(
    monkeypatch, offline_vllm_imports
) -> None:
    import importlib
    import inspect
    import pytest

    offline_vllm_imports()
    _stub_flashinfer(monkeypatch)
    mods = _load_modules()

    mod_src = inspect.getsource(mods.indexer_mod)
    assert "gemma_rmsnorm as _unfused_gemma_rmsnorm" in mod_src, (
        "applied qwen4_exp indexer patch is missing; "
        "run python tools/musa_sync.py check-series"
    )

    # Remove flashinfer completely and install spy on vllm_musa.jit_kernel.csrc.norm.gemma_rmsnorm.
    monkeypatch.setitem(sys.modules, "flashinfer", None)
    monkeypatch.setitem(sys.modules, "flashinfer.norm", None)

    calls: list[tuple[tuple[int, ...], tuple[int, ...], float]] = []

    def _spy_musa_gemma_rmsnorm(x, weight, eps=1e-6, out=None, enable_pdl=None):
        del out, enable_pdl
        assert x.ndim == 2
        calls.append((tuple(x.shape), tuple(weight.shape), float(eps)))
        return x

    fake_csrc = types.ModuleType("vllm_musa.jit_kernel.csrc")
    fake_csrc.__path__ = []
    fake_norm = types.ModuleType("vllm_musa.jit_kernel.csrc.norm")
    fake_norm.gemma_rmsnorm = _spy_musa_gemma_rmsnorm
    monkeypatch.setitem(sys.modules, "vllm_musa.jit_kernel.csrc", fake_csrc)
    monkeypatch.setitem(sys.modules, "vllm_musa.jit_kernel.csrc.norm", fake_norm)

    platforms_mod = importlib.import_module("vllm.platforms")
    monkeypatch.setattr(
        platforms_mod,
        "current_platform",
        SimpleNamespace(is_musa=lambda: True),
    )
    reloaded = importlib.reload(mods.indexer_mod)
    assert reloaded._unfused_gemma_rmsnorm is _spy_musa_gemma_rmsnorm

    head_dim = 256
    num_tokens = 2
    monkeypatch.setattr(reloaded, "apply_qsa_rope", lambda _rotary, _pos, x: x)
    monkeypatch.setattr(
        mods.qsa_ops,
        "qsa_compress_groups_with_ratio",
        lambda raw_keys, *_a, **_kw: (
            raw_keys,
            torch.zeros((num_tokens, 1), dtype=torch.int32),
        ),
    )
    monkeypatch.setattr(mods.qsa_ops, "qsa_store_cache_rows", lambda *_a: None)
    monkeypatch.setattr(
        mods.qsa_indexer_ops, "qsa_select_paged_prefill", lambda *a: a[-2].fill_(5)
    )
    monkeypatch.setattr(mods.qsa_indexer_ops, "expand_qsa_block_indices", lambda *_a: None)

    raw_meta = SimpleNamespace(
        num_actual_tokens=num_tokens,
        slot_mapping=torch.arange(num_tokens, dtype=torch.int32),
        block_table=torch.zeros((1, 1), dtype=torch.int32),
        query_start_loc=torch.tensor([0, num_tokens], dtype=torch.int32),
        logical_positions=torch.arange(num_tokens, dtype=torch.int32),
        token_to_req=torch.zeros(num_tokens, dtype=torch.int32),
    )
    comp_meta = SimpleNamespace(
        slot_mapping=torch.arange(num_tokens, dtype=torch.int32),
        logical_positions=torch.arange(num_tokens, dtype=torch.int32),
        num_decode_tokens=0,
        decode_query_len=0,
        num_decodes=0,
        visible_blocks=torch.zeros(num_tokens, dtype=torch.int32),
        block_table=torch.zeros((1, 1), dtype=torch.int32),
        query_start_loc=torch.tensor([0, num_tokens], dtype=torch.int32),
        max_query_len=num_tokens,
        max_seq_len=num_tokens,
    )
    norm = SimpleNamespace(
        weight=torch.zeros(head_dim, dtype=torch.bfloat16), variance_epsilon=1e-6
    )
    indexer = SimpleNamespace(
        index_n_heads=2,
        index_kv_heads=1,
        index_head_dim=head_dim,
        indexer_dtype=torch.bfloat16,
        token_topk=4,
        compress_ratio=4,
        rotary_emb=SimpleNamespace(mrope_section=None, cos_sin_cache=torch.empty(1)),
        q_layernorm=norm,
        k_layernorm=norm,
        raw_key_cache=SimpleNamespace(
            key_cache=torch.empty(num_tokens, 1, head_dim, dtype=torch.bfloat16),
            rope_position_cache=None,
        ),
        compressed_key_cache=SimpleNamespace(kv_cache=torch.empty(1)),
        skip_topk=False,
        _last_block_indices=None,
        packed_output_width=8,
        _metadata=lambda: (raw_meta, comp_meta),
    )
    attn = SimpleNamespace(use_fused_qsa_prepare=False)
    projected_qk = torch.zeros(num_tokens, 3 * head_dim, dtype=torch.bfloat16)
    positions = torch.arange(num_tokens, dtype=torch.int32)
    out = torch.empty(num_tokens, 8, dtype=torch.int32)

    selected, _ = reloaded.QSAIndexer.forward(
        indexer, projected_qk, positions, out=out, attn=attn
    )
    assert selected is out
    # Both q_layernorm ((2*2, 256)) and k_layernorm ((2, 256)) must hit MUSA fallback.
    assert calls == [((4, 256), (256,), 1e-6), ((2, 256), (256,), 1e-6)]

    # Negative control: non-MUSA must keep lazy flashinfer import and fail closed.
    monkeypatch.setattr(
        platforms_mod,
        "current_platform",
        SimpleNamespace(is_musa=lambda: False),
    )
    reloaded_non_musa = importlib.reload(mods.indexer_mod)
    assert reloaded_non_musa._unfused_gemma_rmsnorm is None
    with pytest.raises(ImportError):
        reloaded_non_musa.QSAIndexer.forward(
            indexer, projected_qk, positions, out=out, attn=attn
        )


def test_musa_gemma_rmsnorm_live_gpu_qsa_contract() -> None:
    import pytest

    if not (hasattr(torch, "musa") and torch.musa.is_available()):
        pytest.skip("MUSA hardware required")

    from vllm_musa.jit_kernel.csrc.norm import gemma_rmsnorm

    torch.manual_seed(42)
    eps = 1e-6
    for num_tokens, n_heads, head_dim in [(7, 4, 256), (16, 1, 128)]:
        q_3d = torch.randn(
            (num_tokens, n_heads, head_dim), device="musa", dtype=torch.bfloat16
        )
        weight = (
            torch.randn((head_dim,), device="musa", dtype=torch.float32) * 0.25
        ).to(torch.bfloat16)

        actual = gemma_rmsnorm(q_3d.reshape(-1, head_dim), weight, eps).reshape_as(q_3d)
        x_f32 = q_3d.float()
        inv_rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + eps)
        expected = (x_f32 * inv_rms * (1.0 + weight.float())).to(torch.bfloat16)
        torch.testing.assert_close(actual, expected, atol=1e-2, rtol=1e-2)
