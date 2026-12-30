import sys
import types
from importlib import import_module
from importlib.machinery import ModuleSpec
from types import SimpleNamespace

import torch


def _identity_norm(x, _weight, _eps):
    return x


class _CallableIdentityNorm:
    def __init__(self, head_dim):
        self.weight = torch.ones(head_dim, dtype=torch.bfloat16)
        self.variance_epsilon = 1e-6

    def __call__(self, x):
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
    indexer_mod = import_module("vllm.models.qwen4_exp.nvidia.qsa_indexer")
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
        args[-3].fill_(3)

    monkeypatch.setattr(mods.qsa_indexer_ops, "qsa_select_paged_prefill", fake_prefill)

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
    norm = _CallableIdentityNorm(head_dim)
    indexer = SimpleNamespace(
        index_n_heads=1,
        index_kv_heads=1,
        index_head_dim=head_dim,
        indexer_dtype=torch.bfloat16,
        token_topk=4,
        compress_ratio=4,
        block_topk=1,
        topk_backend="auto",
        rotary_emb=SimpleNamespace(mrope_section=None, cos_sin_cache=torch.empty(1)),
        q_layernorm=norm,
        k_layernorm=norm,
        raw_key_cache=raw_key_cache,
        compressed_key_cache=compressed_key_cache,
        skip_topk=skip_topk,
        _metadata=lambda: (raw_metadata, compressed_metadata),
    )
    attn = SimpleNamespace(use_fused_qsa_prepare=False)
    projected_qk = torch.empty(num_tokens, 2 * head_dim, dtype=torch.bfloat16)
    positions = torch.arange(num_tokens, dtype=torch.int32)
    out = (
        torch.full((num_tokens, 1), 7, dtype=torch.int32)
        if skip_topk
        else torch.empty(num_tokens, 1, dtype=torch.int32)
    )

    result = mods.QSAIndexer.forward(
        indexer,
        projected_qk,
        positions,
        out=out,
        attn=attn,
    )
    return out, result


def test_forward_returns_current_block_indices(monkeypatch, offline_vllm_imports):
    offline_vllm_imports()
    out, (selected, main_outputs) = _run_forward(monkeypatch, skip_topk=False)

    assert selected is out
    assert main_outputs is None
    assert torch.all(selected == 3)


def test_forward_reuses_mtp_block_indices(monkeypatch, offline_vllm_imports):
    offline_vllm_imports()
    out, (selected, main_outputs) = _run_forward(monkeypatch, skip_topk=True)

    assert selected is out
    assert main_outputs is None
    assert torch.all(selected == 7)


def test_run_qsa_forwards_structured_block_indices(monkeypatch, offline_vllm_imports):
    offline_vllm_imports()
    _stub_flashinfer(monkeypatch)
    mods = _load_modules()
    selected = torch.tensor(
        [[0, 1, 2, 3, 4, 5, 6, 7], [8, 9, 10, 11, 12, 13, 14, 15]],
        dtype=torch.int32,
    )
    selected_positions = torch.tensor([13, 14], dtype=torch.int32)
    captured = {}

    class FakeIndexer:
        raw_key_cache = SimpleNamespace(prefix="qsa-indexer")
        block_topk = 8
        skip_topk = False

        def __call__(self, *_args, **_kwargs):
            return selected, None

    class FakeImpl:
        def do_kv_cache_update(self, *_args):
            pass

        def forward(self, *_args, **kwargs):
            captured["block_indices"] = kwargs["block_indices"]
            captured["positions"] = kwargs["positions"]

    main_metadata = SimpleNamespace(
        num_actual_tokens=2,
        slot_mapping=torch.zeros(2, dtype=torch.int32),
        max_query_len=2,
    )
    indexer_metadata = SimpleNamespace(
        logical_positions=selected_positions,
        token_to_req=torch.zeros(2, dtype=torch.int32),
    )
    attention = SimpleNamespace(
        layer_name="qsa",
        kv_cache=torch.empty(1),
        index_group=None,
        topk_indices_buffer=torch.empty(2, 8, dtype=torch.int32),
        topk_positions_buffer=None,
        indexer=FakeIndexer(),
        impl=FakeImpl(),
        _max_decode_query_len=1,
        q_dtype=torch.bfloat16,
    )
    monkeypatch.setattr(
        mods.qsa_mod,
        "get_forward_context",
        lambda: SimpleNamespace(
            attn_metadata={"qsa": main_metadata, "qsa-indexer": indexer_metadata}
        ),
    )

    mods.qsa_mod.Qwen4ExpQSAAttention._run_qsa(
        attention,
        projected_qk=torch.empty(2, 1),
        positions=torch.zeros(2, dtype=torch.int32),
        query=torch.empty(2, 3, 256, dtype=torch.bfloat16),
        key=torch.empty(2, 1, 256, dtype=torch.bfloat16),
        value=torch.empty(2, 1, 256, dtype=torch.bfloat16),
        output=torch.empty(2, 3, 256, dtype=torch.bfloat16),
        output_gate=torch.empty(2, 3, dtype=torch.bfloat16),
        qkv=torch.empty(2, 1, dtype=torch.bfloat16),
    )

    assert captured["block_indices"] is selected
    assert torch.equal(captured["positions"], selected_positions)


def _run_impl_forward(monkeypatch, offline_vllm_imports, *, compress_ratio):
    offline_vllm_imports()
    _stub_flashinfer(monkeypatch)
    mods = _load_modules()
    mate_mod = import_module("vllm_musa.v1.attention.ops.qsa_mate")
    block_indices = torch.arange(16, dtype=torch.int32).reshape(8, 2)
    token_indices = torch.full((8, 11), -1, dtype=torch.int32)
    captured = {}

    monkeypatch.setattr(
        mods.qsa_mod,
        "current_platform",
        SimpleNamespace(is_musa=lambda: True),
    )
    monkeypatch.setattr(
        mods.qsa_mod,
        "_expand_musa_qsa_indices",
        lambda *_args, **_kwargs: token_indices,
    )
    monkeypatch.setattr(mods.qsa_mod, "_apply_qsa_output_gate", lambda *_args: None)
    monkeypatch.setattr(mate_mod, "mate_qsa_available", lambda: True)

    def fake_mate(*args, **kwargs):
        captured["token_indices"] = args[3]
        captured["block_indices"] = kwargs.get("block_indices")
        return args[9]

    monkeypatch.setattr(mate_mod, "mate_qsa_attention_with_positions", fake_mate)
    impl = SimpleNamespace(is_nvfp4=False, index_group=None, head_size=256)
    layer = SimpleNamespace(indexer=SimpleNamespace(compress_ratio=compress_ratio))
    query = torch.empty((8, 3, 256), dtype=torch.bfloat16)
    kv_cache = torch.empty((1, 4, 1, 512), dtype=torch.bfloat16)
    metadata = SimpleNamespace(
        num_actual_tokens=8,
        max_seq_len=512,
        seq_lens=torch.tensor([512], dtype=torch.int32),
        block_table=torch.zeros((1, 1), dtype=torch.int32),
    )
    output = torch.empty_like(query)
    result = mods.qsa_mod.Qwen4ExpQSAImpl.forward(
        impl,
        layer,
        query,
        kv_cache,
        metadata,
        output,
        token_to_req=torch.zeros(8, dtype=torch.int32),
        use_prefill_config=False,
        output_gate=torch.empty((8, 3), dtype=torch.bfloat16),
        block_indices=block_indices,
        positions=torch.arange(8, dtype=torch.int32),
    )

    assert result is output
    assert captured["token_indices"] is token_indices
    return captured["block_indices"], block_indices


def _run_prefill_impl_forward(
    monkeypatch,
    offline_vllm_imports,
    *,
    max_seq_len: int,
):
    offline_vllm_imports()
    _stub_flashinfer(monkeypatch)
    mods = _load_modules()
    mate_mod = import_module("vllm_musa.v1.attention.ops.qsa_mate")
    fa3_mod = import_module("vllm_musa.v1.attention.ops.qsa_fa3")
    block_indices = torch.full((8, 512), -1, dtype=torch.int32)
    token_indices = torch.full((8, 2051), -1, dtype=torch.int32)
    captured = {"expanded": False}

    monkeypatch.setattr(
        mods.qsa_mod,
        "current_platform",
        SimpleNamespace(is_musa=lambda: True),
    )

    def fake_expand(*_args, **_kwargs):
        captured["expanded"] = True
        return token_indices

    monkeypatch.setattr(mods.qsa_mod, "_expand_musa_qsa_indices", fake_expand)
    monkeypatch.setattr(mods.qsa_mod, "_apply_qsa_output_gate", lambda *_args: None)
    monkeypatch.setattr(mate_mod, "mate_qsa_available", lambda: True)
    monkeypatch.setattr(fa3_mod, "qsa_fa3_available", lambda: True)

    def fake_mate(*args, **kwargs):
        captured["mate"] = True
        captured["mate_token_indices"] = args[3]
        captured["mate_block_indices"] = kwargs.get("block_indices")
        return args[9]

    def fake_fa3(*args):
        captured["fa3"] = True
        captured["fa3_args"] = args
        return args[-1]

    monkeypatch.setattr(mate_mod, "mate_qsa_attention_with_positions", fake_mate)
    monkeypatch.setattr(fa3_mod, "qsa_dense_attention", fake_fa3)

    impl = SimpleNamespace(is_nvfp4=False, index_group=None, head_size=256)
    layer = SimpleNamespace(indexer=SimpleNamespace(compress_ratio=4))
    query = torch.empty((8, 16, 256), dtype=torch.bfloat16)
    kv_cache = torch.empty((2, 2, 4, 512), dtype=torch.bfloat16)
    query_start_loc = torch.tensor([0, 5, 8], dtype=torch.int32)
    seq_lens = torch.tensor([max_seq_len, max_seq_len - 3], dtype=torch.int32)
    metadata = SimpleNamespace(
        num_actual_tokens=8,
        max_query_len=5,
        max_seq_len=max_seq_len,
        query_start_loc=query_start_loc,
        seq_lens=seq_lens,
        block_table=torch.zeros((2, 2), dtype=torch.int32),
    )
    output = torch.empty_like(query)
    result = mods.qsa_mod.Qwen4ExpQSAImpl.forward(
        impl,
        layer,
        query,
        kv_cache,
        metadata,
        output,
        token_to_req=torch.zeros(8, dtype=torch.int32),
        use_prefill_config=True,
        output_gate=torch.empty_like(query),
        block_indices=block_indices,
        positions=torch.arange(8, dtype=torch.int32),
    )
    assert result is output
    return captured, query_start_loc, seq_lens, token_indices, block_indices


def test_impl_forward_forwards_block_indices_for_four_token_blocks(
    monkeypatch, offline_vllm_imports
):
    forwarded, expected = _run_impl_forward(
        monkeypatch,
        offline_vllm_imports,
        compress_ratio=4,
    )

    assert forwarded is not None
    assert forwarded.data_ptr() == expected.data_ptr()
    assert torch.equal(forwarded, expected)


def test_impl_forward_omits_block_indices_for_other_compress_ratios(
    monkeypatch, offline_vllm_imports
):
    forwarded, _ = _run_impl_forward(
        monkeypatch,
        offline_vllm_imports,
        compress_ratio=2,
    )

    assert forwarded is None


def test_dense_prefill_routes_to_fa3_without_expanding_indices(
    monkeypatch, offline_vllm_imports
):
    captured, query_start_loc, seq_lens, _, _ = _run_prefill_impl_forward(
        monkeypatch,
        offline_vllm_imports,
        max_seq_len=2051,
    )

    assert captured["fa3"] is True
    assert captured.get("mate") is None
    assert captured["expanded"] is False
    assert captured["fa3_args"][4] is query_start_loc
    assert captured["fa3_args"][5] is seq_lens


def test_long_prefill_routes_to_mate_with_structured_blocks(
    monkeypatch, offline_vllm_imports
):
    captured, _, _, token_indices, block_indices = _run_prefill_impl_forward(
        monkeypatch,
        offline_vllm_imports,
        max_seq_len=2052,
    )

    assert captured.get("fa3") is None
    assert captured["mate"] is True
    assert captured["expanded"] is True
    assert captured["mate_token_indices"] is token_indices
    assert captured["mate_block_indices"].data_ptr() == block_indices.data_ptr()
    assert torch.equal(captured["mate_block_indices"], block_indices)
