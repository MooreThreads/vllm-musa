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


def test_run_qsa_forwards_structured_block_indices(
    monkeypatch, offline_vllm_imports
):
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
