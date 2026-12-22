import sys
import types
from types import SimpleNamespace

import torch
import vllm.models.qwen4_exp.nvidia.indexer_qsa as indexer_mod
import vllm.models.qwen4_exp.nvidia.model  # noqa: F401
import vllm.models.qwen4_exp.nvidia.qsa as qsa_mod
from vllm.models.qwen4_exp.nvidia.indexer_qsa import QSAIndexer
from vllm.models.qwen4_exp.nvidia.ops import qsa as qsa_ops
from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer as qsa_indexer_ops


def _run_forward(monkeypatch, *, skip_topk: bool):
    head_dim = 256
    num_tokens = 2

    def identity_norm(x, _weight, _eps):
        return x

    def fake_compress(raw_keys, *_args, **_kwargs):
        first_positions = torch.zeros((num_tokens, 1), dtype=torch.int32)
        return raw_keys, first_positions

    fake_flashinfer = types.ModuleType("flashinfer")
    fake_norm_module = types.ModuleType("flashinfer.norm")
    fake_norm_module.gemma_rmsnorm = identity_norm
    fake_flashinfer.norm = fake_norm_module
    monkeypatch.setitem(sys.modules, "flashinfer", fake_flashinfer)
    monkeypatch.setitem(sys.modules, "flashinfer.norm", fake_norm_module)
    monkeypatch.setattr(indexer_mod, "apply_qsa_rope", lambda _rotary, _pos, x: x)
    monkeypatch.setattr(qsa_ops, "qsa_compress_groups_with_ratio", fake_compress)
    monkeypatch.setattr(qsa_ops, "qsa_store_cache_rows", lambda *_args: None)

    def fake_prefill(*args):
        args[-2].fill_(3)

    monkeypatch.setattr(qsa_indexer_ops, "qsa_select_paged_prefill", fake_prefill)
    monkeypatch.setattr(
        qsa_indexer_ops, "expand_qsa_block_indices", lambda *_args: None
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
        _last_block_indices=None,
        packed_output_width=8,
        _metadata=lambda: (raw_metadata, compressed_metadata),
    )
    attn = SimpleNamespace(use_fused_qsa_prepare=False)
    projected_qk = torch.empty(num_tokens, 2 * head_dim, dtype=torch.bfloat16)
    positions = torch.arange(num_tokens, dtype=torch.int32)
    out = torch.empty(num_tokens, 8, dtype=torch.int32)

    result = QSAIndexer.forward(
        indexer,
        projected_qk,
        positions,
        out=out,
        attn=attn,
    )
    return out, result, indexer


def test_forward_exposes_current_block_indices(monkeypatch):
    out, (selected, main_outputs), indexer = _run_forward(monkeypatch, skip_topk=False)

    assert selected is out
    assert main_outputs is None
    assert indexer._last_block_indices is not None
    assert indexer._last_block_indices.shape == (2, 1)
    assert torch.all(indexer._last_block_indices == 3)


def test_forward_drops_block_indices_when_reusing_mtp_topk(monkeypatch):
    out, (selected, main_outputs), indexer = _run_forward(monkeypatch, skip_topk=True)

    assert selected is out
    assert main_outputs is None
    assert indexer._last_block_indices is None


def test_run_qsa_forwards_and_releases_block_indices(monkeypatch):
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
        qsa_mod,
        "get_forward_context",
        lambda: SimpleNamespace(
            attn_metadata={"qsa": main_metadata, "qsa-indexer": side_metadata}
        ),
    )

    qsa_mod.Qwen4ExpQSAAttention._run_qsa(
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
