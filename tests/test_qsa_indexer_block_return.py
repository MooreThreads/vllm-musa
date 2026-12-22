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


def _parse_and_validate_patch_hunks(patch_text: str) -> list[tuple[int, int, list[str]]]:
    import re

    hunk_re = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
    lines = patch_text.splitlines()
    hunks: list[tuple[int, int, list[str]]] = []
    i = 0
    while i < len(lines):
        m = hunk_re.match(lines[i])
        if not m:
            i += 1
            continue
        exp_old = int(m.group(2) or "1")
        exp_new = int(m.group(4) or "1")
        i += 1
        old_cnt = 0
        new_cnt = 0
        body: list[str] = []
        while i < len(lines) and not lines[i].startswith("@@ ") and not lines[i].startswith("-- "):
            ln = lines[i]
            if ln.startswith("+"):
                new_cnt += 1
                body.append(ln)
            elif ln.startswith("-"):
                old_cnt += 1
                body.append(ln)
            elif ln.startswith(" ") or ln == "":
                old_cnt += 1
                new_cnt += 1
                body.append(ln)
            else:
                break
            i += 1
        assert old_cnt == exp_old, f"Hunk old count mismatch: expected {exp_old}, got {old_cnt}"
        assert new_cnt == exp_new, f"Hunk new count mismatch: expected {exp_new}, got {new_cnt}"
        hunks.append((exp_old, exp_new, body))
    assert hunks, "No unified diff hunks found in patch"
    return hunks


def _compile_patched_gemma_resolver():
    import textwrap
    from pathlib import Path

    patch_path = (
        Path(__file__).resolve().parent.parent
        / "vllm_musa"
        / "patches"
        / "series"
        / "02-models/vllm/models/qwen4_exp/nvidia/indexer_qsa.py.patch"
    )
    patch_text = patch_path.read_text(encoding="utf-8")
    hunks = _parse_and_validate_patch_hunks(patch_text)

    added_block: list[str] = []
    for _old_n, _new_n, body in hunks:
        joined = "\n".join(body)
        if "# Unfused reference path" in joined:
            for ln in body:
                if ln.startswith("+"):
                    added_block.append(ln[1:])
            break
    assert added_block, "Could not locate unfused gemma_rmsnorm fallback hunk in patch"
    dedented = textwrap.dedent("\n".join(added_block))
    wrapper_src = (
        "def _resolve(current_platform):\n"
        + textwrap.indent(dedented, "    ")
        + "\n    return gemma_rmsnorm\n"
    )
    ns: dict[str, object] = {}
    exec(compile(wrapper_src, str(patch_path), "exec"), ns)
    return ns["_resolve"]


def test_indexer_qsa_patch_hunk_integrity_and_runtime_dispatch(monkeypatch) -> None:
    resolve_fn = _compile_patched_gemma_resolver()

    musa_fn = lambda x, w, eps=1e-6: ("musa", x, w, eps)
    fi_fn = lambda x, w, eps=1e-6: ("flashinfer", x, w, eps)

    fake_vllm_musa = types.ModuleType("vllm_musa")
    fake_vllm_musa.__path__ = []
    fake_jit = types.ModuleType("vllm_musa.jit_kernel")
    fake_jit.__path__ = []
    fake_csrc = types.ModuleType("vllm_musa.jit_kernel.csrc")
    fake_csrc.__path__ = []
    fake_norm = types.ModuleType("vllm_musa.jit_kernel.csrc.norm")
    fake_norm.gemma_rmsnorm = musa_fn
    monkeypatch.setitem(sys.modules, "vllm_musa", fake_vllm_musa)
    monkeypatch.setitem(sys.modules, "vllm_musa.jit_kernel", fake_jit)
    monkeypatch.setitem(sys.modules, "vllm_musa.jit_kernel.csrc", fake_csrc)
    monkeypatch.setitem(sys.modules, "vllm_musa.jit_kernel.csrc.norm", fake_norm)

    # 1. MUSA fallback when flashinfer is absent.
    monkeypatch.setitem(sys.modules, "flashinfer", None)
    monkeypatch.setitem(sys.modules, "flashinfer.norm", None)
    fn = resolve_fn(SimpleNamespace(is_musa=lambda: True))
    assert fn is musa_fn

    # 2. Negative control: non-MUSA platform must re-raise ImportError when flashinfer is absent.
    with __import__("pytest").raises(ImportError):
        resolve_fn(SimpleNamespace(is_musa=lambda: False))

    # 3. Priority check: when flashinfer.norm is installed, prefer it over fallback.
    fake_fi = types.ModuleType("flashinfer")
    fake_fi.__path__ = []
    fake_fi_norm = types.ModuleType("flashinfer.norm")
    fake_fi_norm.gemma_rmsnorm = fi_fn
    fake_fi.norm = fake_fi_norm
    monkeypatch.setitem(sys.modules, "flashinfer", fake_fi)
    monkeypatch.setitem(sys.modules, "flashinfer.norm", fake_fi_norm)
    assert resolve_fn(SimpleNamespace(is_musa=lambda: True)) is fi_fn


def test_qsa_indexer_forward_executes_musa_fallback_without_flashinfer(
    monkeypatch, offline_vllm_imports
) -> None:
    import ast
    import inspect
    import pytest

    offline_vllm_imports()
    _stub_flashinfer(monkeypatch)
    mods = _load_modules()

    # Build an in-memory patched QSAIndexer.forward if running against pre-patch vllm source.
    mod_src = inspect.getsource(mods.indexer_mod)
    unpatched_stmt = "            from flashinfer.norm import gemma_rmsnorm"
    patched_block = (
        "            try:\n"
        "                from flashinfer.norm import gemma_rmsnorm\n"
        "            except ImportError:\n"
        "                if not current_platform.is_musa():\n"
        "                    raise\n"
        "                from vllm_musa.jit_kernel.csrc.norm import gemma_rmsnorm"
    )
    if "from vllm_musa.jit_kernel.csrc.norm import gemma_rmsnorm" not in mod_src:
        assert unpatched_stmt in mod_src
        mod_src = mod_src.replace(unpatched_stmt, patched_block, 1)
        tree = ast.parse(mod_src)
        cls_node = next(
            n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "QSAIndexer"
        )
        fwd_node = next(
            n for n in cls_node.body if isinstance(n, ast.FunctionDef) and n.name == "forward"
        )
        tmp_ns: dict[str, object] = {}
        exec(
            compile(ast.Module(body=[fwd_node], type_ignores=[]), "<patched_indexer_qsa>", "exec"),
            tmp_ns,
        )
        raw_fn = tmp_ns["forward"]
        bound_fn = types.FunctionType(
            raw_fn.__code__,
            mods.indexer_mod.__dict__,
            raw_fn.__name__,
            raw_fn.__defaults__,
            raw_fn.__closure__,
        )
        monkeypatch.setattr(mods.QSAIndexer, "forward", bound_fn)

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

    # Set up QSAIndexer stubs WITHOUT _stub_flashinfer.
    head_dim = 256
    num_tokens = 2
    monkeypatch.setattr(mods.indexer_mod, "apply_qsa_rope", lambda _rotary, _pos, x: x)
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

    monkeypatch.setattr(
        mods.indexer_mod,
        "current_platform",
        SimpleNamespace(is_musa=lambda: True),
        raising=False,
    )
    selected, _ = mods.QSAIndexer.forward(
        indexer, projected_qk, positions, out=out, attn=attn
    )
    assert selected is out
    # Both q_layernorm ((2*2, 256)) and k_layernorm ((2, 256)) must hit MUSA fallback.
    assert calls == [((4, 256), (256,), 1e-6), ((2, 256), (256,), 1e-6)]

    # Negative control: non-MUSA must fail closed with ImportError.
    monkeypatch.setattr(
        mods.indexer_mod,
        "current_platform",
        SimpleNamespace(is_musa=lambda: False),
        raising=False,
    )
    with pytest.raises(ImportError):
        mods.QSAIndexer.forward(indexer, projected_qk, positions, out=out, attn=attn)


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
