# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm_musa.v1.attention.ops import flashmla

_HAS_MUSA = hasattr(torch.version, "musa") and torch.version.musa is not None


class _FakeFlashMLA:
    def __init__(self) -> None:
        self.public_calls = 0

    def flash_mla_sparse_fwd(self, **kwargs):
        self.public_calls += 1
        q = kwargs["q"]
        result = torch.full_like(q, 3)
        aux_shape = (q.shape[0], q.shape[1])
        max_logits = torch.full(aux_shape, 4, dtype=torch.float32)
        lse = torch.full(aux_shape, 5, dtype=torch.float32)
        return result, max_logits, lse


class _FakeAdapter:
    def __init__(
        self,
        *,
        result_idx: tuple[int, ...] = (3, 4, 5),
        launch_error: Exception | None = None,
    ) -> None:
        self.result_idx = list(result_idx)
        self.launch_error = launch_error
        self.calls = 0

    def executable(self, *args):
        self.calls += 1
        if self.launch_error is not None:
            raise self.launch_error
        out, max_logits, lse = args[3], args[4], args[5]
        out.fill_(6)
        max_logits.fill_(7)
        lse.fill_(8)


def _fake_kernel(
    adapter: _FakeAdapter,
    *,
    backend: str = "tvm_ffi",
    param_names: tuple[str, ...] = flashmla._MATE_SPARSE_DIRECT_OUT_SINK_PARAM_NAMES,
):
    return SimpleNamespace(
        execution_backend=backend,
        adapter=adapter,
        prim_func=SimpleNamespace(
            params=[SimpleNamespace(name=name) for name in param_names]
        ),
    )


def _inputs(heads: int = 64):
    q = torch.zeros((8, heads, 512), dtype=torch.bfloat16)
    kv = torch.zeros((8, 1, 512), dtype=torch.bfloat16)
    indices = torch.zeros((8, 1, 64), dtype=torch.int32)
    topk_length = torch.full((8,), 64, dtype=torch.int32)
    attn_sink = torch.zeros((heads,), dtype=torch.float32)
    out = torch.empty_like(q)
    return q, kv, indices, topk_length, attn_sink, out


def _direct_out_patches(
    adapter: _FakeAdapter,
    *,
    kernel_backend: str = "tvm_ffi",
    param_names: tuple[str, ...] = flashmla._MATE_SPARSE_DIRECT_OUT_SINK_PARAM_NAMES,
    skip_dry_run=lambda: False,
    is_musa_tensor=lambda tensor: True,
    is_capturing=lambda: False,
):
    kernel = _fake_kernel(
        adapter,
        backend=kernel_backend,
        param_names=param_names,
    )
    return patch.multiple(
        flashmla,
        _MATE_SPARSE_DIRECT_OUT_IMPORT_ERROR=None,
        _mate_skip_kernel_launch_if_dry_run=skip_dry_run,
        _mate_resolve_num_mps=lambda device, requested: 60,
        _mate_sparse_model1_kernel=object(),
        _mate_prep_strided_tensor=(
            lambda name, tensor, multiple: (tensor, tuple(tensor.shape))
        ),
        _mate_validate_prefill_attn_sink=lambda sink, heads: sink,
        _mate_validate_token_lengths=lambda lengths, seq_len, name: lengths,
        _mate_jit_for_tensor_addressing=(
            lambda fn, q_t, kv_t, idx_t: lambda *a, **kw: kernel
        ),
        _mate_tensor_byte_span=lambda tensor: 8192,
        _mate_use_model1_persistence=lambda seq_len, heads, lengths: True,
        _is_musa_tensor=is_musa_tensor,
        is_current_stream_capturing=is_capturing,
    )


def _call(
    fake: _FakeFlashMLA,
    *,
    allow_direct_out: bool,
    heads: int = 64,
    out_alias_q: bool = False,
    with_sink: bool = True,
):
    q, kv, indices, topk_length, attn_sink, out = _inputs(heads)
    if out_alias_q:
        out = q
    sink_arg = attn_sink if with_sink else None
    with patch.object(flashmla, "_flash_mla", fake):
        result = flashmla.flash_mla_sparse_fwd(
            q,
            kv,
            indices,
            1.0,
            attn_sink=sink_arg,
            topk_length=topk_length,
            out=out,
            allow_sparse_direct_out=allow_direct_out,
        )
    return result, out


@pytest.mark.parametrize("with_sink", [True, False])
def test_dsv4_sparse_prefill_writes_directly_to_out(with_sink: bool) -> None:
    fake = _FakeFlashMLA()
    adapter = _FakeAdapter()
    param_names = (
        flashmla._MATE_SPARSE_DIRECT_OUT_SINK_PARAM_NAMES
        if with_sink
        else flashmla._MATE_SPARSE_DIRECT_OUT_NOSINK_PARAM_NAMES
    )

    with _direct_out_patches(adapter, param_names=param_names):
        (result, max_logits, lse), out = _call(
            fake, allow_direct_out=True, with_sink=with_sink
        )

    assert fake.public_calls == 0
    assert adapter.calls == 1
    assert result is out
    assert torch.all(out == 6)
    assert torch.all(max_logits == 7)
    assert torch.all(lse == 8)


@pytest.mark.parametrize(
    ("allow_direct_out", "heads"),
    [(False, 64), (True, 8)],
)
def test_sparse_prefill_preserves_public_fallback_without_exact_owner_and_shape(
    allow_direct_out: bool,
    heads: int,
) -> None:
    fake = _FakeFlashMLA()
    adapter = _FakeAdapter()

    with _direct_out_patches(adapter):
        (result, max_logits, lse), out = _call(
            fake,
            allow_direct_out=allow_direct_out,
            heads=heads,
        )

    assert fake.public_calls == 1
    assert adapter.calls == 0
    assert result is out
    assert torch.all(out == 3)
    assert torch.all(max_logits == 4)
    assert torch.all(lse == 5)


def test_sparse_prefill_preserves_public_fallback_on_non_musa_device() -> None:
    fake = _FakeFlashMLA()
    adapter = _FakeAdapter()

    with _direct_out_patches(
        adapter,
        is_musa_tensor=flashmla._is_musa_tensor,
    ):
        _call(fake, allow_direct_out=True)

    assert fake.public_calls == 1
    assert adapter.calls == 0


def test_sparse_prefill_preserves_public_fallback_on_optional_import_failure() -> None:
    fake = _FakeFlashMLA()

    with patch.multiple(
        flashmla,
        _MATE_SPARSE_DIRECT_OUT_IMPORT_ERROR=OSError("missing TileLang runtime"),
    ):
        _call(fake, allow_direct_out=True)

    assert fake.public_calls == 1


def test_sparse_prefill_preserves_public_fallback_during_graph_capture() -> None:
    fake = _FakeFlashMLA()
    adapter = _FakeAdapter()

    with _direct_out_patches(adapter, is_capturing=lambda: True):
        _call(fake, allow_direct_out=True)

    assert fake.public_calls == 1
    assert adapter.calls == 0


def test_sparse_prefill_preserves_public_fallback_when_out_aliases_input() -> None:
    fake = _FakeFlashMLA()
    adapter = _FakeAdapter()

    with _direct_out_patches(adapter):
        _call(fake, allow_direct_out=True, out_alias_q=True)

    assert fake.public_calls == 1
    assert adapter.calls == 0


@pytest.mark.parametrize(
    ("kernel_backend", "param_names", "result_idx"),
    [
        ("python", flashmla._MATE_SPARSE_DIRECT_OUT_SINK_PARAM_NAMES, (3, 4, 5)),
        ("tvm_ffi", ("wrong",), (3, 4, 5)),
        ("tvm_ffi", flashmla._MATE_SPARSE_DIRECT_OUT_SINK_PARAM_NAMES, (8, 9, 10)),
    ],
)
def test_sparse_prefill_preserves_public_fallback_on_private_abi_mismatch(
    kernel_backend: str,
    param_names: tuple[str, ...],
    result_idx: tuple[int, ...],
) -> None:
    fake = _FakeFlashMLA()
    adapter = _FakeAdapter(result_idx=result_idx)

    with _direct_out_patches(
        adapter,
        kernel_backend=kernel_backend,
        param_names=param_names,
    ):
        _call(fake, allow_direct_out=True)

    assert fake.public_calls == 1
    assert adapter.calls == 0


def test_sparse_prefill_dry_run_skips_private_launch() -> None:
    fake = _FakeFlashMLA()
    adapter = _FakeAdapter()

    with _direct_out_patches(adapter, skip_dry_run=lambda: True):
        (result, max_logits, lse), out = _call(fake, allow_direct_out=True)

    assert fake.public_calls == 0
    assert adapter.calls == 0
    assert result is out
    assert max_logits.shape == (8, 64)
    assert lse.shape == (8, 64)


def test_sparse_prefill_does_not_retry_after_private_launch_failure() -> None:
    fake = _FakeFlashMLA()
    adapter = _FakeAdapter(launch_error=RuntimeError("launch failed"))

    with (
        _direct_out_patches(adapter),
        pytest.raises(RuntimeError, match="launch failed"),
    ):
        _call(fake, allow_direct_out=True)

    assert fake.public_calls == 0
    assert adapter.calls == 1


@pytest.mark.skipif(not _HAS_MUSA, reason="requires MUSA hardware")
@pytest.mark.parametrize("seq_len", [128, 1536])
@pytest.mark.parametrize("with_sink", [True, False])
def test_dsv4_sparse_direct_out_matches_public_path_on_musa(
    seq_len: int,
    with_sink: bool,
) -> None:
    from flash_mla import flash_mla_sparse_fwd as public_flash_mla_sparse_fwd

    device = torch.device("musa")
    q = torch.randn((seq_len, 64, 512), dtype=torch.bfloat16, device=device)
    kv = torch.randn((seq_len, 1, 512), dtype=torch.bfloat16, device=device)
    indices = torch.arange(64, dtype=torch.int32, device=device)
    indices = indices.view(1, 1, 64).expand(seq_len, 1, 64).contiguous()
    topk_length = torch.full((seq_len,), 64, dtype=torch.int32, device=device)
    attn_sink = (
        torch.zeros((64,), dtype=torch.float32, device=device) if with_sink else None
    )

    public_out, public_max, public_lse = public_flash_mla_sparse_fwd(
        q=q,
        kv=kv,
        indices=indices,
        sm_scale=1.0,
        attn_sink=attn_sink,
        topk_length=topk_length,
    )
    direct_buffer = torch.empty_like(q)
    direct_results = []
    original_direct_out = flashmla._flash_mla_sparse_fwd_direct_out

    def _record_direct_out(*args, **kwargs):
        result = original_direct_out(*args, **kwargs)
        direct_results.append(result)
        return result

    with patch.object(
        flashmla,
        "_flash_mla_sparse_fwd_direct_out",
        _record_direct_out,
    ):
        direct_out, direct_max, direct_lse = flashmla.flash_mla_sparse_fwd(
            q,
            kv,
            indices,
            1.0,
            d_v=512,
            attn_sink=attn_sink,
            topk_length=topk_length,
            out=direct_buffer,
            allow_sparse_direct_out=True,
        )

    assert len(direct_results) == 1
    assert direct_results[0] is not None
    assert direct_out is direct_buffer
    assert torch.equal(direct_out, public_out)
    assert torch.equal(direct_max, public_max)
    assert torch.equal(direct_lse, public_lse)
