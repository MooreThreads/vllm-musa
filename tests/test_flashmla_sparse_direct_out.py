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


def _reference_pack8_swa_fwd(
    *,
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor | None,
    topk_length: torch.Tensor | None = None,
    row_masks: torch.Tensor | None = None,
    sm_scale: float,
    d_v: int = 512,
    attn_sink: torch.Tensor | None = None,
    causal_window: int = 0,
    compressed_kv_len: int = 0,
    compress_ratio: int = 1,
):
    del d_v, compressed_kv_len, compress_ratio
    seq_len, heads, dim = q.shape
    assert seq_len % 8 == 0 and heads == 8 and dim == 512
    q_f = q.float()
    kv_f = kv[:, 0, :].float()
    out = torch.zeros((seq_len, heads, dim), dtype=torch.float32)

    for row in range(seq_len):
        pack_idx = row // 8
        row_j = row % 8
        if indices is None:
            valid_idx = [
                k
                for k in range(kv_f.shape[0])
                if k <= row and (causal_window <= 0 or k > row - causal_window)
            ]
        else:
            t_len = (
                int(topk_length[pack_idx].item())
                if topk_length is not None
                else indices.shape[-1]
            )
            valid_idx = []
            for col in range(t_len):
                k = int(indices[pack_idx, 0, col].item())
                if k < 0 or k >= kv_f.shape[0]:
                    continue
                if row_masks is not None:
                    mask_val = int(row_masks[pack_idx, 0, col].item())
                    if ((mask_val >> row_j) & 1) == 0:
                        continue
                elif k > row or (causal_window > 0 and k <= row - causal_window):
                    continue
                valid_idx.append(k)
        if not valid_idx:
            continue
        k_sel = kv_f[valid_idx]
        scores = (q_f[row] @ k_sel.t()) * sm_scale
        max_s = scores.max(dim=-1, keepdim=True).values
        exp_s = torch.exp(scores - max_s)
        denom = exp_s.sum(dim=-1, keepdim=True)
        if attn_sink is not None:
            denom = denom + torch.exp(attn_sink.float().unsqueeze(-1) - max_s)
        out[row] = (exp_s / denom) @ k_sel

    aux = torch.zeros((seq_len, heads), dtype=torch.float32)
    return out.to(q.dtype), aux, aux


def _exact_request_swa_reference(
    q: torch.Tensor,
    kv: torch.Tensor,
    sm_scale: float,
    attn_sink: torch.Tensor | None,
    causal_window: int,
) -> torch.Tensor:
    q_len, heads, dim = q.shape
    kv_len = kv.shape[0]
    prefix_w = kv_len - q_len
    q_f = q[:, :8, :].float()
    kv_f = kv.float()
    out = torch.zeros((q_len, 8, dim), dtype=torch.float32)
    for t in range(q_len):
        kv_pos = prefix_w + t
        lo = max(0, kv_pos - (causal_window - 1))
        k_sel = kv_f[lo : kv_pos + 1]
        scores = (q_f[t] @ k_sel.t()) * sm_scale
        max_s = scores.max(dim=-1, keepdim=True).values
        exp_s = torch.exp(scores - max_s)
        denom = exp_s.sum(dim=-1, keepdim=True)
        if attn_sink is not None:
            denom = denom + torch.exp(attn_sink[:8].float().unsqueeze(-1) - max_s)
        out[t] = (exp_s / denom) @ k_sel
    padded = torch.full((q_len, heads, dim), -7.0, dtype=q.dtype)
    padded[:, :8, :] = out.to(q.dtype)
    return padded


def test_pack8_swa_prefill_supports_unaligned_multi_req_and_continuation() -> None:
    torch.manual_seed(42)
    query_lens = [5, 16, 11]
    kv_lens = [5, 29, 43]
    total_q = sum(query_lens)
    max_kv = max(kv_lens)
    causal_window = 16

    q = torch.randn((total_q, 64, 512), dtype=torch.bfloat16)
    kv = torch.randn((len(query_lens), max_kv, 512), dtype=torch.bfloat16)
    attn_sink = torch.linspace(-2.0, 0.5, 64, dtype=torch.float32)
    out = torch.full_like(q, -7.0)
    calls = []

    def _recording_pack8(**kwargs):
        calls.append(
            (
                tuple(kwargs["q"].shape),
                tuple(kwargs["kv"].shape),
                kwargs["indices"] is not None,
                kwargs["row_masks"] is not None,
            )
        )
        return _reference_pack8_swa_fwd(**kwargs)

    with patch.multiple(
        flashmla,
        _mate_sparse_pack8_fwd=_recording_pack8,
        _is_musa_tensor=lambda tensor: True,
        is_current_stream_capturing=lambda: False,
    ):
        handled = flashmla.maybe_flash_mla_swa_only_prefill_pack8(
            q=q,
            kv=kv,
            sm_scale=512**-0.5,
            attn_sink=attn_sink,
            out=out,
            local_heads=8,
            causal_window=causal_window,
            query_lens=query_lens,
            kv_lens=kv_lens,
        )

    assert handled is True
    assert calls == [
        ((8, 8, 512), (8, 1, 512), False, False),
        ((16, 8, 512), (29, 1, 512), True, True),
        ((16, 8, 512), (43, 1, 512), True, True),
    ]

    offset = 0
    for req_idx, (q_l, kv_l) in enumerate(zip(query_lens, kv_lens)):
        expected = _exact_request_swa_reference(
            q[offset : offset + q_l],
            kv[req_idx, :kv_l],
            512**-0.5,
            attn_sink,
            causal_window,
        )
        torch.testing.assert_close(
            out[offset : offset + q_l], expected, rtol=1e-2, atol=1e-2
        )
        offset += q_l
