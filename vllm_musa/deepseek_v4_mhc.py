# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4 MHC helpers for MUSA runtime and diagnostic paths."""

from __future__ import annotations

import torch
from vllm.logger import init_logger

from vllm_musa.kernels.mhc_config import (
    DSV41_MHC_BROADCAST_HIDDEN_SIZE,
    MHC_PRE_DECODE_NORM_FUSE_MAX_TOKENS,
    mhc_decode_norm_fuse_supports_tokens,
    mhc_delayed_prefill_mixes_only,
    mhc_mega_mhc_supports_tokens,
)

logger = init_logger(__name__)


def mhc_pre_musa(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # The shape-dispatched optimized provider is the production default.  The
    # old implementation selector was only useful for A/B experiments and made
    # the selected path depend on process-global environment state.
    impl = _select_mhc_pre_auto_impl(residual)
    if impl in {"native", "musa", "mu"}:
        return _mhc_pre_native_provider(
            residual,
            fn,
            hc_scale,
            hc_base,
            rms_eps,
            hc_pre_eps,
            hc_sinkhorn_eps,
            hc_post_mult_value,
            sinkhorn_repeat,
        )
    if impl in {"torch", "fallback"}:
        return mhc_pre_torch_fallback(
            residual,
            fn,
            hc_scale,
            hc_base,
            rms_eps,
            hc_pre_eps,
            hc_sinkhorn_eps,
            hc_post_mult_value,
            sinkhorn_repeat,
        )
    if impl in {"tilelang", "jit"}:
        try:
            return _mhc_pre_tilelang_provider(
                residual,
                fn,
                hc_scale,
                hc_base,
                rms_eps,
                hc_pre_eps,
                hc_sinkhorn_eps,
                hc_post_mult_value,
                sinkhorn_repeat,
            )
        except (ImportError, OSError, NotImplementedError, RuntimeError):
            return _mhc_pre_native_provider(
                residual,
                fn,
                hc_scale,
                hc_base,
                rms_eps,
                hc_pre_eps,
                hc_sinkhorn_eps,
                hc_post_mult_value,
                sinkhorn_repeat,
            )
    if impl in {"deepgemm_big_fuse", "deepgemm-big-fuse"}:
        try:
            return _mhc_pre_deepgemm_big_fuse_provider(
                residual,
                fn,
                hc_scale,
                hc_base,
                rms_eps,
                hc_pre_eps,
                hc_sinkhorn_eps,
                hc_post_mult_value,
                sinkhorn_repeat,
            )
        except (ImportError, OSError, NotImplementedError, RuntimeError):
            return _mhc_pre_native_provider(
                residual,
                fn,
                hc_scale,
                hc_base,
                rms_eps,
                hc_pre_eps,
                hc_sinkhorn_eps,
                hc_post_mult_value,
                sinkhorn_repeat,
            )
    raise ValueError(f"unsupported DeepSeek-V4 MHC pre impl: {impl!r}")


def _apply_optional_rms_norm(
    x: torch.Tensor,
    norm_weight: torch.Tensor | None,
    norm_eps: float,
) -> torch.Tensor:
    if norm_weight is None:
        return x
    musa_result = _try_mhc_weighted_rms_norm_musa(x, norm_weight, norm_eps)
    if musa_result is not None:
        return musa_result
    x_float = x.to(torch.float32)
    variance = x_float.pow(2).mean(dim=-1, keepdim=True)
    x_float = x_float * torch.rsqrt(variance + norm_eps)
    x_float = x_float * norm_weight.to(torch.float32)
    return x_float.to(x.dtype)


def _mhc_weighted_rms_norm_threads(hidden_size: int) -> int | None:
    if hidden_size % 128 == 0:
        return 128
    if hidden_size % 64 == 0:
        return 64
    return None


def _try_mhc_weighted_rms_norm_musa(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
) -> torch.Tensor | None:
    hidden_size = x.shape[-1]
    threads = _mhc_weighted_rms_norm_threads(hidden_size)
    supported = (
        x.device.type == "musa"
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and x.dim() >= 2
        and norm_weight.shape == (hidden_size,)
        and norm_weight.device == x.device
        and norm_weight.dtype == torch.bfloat16
        and norm_weight.is_contiguous()
        and threads is not None
    )
    if not supported:
        return None

    try:
        from vllm_musa.deepseek_v4_jit.tilelang_kernels import (
            mhc_weighted_rmsnorm_kernel,
            mhc_weighted_rmsnorm_mudnn_like_kernel,
        )

        x_2d = x.view(-1, hidden_size)
        out_2d = torch.empty_like(x_2d)
        kernel_factory = (
            mhc_weighted_rmsnorm_mudnn_like_kernel
            if hidden_size == 4096
            else mhc_weighted_rmsnorm_kernel
        )
        kernel_factory(hidden_size, threads=threads)(
            x_2d,
            norm_weight,
            out_2d,
            float(norm_eps),
        )
        return out_2d.view_as(x)
    except (ImportError, OSError, NotImplementedError, RuntimeError):
        return None


def mhc_pre_musa_with_norm(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if norm_weight is not None and (
        _select_mhc_pre_auto_impl(residual) == "deepgemm_big_fuse"
    ):
        try:
            fused_result = _mhc_pre_deepgemm_norm_fuse_provider(
                residual,
                fn,
                hc_scale,
                hc_base,
                rms_eps,
                hc_pre_eps,
                hc_sinkhorn_eps,
                hc_post_mult_value,
                sinkhorn_repeat,
                norm_weight,
                norm_eps,
            )
        except (ImportError, OSError, NotImplementedError, RuntimeError):
            fused_result = None
        if fused_result is not None:
            return fused_result
    post_mix, comb_mix, layer_input = mhc_pre_musa(
        residual,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
    )
    return (
        post_mix,
        comb_mix,
        _apply_optional_rms_norm(
            layer_input,
            norm_weight,
            norm_eps,
        ),
    )


def mhc_fused_post_pre_musa(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    n_splits: int = 1,
    tile_n: int = 1,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    del n_splits, tile_n
    fused_result = _try_mhc_fused_post_prenorm_musa(
        x,
        residual,
        post_layer_mix,
        comb_res_mix,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        norm_weight,
        norm_eps,
    )
    if fused_result is not None:
        return fused_result

    residual_cur = mhc_post_musa(x, residual, post_layer_mix, comb_res_mix)
    post_mix_cur, comb_mix_cur, layer_input_cur = mhc_pre_musa_with_norm(
        residual_cur,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        norm_weight,
        norm_eps,
    )
    return residual_cur, post_mix_cur, comb_mix_cur, layer_input_cur


def mhc_pre_delayed_musa(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    pre_mix: torch.Tensor | None = None,
    x: torch.Tensor | None = None,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """mHC pre with a carried pre-mix; returns the next pre-mix as well."""
    if x is not None and pre_mix is None and residual.dim() == 3:
        num_tokens, hc_mult, hidden_size = residual.shape
        use_h_projection = (
            hc_mult == 4
            and hidden_size == DSV41_MHC_BROADCAST_HIDDEN_SIZE
            and x.shape == (num_tokens, hidden_size)
            and x.dtype == torch.bfloat16
            and x.device == residual.device
            and x.is_contiguous()
        )
        broadcast = _mhc_pre_delayed_broadcast_inputs(
            residual, fn, use_h_projection=use_h_projection
        )
        if broadcast is not None and _mhc_pre_delayed_decode_norm_fuse_supported(
            residual, broadcast[1], norm_weight
        ):
            try:
                return _mhc_pre_delayed_decode_norm_fuse(
                    residual,
                    broadcast[0],
                    hc_scale,
                    hc_base,
                    rms_eps,
                    hc_pre_eps,
                    hc_sinkhorn_eps,
                    hc_post_mult_value,
                    sinkhorn_repeat,
                    broadcast[1],
                    norm_weight,
                    norm_eps,
                    broadcast_x=x if use_h_projection else None,
                )
            except (ImportError, OSError, NotImplementedError, RuntimeError) as exc:
                logger.warning_once(
                    "Broadcast delayed mHC decode norm-fuse unavailable: %s",
                    exc,
                )
    if x is None and pre_mix is None and residual.dim() == 3:
        # Without a carried pre-mix the layer input is copy 0 of the stream: the
        # identity pre-mix of the fused decode pre.
        identity = _identity_pre_mix(residual)
        if identity is not None and _mhc_pre_delayed_decode_norm_fuse_supported(
            residual, identity, norm_weight
        ):
            try:
                return _mhc_pre_delayed_decode_norm_fuse(
                    residual,
                    fn,
                    hc_scale,
                    hc_base,
                    rms_eps,
                    hc_pre_eps,
                    hc_sinkhorn_eps,
                    hc_post_mult_value,
                    sinkhorn_repeat,
                    identity,
                    norm_weight,
                    norm_eps,
                )
            except (ImportError, OSError, NotImplementedError, RuntimeError) as exc:
                logger.warning_once(
                    "Fused first-layer mHC decode pre unavailable: %s", exc
                )
    if x is None and _mhc_pre_delayed_decode_norm_fuse_supported(
        residual, pre_mix, norm_weight
    ):
        try:
            return _mhc_pre_delayed_decode_norm_fuse(
                residual,
                fn,
                hc_scale,
                hc_base,
                rms_eps,
                hc_pre_eps,
                hc_sinkhorn_eps,
                hc_post_mult_value,
                sinkhorn_repeat,
                pre_mix,
                norm_weight,
                norm_eps,
            )
        except (ImportError, OSError, NotImplementedError, RuntimeError) as exc:
            logger.warning_once("Fused delayed mHC decode pre unavailable: %s", exc)
    fused = None
    if (
        x is None
        and residual.shape[0] > 0
        and _mhc_pre_delayed_big_fuse_supported(residual)
    ):
        try:
            fused = _mhc_pre_delayed_big_fuse(
                residual.contiguous(),
                fn,
                hc_scale,
                hc_base,
                rms_eps,
                hc_pre_eps,
                hc_sinkhorn_eps,
                hc_post_mult_value,
                sinkhorn_repeat,
            )
        except (ImportError, OSError, NotImplementedError, RuntimeError) as exc:
            logger.warning_once(
                "Fused delayed mHC pre unavailable, using the torch path: %s", exc
            )
            fused = None
    if fused is not None:
        from vllm_musa.kernels.mhc_collapse import mhc_collapse

        post, comb, next_pre_mix = fused
        layer_input = (
            residual[:, 0] if pre_mix is None else mhc_collapse(residual, pre_mix)
        )
    else:
        from vllm.model_executor.kernels.mhc.torch import mhc_pre_delayed_torch

        post, comb, layer_input, next_pre_mix = mhc_pre_delayed_torch(
            residual,
            fn,
            hc_scale,
            hc_base,
            rms_eps,
            hc_pre_eps,
            hc_sinkhorn_eps,
            hc_post_mult_value,
            sinkhorn_repeat,
            pre_mix=pre_mix,
            x=x,
        )
    layer_input = _apply_optional_rms_norm(layer_input, norm_weight, norm_eps)
    return (
        post.contiguous(),
        comb.contiguous(),
        layer_input.contiguous(),
        next_pre_mix.contiguous(),
    )


_IDENTITY_PRE_MIX: dict[tuple[torch.device, int], torch.Tensor] = {}


def _stream_is_capturing() -> bool:
    is_capturing = getattr(torch.cuda, "is_current_stream_capturing", None)
    try:
        return True if is_capturing is None else bool(is_capturing())
    except Exception:
        return True


def _mhc_pre_delayed_broadcast_inputs(
    residual: torch.Tensor,
    fn: torch.Tensor,
    *,
    use_h_projection: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Projection weights and identity pre-mix for identical residual streams.

    With every copy equal, ``fn / hc`` repeated per copy mixes like the
    broadcast ``fn`` on one copy, and the identity pre-mix selects copy 0.
    The H-wide path uses the original broadcast weights directly.
    """
    num_tokens, hc_mult, hidden_size = residual.shape
    if fn.dim() != 2 or fn.shape[-1] != hidden_size or fn.dtype != torch.float32:
        return None
    identity = _identity_pre_mix(residual)
    if identity is None:
        return None
    if use_h_projection:
        return fn, identity
    # Keyed by the tensor's version counter, so an in-place weight update rebuilds it.
    cached = getattr(fn, "_musa_hc_full_fn", None)
    if (
        cached is not None
        and cached[0] == fn._version
        and cached[1].shape[1] == hc_mult * hidden_size
    ):
        full_fn = cached[1]
    elif _stream_is_capturing():
        return None
    else:
        full_fn = (fn / hc_mult).repeat(1, hc_mult).contiguous()
        fn._musa_hc_full_fn = (fn._version, full_fn)
    return full_fn, identity


def _identity_pre_mix(residual: torch.Tensor) -> torch.Tensor | None:
    """Pre-mix that selects copy 0, built outside graph capture and reused."""
    num_tokens, hc_mult = residual.shape[0], residual.shape[1]
    key = (residual.device, hc_mult)
    identity = _IDENTITY_PRE_MIX.get(key)
    if identity is None or identity.shape[0] < num_tokens:
        if _stream_is_capturing():
            return None
        identity = torch.zeros(
            (max(num_tokens, MHC_PRE_DECODE_NORM_FUSE_MAX_TOKENS), hc_mult),
            dtype=torch.float32,
            device=residual.device,
        )
        identity[:, 0] = 1.0
        _IDENTITY_PRE_MIX[key] = identity
    return identity[:num_tokens]


def _mhc_pre_delayed_decode_norm_fuse_supported(
    residual: torch.Tensor,
    pre_mix: torch.Tensor | None,
    norm_weight: torch.Tensor | None,
) -> bool:
    if pre_mix is None or norm_weight is None or residual.dim() != 3:
        return False
    num_tokens, hc_mult, hidden_size = residual.shape
    return (
        residual.device.type == "musa"
        and residual.dtype == torch.bfloat16
        and residual.is_contiguous()
        and mhc_decode_norm_fuse_supports_tokens(num_tokens)
        and hc_mult == 4
        and hidden_size % 1024 == 0
        and pre_mix.shape == (num_tokens, hc_mult)
        and pre_mix.dtype == torch.float32
        and norm_weight.shape == (hidden_size,)
        and norm_weight.dtype == torch.bfloat16
        and norm_weight.is_contiguous()
        and norm_weight.device == residual.device
    )


def _mhc_pre_delayed_decode_norm_fuse(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    pre_mix: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
    *,
    broadcast_x: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split-K prenorm GEMM plus one kernel for the mixes, next pre-mix and normed
    input."""
    num_tokens, hc_mult, hidden_size = residual.shape
    proj_input = residual.view(num_tokens, -1) if broadcast_x is None else broadcast_x
    projection_k = proj_input.shape[1]
    hc_mult3 = hc_mult * (2 + hc_mult)
    if (
        fn.dtype != torch.float32
        or not fn.is_contiguous()
        or fn.shape != (hc_mult3, projection_k)
        or hc_scale.dtype != torch.float32
        or hc_scale.shape != (3,)
        or hc_base.dtype != torch.float32
        or hc_base.shape != (hc_mult3,)
    ):
        raise NotImplementedError("unsupported delayed mHC pre parameters")
    from vllm_musa.kernels.mhc_prenorm import mhc_prenorm_fma, mhc_prenorm_fma_config

    fma_config = mhc_prenorm_fma_config(
        num_tokens, projection_k, hc_mult3, broadcast_input=broadcast_x is not None
    )
    if fma_config is not None:
        gemm_out_mul, gemm_out_sqrsum = mhc_prenorm_fma(proj_input, fn, fma_config)
    else:
        split_k = _mhc_pre_decode_norm_fuse_split_k(num_tokens, projection_k)
        gemm_out_mul, gemm_out_sqrsum = _mhc_prenorm_gemm_sqrsum_deepgemm(
            proj_input,
            fn,
            split_k=split_k,
        )
    post_mix = torch.empty(
        (num_tokens, hc_mult), dtype=torch.float32, device=residual.device
    )
    comb_mix = torch.empty(
        (num_tokens, hc_mult * hc_mult), dtype=torch.float32, device=residual.device
    )
    layer_input = torch.empty(
        (num_tokens, hidden_size), dtype=torch.bfloat16, device=residual.device
    )
    next_pre_mix = torch.empty_like(post_mix)

    from vllm_musa.deepseek_v4_jit.tilelang_kernels import (
        mhc_pre_delayed_decode_norm_fuse_kernel,
    )

    mhc_pre_delayed_decode_norm_fuse_kernel(
        hidden_size,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        n_splits=gemm_out_mul.shape[0],
        hc_mult=hc_mult,
        rms_numel=projection_k,
    )(
        gemm_out_mul,
        gemm_out_sqrsum,
        hc_scale.contiguous(),
        hc_base.contiguous(),
        residual,
        norm_weight,
        pre_mix.contiguous(),
        post_mix,
        comb_mix,
        layer_input,
        next_pre_mix,
        float(norm_eps),
    )
    return (
        post_mix.view(num_tokens, hc_mult, 1),
        comb_mix.view(num_tokens, hc_mult, hc_mult),
        layer_input,
        next_pre_mix,
    )


def _mhc_pre_delayed_big_fuse_supported(residual: torch.Tensor) -> bool:
    # The fused kernel and the split-K prenorm GEMM cover these DeepSeek-V4.x widths.
    return residual.shape[-2] == 4 and residual.shape[-1] in {4096, 5120, 7168}


def _mhc_pre_delayed_big_fuse(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Post and comb mixes from the fused kernel, and this sublayer's pre-mix."""
    num_tokens, hc_mult, hidden_size = residual.shape
    post_mix, comb_mix, _, mixes, sqrsum = _mhc_pre_deepgemm_big_fuse_run(
        residual,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        mixes_only=mhc_delayed_prefill_mixes_only(num_tokens),
    )
    rms = torch.rsqrt(sqrsum.sum(dim=0) / float(hc_mult * hidden_size) + rms_eps)
    pre_logits = mixes[:, :, :hc_mult].sum(dim=0) * rms.unsqueeze(-1) * hc_scale[0]
    next_pre_mix = torch.sigmoid(pre_logits + hc_base[:hc_mult]) + hc_pre_eps
    return (
        post_mix.view(num_tokens, hc_mult, 1),
        comb_mix.view(num_tokens, hc_mult, hc_mult),
        next_pre_mix,
    )


def _resolve_mate_mega_mhc():
    """Return MATE's ``mega_mhc`` callable when installed."""
    try:
        from mate import mega_mhc
    except (ImportError, OSError):
        return None
    return mega_mhc if callable(mega_mhc) else None


def _fn_is_16byte_aligned(fn: torch.Tensor) -> bool:
    data_ptr = getattr(fn, "data_ptr", None)
    return True if data_ptr is None else (int(data_ptr()) & 15) == 0


def _can_use_mate_mega_mhc_delayed(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    pre_mix: torch.Tensor | None,
    norm_weight: torch.Tensor | None,
    capture_aux: bool,
) -> bool:
    if capture_aux or pre_mix is None or norm_weight is None:
        return False
    if residual.dim() != 3 or x.dim() != 2:
        return False
    num_tokens, hc_mult, hidden_size = residual.shape
    if (
        hc_mult != 4
        or hidden_size not in (3072, 4096, 5120)
        or not mhc_mega_mhc_supports_tokens(num_tokens)
    ):
        return False
    hc_mult3 = hc_mult * (2 + hc_mult)
    return (
        residual.device.type == "musa"
        and num_tokens <= (1 << 20)
        and _fn_is_16byte_aligned(fn)
        and x.device == residual.device
        and post_layer_mix.device == residual.device
        and comb_res_mix.device == residual.device
        and fn.device == residual.device
        and hc_scale.device == residual.device
        and hc_base.device == residual.device
        and pre_mix.device == residual.device
        and norm_weight.device == residual.device
        and x.dtype == torch.bfloat16
        and residual.dtype == torch.bfloat16
        and post_layer_mix.dtype == torch.float32
        and comb_res_mix.dtype == torch.float32
        and fn.dtype == torch.float32
        and hc_scale.dtype == torch.float32
        and hc_base.dtype == torch.float32
        and pre_mix.dtype == torch.float32
        and norm_weight.dtype == torch.bfloat16
        and x.shape == (num_tokens, hidden_size)
        and post_layer_mix.shape in ((num_tokens, hc_mult, 1), (num_tokens, hc_mult))
        and comb_res_mix.shape == (num_tokens, hc_mult, hc_mult)
        and pre_mix.shape in ((num_tokens, hc_mult), (num_tokens, hc_mult, 1))
        and norm_weight.shape == (hidden_size,)
        and fn.shape == (hc_mult3, hc_mult * hidden_size)
        and hc_scale.shape == (3,)
        and hc_base.shape == (hc_mult3,)
        and all(
            tensor.is_contiguous()
            for tensor in (
                x,
                residual,
                post_layer_mix,
                comb_res_mix,
                pre_mix,
                fn,
                hc_scale,
                hc_base,
                norm_weight,
            )
        )
    )


def _try_mhc_shifted_post_pre_mate_mega_mhc(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    pre_mix: torch.Tensor | None,
    norm_weight: torch.Tensor | None,
    norm_eps: float,
    capture_aux: bool,
) -> (
    tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]
    | None
):
    if not _can_use_mate_mega_mhc_delayed(
        x,
        residual,
        post_layer_mix,
        comb_res_mix,
        fn,
        hc_scale,
        hc_base,
        pre_mix,
        norm_weight,
        capture_aux,
    ):
        return None
    mega_mhc_fn = _resolve_mate_mega_mhc()
    if mega_mhc_fn is None:
        return None

    assert pre_mix is not None and norm_weight is not None
    num_tokens, hc_mult, hidden_size = residual.shape
    new_residual = torch.empty_like(residual)
    new_prev_mix = x.new_empty((num_tokens, hc_mult, 1), dtype=torch.float32)
    new_post_mix = x.new_empty((num_tokens, hc_mult, 1), dtype=torch.float32)
    new_comb_res_mix = torch.empty_like(comb_res_mix)
    y_bf16 = x.new_empty((num_tokens, hidden_size), dtype=torch.bfloat16)
    shifted_prev = (
        pre_mix.unsqueeze(-1)
        if pre_mix.dim() == 2
        else pre_mix.view(num_tokens, hc_mult, 1)
    )
    post_in = (
        post_layer_mix.unsqueeze(-1) if post_layer_mix.dim() == 2 else post_layer_mix
    )
    try:
        mega_mhc_fn(
            x=x,
            residual=residual,
            shifted_prev_mix=shifted_prev,
            post_mix=post_in,
            comb_res_mix=comb_res_mix,
            fn=fn,
            mix_scales=hc_scale,
            mix_bases=hc_base,
            hc_mult=hc_mult,
            hc_norm_eps=rms_eps,
            hc_pre_eps=hc_pre_eps,
            hc_post_scale=hc_post_mult_value,
            sinkhorn_eps=hc_sinkhorn_eps,
            num_sinkhorn_iters=sinkhorn_repeat,
            rmsnorm_weight=norm_weight,
            rmsnorm_eps=norm_eps,
            rmsnorm_scale=1.0,
            new_residual=new_residual,
            new_prev_mix=new_prev_mix,
            new_post_mix=new_post_mix,
            new_comb_res_mix=new_comb_res_mix,
            y_bf16=y_bf16,
        )
    except (ImportError, OSError, NotImplementedError, RuntimeError, ValueError) as exc:
        logger.warning_once(
            "MATE mega_mhc execution failed, falling back to decomposed MUSA mHC: %s",
            exc,
        )
        return None

    logger.info_once("MATE MegaMHC executed (shifted post/pre)")
    aux = new_residual.new_empty((0, hidden_size))
    return (
        new_residual,
        new_post_mix,
        new_comb_res_mix,
        y_bf16,
        new_prev_mix.squeeze(-1),
        aux,
    )


def mhc_fused_post_pre_delayed_musa(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    pre_mix: torch.Tensor | None = None,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
    capture_aux: bool = False,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
]:
    """mHC post followed by the next delayed mHC pre; the last output is the
    BF16 mean over the post-mapped streams when ``capture_aux`` is set."""
    mega_outputs = _try_mhc_shifted_post_pre_mate_mega_mhc(
        x,
        residual,
        post_layer_mix,
        comb_res_mix,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        pre_mix,
        norm_weight,
        norm_eps,
        capture_aux,
    )
    if mega_outputs is not None:
        return mega_outputs
    residual_cur = mhc_post_musa(x, residual, post_layer_mix, comb_res_mix)
    if capture_aux:
        from vllm_musa.kernels.mhc_collapse import mhc_collapse

        aux = mhc_collapse(residual_cur)
    else:
        aux = residual_cur.new_empty((0, residual_cur.shape[-1]))
    post, comb, layer_input, next_pre_mix = mhc_pre_delayed_musa(
        residual_cur,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        pre_mix=pre_mix,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
    )
    return residual_cur, post, comb, layer_input, next_pre_mix, aux


def _try_mhc_fused_post_prenorm_musa(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    hc_mult = residual.shape[-2]
    hidden_size = residual.shape[-1]
    num_tokens = residual.numel() // (hc_mult * hidden_size)
    hc_mult3 = hc_mult * (2 + hc_mult)
    outer_shape = residual.shape[:-2]

    supported = (
        residual.device.type == "musa"
        and 0 < num_tokens <= 16
        and hc_mult == 4
        and hidden_size == 4096
        and x.device == residual.device
        and post_layer_mix.device == residual.device
        and comb_res_mix.device == residual.device
        and fn.device == residual.device
        and hc_scale.device == residual.device
        and hc_base.device == residual.device
        and x.dtype == torch.bfloat16
        and residual.dtype == torch.bfloat16
        and post_layer_mix.dtype == torch.float32
        and comb_res_mix.dtype == torch.float32
        and fn.dtype == torch.float32
        and hc_scale.dtype == torch.float32
        and hc_base.dtype == torch.float32
        and x.is_contiguous()
        and residual.is_contiguous()
        and post_layer_mix.is_contiguous()
        and comb_res_mix.is_contiguous()
        and fn.is_contiguous()
        and hc_scale.is_contiguous()
        and hc_base.is_contiguous()
        and x.shape == (*outer_shape, hidden_size)
        and post_layer_mix.shape
        in (
            (*outer_shape, hc_mult, 1),
            (*outer_shape, hc_mult),
        )
        and comb_res_mix.shape == (*outer_shape, hc_mult, hc_mult)
        and fn.shape == (hc_mult3, hc_mult * hidden_size)
        and hc_scale.shape == (3,)
        and hc_base.shape == (hc_mult3,)
    )
    if not supported:
        return None

    residual_flat = residual.view(num_tokens, hc_mult, hidden_size)
    x_flat = x.view(num_tokens, hidden_size)
    post_flat = post_layer_mix.view(num_tokens, hc_mult)
    comb_flat = comb_res_mix.view(num_tokens, hc_mult, hc_mult)
    tile_n = 2 if num_tokens < 8 else 3
    split_k = 8 if num_tokens < 8 else 4

    residual_cur = torch.empty_like(residual_flat)
    gemm_out_mul = torch.empty(
        split_k,
        num_tokens,
        hc_mult3,
        dtype=torch.float32,
        device=residual.device,
    )
    gemm_out_sqrsum = torch.empty(
        split_k,
        num_tokens,
        dtype=torch.float32,
        device=residual.device,
    )

    from vllm_musa.deepseek_v4_jit.tilelang_kernels import (
        mhc_fused_post_prenorm_kernel,
        mhc_pre_big_fuse_decode_split_kernel,
    )

    mhc_fused_post_prenorm_kernel(
        hidden_size,
        n_out=hc_mult3,
        threads=256,
        tile_n=tile_n,
        split_k=split_k,
    )(
        comb_flat,
        residual_flat,
        post_flat,
        x_flat,
        fn.view(hc_mult3, hc_mult, hidden_size),
        gemm_out_mul,
        gemm_out_sqrsum,
        residual_cur,
    )

    fused_result = None
    if _mhc_pre_decode_norm_fuse_supported(residual_cur, norm_weight):
        try:
            fused_result = _mhc_pre_decode_norm_fuse(
                gemm_out_mul,
                gemm_out_sqrsum,
                hc_scale,
                hc_base,
                residual_cur,
                norm_weight,
                norm_eps,
                rms_eps,
                hc_pre_eps,
                hc_sinkhorn_eps,
                hc_post_mult_value,
                sinkhorn_repeat,
            )
        except (ImportError, OSError, NotImplementedError, RuntimeError):
            fused_result = None
    if fused_result is not None:
        post_mix_cur, comb_mix_cur, layer_input_cur = fused_result
        return (
            residual_cur.view(*outer_shape, hc_mult, hidden_size),
            post_mix_cur.view(*outer_shape, hc_mult, 1),
            comb_mix_cur.view(*outer_shape, hc_mult, hc_mult),
            layer_input_cur.view(*outer_shape, hidden_size),
        )

    post_mix_cur = torch.empty(
        num_tokens,
        hc_mult,
        dtype=torch.float32,
        device=residual.device,
    )
    comb_mix_cur = torch.empty(
        num_tokens,
        hc_mult * hc_mult,
        dtype=torch.float32,
        device=residual.device,
    )
    layer_input_cur = torch.empty(
        num_tokens,
        hidden_size,
        dtype=torch.bfloat16,
        device=residual.device,
    )
    threads, hidden_block, pass_config = _resolve_mhc_pre_big_fuse_config(
        num_tokens,
        split_k,
    )
    mhc_pre_big_fuse_decode_split_kernel(
        hidden_size,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        n_splits=split_k,
        hc_mult=hc_mult,
        threads=threads,
        hidden_block=hidden_block,
        pass_config=pass_config,
    )(
        gemm_out_mul,
        gemm_out_sqrsum,
        hc_scale,
        hc_base,
        residual_cur,
        post_mix_cur,
        comb_mix_cur,
        layer_input_cur,
    )
    layer_input_cur = _apply_optional_rms_norm(
        layer_input_cur,
        norm_weight,
        norm_eps,
    )

    return (
        residual_cur.view(*outer_shape, hc_mult, hidden_size),
        post_mix_cur.view(*outer_shape, hc_mult, 1),
        comb_mix_cur.view(*outer_shape, hc_mult, hc_mult),
        layer_input_cur.view(*outer_shape, hidden_size),
    )


def _reshape_hc_head_input(
    hidden_states: torch.Tensor,
    hc_fn: torch.Tensor,
) -> tuple[torch.Tensor, torch.Size, int]:
    hc_mult = hc_fn.shape[0]
    flat_hidden = hc_fn.shape[1]
    if hidden_states.shape[-1] == flat_hidden:
        if flat_hidden % hc_mult != 0:
            raise ValueError(
                f"hc_head hidden width {flat_hidden} is not divisible by hc_mult "
                f"{hc_mult}"
            )
        hidden_size = flat_hidden // hc_mult
        token_shape = hidden_states.shape[:-1]
        grouped = hidden_states.reshape(-1, hc_mult, hidden_size)
    elif (
        hidden_states.dim() >= 2
        and hidden_states.shape[-2] * hidden_states.shape[-1] == flat_hidden
    ):
        token_shape = hidden_states.shape[:-2]
        hidden_size = hidden_states.shape[-1]
        grouped = hidden_states.reshape(-1, hidden_states.shape[-2], hidden_size)
    else:
        raise ValueError(
            "hc_head hidden_states must have trailing shape "
            f"({flat_hidden},) or (*, {flat_hidden}); got "
            f"{tuple(hidden_states.shape)}"
        )
    if grouped.shape[1] != hc_mult:
        raise ValueError(
            f"hc_head grouped dimension must match hc_mult {hc_mult}, got "
            f"{grouped.shape[1]}"
        )
    return grouped, token_shape, hidden_size


def hc_head_musa(
    hidden_states: torch.Tensor,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_norm_eps: float,
    hc_eps: float,
) -> torch.Tensor:
    dtype = hidden_states.dtype
    grouped, token_shape, hidden_size = _reshape_hc_head_input(hidden_states, hc_fn)
    grouped = grouped.to(torch.float32)
    x = grouped.reshape(grouped.shape[0], -1)
    rsqrt = torch.rsqrt(x.square().mean(-1, keepdim=True) + rms_norm_eps)
    mixes = (x @ hc_fn.to(torch.float32).t()) * rsqrt
    pre = (
        torch.sigmoid(mixes * hc_scale.to(torch.float32) + hc_base.to(torch.float32))
        + hc_eps
    )
    y = torch.sum(pre.unsqueeze(-1) * grouped, dim=1)
    return y.reshape(*token_shape, hidden_size).to(dtype)


def _select_mhc_pre_auto_impl(residual: torch.Tensor) -> str:
    hc_mult = residual.shape[-2]
    hidden_size = residual.shape[-1]
    if hc_mult == 4 and hidden_size in {4096, 7168}:
        return "deepgemm_big_fuse"
    return "native"


def mhc_pre_musa_fallback(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return mhc_pre_musa(
        residual,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
    )


def mhc_pre_torch_fallback(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    assert residual.dtype == torch.bfloat16
    assert fn.dtype == torch.float32
    assert hc_scale.dtype == torch.float32
    assert hc_base.dtype == torch.float32

    hc_mult = residual.shape[-2]
    hidden_size = residual.shape[-1]
    hc_mult2 = hc_mult * hc_mult
    hc_mult3 = hc_mult * 2 + hc_mult2
    hc_hidden_size = hc_mult * hidden_size
    assert fn.shape == (hc_mult3, hc_hidden_size)
    assert hc_scale.shape == (3,)
    assert hc_base.shape == (hc_mult3,)

    outer_shape = residual.shape[:-2]
    residual_flat = residual.reshape(-1, hc_mult, hidden_size)
    num_tokens = residual_flat.shape[0]
    x_float = residual_flat.reshape(num_tokens, hc_hidden_size).to(torch.float32)

    mixes = x_float @ fn.t()
    rms = torch.rsqrt(x_float.square().sum(dim=-1) / float(hc_hidden_size) + rms_eps)
    mixes = mixes * rms.unsqueeze(-1)

    pre_mix = (
        torch.sigmoid(mixes[:, :hc_mult] * hc_scale[0] + hc_base[:hc_mult]) + hc_pre_eps
    )
    post_mix = (
        torch.sigmoid(
            mixes[:, hc_mult : 2 * hc_mult] * hc_scale[1]
            + hc_base[hc_mult : 2 * hc_mult]
        )
        * hc_post_mult_value
    )
    comb_mix = mixes[:, 2 * hc_mult :].reshape(num_tokens, hc_mult, hc_mult) * hc_scale[
        2
    ] + hc_base[2 * hc_mult :].reshape(hc_mult, hc_mult)
    comb_mix = torch.softmax(comb_mix, dim=-1) + hc_sinkhorn_eps
    comb_mix = comb_mix / (comb_mix.sum(dim=-2, keepdim=True) + hc_sinkhorn_eps)
    for _ in range(sinkhorn_repeat - 1):
        comb_mix = comb_mix / (comb_mix.sum(dim=-1, keepdim=True) + hc_sinkhorn_eps)
        comb_mix = comb_mix / (comb_mix.sum(dim=-2, keepdim=True) + hc_sinkhorn_eps)

    layer_input = (
        (pre_mix.unsqueeze(-1) * residual_flat.to(torch.float32))
        .sum(dim=1)
        .to(torch.bfloat16)
    )

    return (
        post_mix.reshape(*outer_shape, hc_mult, 1),
        comb_mix.reshape(*outer_shape, hc_mult, hc_mult),
        layer_input.reshape(*outer_shape, hidden_size),
    )


def select_mhc_prenorm_split_k(num_tokens: int, hc_hidden_size: int) -> int:
    """Return the measured default split-K for DeepSeek-V4 MHC PreNorm."""
    if hc_hidden_size == 16384:
        if num_tokens <= 64:
            return 64
        if num_tokens <= 128:
            return 16
        if num_tokens <= 256:
            return 8
        if num_tokens <= 1024:
            return 32
        if num_tokens <= 2048:
            return 16
        return 4
    if hc_hidden_size == 20480:
        if num_tokens <= 64:
            return 40
        if num_tokens <= 4096:
            return 20
        return 8

    return 16 if num_tokens <= 1024 else 8


def _get_mhc_pre_deepgemm_split_k(
    num_tokens: int,
    hc_hidden_size: int,
) -> int:
    split_k = select_mhc_prenorm_split_k(num_tokens, hc_hidden_size)
    if split_k <= 0:
        raise ValueError(f"MHC pre DeepGEMM split_k must be > 0, got {split_k}")
    if hc_hidden_size % split_k != 0:
        raise ValueError(
            "DeepGEMM MHC prenorm requires K divisible by split_k, "
            f"got K={hc_hidden_size}, split_k={split_k}"
        )
    return split_k


def _select_mhc_pre_big_fuse_prenorm_impl(
    num_tokens: int,
    hc_hidden_size: int,
) -> str:
    return "deepgemm"


def _mhc_prenorm_gemm_sqrsum_tilelang_decode_partials(
    residual_flat: torch.Tensor,
    fn: torch.Tensor,
    *,
    split_k: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    x_flat = residual_flat.view(residual_flat.shape[0], -1).bfloat16()
    num_tokens, hc_hidden_size = x_flat.shape
    mhc_mult3 = fn.shape[0]
    if split_k <= 0:
        raise ValueError(f"TileLang MHC prenorm split_k must be > 0, got {split_k}")
    if num_tokens > 64 or hc_hidden_size != 16384:
        raise NotImplementedError(
            "TileLang decode MHC prenorm partials only support "
            f"num_tokens <= 64 and K=16384, got num_tokens={num_tokens}, "
            f"K={hc_hidden_size}"
        )
    if hc_hidden_size % split_k != 0:
        raise ValueError(
            "TileLang MHC prenorm requires K divisible by split_k, "
            f"got K={hc_hidden_size}, split_k={split_k}"
        )
    split_size = hc_hidden_size // split_k
    if split_size % 128 != 0:
        raise ValueError(
            "TileLang decode MHC prenorm partials require split_size "
            f"divisible by 128, got split_size={split_size}"
        )

    d_part = torch.empty(
        split_k,
        num_tokens,
        mhc_mult3,
        dtype=torch.float32,
        device=residual_flat.device,
    )
    s_part = torch.empty(
        split_k,
        num_tokens,
        dtype=torch.float32,
        device=residual_flat.device,
    )

    from vllm_musa.deepseek_v4_jit.tilelang_kernels import (
        mhc_prenorm_splitk_x_tme_cast_kernel,
    )

    mhc_prenorm_splitk_x_tme_cast_kernel(
        mhc_mult3,
        hc_hidden_size,
        split_k=split_k,
        token_block=32,
        hidden_block=128,
        num_stages=2,
    )(
        x_flat,
        fn.float().contiguous(),
        d_part,
        s_part,
    )
    return d_part, s_part


def _resolve_mhc_pre_big_fuse_config(
    num_tokens: int,
    n_splits: int,
) -> tuple[int, int, str]:
    is_tiny_decode = num_tokens <= 32
    is_decode_like = num_tokens <= 64
    is_mid_prefill = 128 < num_tokens <= 512

    # Prefill selects 128 threads. Delayed mixes_only replay matched the
    # reference bit-for-bit with this setting. A 32-thread launch is unmeasured.
    threads = 128 if is_tiny_decode else 256 if is_decode_like else 128
    hidden_block = 512 if is_tiny_decode or is_mid_prefill else 1024
    pass_config = (
        "aggressive_index32"
        if (is_decode_like or is_mid_prefill) and n_splits != 1
        else "safe"
    )
    return threads, hidden_block, pass_config


def _mhc_prenorm_gemm_sqrsum_deepgemm(
    residual_flat: torch.Tensor,
    fn: torch.Tensor,
    *,
    split_k: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    try:
        from deep_gemm.interface import tf32_hc_prenorm_gemm
    except ImportError:
        try:
            from deep_gemm import tf32_hc_prenorm_gemm
        except ImportError:
            from mate.deep_gemm import tf32_hc_prenorm_gemm

    x_flat = residual_flat.view(residual_flat.shape[0], -1).bfloat16()
    num_tokens, hc_hidden_size = x_flat.shape
    mhc_mult3 = fn.shape[0]
    if split_k <= 0:
        raise ValueError(f"DeepGEMM MHC prenorm split_k must be > 0, got {split_k}")
    if hc_hidden_size % split_k != 0:
        raise ValueError(
            "DeepGEMM MHC prenorm requires K divisible by split_k, "
            f"got K={hc_hidden_size}, split_k={split_k}"
        )

    if split_k == 1:
        d_out = torch.empty(
            num_tokens,
            mhc_mult3,
            dtype=torch.float32,
            device=residual_flat.device,
        )
        s_out = torch.empty(
            num_tokens,
            dtype=torch.float32,
            device=residual_flat.device,
        )
        tf32_hc_prenorm_gemm(
            x_flat,
            fn.float().contiguous(),
            d_out,
            s_out,
            num_splits=1,
        )
        return d_out.unsqueeze(0), s_out.unsqueeze(0)

    d_part = torch.empty(
        split_k,
        num_tokens,
        mhc_mult3,
        dtype=torch.float32,
        device=residual_flat.device,
    )
    s_part = torch.empty(
        split_k,
        num_tokens,
        dtype=torch.float32,
        device=residual_flat.device,
    )
    tf32_hc_prenorm_gemm(
        x_flat,
        fn.float().contiguous(),
        d_part,
        s_part,
        num_splits=split_k,
    )
    return d_part, s_part


def _mhc_pre_deepgemm_big_fuse_provider(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    post_mix, comb_mix, layer_input, _, _ = _mhc_pre_deepgemm_big_fuse_run(
        residual,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
    )
    outer_shape = residual.shape[:-2]
    hc_mult, hidden_size = residual.shape[-2:]
    return (
        post_mix.view(*outer_shape, hc_mult, 1),
        comb_mix.view(*outer_shape, hc_mult, hc_mult),
        layer_input.view(*outer_shape, hidden_size),
    )


def _mhc_pre_deepgemm_big_fuse_run(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    *,
    mixes_only: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused mHC pre on token-flat outputs, plus the split-K prenorm partials."""
    assert residual.dtype == torch.bfloat16
    assert fn.dtype == torch.float32
    assert hc_scale.dtype == torch.float32
    assert hc_base.dtype == torch.float32

    _require_contiguous("residual", residual)
    _require_contiguous("fn", fn)
    _require_contiguous("hc_scale", hc_scale)
    _require_contiguous("hc_base", hc_base)

    hc_mult = residual.shape[-2]
    hidden_size = residual.shape[-1]
    if hc_mult != 4:
        raise NotImplementedError(
            f"MHC pre DeepGEMM big-fuse provider only supports hc_mult=4, got {hc_mult}"
        )

    hc_mult2 = hc_mult * hc_mult
    hc_mult3 = hc_mult * (2 + hc_mult)
    hc_hidden_size = hc_mult * hidden_size
    if hc_mult3 > 32:
        raise NotImplementedError(
            "MHC pre DeepGEMM big-fuse provider requires hc_mult3 <= 32, "
            f"got {hc_mult3}"
        )
    if fn.shape != (hc_mult3, hc_hidden_size):
        raise ValueError(
            "MHC pre DeepGEMM big-fuse provider fn mismatch: "
            f"fn={fn.shape}, expected={(hc_mult3, hc_hidden_size)}"
        )
    if hc_scale.shape != (3,) or hc_base.shape != (hc_mult3,):
        raise ValueError(
            "MHC pre DeepGEMM big-fuse provider scale/base mismatch: "
            f"hc_scale={hc_scale.shape}, hc_base={hc_base.shape}"
        )

    residual_flat = residual.view(-1, hc_mult, hidden_size)
    num_tokens = residual_flat.shape[0]
    use_decode_split = num_tokens <= 64
    assert not (use_decode_split and mixes_only), (
        "the split decode kernel requires a layer output"
    )
    split_k = _get_mhc_pre_deepgemm_split_k(num_tokens, hc_hidden_size)
    prenorm_impl = _select_mhc_pre_big_fuse_prenorm_impl(
        num_tokens,
        hc_hidden_size,
    )
    threads, hidden_block, pass_config = _resolve_mhc_pre_big_fuse_config(
        num_tokens,
        split_k,
    )
    if hidden_block <= 0 or hidden_size % hidden_block != 0:
        raise NotImplementedError(
            "MHC pre DeepGEMM big-fuse provider requires hidden_size divisible "
            f"by hidden_block, got hidden_size={hidden_size}, "
            f"hidden_block={hidden_block}"
        )

    post_mix = torch.empty(
        (num_tokens, hc_mult),
        dtype=torch.float32,
        device=residual.device,
    )
    comb_mix = torch.empty(
        (num_tokens, hc_mult2),
        dtype=torch.float32,
        device=residual.device,
    )
    # TileLang takes a tensor argument in both modes. Zero width needs no storage.
    layer_input = torch.empty(
        (num_tokens, 0 if mixes_only else hidden_size),
        dtype=torch.bfloat16,
        device=residual.device,
    )
    if prenorm_impl == "tilelang":
        gemm_out_mul, gemm_out_sqrsum = (
            _mhc_prenorm_gemm_sqrsum_tilelang_decode_partials(
                residual_flat,
                fn,
                split_k=split_k,
            )
        )
    else:
        gemm_out_mul, gemm_out_sqrsum = _mhc_prenorm_gemm_sqrsum_deepgemm(
            residual_flat,
            fn,
            split_k=split_k,
        )

    _require_contiguous("gemm_out_mul", gemm_out_mul)
    _require_contiguous("gemm_out_sqrsum", gemm_out_sqrsum)

    from vllm_musa.deepseek_v4_jit.tilelang_kernels import (
        mhc_pre_big_fuse_decode_split_kernel,
        mhc_pre_big_fuse_kernel,
    )

    kernel_factory = (
        mhc_pre_big_fuse_decode_split_kernel
        if use_decode_split
        else mhc_pre_big_fuse_kernel
    )
    kernel_factory(
        hidden_size,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        n_splits=gemm_out_mul.shape[0],
        hc_mult=hc_mult,
        threads=threads,
        hidden_block=hidden_block,
        pass_config=pass_config,
        **({"mixes_only": True} if mixes_only else {}),
    )(
        gemm_out_mul,
        gemm_out_sqrsum,
        hc_scale,
        hc_base,
        residual_flat,
        post_mix,
        comb_mix,
        layer_input,
    )

    return post_mix, comb_mix, layer_input, gemm_out_mul, gemm_out_sqrsum


def _mhc_pre_decode_norm_fuse_split_k(num_tokens: int, hc_hidden_size: int) -> int:
    # The generic table drops to split-K 8 above 128 tokens, which is slower for
    # the fused reduction than 16.
    if (
        hc_hidden_size == 16384
        and 64 < num_tokens <= MHC_PRE_DECODE_NORM_FUSE_MAX_TOKENS
    ):
        return 16
    return _get_mhc_pre_deepgemm_split_k(num_tokens, hc_hidden_size)


def _mhc_pre_decode_norm_fuse_supported(
    residual_flat: torch.Tensor,
    norm_weight: torch.Tensor | None,
) -> bool:
    num_tokens, hc_mult, hidden_size = residual_flat.shape
    return (
        norm_weight is not None
        and residual_flat.device.type == "musa"
        and residual_flat.dtype == torch.bfloat16
        and residual_flat.is_contiguous()
        and mhc_decode_norm_fuse_supports_tokens(num_tokens)
        and hc_mult == 4
        and hidden_size == 4096
        and norm_weight.shape == (hidden_size,)
        and norm_weight.dtype == torch.bfloat16
        and norm_weight.device == residual_flat.device
        and norm_weight.is_contiguous()
    )


def _mhc_pre_decode_norm_fuse(
    gemm_out_mul: torch.Tensor,
    gemm_out_sqrsum: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    residual_flat: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    num_tokens, hc_mult, hidden_size = residual_flat.shape
    post_mix = torch.empty(
        (num_tokens, hc_mult),
        dtype=torch.float32,
        device=residual_flat.device,
    )
    comb_mix = torch.empty(
        (num_tokens, hc_mult * hc_mult),
        dtype=torch.float32,
        device=residual_flat.device,
    )
    layer_input = torch.empty(
        (num_tokens, hidden_size),
        dtype=torch.bfloat16,
        device=residual_flat.device,
    )

    from vllm_musa.deepseek_v4_jit.tilelang_kernels import (
        mhc_pre_decode_norm_fuse_kernel,
    )

    mhc_pre_decode_norm_fuse_kernel(
        hidden_size,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        n_splits=gemm_out_mul.shape[0],
        hc_mult=hc_mult,
    )(
        gemm_out_mul,
        gemm_out_sqrsum,
        hc_scale,
        hc_base,
        residual_flat,
        norm_weight,
        post_mix,
        comb_mix,
        layer_input,
        float(norm_eps),
    )
    return post_mix, comb_mix, layer_input


def _mhc_pre_deepgemm_norm_fuse_provider(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    norm_weight: torch.Tensor,
    norm_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    hc_mult = residual.shape[-2]
    hidden_size = residual.shape[-1]
    hc_mult3 = hc_mult * (2 + hc_mult)
    supported = (
        residual.dtype == torch.bfloat16
        and residual.is_contiguous()
        and fn.dtype == torch.float32
        and fn.is_contiguous()
        and fn.shape == (hc_mult3, hc_mult * hidden_size)
        and hc_scale.dtype == torch.float32
        and hc_scale.is_contiguous()
        and hc_scale.shape == (3,)
        and hc_base.dtype == torch.float32
        and hc_base.is_contiguous()
        and hc_base.shape == (hc_mult3,)
    )
    if not supported:
        return None
    outer_shape = residual.shape[:-2]
    residual_flat = residual.view(-1, hc_mult, hidden_size)
    if not _mhc_pre_decode_norm_fuse_supported(residual_flat, norm_weight):
        return None

    split_k = _mhc_pre_decode_norm_fuse_split_k(
        residual_flat.shape[0],
        hc_mult * hidden_size,
    )
    gemm_out_mul, gemm_out_sqrsum = _mhc_prenorm_gemm_sqrsum_deepgemm(
        residual_flat,
        fn,
        split_k=split_k,
    )
    post_mix, comb_mix, layer_input = _mhc_pre_decode_norm_fuse(
        gemm_out_mul,
        gemm_out_sqrsum,
        hc_scale,
        hc_base,
        residual_flat,
        norm_weight,
        norm_eps,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
    )
    return (
        post_mix.view(*outer_shape, hc_mult, 1),
        comb_mix.view(*outer_shape, hc_mult, hc_mult),
        layer_input.view(*outer_shape, hidden_size),
    )


def _mhc_pre_native_provider(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    assert residual.dtype == torch.bfloat16
    assert fn.dtype == torch.float32
    assert hc_scale.dtype == torch.float32
    assert hc_base.dtype == torch.float32

    _require_contiguous("residual", residual)
    _require_contiguous("fn", fn)
    _require_contiguous("hc_scale", hc_scale)
    _require_contiguous("hc_base", hc_base)

    hc_mult = residual.shape[-2]
    hidden_size = residual.shape[-1]
    if hc_mult != 4:
        raise NotImplementedError(
            f"MHC pre native provider only supports hc_mult=4, got {hc_mult}"
        )
    hc_mult3 = hc_mult * (2 + hc_mult)
    hc_hidden_size = hc_mult * hidden_size
    if fn.shape != (hc_mult3, hc_hidden_size):
        raise ValueError(
            "MHC pre native provider fn mismatch: "
            f"fn={fn.shape}, expected={(hc_mult3, hc_hidden_size)}"
        )
    if hc_scale.shape != (3,) or hc_base.shape != (hc_mult3,):
        raise ValueError(
            "MHC pre native provider scale/base mismatch: "
            f"hc_scale={hc_scale.shape}, hc_base={hc_base.shape}"
        )

    outer_shape = residual.shape[:-2]
    residual_flat = residual.view(-1, hc_mult, hidden_size)
    num_tokens = residual_flat.shape[0]
    post_mix = torch.empty(
        (num_tokens, hc_mult), dtype=torch.float32, device=residual.device
    )
    comb_mix = torch.empty(
        (num_tokens, hc_mult, hc_mult),
        dtype=torch.float32,
        device=residual.device,
    )
    layer_input = torch.empty(
        (num_tokens, hidden_size), dtype=torch.bfloat16, device=residual.device
    )

    from vllm_musa import _custom_ops as _musa_custom_ops

    _musa_custom_ops.deepseek_v4_mhc_pre(
        residual_flat,
        fn,
        hc_scale,
        hc_base,
        post_mix,
        comb_mix,
        layer_input,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
    )
    return (
        post_mix.view(*outer_shape, hc_mult, 1),
        comb_mix.view(*outer_shape, hc_mult, hc_mult),
        layer_input.view(*outer_shape, hidden_size),
    )


def _mhc_pre_tilelang_provider(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    assert residual.dtype == torch.bfloat16
    assert fn.dtype == torch.float32
    assert hc_scale.dtype == torch.float32
    assert hc_base.dtype == torch.float32

    _require_contiguous("residual", residual)
    _require_contiguous("fn", fn)
    _require_contiguous("hc_scale", hc_scale)
    _require_contiguous("hc_base", hc_base)

    hc_mult = residual.shape[-2]
    hidden_size = residual.shape[-1]
    if hc_mult != 4:
        raise NotImplementedError(
            f"MHC pre TileLang provider only supports hc_mult=4, got {hc_mult}"
        )

    hc_mult3 = hc_mult * (2 + hc_mult)
    hc_hidden_size = hc_mult * hidden_size
    if fn.shape != (hc_mult3, hc_hidden_size):
        raise ValueError(
            "MHC pre TileLang provider fn mismatch: "
            f"fn={fn.shape}, expected={(hc_mult3, hc_hidden_size)}"
        )
    if hidden_size % 256 != 0:
        raise NotImplementedError(
            "MHC pre TileLang provider requires hidden_size divisible by 256, "
            f"got {hidden_size}"
        )

    from vllm_musa.deepseek_v4_jit.tilelang_kernels import (
        mhc_pre_split_sinkhorn_kernel,
    )

    outer_shape = residual.shape[:-2]
    residual_flat = residual.view(-1, hc_mult, hidden_size)
    num_tokens = residual_flat.shape[0]
    x_float = residual_flat.view(num_tokens, hc_hidden_size).to(torch.float32)
    mixes = x_float @ fn.t()
    rms = torch.rsqrt(x_float.square().sum(dim=-1) / float(hc_hidden_size) + rms_eps)
    mixes = (mixes * rms.unsqueeze(-1)).contiguous()

    post_mix = torch.empty(
        (num_tokens, hc_mult), dtype=torch.float32, device=residual.device
    )
    pre_mix = torch.empty(
        (num_tokens, hc_mult), dtype=torch.float32, device=residual.device
    )
    comb_mix = torch.empty(
        (num_tokens, hc_mult * hc_mult),
        dtype=torch.float32,
        device=residual.device,
    )

    mhc_pre_split_sinkhorn_kernel(hc_mult, sinkhorn_repeat)(
        mixes,
        hc_scale,
        hc_base,
        pre_mix,
        post_mix,
        comb_mix,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
    )
    layer_input = (
        (pre_mix.unsqueeze(-1) * residual_flat.to(torch.float32))
        .sum(dim=1)
        .to(torch.bfloat16)
    )

    return (
        post_mix.view(*outer_shape, hc_mult, 1),
        comb_mix.view(*outer_shape, hc_mult, hc_mult),
        layer_input.view(*outer_shape, hidden_size),
    )


def mhc_post_musa(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
) -> torch.Tensor:
    try:
        return _mhc_post_tilelang_provider(x, residual, post_layer_mix, comb_res_mix)
    except (ImportError, OSError, NotImplementedError, RuntimeError):
        return mhc_post_torch_fallback(x, residual, post_layer_mix, comb_res_mix)


def mhc_post_musa_fallback(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
) -> torch.Tensor:
    return mhc_post_musa(x, residual, post_layer_mix, comb_res_mix)


def mhc_post_torch_fallback(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
) -> torch.Tensor:
    outer_shape = residual.shape[:-2]
    hc = residual.shape[-2]
    hidden = residual.shape[-1]
    residual_flat = residual.reshape(-1, hc, hidden).to(torch.float32)
    x_flat = x.reshape(-1, hidden).to(torch.float32)
    post_flat = post_layer_mix.reshape(-1, hc, 1).to(torch.float32)
    comb_flat = comb_res_mix.reshape(-1, hc, hc).to(torch.float32)

    out = torch.einsum("tij,tih->tjh", comb_flat, residual_flat)
    out = out + post_flat * x_flat.unsqueeze(1)
    return out.to(residual.dtype).reshape(*outer_shape, hc, hidden)


def _require_contiguous(name: str, tensor: torch.Tensor) -> None:
    if not tensor.is_contiguous():
        raise NotImplementedError(f"MHC TileLang provider requires contiguous {name}")


def _mhc_post_tilelang_provider(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
) -> torch.Tensor:
    assert x.dtype == torch.bfloat16
    assert residual.dtype == torch.bfloat16
    assert post_layer_mix.dtype == torch.float32
    assert comb_res_mix.dtype == torch.float32

    _require_contiguous("x", x)
    _require_contiguous("residual", residual)
    _require_contiguous("post_layer_mix", post_layer_mix)
    _require_contiguous("comb_res_mix", comb_res_mix)

    outer_shape = residual.shape[:-2]
    hc = residual.shape[-2]
    hidden = residual.shape[-1]
    if hc != 4:
        raise NotImplementedError(
            f"MHC post TileLang provider only supports hc_mult=4, got {hc}"
        )

    x_flat = x.view(-1, hidden)
    residual_flat = residual.view(-1, hc, hidden)
    post_flat = post_layer_mix.view(-1, hc, 1).squeeze(-1)
    comb_flat = comb_res_mix.view(-1, hc, hc)
    if x_flat.shape[0] != residual_flat.shape[0]:
        raise ValueError(
            "MHC post TileLang provider token mismatch: "
            f"x={x_flat.shape}, residual={residual_flat.shape}"
        )

    from vllm_musa.deepseek_v4_jit.tilelang_kernels import mhc_post_kernel

    out = torch.empty_like(residual_flat)
    mhc_post_kernel(hidden)(x_flat, residual_flat, post_flat, comb_flat, out)
    return out.view(*outer_shape, hc, hidden)


def warmup_mate_mega_mhc_for_model(
    model: torch.nn.Module,
    *,
    max_tokens: int,
    cudagraph_capture_sizes: list[int] | None = None,
) -> None:
    """Pre-compile MATE ``mega_mhc`` Triton / muDNN buckets for DSV4.1 layers."""
    mega_mhc_fn = _resolve_mate_mega_mhc()
    if mega_mhc_fn is None or max_tokens <= 0:
        return

    sample_layer = next(
        (
            module
            for module in model.modules()
            if isinstance(getattr(module, "hc_attn_fn", None), torch.Tensor)
            and getattr(module, "hc_mult", None) == 4
            and getattr(module, "attn_norm", None) is not None
        ),
        None,
    )
    if sample_layer is None:
        return

    fn = sample_layer.hc_attn_fn
    if fn.device.type != "musa":
        return
    hc_mult = 4
    hidden_size = int(getattr(sample_layer, "hidden_size", fn.shape[-1] // hc_mult))
    if hidden_size not in (3072, 4096, 5120):
        return

    if getattr(sample_layer, "use_sequence_parallel", False):
        tp_size = sample_layer.ffn.tp_size
        max_tokens = (max_tokens + tp_size - 1) // tp_size
        if cudagraph_capture_sizes:
            cudagraph_capture_sizes = [
                (size + tp_size - 1) // tp_size for size in cudagraph_capture_sizes
            ]

    candidates = {
        16,
        32,
        64,
        128,
        256,
        min(max_tokens, 257),
        min(max_tokens, 512),
        min(max_tokens, 4096),
    }
    if cudagraph_capture_sizes:
        candidates.update(int(s) for s in cudagraph_capture_sizes if int(s) > 0)
    buckets = sorted(
        t for t in candidates if t <= max_tokens and mhc_mega_mhc_supports_tokens(t)
    )
    if not buckets:
        return

    device = fn.device
    max_bucket = buckets[-1]
    x_buf = torch.zeros((max_bucket, hidden_size), dtype=torch.bfloat16, device=device)
    res_buf = torch.zeros(
        (max_bucket, hc_mult, hidden_size), dtype=torch.bfloat16, device=device
    )
    prev_buf = torch.full(
        (max_bucket, hc_mult, 1), 0.25, dtype=torch.float32, device=device
    )
    post_buf = torch.ones((max_bucket, hc_mult, 1), dtype=torch.float32, device=device)
    comb_buf = torch.full(
        (max_bucket, hc_mult, hc_mult), 0.25, dtype=torch.float32, device=device
    )
    out_res = torch.empty_like(res_buf)
    out_prev = torch.empty_like(prev_buf)
    out_post = torch.empty_like(post_buf)
    out_comb = torch.empty_like(comb_buf)
    out_y = torch.empty_like(x_buf)

    norm_weight = sample_layer.attn_norm.weight
    rms_eps = float(getattr(sample_layer, "rms_norm_eps", 1e-6))
    hc_eps = float(getattr(sample_layer, "hc_eps", 1e-6))
    hc_post_alpha = float(getattr(sample_layer, "hc_post_alpha", 2.0))
    sinkhorn_iters = int(getattr(sample_layer, "hc_sinkhorn_iters", 20))

    try:
        for tokens in buckets:
            mega_mhc_fn(
                x=x_buf[:tokens],
                residual=res_buf[:tokens],
                shifted_prev_mix=prev_buf[:tokens],
                post_mix=post_buf[:tokens],
                comb_res_mix=comb_buf[:tokens],
                fn=fn,
                mix_scales=sample_layer.hc_attn_scale,
                mix_bases=sample_layer.hc_attn_base,
                hc_mult=hc_mult,
                hc_norm_eps=rms_eps,
                hc_pre_eps=hc_eps,
                hc_post_scale=hc_post_alpha,
                sinkhorn_eps=hc_eps,
                num_sinkhorn_iters=sinkhorn_iters,
                rmsnorm_weight=norm_weight,
                rmsnorm_eps=rms_eps,
                rmsnorm_scale=1.0,
                new_residual=out_res[:tokens],
                new_prev_mix=out_prev[:tokens],
                new_post_mix=out_post[:tokens],
                new_comb_res_mix=out_comb[:tokens],
                y_bf16=out_y[:tokens],
            )
        logger.info_once(
            "Warmed up MATE mega_mhc kernels for H=%d across token buckets %s.",
            hidden_size,
            tuple(buckets),
        )
    except (ImportError, OSError, NotImplementedError, RuntimeError, ValueError) as exc:
        logger.warning_once("Skipping MATE mega_mhc warmup: %s", exc)
