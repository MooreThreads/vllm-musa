# SPDX-License-Identifier: Apache-2.0
"""MUSA OOT pluggable layer: use MATE GDN for Qwen3.5."""

from __future__ import annotations

import bisect
import os
from collections.abc import Callable
from typing import Any

import torch
import torch.nn.functional as F
import vllm.envs as envs
from mate.gdn_decode import gated_delta_rule_decode
from mate.gdn_prefill import chunk_gated_delta_rule
from vllm.config import (
    CUDAGraphMode,
    get_current_vllm_config,  # noqa: F401
)
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
    QwenGatedDeltaNetAttention,
)
from vllm.utils.torch_utils import (
    _encode_layer_name,
    direct_register_custom_op,
)

from vllm_musa.optimization_contract import (
    OptimizationFeature,
    resolve_optimization_contract,
)

logger = init_logger(__name__)

_GDN_DUAL_STREAM_TOKEN_THRESHOLD = 1024
_GDN_INPUT_PROJECTION_STREAMS: dict[int, Any] = {}
_MUSA_FUSED_PREFILL_CONV_WARMED: set[tuple[int, int, bool]] = set()


def _mate_state_pool_zero_copy(state: torch.Tensor) -> bool:
    """Whether mate can read and update this VK state pool in place.

    Mirrors ``mate.gdn_decode._can_use_state_without_copy``: dense per-block
    layout with a 16-byte aligned page stride and base address. Padded page
    strides (packed conv/SSM cache) qualify; exotic layouts must be copied.
    """
    if state.dim() != 4 or state.dtype not in (torch.float32, torch.bfloat16):
        return False
    if state.is_contiguous():
        return True
    _, heads, dim_v, dim_k = state.shape
    return (
        state.stride()[1:] == (dim_v * dim_k, dim_k, 1)
        and state.stride(0) >= heads * dim_v * dim_k
        and state.stride(0) * state.element_size() % 16 == 0
        and state.data_ptr() % 16 == 0
    )


def _log_once(method_name: str, message: str, *args) -> None:
    log_method = getattr(logger, f"{method_name}_once", None)
    if log_method is None:
        log_method = getattr(logger, method_name)
    log_method(message, *args)


def _is_current_stream_capturing() -> bool:
    try:
        return bool(torch.cuda.is_current_stream_capturing())
    except (AttributeError, RuntimeError):
        return False


def _get_gdn_input_projection_stream(*, create: bool) -> Any | None:
    device_index = int(torch.musa.current_device())
    stream = _GDN_INPUT_PROJECTION_STREAMS.get(device_index)
    if stream is None and create:
        stream = torch.musa.Stream()
        _GDN_INPUT_PROJECTION_STREAMS[device_index] = stream
    return stream


def _allocate_gdn_output(
    shape: tuple[int, ...],
    *,
    dtype: torch.dtype,
    device: torch.device,
    capture_sizes: tuple[int, ...],
) -> torch.Tensor:
    """Allocate GDN output while zeroing only possible graph padding."""
    forward_context = get_forward_context()
    batch_descriptor = forward_context.batch_descriptor
    if (
        forward_context.attn_metadata is None
        or forward_context.cudagraph_runtime_mode == CUDAGraphMode.NONE
        or batch_descriptor is None
    ):
        return torch.zeros(shape, dtype=dtype, device=device)

    current_bucket = batch_descriptor.num_tokens
    bucket_index = (
        bisect.bisect_left(capture_sizes, current_bucket) if capture_sizes else -1
    )
    if (
        bucket_index < 0
        or bucket_index >= len(capture_sizes)
        or capture_sizes[bucket_index] != current_bucket
        or shape[0] != current_bucket
    ):
        return torch.zeros(shape, dtype=dtype, device=device)

    previous_bucket = capture_sizes[bucket_index - 1] if bucket_index > 0 else 0
    output = torch.empty(shape, dtype=dtype, device=device)
    if current_bucket - previous_bucket > 1:
        output[previous_bucket:current_bucket].zero_()
    return output


@QwenGatedDeltaNetAttention.register_oot
class MusaQwenGatedDeltaNetAttention(QwenGatedDeltaNetAttention):
    """MUSA replacement for Qwen3.5 GDN attention.

    Keeps upstream construction and the qwen_gdn_attention_core call chain, but
    routes the core recurrent path through MATE kernels when available.
    """

    def get_cache_checkpoint_alignment(self) -> None:
        """MATE writes only the final state, so split at cache boundaries."""
        return None

    def __init__(
        self,
        config,
        vllm_config,
        prefix: str = "",
        gqa_interleaved_layout: bool = False,
        reduce_results: bool = True,
        overlap_ba_proj: bool = False,
        fused_gdn_gated_rms_norm: (
            Callable[..., torch.Tensor | QuantizedActivation] | None
        ) = None,
        norm_eps: float | None = None,
        a_log_dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__(
            config,
            vllm_config,
            prefix,
            gqa_interleaved_layout,
            reduce_results=reduce_results,
            overlap_ba_proj=overlap_ba_proj,
            fused_gdn_gated_rms_norm=fused_gdn_gated_rms_norm,
            norm_eps=norm_eps,
            a_log_dtype=a_log_dtype,
        )
        # These v0.28 fast paths can hang with the v0.30 GDN metadata and
        # torch 2.11/MUSA 5.2. Keep them available for targeted validation,
        # while using the verified functional paths by default.
        self._musa_enable_tilelang_causal_conv = (
            os.environ.get("VLLM_MUSA_ENABLE_TILELANG_CAUSAL_CONV") == "1"
        )
        self.enable_packed_recurrent_decode = (
            self.enable_packed_recurrent_decode
            and os.environ.get("VLLM_MUSA_ENABLE_PACKED_RECURRENT_DECODE") == "1"
        )
        self._musa_optimization_contract = resolve_optimization_contract(vllm_config)
        compilation_config = vllm_config.compilation_config
        self._gdn_cudagraph_capture_sizes = tuple(
            compilation_config.cudagraph_capture_sizes or ()
        )
        self._lora_enabled = vllm_config.lora_config is not None
        self._packed_qkvzba_weight: torch.Tensor | None = None

    def process_weights_after_loading(self) -> None:
        existing = self._packed_qkvzba_weight
        if os.environ.get("MUSA_GDN_PACKED_PROJ", "1") == "0":
            self._packed_qkvzba_weight = None
            _log_once(
                "debug",
                "GDN packed input projection disabled via MUSA_GDN_PACKED_PROJ=0.",
            )
            return
        if (
            self.gqa_interleaved_layout
            or getattr(self, "disable_tp_for_ba_proj", False)
            or getattr(self, "_lora_enabled", False)
            or envs.VLLM_BATCH_INVARIANT
        ):
            self._packed_qkvzba_weight = None
            _log_once(
                "debug",
                "Skipping GDN packed input projection "
                "(interleaved=%s, disable_tp_ba=%s, lora=%s, batch_invariant=%s).",
                self.gqa_interleaved_layout,
                getattr(self, "disable_tp_for_ba_proj", False),
                getattr(self, "_lora_enabled", False),
                envs.VLLM_BATCH_INVARIANT,
            )
            return

        from vllm.model_executor.layers.linear import (
            MergedColumnParallelLinear,
            UnquantizedLinearMethod,
        )

        qkvz_proj = getattr(self, "in_proj_qkvz", None)
        ba_proj = getattr(self, "in_proj_ba", None)
        if (
            type(qkvz_proj) is not MergedColumnParallelLinear
            or type(ba_proj) is not MergedColumnParallelLinear
            or type(qkvz_proj.quant_method) is not UnquantizedLinearMethod
            or type(ba_proj.quant_method) is not UnquantizedLinearMethod
            or getattr(qkvz_proj, "bias", None) is not None
            or getattr(ba_proj, "bias", None) is not None
        ):
            self._packed_qkvzba_weight = None
            return

        qkvz_w = getattr(qkvz_proj, "weight", None)
        ba_w = getattr(ba_proj, "weight", None)
        expected_qkvz = (self.key_dim * 2 + self.value_dim * 2) // self.tp_size
        expected_ba = (self.num_v_heads * 2) // self.tp_size
        if (
            not isinstance(qkvz_w, torch.Tensor)
            or not isinstance(ba_w, torch.Tensor)
            or qkvz_w.ndim != 2
            or ba_w.ndim != 2
            or qkvz_w.dtype not in (torch.bfloat16, torch.float16)
            or ba_w.dtype != qkvz_w.dtype
            or qkvz_w.device != ba_w.device
            or qkvz_w.device.type != "musa"
            or qkvz_w.shape != (expected_qkvz, self.hidden_size)
            or ba_w.shape != (expected_ba, self.hidden_size)
            or (expected_ba * ba_w.element_size()) % 16 != 0
        ):
            self._packed_qkvzba_weight = None
            return

        packed_shape = (expected_qkvz + expected_ba, self.hidden_size)
        if (
            isinstance(existing, torch.Tensor)
            and existing.shape == packed_shape
            and existing.dtype == qkvz_w.dtype
            and existing.device == qkvz_w.device
            and existing.is_contiguous()
        ):
            # MUSA: update existing storage in place so online weight reload
            # preserves the tensor address bound in captured CUDA graphs.
            qkvz_slice = existing[:expected_qkvz]
            ba_slice = existing[expected_qkvz:]
            if (
                qkvz_w.data.data_ptr() != qkvz_slice.data_ptr()
                or qkvz_w.data.stride() != qkvz_slice.stride()
            ):
                qkvz_slice.copy_(qkvz_w.data)
                qkvz_w.data = qkvz_slice
            if (
                ba_w.data.data_ptr() != ba_slice.data_ptr()
                or ba_w.data.stride() != ba_slice.stride()
            ):
                ba_slice.copy_(ba_w.data)
                ba_w.data = ba_slice
            return

        packed = torch.cat((qkvz_w.data, ba_w.data), dim=0).contiguous()
        qkvz_w.data = packed[:expected_qkvz]
        ba_w.data = packed[expected_qkvz:]
        self._packed_qkvzba_weight = packed
        _log_once("info", "Using packed single-GEMM Qwen GDN input projection.")

    def _get_fp8_dual_stream_params(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, bool] | None:
        if (
            os.environ.get("MUSA_GDN_OPAQUE_DUAL_STREAM", "1") == "0"
            or getattr(self, "_lora_enabled", False)
            or envs.VLLM_BATCH_INVARIANT
        ):
            return None

        from vllm.model_executor.layers.linear import (
            MergedColumnParallelLinear,
            UnquantizedLinearMethod,
        )

        from vllm_musa.model_executor.kernels.linear.scaled_mm.deep_gemm import (
            MUSADeepGemmFp8BlockScaledMMKernel,
        )

        qkvz_proj = getattr(self, "in_proj_qkvz", None)
        ba_proj = getattr(self, "in_proj_ba", None)
        if (
            type(qkvz_proj) is not MergedColumnParallelLinear
            or type(ba_proj) is not MergedColumnParallelLinear
            or getattr(qkvz_proj, "bias", None) is not None
            or getattr(ba_proj, "bias", None) is not None
            or type(getattr(ba_proj, "quant_method", None))
            is not UnquantizedLinearMethod
        ):
            return None

        fp8_kernel = getattr(
            getattr(qkvz_proj, "quant_method", None), "fp8_linear", None
        )
        if not isinstance(fp8_kernel, MUSADeepGemmFp8BlockScaledMMKernel):
            return None

        params = fp8_kernel._get_layer_params(qkvz_proj)
        qkvz_w = params.weight
        qkvz_ws = (
            params.weight_scale_inv
            if params.weight_scale_inv is not None
            else params.weight_scale
        )
        ba_w = getattr(ba_proj, "weight", None)
        if (
            not isinstance(qkvz_w, torch.Tensor)
            or not isinstance(qkvz_ws, torch.Tensor)
            or not isinstance(ba_w, torch.Tensor)
            or ba_w.ndim != 2
        ):
            return None
        return (
            qkvz_w,
            qkvz_ws,
            ba_w,
            int(fp8_kernel.weight_group_shape.col),
            bool(fp8_kernel.use_deep_gemm_e8m0),
        )

    def _forward_input_projections(
        self,
        hidden_states: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if hidden_states.size(0) < _GDN_DUAL_STREAM_TOKEN_THRESHOLD:
            is_capturing = _is_current_stream_capturing()
            # Decode graph warmup creates the shared stream before capture. If
            # capture starts without warmup, keep the serial path instead of
            # constructing a stream inside the capture region.
            alt_stream = _get_gdn_input_projection_stream(create=not is_capturing)
            if alt_stream is not None and is_capturing:
                current_stream = torch.musa.current_stream(device=hidden_states.device)
                alt_stream.wait_stream(current_stream)
                mixed_qkvz, _ = self.in_proj_qkvz(hidden_states)
                with torch.musa.stream(alt_stream):
                    ba, _ = self.in_proj_ba(hidden_states)
                current_stream.wait_stream(alt_stream)
                return mixed_qkvz, ba

        mixed_qkvz, _ = self.in_proj_qkvz(hidden_states)
        ba, _ = self.in_proj_ba(hidden_states)
        return mixed_qkvz, ba

    def _forward_core(
        self,
        mixed_qkv: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        core_attn_out: torch.Tensor,
    ) -> None:
        attn_metadata = self._get_gdn_attention_metadata(mixed_qkv)
        if attn_metadata is None:
            return

        if attn_metadata.num_prefills <= 0:
            if self._try_mate_decode(mixed_qkv, b, a, core_attn_out, attn_metadata):
                return
            return super()._forward_core(mixed_qkv, b, a, core_attn_out)

        return self._forward_core_mate_prefill(
            mixed_qkv,
            b,
            a,
            core_attn_out,
            attn_metadata,
        )

    def forward_cuda(
        self,
        hidden_states: torch.Tensor,
        qkvz_input: QuantizedActivation | None = None,
    ) -> torch.Tensor:
        # MUSA: Qwen3.5 GDN forward with a single fused z/b/a split kernel
        # (contiguous z/b/a in one launch) replacing the strided-z output-proj
        # copy + b/a contiguous copies. mixed_qkv stays a strided view (conv/MATE
        # accept it) so the large qkv block is never materialized. Qwen3-Next's
        # interleaved layout and the replicated-ba TP path keep the upstream flow.
        if (
            self.gqa_interleaved_layout
            or qkvz_input is not None
            or self._fused_gdn_gated_rms_norm is not None
        ):
            return super().forward_cuda(hidden_states, qkvz_input=qkvz_input)

        num_tokens = hidden_states.size(0)
        qkv_size = (self.key_dim * 2 + self.value_dim) // self.tp_size
        packed_weight = getattr(self, "_packed_qkvzba_weight", None)

        if (
            packed_weight is not None
            and packed_weight.device == hidden_states.device
            and not envs.VLLM_BATCH_INVARIANT
        ):
            from vllm_musa.jit_kernel.tilelang.gdn_fused_proj import fused_zba_packed

            mixed_qkvzba = F.linear(hidden_states, packed_weight)
            mixed_qkv = mixed_qkvzba[:, :qkv_size]
            z, b, a = fused_zba_packed(
                mixed_qkvzba,
                self.num_k_heads // self.tp_size,
                self.num_v_heads // self.tp_size,
                self.head_k_dim,
                self.head_v_dim,
            )
        else:
            fp8_dual_params = self._get_fp8_dual_stream_params()
            if (
                fp8_dual_params is not None
                and fp8_dual_params[0].device == hidden_states.device
            ):
                qkvz_w, qkvz_ws, ba_w, group_size, use_e8m0 = fp8_dual_params
                mixed_qkvz, ba = torch.ops.vllm.musa_gdn_fp8_qkvz_bf16_ba_proj(
                    hidden_states,
                    qkvz_w,
                    qkvz_ws,
                    ba_w,
                    group_size,
                    use_e8m0,
                )
            else:
                mixed_qkvz, ba = self._forward_input_projections(hidden_states)

            mixed_qkv = mixed_qkvz[:, :qkv_size]

            if getattr(self, "disable_tp_for_ba_proj", False) and self.tp_size > 1:
                z = mixed_qkvz[:, qkv_size:].reshape(num_tokens, -1, self.head_v_dim)
                b, a = self.split_ba(ba)
                b = b.contiguous()
                a = a.contiguous()
            else:
                from vllm_musa.jit_kernel.tilelang.gdn_fused_proj import fused_zba

                z, b, a = fused_zba(
                    mixed_qkvz,
                    ba,
                    self.num_k_heads // self.tp_size,
                    self.num_v_heads // self.tp_size,
                    self.head_k_dim,
                    self.head_v_dim,
                )

        core_attn_out = _allocate_gdn_output(
            (num_tokens, self.num_v_heads // self.tp_size, self.head_v_dim),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
            capture_sizes=self._gdn_cudagraph_capture_sizes,
        )

        torch.ops.vllm.qwen_gdn_attention_core(
            mixed_qkv,
            b,
            a,
            core_attn_out,
            layer_name=_encode_layer_name(self.prefix),
        )

        return self._output_projection(core_attn_out, z)

    def _get_gdn_attention_metadata(self, mixed_qkv: torch.Tensor):
        from vllm.forward_context import get_forward_context
        from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

        forward_context = get_forward_context()
        attn_metadata_raw = forward_context.attn_metadata

        if attn_metadata_raw is None:
            self._warmup_musa_fused_prefill_conv(mixed_qkv)
            self._warmup_prefill_kernels(mixed_qkv, 0)
            return None

        assert isinstance(attn_metadata_raw, dict)
        attn_metadata = attn_metadata_raw[self.prefix]
        assert isinstance(attn_metadata, GDNAttentionMetadata)
        return attn_metadata

    def _warmup_musa_fused_prefill_conv(self, mixed_qkv: torch.Tensor) -> None:
        """Compile the fused prefill conv before KV-cache memory is reserved."""
        try:
            from vllm_musa.jit_kernel.tilelang.causal_conv1d import (
                musa_tilelang_causal_conv1d_fn_l2norm,
            )
        except Exception:
            return

        if self.head_k_dim != 128:
            return

        weight = self.conv1d.weight.view(
            self.conv1d.weight.size(0),
            self.conv1d.weight.size(2),
        )
        dim = int(weight.shape[0])
        qk_dim = 2 * (self.key_dim // self.tp_size)
        silu = self.activation in ("silu", "swish")
        key = (dim, qk_dim, silu)
        if key in _MUSA_FUSED_PREFILL_CONV_WARMED:
            return
        _MUSA_FUSED_PREFILL_CONV_WARMED.add(key)

        device = weight.device
        x = torch.zeros((1, dim), dtype=weight.dtype, device=device)
        conv_state = torch.zeros((1, dim, 3), dtype=weight.dtype, device=device)
        cache_indices = torch.zeros((1,), dtype=torch.int32, device=device)
        query_start_loc = torch.tensor([0, 1], dtype=torch.int32, device=device)
        has_initial = torch.ones((1,), dtype=torch.bool, device=device)
        try:
            # Compile both runtime variants used by real prefill metadata.
            for init in (None, has_initial):
                result = musa_tilelang_causal_conv1d_fn_l2norm(
                    x.transpose(0, 1),
                    weight,
                    self.conv1d.bias,
                    conv_state,
                    query_start_loc,
                    cache_indices,
                    has_initial_state=init,
                    activation=self.activation,
                    qk_l2norm_dim=qk_dim,
                    qk_l2norm_head_dim=self.head_k_dim,
                )
                if result is None:
                    return
            _log_once(
                "info",
                "MUSA fused GDN prefill conv warmup active: dim=%d qk=%d",
                dim,
                qk_dim,
            )
        except Exception as exc:
            _log_once(
                "warning",
                "MUSA fused GDN prefill conv warmup failed; falling back: %s",
                exc,
            )

    def _gdn_A_log_f32(self):
        # MUSA: cache the fp32 A_log so the captured decode does not re-cast a
        # constant parameter every layer, every step.
        t = getattr(self, "_A_log_f32_cache", None)
        if t is None:
            t = self.A_log.detach().float()
            self._A_log_f32_cache = t
        return t

    def _gdn_dt_bias_f32(self):
        # MUSA: cache the fp32 dt_bias (stored bf16) to drop the per-layer cast.
        t = getattr(self, "_dt_bias_f32_cache", None)
        if t is None:
            t = self.dt_bias.detach().float()
            self._dt_bias_f32_cache = t
        return t

    def _try_mate_decode(
        self,
        mixed_qkv: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        core_attn_out: torch.Tensor,
        attn_metadata,
    ) -> bool:
        if (
            attn_metadata.spec_sequence_masks is not None
            or attn_metadata.num_decodes <= 0
        ):
            return False

        from vllm.model_executor.layers.mamba.mamba_utils import (
            is_conv_state_dim_first,
        )
        from vllm.third_party.flash_linear_attention.ops import (
            fused_sigmoid_gating_delta_rule_update,
        )

        non_spec_query_start_loc = attn_metadata.non_spec_query_start_loc
        non_spec_state_indices_tensor = attn_metadata.non_spec_state_indices_tensor
        assert non_spec_state_indices_tensor is not None

        num_decode_tokens = attn_metadata.num_decode_tokens
        mixed_qkv = mixed_qkv[:num_decode_tokens]
        b = b[:num_decode_tokens]
        a = a[:num_decode_tokens]

        self_kv_cache = self.kv_cache
        conv_state = (
            self_kv_cache[0]
            if is_conv_state_dim_first()
            else self_kv_cache[0].transpose(-1, -2)
        )
        ssm_state = self_kv_cache[1]

        state_indices = non_spec_state_indices_tensor[:num_decode_tokens]

        conv_weights = self.conv1d.weight.view(
            self.conv1d.weight.size(0),
            self.conv1d.weight.size(2),
        )
        # The upstream wrapper casts BF16 activations to the FP32 cache dtype
        # and casts the result back.  The MUSA kernel accepts those dtypes
        # directly; keep the upstream path as a structural fallback.
        mixed_qkv_tilelang = None
        if getattr(self, "_musa_enable_tilelang_causal_conv", False):
            from vllm_musa.jit_kernel.tilelang.causal_conv1d import (
                musa_tilelang_causal_conv1d_update,
            )

            mixed_qkv_tilelang = musa_tilelang_causal_conv1d_update(
                mixed_qkv,
                conv_state,
                conv_weights,
                self.conv1d.bias,
                self.activation,
                conv_state_indices=state_indices,
            )
        if mixed_qkv_tilelang is None:
            from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
                causal_conv1d_update,
            )

            mixed_qkv = causal_conv1d_update(
                mixed_qkv,
                conv_state,
                conv_weights,
                self.conv1d.bias,
                self.activation,
                conv_state_indices=state_indices,
                validate_data=False,
            )
        else:
            mixed_qkv = mixed_qkv_tilelang

        # MUSA: mate's decode kernel reads q/k/v from strided views; split the
        # packed qkv without materializing contiguous copies.
        _qk_dim = self.key_dim // self.tp_size
        _v_dim = self.value_dim // self.tp_size
        _q, _k, _v = torch.split(mixed_qkv, [_qk_dim, _qk_dim, _v_dim], dim=-1)
        query = _q.unflatten(-1, (-1, self.head_k_dim)).unsqueeze(1)
        key = _k.unflatten(-1, (-1, self.head_k_dim)).unsqueeze(1)
        value = _v.unflatten(-1, (-1, self.head_v_dim)).unsqueeze(1)

        if ssm_state.dtype == torch.float32:
            try:
                _out_view = core_attn_out[:num_decode_tokens].view(
                    num_decode_tokens,
                    1,
                    self.num_v_heads // self.tp_size,
                    self.head_v_dim,
                )
                if _mate_state_pool_zero_copy(ssm_state):
                    mate_kwargs = {
                        "q": query,
                        "k": key,
                        "v": value,
                        "state": ssm_state,
                        "state_layout": "VK",
                        "state_indices": state_indices,
                        "scale": self.head_k_dim**-0.5,
                        "A_log": self._gdn_A_log_f32(),
                        "a": a.view(num_decode_tokens, 1, -1),
                        "dt_bias": self._gdn_dt_bias_f32(),
                        "b": b.view(num_decode_tokens, 1, -1),
                        "disable_state_update": False,
                        "use_qk_l2norm": True,
                        "output": _out_view,
                    }
                    gated_delta_rule_decode(**mate_kwargs)
                    _log_once(
                        "info",
                        "Using MATE GDN decode kernel (zero-copy state pool).",
                    )
                else:
                    active_state = ssm_state[state_indices]
                    mate_kwargs = {
                        "q": query,
                        "k": key,
                        "v": value,
                        "state": active_state,
                        "state_layout": "VK",
                        "scale": self.head_k_dim**-0.5,
                        "A_log": self._gdn_A_log_f32(),
                        "a": a.view(num_decode_tokens, 1, -1),
                        "dt_bias": self._gdn_dt_bias_f32(),
                        "b": b.view(num_decode_tokens, 1, -1),
                        "disable_state_update": False,
                        "use_qk_l2norm": True,
                        "output": _out_view,
                    }
                    _, updated_state = gated_delta_rule_decode(**mate_kwargs)
                    ssm_state[state_indices] = updated_state
                return True
            except Exception as e:
                _log_once(
                    "warning",
                    "MATE GDN decode failed; using recurrent fallback: %s",
                    e,
                )

        try:
            core_attn_out_non_spec, _ = fused_sigmoid_gating_delta_rule_update(
                A_log=self.A_log,
                a=a,
                b=b,
                dt_bias=self.dt_bias,
                q=query,
                k=key,
                v=value,
                initial_state=ssm_state,
                inplace_final_state=True,
                cu_seqlens=non_spec_query_start_loc[: attn_metadata.num_decodes + 1],
                ssm_state_indices=state_indices,
                use_qk_l2norm_in_kernel=True,
            )
        except Exception as exc:
            _log_once(
                "warning",
                "fused decode update failed (%s); using the general decode path",
                exc,
            )
            return False
        core_attn_out[:num_decode_tokens] = core_attn_out_non_spec.squeeze(0)

        return True

    def _try_mate_prefill(
        self,
        mixed_qkv_non_spec: torch.Tensor,
        a_non_spec: torch.Tensor,
        b_non_spec: torch.Tensor,
        ssm_state: torch.Tensor,
        non_spec_state_indices_tensor: torch.Tensor,
        non_spec_query_start_loc: torch.Tensor,
        has_initial_state: torch.Tensor | None,
        out: torch.Tensor | None = None,
        qk_already_l2normed: bool = False,
    ):
        try:
            # MUSA: feed mate no-copy strided q/k/v views (skip the qkv
            # contiguous copy fused_post_conv_prep does) + one fused kernel for
            # the log-space gating (g, beta). mate l2-norms q/k internally.
            hk = self.num_k_heads // self.tp_size
            hv = self.num_v_heads // self.tp_size
            _kd = hk * self.head_k_dim
            _vd = hv * self.head_v_dim
            _qf, _kf, _vf = torch.split(mixed_qkv_non_spec, [_kd, _kd, _vd], dim=-1)
            q = _qf.view(_qf.shape[0], hk, self.head_k_dim)
            k = _kf.view(_kf.shape[0], hk, self.head_k_dim)
            v = _vf.view(_vf.shape[0], hv, self.head_v_dim)
            from vllm_musa.jit_kernel.fused_gdn_gating import fused_gdn_gating

            g, beta = fused_gdn_gating(self.A_log, a_non_spec, b_non_spec, self.dt_bias)

            state_indices = non_spec_state_indices_tensor.to(torch.int64)
            pool_direct = _mate_state_pool_zero_copy(ssm_state)
            # mate compiles the GDN kernel against this dtype; int32 indexing is
            # cheaper and the offsets are bounded by the per-forward token cap.
            cu_seqlens = non_spec_query_start_loc.to(torch.int32)

            mate_kwargs = {
                "q": q,
                "k": k,
                "v": v,
                "g": g,
                "beta": beta,
                "scale": None,
                "output_final_state": True,
                "cu_seqlens": cu_seqlens,
                "use_qk_l2norm_in_kernel": not qk_already_l2normed,
                "is_log_space": True,
            }
            if pool_direct:
                # MUSA: hand mate the state pool + slot mapping so the prefill
                # kernel updates the paged state in place (no gather/scatter).
                mate_kwargs["initial_state"] = ssm_state
                mate_kwargs["output_state"] = ssm_state
                mate_kwargs["state_indices"] = state_indices
                _log_once(
                    "info",
                    "Using MATE GDN prefill kernel (zero-copy state pool).",
                )
                if has_initial_state is not None:
                    mate_kwargs["has_initial_state"] = has_initial_state
            else:
                initial_state = ssm_state[state_indices].to(torch.float32)
                if has_initial_state is not None:
                    initial_state[~has_initial_state, ...] = 0
                mate_kwargs["initial_state"] = initial_state

            # Let mate write straight into the caller's buffer instead of
            # producing a temporary that is then copied into it.
            if out is not None:
                mate_kwargs["output"] = out

            output, final_state = chunk_gated_delta_rule(**mate_kwargs)
            if not pool_direct:
                ssm_state.index_copy_(0, state_indices, final_state.to(ssm_state.dtype))
            return output.unsqueeze(0)
        except Exception as e:
            _log_once(
                "warning",
                "MATE GDN prefill failed; using recurrent fallback: %s",
                e,
            )
            return None

    def _forward_core_mate_prefill(
        self,
        mixed_qkv: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        core_attn_out: torch.Tensor,
        attn_metadata,
    ) -> None:
        from vllm.model_executor.layers.mamba.mamba_utils import (
            is_conv_state_dim_first,
        )
        from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
            causal_conv1d_fn,
            causal_conv1d_update,
        )
        from vllm.third_party.flash_linear_attention.ops import (
            fused_sigmoid_gating_delta_rule_update,
        )

        causal_conv1d_kwargs = {}
        causal_conv1d_fn_l2norm = None
        try:
            from vllm_musa.jit_kernel.tilelang.causal_conv1d import (
                musa_tilelang_causal_conv1d_fn as causal_conv1d_fn,
            )

            causal_conv1d_kwargs["allow_width4_prefill_split"] = (
                self._musa_optimization_contract.prefers(
                    OptimizationFeature.QWEN35_GDN_WIDTH4_PREFILL
                )
            )
        except Exception:
            pass  # MUSA: fall back to Triton causal_conv1d_fn on import failure

        try:
            from vllm_musa.jit_kernel.tilelang.causal_conv1d import (
                musa_tilelang_causal_conv1d_fn_l2norm as causal_conv1d_fn_l2norm,
            )
        except Exception as exc:
            _log_once(
                "warning",
                "MUSA fused GDN prefill conv import failed: %s",
                exc,
            )

        has_initial_state = attn_metadata.has_initial_state
        spec_query_start_loc = attn_metadata.spec_query_start_loc
        non_spec_query_start_loc = attn_metadata.non_spec_query_start_loc
        spec_sequence_masks = attn_metadata.spec_sequence_masks
        spec_token_indx = attn_metadata.spec_token_indx
        non_spec_token_indx = attn_metadata.non_spec_token_indx
        spec_state_indices_tensor = attn_metadata.spec_state_indices_tensor
        non_spec_state_indices_tensor = attn_metadata.non_spec_state_indices_tensor
        num_actual_tokens = attn_metadata.num_actual_tokens
        num_accepted_tokens = attn_metadata.num_accepted_tokens

        self_kv_cache = self.kv_cache
        conv_state = (
            self_kv_cache[0]
            if is_conv_state_dim_first()
            else self_kv_cache[0].transpose(-1, -2)
        )
        ssm_state = self_kv_cache[1]

        mixed_qkv = mixed_qkv[:num_actual_tokens]
        b = b[:num_actual_tokens]
        a = a[:num_actual_tokens]

        conv_weights = self.conv1d.weight.view(
            self.conv1d.weight.size(0),
            self.conv1d.weight.size(2),
        )

        if spec_sequence_masks is not None:
            if attn_metadata.num_prefills == 0 and attn_metadata.num_decodes == 0:
                mixed_qkv_spec = mixed_qkv
                mixed_qkv_non_spec = None
            else:
                mixed_qkv_spec = mixed_qkv.index_select(0, spec_token_indx)
                mixed_qkv_non_spec = mixed_qkv.index_select(0, non_spec_token_indx)
        else:
            mixed_qkv_spec = None
            mixed_qkv_non_spec = mixed_qkv

        if spec_sequence_masks is not None:
            assert spec_state_indices_tensor is not None
            mixed_qkv_spec = causal_conv1d_update(
                mixed_qkv_spec,
                conv_state,
                conv_weights,
                self.conv1d.bias,
                self.activation,
                conv_state_indices=spec_state_indices_tensor[:, 0][
                    : attn_metadata.num_spec_decodes
                ],
                num_accepted_tokens=num_accepted_tokens,
                query_start_loc=spec_query_start_loc,
                max_query_len=spec_state_indices_tensor.size(-1),
                validate_data=False,
            )

        assert mixed_qkv_non_spec is not None
        qk_already_l2normed = False
        if causal_conv1d_fn_l2norm is not None and self.head_k_dim == 128:
            qk_dim_per_rank = self.key_dim // self.tp_size
            try:
                fused_non_spec = causal_conv1d_fn_l2norm(
                    mixed_qkv_non_spec.transpose(0, 1),
                    conv_weights,
                    self.conv1d.bias,
                    conv_state,
                    non_spec_query_start_loc,
                    non_spec_state_indices_tensor,
                    has_initial_state=has_initial_state,
                    activation=self.activation,
                    qk_l2norm_dim=2 * qk_dim_per_rank,
                    qk_l2norm_head_dim=self.head_k_dim,
                    metadata=attn_metadata,
                )
            except Exception as exc:
                _log_once(
                    "warning",
                    "MUSA fused GDN prefill conv failed; falling back: %s",
                    exc,
                )
                fused_non_spec = None
            if fused_non_spec is not None:
                mixed_qkv_non_spec = fused_non_spec.transpose(0, 1)
                qk_already_l2normed = True
                _log_once(
                    "info",
                    "MUSA fused GDN prefill conv active: dim=%d qk=%d",
                    mixed_qkv_non_spec.shape[-1],
                    2 * qk_dim_per_rank,
                )

        if not qk_already_l2normed:
            mixed_qkv_non_spec = causal_conv1d_fn(
                mixed_qkv_non_spec.transpose(0, 1),
                conv_weights,
                self.conv1d.bias,
                activation=self.activation,
                conv_states=conv_state,
                has_initial_state=has_initial_state,
                cache_indices=non_spec_state_indices_tensor,
                query_start_loc=non_spec_query_start_loc,
                metadata=attn_metadata,
                **causal_conv1d_kwargs,
            ).transpose(0, 1)

        query_spec, key_spec, value_spec = self.rearrange_mixed_qkv(mixed_qkv_spec)

        if spec_sequence_masks is not None:
            a_non_spec = a.index_select(0, non_spec_token_indx)
            b_non_spec = b.index_select(0, non_spec_token_indx)
        else:
            a_non_spec = a
            b_non_spec = b

        if spec_sequence_masks is not None:
            a_spec = a.index_select(0, spec_token_indx)
            b_spec = b.index_select(0, spec_token_indx)
            core_attn_out_spec, _ = fused_sigmoid_gating_delta_rule_update(
                A_log=self.A_log,
                a=a_spec,
                b=b_spec,
                dt_bias=self.dt_bias,
                q=query_spec,
                k=key_spec,
                v=value_spec,
                initial_state=ssm_state,
                inplace_final_state=True,
                cu_seqlens=spec_query_start_loc[: attn_metadata.num_spec_decodes + 1],
                ssm_state_indices=spec_state_indices_tensor,
                num_accepted_tokens=num_accepted_tokens,
                use_qk_l2norm_in_kernel=True,
            )
        else:
            core_attn_out_spec = None

        assert non_spec_state_indices_tensor is not None
        # With no spec-decode branch the mate output IS the destination, so hand the
        # buffer down and let the kernel write it.
        mate_out = (
            core_attn_out[:num_actual_tokens] if core_attn_out_spec is None else None
        )
        core_attn_out_non_spec = self._try_mate_prefill(
            mixed_qkv_non_spec,
            a_non_spec,
            b_non_spec,
            ssm_state,
            non_spec_state_indices_tensor,
            non_spec_query_start_loc,
            has_initial_state,
            out=mate_out,
            qk_already_l2normed=qk_already_l2normed,
        )
        wrote_in_place = mate_out is not None and core_attn_out_non_spec is not None
        if core_attn_out_non_spec is None:
            if has_initial_state is not None:
                zero_mask = ~has_initial_state
                if bool(torch.any(zero_mask).item()):
                    ssm_state[non_spec_state_indices_tensor[zero_mask]] = 0

            query_non_spec, key_non_spec, value_non_spec = self.rearrange_mixed_qkv(
                mixed_qkv_non_spec
            )
            core_attn_out_non_spec, _ = fused_sigmoid_gating_delta_rule_update(
                A_log=self.A_log,
                a=a_non_spec,
                b=b_non_spec,
                dt_bias=self.dt_bias,
                q=query_non_spec,
                k=key_non_spec,
                v=value_non_spec,
                initial_state=ssm_state,
                inplace_final_state=True,
                cu_seqlens=non_spec_query_start_loc,
                ssm_state_indices=non_spec_state_indices_tensor,
                use_qk_l2norm_in_kernel=not qk_already_l2normed,
            )

        if spec_sequence_masks is not None:
            merged_out = torch.empty(
                (1, num_actual_tokens, *core_attn_out_spec.shape[2:]),
                dtype=core_attn_out_non_spec.dtype,
                device=core_attn_out_non_spec.device,
            )
            merged_out.index_copy_(1, spec_token_indx, core_attn_out_spec)
            merged_out.index_copy_(1, non_spec_token_indx, core_attn_out_non_spec)
            core_attn_out[:num_actual_tokens] = merged_out.squeeze(0)
        elif not wrote_in_place:
            core_attn_out[:num_actual_tokens] = core_attn_out_non_spec.squeeze(0)


def _musa_gdn_fp8_qkvz_bf16_ba_proj_impl(
    hidden_states: torch.Tensor,
    qkvz_weight: torch.Tensor,
    qkvz_weight_scale: torch.Tensor,
    ba_weight: torch.Tensor,
    group_size: int,
    use_deep_gemm_e8m0: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    from vllm_musa.model_executor.kernels.linear.scaled_mm.deep_gemm import run_deepgemm

    num_tokens = hidden_states.size(0)
    h2d = hidden_states.view(-1, hidden_states.size(-1))
    if 0 < num_tokens < _GDN_DUAL_STREAM_TOKEN_THRESHOLD:
        is_capturing = _is_current_stream_capturing()
        alt_stream = _get_gdn_input_projection_stream(create=not is_capturing)
        if alt_stream is not None and is_capturing:
            current_stream = torch.musa.current_stream(device=hidden_states.device)
            ba = torch.empty(
                (num_tokens, ba_weight.size(0)),
                dtype=ba_weight.dtype,
                device=hidden_states.device,
            )
            alt_stream.wait_stream(current_stream)
            mixed_qkvz = run_deepgemm(
                h2d,
                qkvz_weight,
                qkvz_weight_scale,
                group_size,
                use_deep_gemm_e8m0,
            )
            with torch.musa.stream(alt_stream):
                torch.mm(h2d, ba_weight.t(), out=ba)
            current_stream.wait_stream(alt_stream)
            return mixed_qkvz, ba

    mixed_qkvz = run_deepgemm(
        h2d,
        qkvz_weight,
        qkvz_weight_scale,
        group_size,
        use_deep_gemm_e8m0,
    )
    ba = F.linear(h2d, ba_weight)
    return mixed_qkvz, ba


def _musa_gdn_fp8_qkvz_bf16_ba_proj_fake(
    hidden_states: torch.Tensor,
    qkvz_weight: torch.Tensor,
    qkvz_weight_scale: torch.Tensor,
    ba_weight: torch.Tensor,
    group_size: int,
    use_deep_gemm_e8m0: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    del qkvz_weight_scale, group_size, use_deep_gemm_e8m0
    num_tokens = hidden_states.size(0)
    return (
        hidden_states.new_empty(
            (num_tokens, qkvz_weight.size(0)),
            dtype=torch.bfloat16,
        ),
        hidden_states.new_empty(
            (num_tokens, ba_weight.size(0)),
            dtype=ba_weight.dtype,
        ),
    )


direct_register_custom_op(
    op_name="musa_gdn_fp8_qkvz_bf16_ba_proj",
    op_func=_musa_gdn_fp8_qkvz_bf16_ba_proj_impl,
    fake_impl=_musa_gdn_fp8_qkvz_bf16_ba_proj_fake,
)


logger.info(
    "Registered MusaQwenGatedDeltaNetAttention as the Qwen3.5 GDN OOT pluggable layer."
)


__all__ = ["MusaQwenGatedDeltaNetAttention"]
