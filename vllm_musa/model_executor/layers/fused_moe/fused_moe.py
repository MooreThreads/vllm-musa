# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import contextlib
import json
import os
import time
from functools import cache

import torch
from vllm import _custom_ops as ops
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.utils import moe_kernel_quantize_input
from vllm.model_executor.layers.quantization.utils.mxfp4_utils import dequant_mxfp4
from vllm.model_executor.layers.quantization.utils.mxfp6_utils import dequant_mxfp6
from vllm.model_executor.layers.quantization.utils.ocp_mx_utils import OCP_MX_Scheme
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    get_fp8_min_max,
    kFp8Dynamic128Sym,
    kFp8DynamicTensorSym,
    kFp8DynamicTokenSym,
    kFp8Static128BlockSym,
    kFp8StaticChannelSym,
    kFp8StaticTensorSym,
)
from vllm.platforms import current_platform

from vllm_musa import _custom_ops as musa_ops
from vllm_musa.jit_kernel.csrc.moe import maybe_fast_moe_sum
from vllm_musa.model_executor.layers.fused_moe.dispatch_policy import (
    MusaFusedMoeBackend,
    MusaFusedMoeShape,
    has_calibrated_dimensions,
    has_triton_only_calibration,
    parse_dispatch_backend,
    select_fused_moe_backend,
    thresholds_for_shape,
    triton_config_for_shape,
)
from vllm_musa.optimization_contract import (
    matches_qwen4_fp8_block_moe_gemv_shape,
    matches_qwen35_moe_bf16_decode_gemv_layer,
    matches_qwen35_moe_bf16_prefill_layer,
    qwen4_deepgemm_prefill_min_tokens,
    qwen4_fused_moe_gemv_allowed,
)

logger = init_logger(__name__)


def disable_inplace() -> bool:
    # MUSA: in-place fused-expert output is always allowed here.
    return False


_MOE_SHAPE_INVENTORY_ENV = "VLLM_MUSA_DEEPSEEK_V4_MOE_SHAPE_INVENTORY"
_MOE_SHAPE_INVENTORY_PATH_ENV = "VLLM_MUSA_DEEPSEEK_V4_MOE_SHAPE_INVENTORY_PATH"
_MOE_SHAPE_INVENTORY_MIN_TOKENS_ENV = (
    "VLLM_MUSA_DEEPSEEK_V4_MOE_SHAPE_INVENTORY_MIN_TOKENS"
)
_MOE_SHAPE_INVENTORY_MAX_RECORDS_ENV = (
    "VLLM_MUSA_DEEPSEEK_V4_MOE_SHAPE_INVENTORY_MAX_RECORDS"
)
_MOE_SHAPE_INVENTORY_DEFAULT_PATH = (
    "/tmp/vllm_omni_musa_outputs/deepseek_v4_moe_shape_inventory.jsonl"
)
_MOE_SHAPE_INVENTORY_RECORDS = 0
_MOE_SHAPE_INVENTORY_WARNED = False
_DEEPGEMM_PREFILL_ENV = "VLLM_MUSA_MOE_DEEPGEMM_PREFILL"
_DEEPGEMM_PREFILL_MIN_TOKENS_ENV = "VLLM_MUSA_MOE_DEEPGEMM_PREFILL_MIN_TOKENS"
_DEEPGEMM_PREFILL_DEFAULT_MIN_TOKENS = 2500
_DEEPGEMM_PREFILL_WARNED = False
_DEEPGEMM_BF16_PREFILL_MIN_TOKENS = 1024
_DEEPGEMM_BF16_PREFILL_WARNED = False
_MUSA_GROUPED_GEMM_AVAILABLE = True
_MUSA_FUSED_MOE_REQUESTED_BACKEND = parse_dispatch_backend()
_GEMV_MOE_BLOCK_ENV = "VLLM_MUSA_GEMV_MOE_BLOCK"


def _env_flag_enabled(name: str) -> bool:
    value = os.environ.get(name, "")
    return value.lower() not in {"", "0", "false", "no", "off"}


def _env_flag_disabled(name: str) -> bool:
    """Treat only an explicit falsy value as disabling a default-on path."""

    return os.environ.get(name, "").strip().lower() in {
        "0",
        "false",
        "no",
        "off",
    }


_MOE_SHAPE_INVENTORY_ENABLED = _env_flag_enabled(_MOE_SHAPE_INVENTORY_ENV)


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


def _requested_gemv_block(shape: MusaFusedMoeShape | None) -> tuple[int, int]:
    """Return a graph-static tile request for a contract-selected GEMV shape.

    The explicit environment override remains owned by the C++ op. Passing
    zeroes here lets that override (and the one-token DeepSeek-V4 split-tile
    rule) retain their existing precedence.  Only a selector produced by the
    Python policy, with no explicit environment override, is forwarded.
    """

    if shape is None or os.environ.get(_GEMV_MOE_BLOCK_ENV) is not None:
        return 0, 0
    # Only the DeepSeek-V4 TP8 profile has end-to-end evidence for this scalar.
    # Unknown policy labels stay on the C++ heuristic.
    if shape.gemv_block != "16x8":
        return 0, 0
    return 16, 8


def _tensors_share_device(
    reference: torch.Tensor,
    *tensors: torch.Tensor | None,
) -> bool:
    return all(
        tensor is None or tensor.device == reference.device for tensor in tensors
    )


def _musa_moe_routes_are_supported(
    *,
    hidden_states: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    num_experts: int,
) -> bool:
    return (
        topk_ids.dim() == 2
        and topk_weights.dim() == 2
        and topk_ids.shape == topk_weights.shape
        and topk_ids.shape[0] == hidden_states.shape[0]
        and 0 < topk_ids.shape[1] <= num_experts
        and topk_ids.is_contiguous()
        and topk_weights.is_contiguous()
    )


@cache
def _musa_device_fingerprint(
    device_index: int,
) -> tuple[tuple[int, int], int]:
    try:
        capability = current_platform.get_device_capability(device_index)
        device_capability = (
            (int(capability[0]), int(capability[1]))
            if capability is not None
            else (-1, -1)
        )
        multiprocessor_count = int(
            torch.musa.get_device_properties(device_index).multi_processor_count
        )
        return device_capability, multiprocessor_count
    except Exception:
        return (-1, -1), -1


def _tensor_meta(tensor: torch.Tensor | None) -> dict[str, object] | None:
    if tensor is None:
        return None
    return {
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype),
        "device": str(tensor.device),
        "stride": list(tensor.stride()),
        "is_contiguous": tensor.is_contiguous(),
    }


def _routed_token_histogram(
    topk_ids: torch.Tensor,
    num_experts: int,
) -> dict[str, object]:
    ids_cpu = topk_ids.detach().to(device="cpu", dtype=torch.int64)
    flat_ids = ids_cpu.reshape(-1)
    valid_mask = flat_ids >= 0
    if num_experts > 0:
        valid_mask &= flat_ids < num_experts
    valid_ids = flat_ids[valid_mask]

    histogram_size = num_experts
    if histogram_size <= 0 and valid_ids.numel() > 0:
        histogram_size = int(valid_ids.max().item()) + 1

    if histogram_size > 0:
        histogram = torch.bincount(valid_ids, minlength=histogram_size).tolist()
    else:
        histogram = []

    slot_histograms = []
    for slot in range(ids_cpu.shape[1] if ids_cpu.dim() >= 2 else 0):
        slot_ids = ids_cpu[:, slot].reshape(-1)
        slot_valid = slot_ids >= 0
        if num_experts > 0:
            slot_valid &= slot_ids < num_experts
        if histogram_size > 0:
            slot_histograms.append(
                torch.bincount(slot_ids[slot_valid], minlength=histogram_size).tolist()
            )
        else:
            slot_histograms.append([])

    nonzero = [count for count in histogram if count]
    return {
        "histogram": histogram,
        "slot_histograms": slot_histograms,
        "invalid_count": int((~valid_mask).sum().item()),
        "nonzero_experts": len(nonzero),
        "max_routes_per_expert": max(nonzero) if nonzero else 0,
        "min_routes_per_nonzero_expert": min(nonzero) if nonzero else 0,
    }


def _maybe_record_deepseek_v4_moe_shape_inventory(
    *,
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w1_scale: torch.Tensor | None,
    w2_scale: torch.Tensor | None,
    a1_scale: torch.Tensor | None,
    a2_scale: torch.Tensor | None,
    block_shape: list[int] | None,
    activation: str,
    apply_router_weight_on_input: bool,
    use_fp8_w8a8: bool,
    use_int8_w8a8: bool,
    use_int8_w8a16: bool,
    use_int4_w4a16: bool,
    ocp_mx_scheme: str | None,
    per_channel_quant: bool,
    global_num_experts: int,
) -> None:
    global _MOE_SHAPE_INVENTORY_RECORDS
    global _MOE_SHAPE_INVENTORY_WARNED

    if not _MOE_SHAPE_INVENTORY_ENABLED or _musa_stream_is_capturing():
        return

    num_tokens = hidden_states.size(0)
    min_tokens = _env_int(_MOE_SHAPE_INVENTORY_MIN_TOKENS_ENV, 4096)
    if num_tokens < min_tokens:
        return

    max_records = _env_int(_MOE_SHAPE_INVENTORY_MAX_RECORDS_ENV, 64)
    if max_records >= 0 and max_records <= _MOE_SHAPE_INVENTORY_RECORDS:
        return

    try:
        E, N, _ = w1.size()
        K = w2.size(1)
        num_experts = global_num_experts if global_num_experts > 0 else E
        route_stats = _routed_token_histogram(topk_ids, num_experts)
        record = {
            "event": "deepseek_v4_moe_shape_inventory",
            "time": time.time(),
            "pid": os.getpid(),
            "record_index": _MOE_SHAPE_INVENTORY_RECORDS,
            "num_tokens": num_tokens,
            "top_k": topk_ids.size(1),
            "num_local_experts": E,
            "global_num_experts": num_experts,
            "w1_intermediate_size": N,
            "w2_output_size": K,
            "hidden_states": _tensor_meta(hidden_states),
            "w1": _tensor_meta(w1),
            "w2": _tensor_meta(w2),
            "topk_weights": _tensor_meta(topk_weights),
            "topk_ids": _tensor_meta(topk_ids),
            "w1_scale": _tensor_meta(w1_scale),
            "w2_scale": _tensor_meta(w2_scale),
            "a1_scale": _tensor_meta(a1_scale),
            "a2_scale": _tensor_meta(a2_scale),
            "block_shape": block_shape,
            "activation": activation,
            "apply_router_weight_on_input": apply_router_weight_on_input,
            "use_fp8_w8a8": use_fp8_w8a8,
            "use_int8_w8a8": use_int8_w8a8,
            "use_int8_w8a16": use_int8_w8a16,
            "use_int4_w4a16": use_int4_w4a16,
            "ocp_mx_scheme": ocp_mx_scheme,
            "per_channel_quant": per_channel_quant,
            "routed_token_stats": route_stats,
        }

        output_path = os.environ.get(
            _MOE_SHAPE_INVENTORY_PATH_ENV, _MOE_SHAPE_INVENTORY_DEFAULT_PATH
        )
        output_dir = os.path.dirname(output_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        with open(output_path, "a", encoding="utf-8") as inventory_file:
            inventory_file.write(json.dumps(record, sort_keys=True) + "\n")
        _MOE_SHAPE_INVENTORY_RECORDS += 1
    except Exception as exc:
        if not _MOE_SHAPE_INVENTORY_WARNED:
            logger.warning("Failed to write DeepSeek-V4 MoE shape inventory: %s", exc)
            _MOE_SHAPE_INVENTORY_WARNED = True


def _can_use_musa_fp8_moe_grouped_gemm(
    *,
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    activation: str,
    apply_router_weight_on_input: bool,
    use_fp8_w8a8: bool,
    use_int8_w8a8: bool,
    use_int8_w8a16: bool,
    use_int4_w4a16: bool,
    ocp_mx_scheme: str | None,
    per_channel_quant: bool,
    global_num_experts: int,
    expert_map: torch.Tensor | None,
    w1_scale: torch.Tensor | None,
    w2_scale: torch.Tensor | None,
    w1_zp: torch.Tensor | None,
    w2_zp: torch.Tensor | None,
    a1_scale: torch.Tensor | None,
    a2_scale: torch.Tensor | None,
    block_shape: list[int] | None,
    w1_bias: torch.Tensor | None,
    w2_bias: torch.Tensor | None,
) -> bool:
    if (
        not _MUSA_GROUPED_GEMM_AVAILABLE
        or not use_fp8_w8a8
        or use_int8_w8a8
        or use_int8_w8a16
        or use_int4_w4a16
        or ocp_mx_scheme is not None
        or per_channel_quant
        or expert_map is not None
        or w1_zp is not None
        or w2_zp is not None
        or w1_scale is None
        or w2_scale is None
        or a1_scale is not None
        or a2_scale is not None
        or w1_bias is not None
        or w2_bias is not None
    ):
        return False

    if activation != "silu" or apply_router_weight_on_input:
        return False

    if block_shape != [128, 128]:
        return False

    if hidden_states.dtype != torch.bfloat16:
        return False

    if w1.dtype != torch.float8_e4m3fn or w2.dtype != torch.float8_e4m3fn:
        return False

    if (
        w1_scale.dtype != torch.float32
        or w2_scale.dtype != torch.float32
        or not w1_scale.is_contiguous()
        or not w2_scale.is_contiguous()
    ):
        return False

    if w1.dim() != 3 or w2.dim() != 3 or hidden_states.dim() != 2:
        return False
    E, N, K = w1.shape
    if global_num_experts not in (-1, E):
        return False
    if topk_ids.dtype != torch.int32 or topk_weights.dtype != torch.float32:
        return False
    if not _musa_moe_routes_are_supported(
        hidden_states=hidden_states,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        num_experts=E,
    ):
        return False
    if not (
        hidden_states.is_contiguous()
        and w1.is_contiguous()
        and w2.is_contiguous()
        and _tensors_share_device(
            hidden_states,
            w1,
            w2,
            topk_weights,
            topk_ids,
            w1_scale,
            w2_scale,
        )
    ):
        return False

    if E <= 0 or N % 256 != 0 or K % 128 != 0:
        return False
    unpermute_block = min(K, 1024)
    if K % unpermute_block != 0 or unpermute_block & (unpermute_block - 1) != 0:
        return False
    return (
        hidden_states.size(1) == K
        and w2.shape == (E, K, N // 2)
        and w1_scale.shape == (E, N // 128, K // 128)
        and w2_scale.shape == (E, K // 128, (N // 2) // 128)
    )


def _moe_deepgemm_prefill_shape_supported(
    *,
    hidden_tokens: int,
    local_experts: int,
    w1_output_size: int,
    hidden_size: int,
    top_k: int,
    block_shape: list[int] | None,
    musa_optimization_features: int = 0,
) -> bool:
    """Match calibrated shapes and enforce their token bucket."""

    qwen4_min_tokens = qwen4_deepgemm_prefill_min_tokens(
        local_experts=local_experts,
        w1_output_size=w1_output_size,
        hidden_size=hidden_size,
        top_k=top_k,
        block_shape=block_shape,
        musa_optimization_features=musa_optimization_features,
    )
    if local_experts in (256, 257):
        default_min_tokens = _DEEPGEMM_PREFILL_DEFAULT_MIN_TOKENS
    elif qwen4_min_tokens is not None:
        default_min_tokens = qwen4_min_tokens
    else:
        return False

    min_tokens = _env_int(_DEEPGEMM_PREFILL_MIN_TOKENS_ENV, default_min_tokens)
    return hidden_tokens >= min_tokens


def _can_use_moe_deepgemm_prefill(
    *,
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_ids: torch.Tensor,
    activation: str,
    apply_router_weight_on_input: bool,
    use_fp8_w8a8: bool,
    use_int8_w8a8: bool,
    use_int8_w8a16: bool,
    use_int4_w4a16: bool,
    ocp_mx_scheme: str | None,
    per_channel_quant: bool,
    expert_map: torch.Tensor | None,
    w1_scale: torch.Tensor | None,
    w2_scale: torch.Tensor | None,
    a1_scale: torch.Tensor | None,
    a2_scale: torch.Tensor | None,
    block_shape: list[int] | None,
    w1_bias: torch.Tensor | None,
    w2_bias: torch.Tensor | None,
    musa_optimization_features: int = 0,
) -> bool:
    """Gate the established default-on large-M DeepGEMM prefill path."""

    if _env_flag_disabled(_DEEPGEMM_PREFILL_ENV):
        return False

    min_tokens = _env_int(
        _DEEPGEMM_PREFILL_MIN_TOKENS_ENV, _DEEPGEMM_PREFILL_DEFAULT_MIN_TOKENS
    )
    if hidden_states.size(0) < min_tokens:
        return False

    if (
        not use_fp8_w8a8
        or use_int8_w8a8
        or use_int8_w8a16
        or use_int4_w4a16
        or ocp_mx_scheme is not None
        or per_channel_quant
        or expert_map is not None
        or w1_scale is None
        or w2_scale is None
        or a1_scale is not None
        or a2_scale is not None
        or w1_bias is not None
        or w2_bias is not None
    ):
        return False

    if activation != "silu" or apply_router_weight_on_input:
        return False
    if block_shape != [128, 128] or topk_ids.size(1) > 16:
        return False
    if hidden_states.dtype != torch.bfloat16:
        return False
    if w1.dtype != torch.float8_e4m3fn or w2.dtype != torch.float8_e4m3fn:
        return False
    if w1_scale.dtype != torch.float32 or w2_scale.dtype != torch.float32:
        return False
    if topk_ids.dtype != torch.int32:
        return False
    if not (
        hidden_states.is_contiguous() and w1.is_contiguous() and w2.is_contiguous()
    ):
        return False

    E, N, K = w1.shape
    return (
        _moe_deepgemm_prefill_shape_supported(
            hidden_tokens=hidden_states.size(0),
            local_experts=E,
            w1_output_size=N,
            hidden_size=K,
            top_k=topk_ids.size(1),
            block_shape=block_shape,
            musa_optimization_features=musa_optimization_features,
        )
        and N % 256 == 0
        and K % 128 == 0
        and hidden_states.size(1) == K
        and w2.shape == (E, K, N // 2)
        and w1_scale.shape == (E, N // 128, K // 128)
        and w2_scale.shape == (E, K // 128, (N // 2) // 128)
    )


def _can_use_moe_deepgemm_bf16_prefill(
    *,
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_ids: torch.Tensor,
    activation: str,
    apply_router_weight_on_input: bool,
    use_fp8_w8a8: bool,
    use_int8_w8a8: bool,
    use_int8_w8a16: bool,
    use_int4_w4a16: bool,
    ocp_mx_scheme: str | None,
    per_channel_quant: bool,
    expert_map: torch.Tensor | None,
    w1_scale: torch.Tensor | None,
    w2_scale: torch.Tensor | None,
    a1_scale: torch.Tensor | None,
    a2_scale: torch.Tensor | None,
    block_shape: list[int] | None,
    w1_bias: torch.Tensor | None,
    w2_bias: torch.Tensor | None,
) -> bool:
    if hidden_states.size(0) < _DEEPGEMM_BF16_PREFILL_MIN_TOKENS:
        return False

    if (
        use_fp8_w8a8
        or use_int8_w8a8
        or use_int8_w8a16
        or use_int4_w4a16
        or ocp_mx_scheme is not None
        or per_channel_quant
        or expert_map is not None
        or w1_scale is not None
        or w2_scale is not None
        or a1_scale is not None
        or a2_scale is not None
        or block_shape is not None
        or w1_bias is not None
        or w2_bias is not None
    ):
        return False

    if activation != "silu" or apply_router_weight_on_input:
        return False
    if topk_ids.dtype != torch.int32 or topk_ids.size(1) > 16:
        return False
    if hidden_states.dtype != torch.bfloat16:
        return False
    if w1.dtype != hidden_states.dtype or w2.dtype != hidden_states.dtype:
        return False
    if not (
        hidden_states.is_contiguous() and w1.is_contiguous() and w2.is_contiguous()
    ):
        return False

    E, N, K = w1.shape
    return (
        E in (256, 257)
        and N % 256 == 0
        and K % 128 == 0
        and hidden_states.size(1) == K
        and w2.shape == (E, K, N // 2)
    )


def _is_calibrated_qwen_moe_bf16_prefill_shape(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    global_num_experts: int | None,
) -> bool:
    """Match the TP4 Qwen3.5/3.6-35B-A3B BF16 prefill shape."""
    return matches_qwen35_moe_bf16_prefill_layer(
        hidden_states,
        w1,
        w2,
        topk_weights,
        topk_ids,
        global_num_experts,
        min_tokens=_DEEPGEMM_BF16_PREFILL_MIN_TOKENS,
    )


def _silu_mul_per_token_group_fp8_quant_musa_large(
    input_tensor: torch.Tensor,
    output: torch.Tensor,
    group_size: int,
    swiglu_limit: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    assert input_tensor.dim() == 2
    assert input_tensor.is_contiguous()
    assert input_tensor.shape[-1] % (2 * group_size) == 0
    tokens = input_tensor.shape[0]
    hidden = input_tensor.shape[-1] // 2
    output_s = torch.empty(
        (tokens, hidden // group_size),
        device=input_tensor.device,
        dtype=torch.float32,
    )
    # Use the row-tiled kernel that fuses SiLU+Mul with the group-128 FP8
    # quantization used by the contiguous DeepGEMM path.
    from vllm_musa.jit_kernel.csrc.quant import per_token_group_quant_8bit

    fp8_min, fp8_max = get_fp8_min_max()
    if swiglu_limit is not None:
        torch.ops._C_musa_ops.silu_and_mul_clamp_per_token_group_fp8_quant(
            input_tensor,
            output,
            output_s,
            group_size,
            1e-10,
            fp8_min,
            fp8_max,
            swiglu_limit,
        )
        return output, output_s
    per_token_group_quant_8bit(
        input_tensor,
        output,
        output_s,
        group_size=group_size,
        eps=1e-10,
        min_8bit=fp8_min,
        max_8bit=fp8_max,
        fuse_silu_and_mul=True,
    )
    return output, output_s


def _musa_fp8_moe_grouped_gemm_impl(
    *,
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    expert_map: torch.Tensor | None,
    inplace: bool,
    log_selection: bool = True,
    swiglu_limit: float | None = None,
) -> torch.Tensor:
    from vllm.model_executor.layers.fused_moe.deep_gemm_utils import (
        deepgemm_moe_permute,
        deepgemm_unpermute_and_reduce,
    )
    from vllm.utils.deep_gemm import (
        m_grouped_fp8_gemm_nt_contiguous,
        mk_alignment_scope,
    )

    if log_selection:
        logger.info_once("MUSA fused-MoE diagnostic grouped DeepGEMM selected.")

    qhidden, a1_scale = moe_kernel_quantize_input(
        A=hidden_states,
        A_scale=None,
        quant_dtype=torch.float8_e4m3fn,
        per_act_token_quant=False,
        block_shape=[128, 128],
    )

    (
        qhidden_perm,
        qhidden_scale_perm,
        expert_ids,
        inv_perm,
        align_used,
    ) = deepgemm_moe_permute(
        aq=qhidden,
        aq_scale=a1_scale,
        topk_ids=topk_ids,
        local_num_experts=w1.shape[0],
        expert_map=expert_map,
        expert_tokens_meta=None,
    )

    _, N, K = w1.shape
    with mk_alignment_scope(align_used):
        mm1_out = torch.empty(
            (qhidden_perm.shape[0], N),
            device=hidden_states.device,
            dtype=hidden_states.dtype,
        )
        m_grouped_fp8_gemm_nt_contiguous(
            (qhidden_perm, qhidden_scale_perm.contiguous()),
            (w1, w1_scale.contiguous()),
            mm1_out,
            expert_ids,
        )

        a2q = torch.empty(
            (qhidden_perm.shape[0], N // 2),
            device=hidden_states.device,
            dtype=torch.float8_e4m3fn,
        )
        a2q, a2q_scale = _silu_mul_per_token_group_fp8_quant_musa_large(
            mm1_out.view(-1, N),
            a2q,
            group_size=128,
            swiglu_limit=swiglu_limit,
        )

        mm2_out = torch.empty(
            (qhidden_perm.shape[0], K),
            device=hidden_states.device,
            dtype=hidden_states.dtype,
        )
        m_grouped_fp8_gemm_nt_contiguous(
            (a2q, a2q_scale.contiguous()),
            (w2, w2_scale.contiguous()),
            mm2_out,
            expert_ids,
        )

    if inplace and not disable_inplace():
        output = hidden_states
    else:
        output = torch.empty_like(hidden_states)

    deepgemm_unpermute_and_reduce(
        a=mm2_out,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        inv_perm=inv_perm,
        expert_map=expert_map,
        output=output,
    )
    return output


def _maybe_musa_fp8_moe_grouped_gemm(
    *,
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    inplace: bool,
    activation: str,
    apply_router_weight_on_input: bool,
    use_fp8_w8a8: bool,
    use_int8_w8a8: bool,
    use_int8_w8a16: bool,
    use_int4_w4a16: bool,
    ocp_mx_scheme: str | None,
    per_channel_quant: bool,
    global_num_experts: int,
    expert_map: torch.Tensor | None,
    w1_scale: torch.Tensor | None,
    w2_scale: torch.Tensor | None,
    w1_zp: torch.Tensor | None,
    w2_zp: torch.Tensor | None,
    a1_scale: torch.Tensor | None,
    a2_scale: torch.Tensor | None,
    block_shape: list[int] | None,
    w1_bias: torch.Tensor | None,
    w2_bias: torch.Tensor | None,
    swiglu_limit: float | None = None,
) -> torch.Tensor | None:
    global _DEEPGEMM_PREFILL_WARNED, _MUSA_GROUPED_GEMM_AVAILABLE

    if not _can_use_musa_fp8_moe_grouped_gemm(
        hidden_states=hidden_states,
        w1=w1,
        w2=w2,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        activation=activation,
        apply_router_weight_on_input=apply_router_weight_on_input,
        use_fp8_w8a8=use_fp8_w8a8,
        use_int8_w8a8=use_int8_w8a8,
        use_int8_w8a16=use_int8_w8a16,
        use_int4_w4a16=use_int4_w4a16,
        ocp_mx_scheme=ocp_mx_scheme,
        per_channel_quant=per_channel_quant,
        global_num_experts=global_num_experts,
        expert_map=expert_map,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        w1_zp=w1_zp,
        w2_zp=w2_zp,
        a1_scale=a1_scale,
        a2_scale=a2_scale,
        block_shape=block_shape,
        w1_bias=w1_bias,
        w2_bias=w2_bias,
    ):
        return None

    try:
        assert w1_scale is not None
        assert w2_scale is not None
        return _musa_fp8_moe_grouped_gemm_impl(
            hidden_states=hidden_states,
            w1=w1,
            w2=w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            w1_scale=w1_scale,
            w2_scale=w2_scale,
            expert_map=expert_map,
            inplace=inplace,
            swiglu_limit=swiglu_limit,
        )
    except Exception as exc:
        _MUSA_GROUPED_GEMM_AVAILABLE = False
        if not _DEEPGEMM_PREFILL_WARNED:
            logger.warning(
                "MUSA grouped DeepGEMM MoE path failed; falling back to the "
                "established backend and disabling grouped DeepGEMM for this "
                "worker: %s",
                exc,
            )
            _DEEPGEMM_PREFILL_WARNED = True
        return None


def _musa_fp8_moe_deepgemm_prefill_impl(
    *,
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    inplace: bool,
    swiglu_limit: float | None = None,
) -> torch.Tensor:
    """Run the fused-glue contiguous DeepGEMM prefill implementation."""

    E = w1.shape[0]
    try:
        from vllm_musa.jit_kernel.post_reorder import post_reorder_triton_kernel
        from vllm_musa.jit_kernel.tilelang.deep_gemm_contig_preprocess import (
            can_use_fp8_tilelang,
            deep_gemm_contig_preprocess_fp8_tilelang,
        )

        use_fused = can_use_fp8_tilelang(hidden_states, topk_ids, E, True)
    except Exception:
        use_fused = False

    if not use_fused:
        # The diagnostic grouped helper is the same contiguous DeepGEMM
        # operation with the unfused permute/reduce glue. Retain it as the
        # robust fallback when the fused glue declines a shape.
        return _musa_fp8_moe_grouped_gemm_impl(
            hidden_states=hidden_states,
            w1=w1,
            w2=w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            w1_scale=w1_scale,
            w2_scale=w2_scale,
            expert_map=None,
            inplace=inplace,
            log_selection=False,
            swiglu_limit=swiglu_limit,
        )

    from vllm.utils.deep_gemm import (
        get_mk_alignment_for_contiguous_layout,
        m_grouped_fp8_gemm_nt_contiguous,
        mk_alignment_scope,
    )

    logger.info_once("Using the MUSA fused-glue grouped DeepGEMM MoE prefill path.")

    _, N, K = w1.shape
    M, top_k = topk_ids.shape
    block_m = int(get_mk_alignment_for_contiguous_layout()[0])
    device = hidden_states.device

    src2dst_numel = M * top_k
    all_tokens = (
        (src2dst_numel + E * (block_m - 1) + block_m - 1) // block_m
    ) * block_m

    qhidden_perm = torch.empty(
        (all_tokens, K), device=device, dtype=torch.float8_e4m3fn
    )
    qhidden_scale_perm = torch.empty(
        (all_tokens, K // 128), device=device, dtype=torch.float32
    )
    m_indices = torch.empty(all_tokens, device=device, dtype=torch.int32)
    src2dst = torch.empty(src2dst_numel, device=device, dtype=torch.int32)
    topk_ids_for_combine = torch.empty_like(topk_ids)
    counts = torch.empty(E, device=device, dtype=torch.int32)
    cursor = torch.empty(E, device=device, dtype=torch.int32)

    deep_gemm_contig_preprocess_fp8_tilelang(
        hidden_states,
        topk_ids,
        qhidden_perm,
        qhidden_scale_perm,
        m_indices,
        src2dst,
        topk_ids_for_combine,
        counts,
        cursor,
        E,
        block_m,
    )

    with mk_alignment_scope(block_m):
        mm1_out = torch.empty((all_tokens, N), device=device, dtype=hidden_states.dtype)
        m_grouped_fp8_gemm_nt_contiguous(
            (qhidden_perm, qhidden_scale_perm.contiguous()),
            (w1, w1_scale.contiguous()),
            mm1_out,
            m_indices,
        )

        a2q = torch.empty(
            (all_tokens, N // 2), device=device, dtype=torch.float8_e4m3fn
        )
        a2q, a2q_scale = _silu_mul_per_token_group_fp8_quant_musa_large(
            mm1_out.view(-1, N), a2q, group_size=128, swiglu_limit=swiglu_limit
        )

        mm2_out = torch.empty((all_tokens, K), device=device, dtype=hidden_states.dtype)
        m_grouped_fp8_gemm_nt_contiguous(
            (a2q, a2q_scale.contiguous()),
            (w2, w2_scale.contiguous()),
            mm2_out,
            m_indices,
        )

    if inplace and not disable_inplace():
        output = hidden_states
    else:
        output = torch.empty_like(hidden_states)

    post_reorder_triton_kernel[(M,)](
        mm2_out,
        output,
        src2dst,
        topk_ids,
        topk_weights,
        top_k,
        K,
        BLOCK_SIZE=1024,
    )
    return output


def _moe_deepgemm_bf16_prefill_impl(
    *,
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    inplace: bool,
) -> torch.Tensor:
    import deep_gemm
    from vllm.utils.deep_gemm import (
        get_mk_alignment_for_contiguous_layout,
        mk_alignment_scope,
    )

    from vllm_musa.jit_kernel.post_reorder import post_reorder_triton_kernel
    from vllm_musa.jit_kernel.tilelang.deep_gemm_contig_preprocess import (
        can_use_bf16_tilelang,
        deep_gemm_contig_preprocess_bf16_tilelang,
    )

    E, N, K = w1.shape
    if not can_use_bf16_tilelang(hidden_states, topk_ids, E):
        raise RuntimeError(
            "TileLang BF16 DeepGEMM preprocess does not support this MoE shape"
        )

    logger.info_once("Using the MUSA grouped BF16 DeepGEMM MoE prefill path.")

    M, top_k = topk_ids.shape
    block_m = int(get_mk_alignment_for_contiguous_layout()[0])
    device = hidden_states.device
    src2dst_numel = M * top_k
    all_tokens = (
        (src2dst_numel + E * (block_m - 1) + block_m - 1) // block_m
    ) * block_m

    hidden_perm = torch.empty((all_tokens, K), device=device, dtype=hidden_states.dtype)
    m_indices = torch.empty(all_tokens, device=device, dtype=torch.int32)
    src2dst = torch.empty(src2dst_numel, device=device, dtype=torch.int32)
    topk_ids_for_combine = torch.empty_like(topk_ids)
    counts = torch.empty(E, device=device, dtype=torch.int32)
    cursor = torch.empty(E, device=device, dtype=torch.int32)

    deep_gemm_contig_preprocess_bf16_tilelang(
        hidden_states,
        topk_ids,
        hidden_perm,
        m_indices,
        src2dst,
        topk_ids_for_combine,
        counts,
        cursor,
        E,
        block_m,
    )

    with mk_alignment_scope(block_m):
        mm1_out = torch.empty((all_tokens, N), device=device, dtype=hidden_states.dtype)
        deep_gemm.m_grouped_bf16_gemm_nt_contiguous(
            hidden_perm,
            w1,
            mm1_out,
            m_indices,
            alignment_m=block_m,
        )

        act_out = torch.empty(
            (all_tokens, N // 2), device=device, dtype=hidden_states.dtype
        )
        torch.ops._C.silu_and_mul(act_out, mm1_out)

        mm2_out = torch.empty((all_tokens, K), device=device, dtype=hidden_states.dtype)
        deep_gemm.m_grouped_bf16_gemm_nt_contiguous(
            act_out,
            w2,
            mm2_out,
            m_indices,
            alignment_m=block_m,
        )

    if inplace and not disable_inplace():
        output = hidden_states
    else:
        output = torch.empty_like(hidden_states)

    post_reorder_triton_kernel[(M,)](
        mm2_out,
        output,
        src2dst,
        topk_ids,
        topk_weights,
        top_k,
        K,
        BLOCK_SIZE=1024,
    )
    return output


def _maybe_moe_deepgemm_prefill(
    *,
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    inplace: bool,
    activation: str,
    apply_router_weight_on_input: bool,
    use_fp8_w8a8: bool,
    use_int8_w8a8: bool,
    use_int8_w8a16: bool,
    use_int4_w4a16: bool,
    ocp_mx_scheme: str | None,
    per_channel_quant: bool,
    expert_map: torch.Tensor | None,
    w1_scale: torch.Tensor | None,
    w2_scale: torch.Tensor | None,
    a1_scale: torch.Tensor | None,
    a2_scale: torch.Tensor | None,
    block_shape: list[int] | None,
    w1_bias: torch.Tensor | None,
    w2_bias: torch.Tensor | None,
    swiglu_limit: float | None = None,
    musa_optimization_features: int = 0,
) -> torch.Tensor | None:
    global _DEEPGEMM_PREFILL_WARNED

    if not _can_use_moe_deepgemm_prefill(
        hidden_states=hidden_states,
        w1=w1,
        w2=w2,
        topk_ids=topk_ids,
        activation=activation,
        apply_router_weight_on_input=apply_router_weight_on_input,
        use_fp8_w8a8=use_fp8_w8a8,
        use_int8_w8a8=use_int8_w8a8,
        use_int8_w8a16=use_int8_w8a16,
        use_int4_w4a16=use_int4_w4a16,
        ocp_mx_scheme=ocp_mx_scheme,
        per_channel_quant=per_channel_quant,
        expert_map=expert_map,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        a1_scale=a1_scale,
        a2_scale=a2_scale,
        block_shape=block_shape,
        w1_bias=w1_bias,
        w2_bias=w2_bias,
        musa_optimization_features=musa_optimization_features,
    ):
        return None

    try:
        assert w1_scale is not None
        assert w2_scale is not None
        return _musa_fp8_moe_deepgemm_prefill_impl(
            hidden_states=hidden_states,
            w1=w1,
            w2=w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            w1_scale=w1_scale,
            w2_scale=w2_scale,
            inplace=inplace,
            swiglu_limit=swiglu_limit,
        )
    except Exception as exc:
        if not _DEEPGEMM_PREFILL_WARNED:
            logger.warning(
                "Grouped DeepGEMM MoE prefill path failed; falling back to the "
                "established upstream backend: %s",
                exc,
            )
            _DEEPGEMM_PREFILL_WARNED = True
        return None


def _maybe_moe_deepgemm_bf16_prefill(
    *,
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    inplace: bool,
    activation: str,
    apply_router_weight_on_input: bool,
    use_fp8_w8a8: bool,
    use_int8_w8a8: bool,
    use_int8_w8a16: bool,
    use_int4_w4a16: bool,
    ocp_mx_scheme: str | None,
    per_channel_quant: bool,
    expert_map: torch.Tensor | None,
    w1_scale: torch.Tensor | None,
    w2_scale: torch.Tensor | None,
    a1_scale: torch.Tensor | None,
    a2_scale: torch.Tensor | None,
    block_shape: list[int] | None,
    w1_bias: torch.Tensor | None,
    w2_bias: torch.Tensor | None,
) -> torch.Tensor | None:
    global _DEEPGEMM_BF16_PREFILL_WARNED

    if not _can_use_moe_deepgemm_bf16_prefill(
        hidden_states=hidden_states,
        w1=w1,
        w2=w2,
        topk_ids=topk_ids,
        activation=activation,
        apply_router_weight_on_input=apply_router_weight_on_input,
        use_fp8_w8a8=use_fp8_w8a8,
        use_int8_w8a8=use_int8_w8a8,
        use_int8_w8a16=use_int8_w8a16,
        use_int4_w4a16=use_int4_w4a16,
        ocp_mx_scheme=ocp_mx_scheme,
        per_channel_quant=per_channel_quant,
        expert_map=expert_map,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        a1_scale=a1_scale,
        a2_scale=a2_scale,
        block_shape=block_shape,
        w1_bias=w1_bias,
        w2_bias=w2_bias,
    ):
        return None

    try:
        return _moe_deepgemm_bf16_prefill_impl(
            hidden_states=hidden_states,
            w1=w1,
            w2=w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            inplace=inplace,
        )
    except Exception as exc:
        if not _DEEPGEMM_BF16_PREFILL_WARNED:
            logger.warning(
                "Grouped BF16 DeepGEMM MoE prefill path failed; "
                "falling back to the upstream Triton path: %s",
                exc,
            )
            _DEEPGEMM_BF16_PREFILL_WARNED = True
        return None


def _musa_fp8_moe_scale_block_size(input_size: int) -> int:
    if input_size % 128 == 0:
        return 128
    if input_size % 64 == 0:
        return 64
    raise ValueError(
        "MUSA static FP8 MoE scale expansion requires the weight input "
        f"dimension to be divisible by 64 or 128, got {input_size}."
    )


def _maybe_expand_fp8_moe_per_tensor_scale(
    scale: torch.Tensor | None,
    weight: torch.Tensor,
) -> torch.Tensor | None:
    """Expand static per-tensor FP8 MoE scales for the native MUSA GEMV op.

    The native op indexes FP8 scales as block scales with shape
    [expert, output_block, input_block]. Static FP8 checkpoints store one
    weight scale per expert, so materialize the equivalent block view here.
    """
    if scale is None or weight.dtype != torch.float8_e4m3fn or scale.dim() >= 3:
        return scale

    num_experts, output_size, input_size = weight.shape

    if scale.dim() == 0:
        per_expert_scale = scale.expand(num_experts)
    elif scale.dim() == 1:
        if scale.numel() == 1:
            per_expert_scale = scale.expand(num_experts)
        elif scale.numel() == num_experts:
            per_expert_scale = scale
        else:
            return scale
    elif scale.dim() == 2 and scale.shape == (num_experts, 1):
        per_expert_scale = scale[:, 0]
    else:
        return scale

    block_size = _musa_fp8_moe_scale_block_size(input_size)
    if input_size // block_size == 1 and block_size != 128:
        raise ValueError(
            "MUSA native FP8 MoE GEMV cannot disambiguate a 64-wide "
            "single input scale block."
        )
    if output_size % block_size != 0:
        raise ValueError(
            "MUSA native FP8 MoE GEMV requires the weight output "
            f"dimension to be divisible by scale block {block_size}, got "
            f"{output_size}."
        )
    output_blocks = output_size // block_size
    input_blocks = input_size // block_size
    return (
        per_expert_scale.view(num_experts, 1, 1)
        .expand(num_experts, output_blocks, input_blocks)
        .contiguous()
    )


def _musa_fp8_moe_scale_layout_is_supported(
    scale: torch.Tensor | None,
    weight: torch.Tensor,
) -> bool:
    if scale is None or scale.dtype != torch.float32 or not scale.is_contiguous():
        return False
    num_experts, output_size, input_size = weight.shape
    per_tensor_layout = False
    if scale.dim() == 0:
        per_tensor_layout = True
    elif scale.dim() == 1:
        per_tensor_layout = scale.numel() in (1, num_experts)
    elif scale.dim() == 2:
        per_tensor_layout = scale.shape == (num_experts, 1)
    if per_tensor_layout:
        try:
            group_size = _musa_fp8_moe_scale_block_size(input_size)
        except ValueError:
            return False
        return output_size % group_size == 0 and not (
            input_size // group_size == 1 and group_size != 128
        )
    if scale.dim() != 3 or scale.shape[0] != num_experts:
        return False
    for group_size in (128, 64):
        if input_size % group_size != 0 or output_size % group_size != 0:
            continue
        input_blocks = input_size // group_size
        # The native op infers a 128-wide input scale block whenever the final
        # scale dimension is one; a 64-wide layout with one input block is
        # therefore ambiguous and unsafe.
        if input_blocks == 1 and group_size != 128:
            continue
        expected_shape = (
            num_experts,
            output_size // group_size,
            input_blocks,
        )
        if scale.shape == expected_shape:
            return True
    return False


def _can_use_musa_native_fp8_moe_gemv(
    *,
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    activation: str,
    use_fp8_w8a8: bool,
    use_int8_w8a8: bool,
    use_int8_w8a16: bool,
    use_int4_w4a16: bool,
    ocp_mx_scheme: str | None,
    per_channel_quant: bool,
    global_num_experts: int,
    expert_map: torch.Tensor | None,
    w1_scale: torch.Tensor | None,
    w2_scale: torch.Tensor | None,
    w1_zp: torch.Tensor | None,
    w2_zp: torch.Tensor | None,
    a1_scale: torch.Tensor | None,
    a2_scale: torch.Tensor | None,
    w1_bias: torch.Tensor | None,
    w2_bias: torch.Tensor | None,
) -> bool:
    if (
        not use_fp8_w8a8
        or use_int8_w8a8
        or use_int8_w8a16
        or use_int4_w4a16
        or ocp_mx_scheme is not None
        or per_channel_quant
        or expert_map is not None
        or w1_zp is not None
        or w2_zp is not None
        or a1_scale is not None
        or a2_scale is not None
        or w1_bias is not None
        or w2_bias is not None
        or activation != "silu"
    ):
        return False
    if (
        hidden_states.dtype != torch.bfloat16
        or w1.dtype != torch.float8_e4m3fn
        or w2.dtype != torch.float8_e4m3fn
        or topk_ids.dtype != torch.int32
        or topk_weights.dtype != torch.float32
    ):
        return False
    if not (
        hidden_states.is_contiguous()
        and w1.is_contiguous()
        and w2.is_contiguous()
        and topk_ids.is_contiguous()
        and topk_weights.is_contiguous()
    ):
        return False
    if hidden_states.dim() != 2 or w1.dim() != 3 or w2.dim() != 3:
        return False

    num_experts, w1_output_size, hidden_size = w1.shape
    if w2.shape[0] != num_experts:
        return False
    if global_num_experts not in (-1, num_experts):
        return False
    if not _musa_moe_routes_are_supported(
        hidden_states=hidden_states,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        num_experts=num_experts,
    ):
        return False
    if not _tensors_share_device(
        hidden_states,
        w1,
        w2,
        topk_weights,
        topk_ids,
        w1_scale,
        w2_scale,
    ):
        return False
    if w1_output_size % 2 != 0 or hidden_size != hidden_states.shape[1]:
        return False
    if w2.shape != (num_experts, hidden_size, w1_output_size // 2):
        return False
    if hidden_size % 64 != 0 or (w1_output_size // 2) % 64 != 0:
        return False
    return _musa_fp8_moe_scale_layout_is_supported(
        w1_scale, w1
    ) and _musa_fp8_moe_scale_layout_is_supported(w2_scale, w2)


# Upper token bound for the general FP8 block GEMV path. The native
# block-scaled path below uses its own per-block window.
_FP8_BLOCK_MOE_GEMV_MAX_TOKENS = _env_int("VLLM_MUSA_FP8_BLOCK_MOE_GEMV_MAX_TOKENS", 5)
_FP8_BLOCK_MOE_GEMV_NATIVE_MAX_TOKENS = {32: 32, 64: 12, 128: 16}
_FP8_BLOCK_SCALED_MOE_GEMV_BLOCK_SIZES = (16, 32, 64, 128)


def _native_fp8_block_scaled_moe_gemv_supported(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w1_scale: torch.Tensor | None,
    w2_scale: torch.Tensor | None,
    block_shape: list[int] | None,
    gemm1_clamp_limit: float | None,
    musa_optimization_features: int = 0,
) -> bool:
    """Whether the native W8A16 block-scaled MoE GEMV pair can run this call."""
    if (
        block_shape is None
        or len(block_shape) != 2
        or block_shape[0] != block_shape[1]
        or block_shape[0] not in _FP8_BLOCK_SCALED_MOE_GEMV_BLOCK_SIZES
        or hidden_states.dim() != 2
        or w1.dim() != 3
        or w2.dim() != 3
        or hidden_states.dtype != torch.bfloat16
        or w1.dtype != torch.float8_e4m3fn
        or w2.dtype != torch.float8_e4m3fn
        or topk_ids.dtype != torch.int32
        or topk_weights.dtype != torch.float32
        or w1_scale is None
        or w2_scale is None
        or w1_scale.dtype != torch.float32
        or w2_scale.dtype != torch.float32
        or (gemm1_clamp_limit is not None and gemm1_clamp_limit <= 0)
        or not (
            hidden_states.is_contiguous()
            and w1.is_contiguous()
            and w2.is_contiguous()
            and topk_ids.is_contiguous()
            and topk_weights.is_contiguous()
            and w1_scale.is_contiguous()
            and w2_scale.is_contiguous()
        )
    ):
        return False
    block = block_shape[0]
    num_tokens, hidden_size = hidden_states.shape
    num_experts, w1_out, w1_k = w1.shape
    if (
        num_tokens <= 0
        or w1_out % 2 != 0
        or w1_k != hidden_size
        or hidden_size % block != 0
        or topk_ids.dim() != 2
        or topk_ids.shape != topk_weights.shape
        or topk_ids.shape[0] != num_tokens
        or not 0 < topk_ids.shape[1] <= 16
    ):
        return False
    inter = w1_out // 2
    if not matches_qwen4_fp8_block_moe_gemv_shape(
        hidden_size=hidden_size,
        intermediate_size=inter,
        block_size=block,
        musa_optimization_features=musa_optimization_features,
    ):
        return False
    if (
        inter % block != 0
        or w2.shape != (num_experts, hidden_size, inter)
        or w1_scale.shape != (num_experts, w1_out // block, hidden_size // block)
        or w2_scale.shape != (num_experts, hidden_size // block, inter // block)
    ):
        return False
    return _tensors_share_device(
        hidden_states, w1, w2, topk_weights, topk_ids, w1_scale, w2_scale
    )


def _can_use_musa_fp8_block_moe_gemv(
    *,
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    activation: str,
    apply_router_weight_on_input: bool,
    use_fp8_w8a8: bool,
    use_int8_w8a8: bool,
    use_int8_w8a16: bool,
    use_int4_w4a16: bool,
    ocp_mx_scheme: str | None,
    per_channel_quant: bool,
    expert_map: torch.Tensor | None,
    w1_scale: torch.Tensor | None,
    w2_scale: torch.Tensor | None,
    w1_zp: torch.Tensor | None,
    w2_zp: torch.Tensor | None,
    a1_scale: torch.Tensor | None,
    a2_scale: torch.Tensor | None,
    block_shape: list[int] | None,
    w1_bias: torch.Tensor | None,
    w2_bias: torch.Tensor | None,
    gemm1_clamp_limit: float | None = None,
    musa_optimization_features: int = 0,
) -> bool:
    """Small-M FP8 MoE whose scale blocks are finer than the native GEMV's."""
    if (
        not use_fp8_w8a8
        or use_int8_w8a8
        or use_int8_w8a16
        or use_int4_w4a16
        or ocp_mx_scheme is not None
        or per_channel_quant
        or apply_router_weight_on_input
        or activation != "silu"
        or expert_map is not None
        or w1_zp is not None
        or w2_zp is not None
        or a1_scale is not None
        or a2_scale is not None
        or w1_bias is not None
        or w2_bias is not None
        or block_shape is None
        or len(block_shape) != 2
        or block_shape[1] not in (16, 32, 64, 128)
    ):
        return False
    native_supported = hidden_states.dim() == 2 and (
        _native_fp8_block_scaled_moe_gemv_supported(
            hidden_states,
            w1,
            w2,
            topk_weights,
            topk_ids,
            w1_scale,
            w2_scale,
            block_shape,
            gemm1_clamp_limit,
            musa_optimization_features,
        )
    )
    max_tokens = _FP8_BLOCK_MOE_GEMV_MAX_TOKENS
    if native_supported and not (
        block_shape[1] == 32 and gemm1_clamp_limit is not None
    ):
        max_tokens = max(
            max_tokens,
            _FP8_BLOCK_MOE_GEMV_NATIVE_MAX_TOKENS.get(block_shape[1], 0),
        )
    if hidden_states.dim() == 2 and _native_fp8_block_moe_gemv_supported(
        hidden_states, w1, w2, topk_ids, block_shape, gemm1_clamp_limit
    ):
        max_tokens = max(max_tokens, _NATIVE_FP8_BLOCK_MOE_GEMV_MAX_TOKENS)
    if hidden_states.dim() == 2 and _fp8_moe_mma_eligible(
        hidden_states,
        w1,
        w2,
        w1_scale,
        w2_scale,
        topk_ids,
        block_shape,
        gemm1_clamp_limit,
    ):
        max_tokens = max(max_tokens, hidden_states.shape[0])
    if (
        hidden_states.dim() != 2
        or not 0 < hidden_states.shape[0] <= max_tokens
        or hidden_states.dtype != torch.bfloat16
        or not hidden_states.is_contiguous()
        or w1.dim() != 3
        or w2.dim() != 3
        or w1.dtype != torch.float8_e4m3fn
        or w2.dtype != torch.float8_e4m3fn
        or not w1.is_contiguous()
        or not w2.is_contiguous()
        or topk_ids.dim() != 2
        or topk_ids.shape != topk_weights.shape
        or topk_ids.shape[0] != hidden_states.shape[0]
    ):
        return False
    num_experts, w1_output_size, hidden_size = w1.shape
    if w1_output_size % 2 or w2.shape != (
        num_experts,
        hidden_size,
        w1_output_size // 2,
    ):
        return False
    if block_shape[1] == 128 and not native_supported:
        from vllm_musa.kernels.fp8_block_gemv import (
            fp8_block_moe_gemv_measured,
        )

        if not fp8_block_moe_gemv_measured(w1, w2):
            return False
    block_n, block_k = block_shape
    for scale, weight in ((w1_scale, w1), (w2_scale, w2)):
        if (
            scale is None
            or scale.dtype != torch.float32
            or not scale.is_contiguous()
            or scale.shape
            != (
                num_experts,
                -(-weight.shape[1] // block_n),
                -(-weight.shape[2] // block_k),
            )
        ):
            return False
    return _tensors_share_device(
        hidden_states, w1, w2, topk_weights, topk_ids, w1_scale, w2_scale
    )


_NATIVE_FP8_BLOCK_MOE_GEMV = os.environ.get("VLLM_MUSA_FP8_NATIVE_MOE_GEMV", "1") != "0"
_NATIVE_FP8_BLOCK_MOE_GEMV_MAX_TOKENS = 8
# The native path takes two more launches than the Triton GEMVs, which quantize
# in-kernel; it wins from four tokens.
_NATIVE_FP8_BLOCK_MOE_GEMV_MIN_TOKENS = 4


def _native_fp8_block_moe_gemv_supported(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_ids: torch.Tensor,
    block_shape: list[int],
    gemm1_clamp_limit: float | None,
) -> bool:
    """Shapes the native routed GEMVs are built for: 32x32 blocks, top-3 or top-6,
    a 288-wide down projection and the clamped SwiGLU, up to 8 tokens."""
    return (
        _NATIVE_FP8_BLOCK_MOE_GEMV
        and gemm1_clamp_limit is not None
        and block_shape is not None
        and list(block_shape) == [32, 32]
        and topk_ids.dim() == 2
        and topk_ids.shape[1] in (3, 6)
        and w2.dim() == 3
        and w2.shape[2] == 288
        and hidden_states.shape[-1] % 32 == 0
        and _NATIVE_FP8_BLOCK_MOE_GEMV_MIN_TOKENS
        <= hidden_states.shape[0]
        <= _NATIVE_FP8_BLOCK_MOE_GEMV_MAX_TOKENS
    )


def _fp8_moe_mma_eligible(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor | None,
    w2_scale: torch.Tensor | None,
    topk_ids: torch.Tensor,
    block_shape: list[int] | None,
    gemm1_clamp_limit: float | None,
) -> bool:
    """The FP8-dot MoE for 32x32 blocks and the clamped SwiGLU: from four tokens, or
    at any batch the router already wrote the expert route map for."""
    if (
        gemm1_clamp_limit is None
        or block_shape is None
        or list(block_shape) != [32, 32]
        or w1_scale is None
        or w2_scale is None
    ):
        return False
    from vllm_musa.kernels.fp8_moe_mma import MIN_TOKENS, fp8_moe_mma_supported

    routed_map = getattr(topk_ids, "musa_route_map", None) is not None
    return (
        hidden_states.shape[0] >= MIN_TOKENS or routed_map
    ) and fp8_moe_mma_supported(hidden_states, w1, w2, w1_scale, w2_scale, topk_ids)


def _musa_fp8_block_moe_gemv(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    block_shape: list[int],
    gemm1_clamp_limit: float | None,
    musa_optimization_features: int = 0,
) -> torch.Tensor:
    """The upstream FP8 block MoE with routed-row GEMVs in place of the GEMMs.

    The GEMVs quantize their activations per ``block_shape[1]`` group in-kernel,
    and the down projection applies SwiGLU and sums each token's routed rows
    before rounding. With a clamp limit the SwiGLU is clamped.
    """
    from vllm_musa.kernels.fp8_block_gemv import (
        fp8_block_moe_gemv,
        fp8_block_moe_gemv_fuse_swiglu,
    )

    num_tokens, hidden_size = hidden_states.shape
    top_k = topk_ids.shape[1]
    w1_output_size = w1.shape[1]
    rows = num_tokens * top_k
    group_size = block_shape[1]
    expert_ids = topk_ids.reshape(-1).contiguous()

    if _fp8_moe_mma_eligible(
        hidden_states,
        w1,
        w2,
        w1_scale,
        w2_scale,
        topk_ids,
        block_shape,
        gemm1_clamp_limit,
    ):
        from vllm_musa.kernels.fp8_moe_mma import fp8_moe_mma

        return fp8_moe_mma(
            hidden_states,
            w1,
            w2,
            topk_weights,
            topk_ids,
            w1_scale,
            w2_scale,
            gemm1_clamp_limit,
        )
    if _native_fp8_block_moe_gemv_supported(
        hidden_states, w1, w2, topk_ids, block_shape, gemm1_clamp_limit
    ):
        from vllm_musa.jit_kernel.csrc import fp8_block_gemv as native

        xq, xs = native.act_quant(hidden_states)
        cache1 = torch.empty(
            (rows, w1_output_size),
            device=hidden_states.device,
            dtype=hidden_states.dtype,
        )
        native.moe_w1_gemv(
            xq, xs, w1, w1_scale, expert_ids.to(torch.int32), cache1, top_k
        )
        aq, a_scale = native.act_quant(cache1, gemm1_clamp_limit)
        out = torch.empty_like(hidden_states)
        return native.moe_w2_gemv(
            aq,
            a_scale,
            w2,
            w2_scale,
            expert_ids.to(torch.int32),
            topk_weights.reshape(-1).to(torch.float32).contiguous(),
            out,
        )
    if _native_fp8_block_scaled_moe_gemv_supported(
        hidden_states,
        w1,
        w2,
        topk_weights,
        topk_ids,
        w1_scale,
        w2_scale,
        block_shape,
        gemm1_clamp_limit,
        musa_optimization_features,
    ):
        from vllm_musa.jit_kernel.csrc import (
            fp8_block_moe_gemv_native as native_block,
        )

        logger.info_once(
            "MUSA fused MoE uses the native block-scaled GEMV for %s scale blocks.",
            tuple(block_shape),
        )
        return native_block.fp8_block_moe_gemv_native(
            hidden_states,
            w1,
            w2,
            topk_weights,
            topk_ids,
            w1_scale,
            w2_scale,
            gemm1_clamp_limit,
        )

    cache1 = torch.empty(
        (rows, w1_output_size), device=hidden_states.device, dtype=hidden_states.dtype
    )
    fp8_block_moe_gemv(
        hidden_states,
        None,
        w1,
        w1_scale,
        cache1,
        expert_ids,
        top_k,
        quant_group=group_size,
    )
    fuse_swiglu = gemm1_clamp_limit is None and fp8_block_moe_gemv_fuse_swiglu(
        w2, num_tokens
    )
    if gemm1_clamp_limit is None and not fuse_swiglu:
        from vllm.model_executor.layers.fused_moe.activation import (
            MoEActivation,
            apply_moe_activation,
        )

        down_input = torch.empty(
            (rows, w1_output_size // 2),
            device=hidden_states.device,
            dtype=hidden_states.dtype,
        )
        apply_moe_activation(MoEActivation.SILU, down_input, cache1)
    else:
        down_input = cache1
    out = torch.empty_like(hidden_states)
    fp8_block_moe_gemv(
        down_input,
        None,
        w2,
        w2_scale,
        out,
        expert_ids,
        1,
        routed_weights=topk_weights.reshape(-1).contiguous(),
        quant_group=group_size,
        sum_topk=top_k,
        swiglu_limit=gemm1_clamp_limit,
        fuse_swiglu=fuse_swiglu,
    )
    return out


def _can_use_qwen35_bf16_moe_decode_gemv(
    *,
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    activation: str,
    use_fp8_w8a8: bool,
    use_int8_w8a8: bool,
    use_int8_w8a16: bool,
    use_int4_w4a16: bool,
    ocp_mx_scheme: str | None,
    per_channel_quant: bool,
    global_num_experts: int,
    expert_map: torch.Tensor | None,
    w1_scale: torch.Tensor | None,
    w2_scale: torch.Tensor | None,
    w1_zp: torch.Tensor | None,
    w2_zp: torch.Tensor | None,
    a1_scale: torch.Tensor | None,
    a2_scale: torch.Tensor | None,
    w1_bias: torch.Tensor | None,
    w2_bias: torch.Tensor | None,
) -> bool:
    if (
        use_fp8_w8a8
        or use_int8_w8a8
        or use_int8_w8a16
        or use_int4_w4a16
        or ocp_mx_scheme is not None
        or per_channel_quant
        or expert_map is not None
        or w1_scale is not None
        or w2_scale is not None
        or w1_zp is not None
        or w2_zp is not None
        or a1_scale is not None
        or a2_scale is not None
        or w1_bias is not None
        or w2_bias is not None
        or activation != "silu"
    ):
        return False
    if not (
        hidden_states.is_contiguous()
        and w1.is_contiguous()
        and w2.is_contiguous()
        and topk_weights.is_contiguous()
        and topk_ids.is_contiguous()
    ):
        return False
    return matches_qwen35_moe_bf16_decode_gemv_layer(
        hidden_states,
        w1,
        w2,
        topk_weights,
        topk_ids,
        global_num_experts,
        max_tokens=12,
    )


def _can_use_musa_native_bf16_moe_gemv(
    *,
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    activation: str,
    apply_router_weight_on_input: bool,
    use_fp8_w8a8: bool,
    use_int8_w8a8: bool,
    use_int8_w8a16: bool,
    use_int4_w4a16: bool,
    ocp_mx_scheme: str | None,
    per_channel_quant: bool,
    global_num_experts: int,
    expert_map: torch.Tensor | None,
    w1_scale: torch.Tensor | None,
    w2_scale: torch.Tensor | None,
    w1_zp: torch.Tensor | None,
    w2_zp: torch.Tensor | None,
    a1_scale: torch.Tensor | None,
    a2_scale: torch.Tensor | None,
    w1_bias: torch.Tensor | None,
    w2_bias: torch.Tensor | None,
) -> bool:
    """Match a separately calibrated native BF16 MoE GEMV shape."""

    if (
        use_fp8_w8a8
        or use_int8_w8a8
        or use_int8_w8a16
        or use_int4_w4a16
        or ocp_mx_scheme is not None
        or per_channel_quant
        or expert_map is not None
        or apply_router_weight_on_input
        or activation != "silu"
        or any(
            value is not None
            for value in (
                w1_scale,
                w2_scale,
                w1_zp,
                w2_zp,
                a1_scale,
                a2_scale,
                w1_bias,
                w2_bias,
            )
        )
    ):
        return False
    if (
        hidden_states.dtype != torch.bfloat16
        or w1.dtype != torch.bfloat16
        or w2.dtype != torch.bfloat16
        or topk_ids.dtype != torch.int32
        or topk_weights.dtype != torch.float32
        or hidden_states.dim() != 2
        or w1.dim() != 3
        or w2.dim() != 3
    ):
        return False
    num_experts, w1_output_size, hidden_size = w1.shape
    if global_num_experts not in (-1, num_experts):
        return False
    if w2.shape != (num_experts, hidden_size, w1_output_size // 2):
        return False
    if hidden_states.shape[1] != hidden_size:
        return False
    if w1_output_size % 2 or hidden_size % 64 or (w1_output_size // 2) % 64:
        return False
    if not _musa_moe_routes_are_supported(
        hidden_states=hidden_states,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        num_experts=num_experts,
    ):
        return False
    return _tensors_share_device(hidden_states, w1, w2, topk_weights, topk_ids) and all(
        tensor.is_contiguous()
        for tensor in (hidden_states, w1, w2, topk_weights, topk_ids)
    )


def _musa_fused_moe_shape(
    *,
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_ids: torch.Tensor,
    w1_scale: torch.Tensor | None,
    w2_scale: torch.Tensor | None,
    block_shape: list[int] | None,
    activation: str,
    expert_map: torch.Tensor | None,
    stream_is_capturing: bool,
    device_capability: tuple[int, int],
    multiprocessor_count: int,
) -> MusaFusedMoeShape:
    block_n = block_shape[0] if block_shape else 0
    block_k = block_shape[1] if block_shape and len(block_shape) > 1 else 0
    gemv_block = os.environ.get("VLLM_MUSA_GEMV_MOE_BLOCK")
    if gemv_block is None:
        # DeepSeek-V4 Flash TP8 has a unique per-rank routed-expert shape. The
        # explicit generic override wins in C++; otherwise this label forwards
        # the validated 16x8 tile for multi-token GEMV dispatch.
        is_deepseek_v4_flash_tp8_shape = (
            w1.shape[0] == 256
            and w1.shape[1] == 512
            and w2.shape[2] == 256
            and hidden_states.shape[1] == 4096
            and topk_ids.shape[1] == 6
            and block_n == 128
            and block_k == 128
        )
        gemv_block = "16x8" if is_deepseek_v4_flash_tp8_shape else "auto"
    return MusaFusedMoeShape(
        device_capability=device_capability,
        multiprocessor_count=multiprocessor_count,
        local_experts=w1.shape[0],
        w1_output_size=w1.shape[1],
        w2_input_size=w2.shape[2],
        hidden_size=hidden_states.shape[1],
        top_k=topk_ids.shape[1],
        block_n=block_n,
        block_k=block_k,
        activation=activation,
        expert_parallel=expert_map is not None,
        hidden_dtype=str(hidden_states.dtype),
        weight_dtype=str(w1.dtype),
        scale_dtype=str(w1_scale.dtype) if w1_scale is not None else "none",
        w1_scale_shape=tuple(w1_scale.shape) if w1_scale is not None else (),
        w2_scale_shape=tuple(w2_scale.shape) if w2_scale is not None else (),
        gemv_block=gemv_block,
        graph_mode="capture" if stream_is_capturing else "eager",
    )


def _musa_stream_is_capturing() -> bool:
    for module_name in ("musa", "cuda"):
        module = getattr(torch, module_name, None)
        is_capturing = getattr(module, "is_current_stream_capturing", None)
        if is_capturing is None:
            continue
        try:
            return bool(is_capturing())
        except Exception:
            continue
    # Grouped DeepGEMM is not capture-safe. An unavailable or broken capture
    # query must conservatively disable it instead of failing open.
    return True


def _supports_quant_scheme(
    weight_key,
    activation_key,
) -> bool:
    p = current_platform
    if p.is_rocm():
        from vllm.platforms.rocm import on_gfx9

        is_rocm_on_gfx9 = on_gfx9()
    else:
        is_rocm_on_gfx9 = False
    # ==================== MUSA ADAPTATION ====================
    device_supports_fp8 = is_rocm_on_gfx9 or (p.is_musa() and p.supports_fp8())
    # ========================== END ==========================
    if not device_supports_fp8:
        return (weight_key, activation_key) == (None, None)

    SUPPORTED_W_A = [
        (None, None),
        (kFp8Static128BlockSym, kFp8Dynamic128Sym),
        (kFp8StaticChannelSym, kFp8DynamicTokenSym),
        (kFp8StaticTensorSym, kFp8DynamicTokenSym),
        (kFp8StaticTensorSym, kFp8StaticTensorSym),
        (kFp8StaticTensorSym, kFp8DynamicTensorSym),
    ]
    return (weight_key, activation_key) in SUPPORTED_W_A


def fused_experts_impl(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    activation: str = "silu",
    apply_router_weight_on_input: bool = False,
    use_fp8_w8a8: bool = False,
    use_int8_w8a8: bool = False,
    use_int8_w8a16: bool = False,
    use_int4_w4a16: bool = False,
    ocp_mx_scheme: str | None = None,
    per_channel_quant: bool = False,
    global_num_experts: int = -1,
    expert_map: torch.Tensor | None = None,
    w1_scale: torch.Tensor | None = None,
    w2_scale: torch.Tensor | None = None,
    w1_zp: torch.Tensor | None = None,
    w2_zp: torch.Tensor | None = None,
    a1_scale: torch.Tensor | None = None,
    a2_scale: torch.Tensor | None = None,
    block_shape: list[int] | None = None,
    w1_bias: torch.Tensor | None = None,
    w2_bias: torch.Tensor | None = None,
    *,
    inplace: bool = False,
    _allow_deepgemm_prefill: bool = True,
    _gemv_block: tuple[int, int] = (0, 0),
    _swiglu_limit: float | None = None,
    musa_optimization_features: int = 0,
) -> torch.Tensor:
    # Check constraints.
    if use_int4_w4a16:
        assert hidden_states.size(1) // 2 == w1.size(2), "Hidden size mismatch"
    elif ocp_mx_scheme is not None:
        if ocp_mx_scheme in {
            "w_mxfp4_a_mxfp4",
            "w_mxfp4_a_mxfp6_e3m2",
            "w_mxfp4_a_mxfp6_e2m3",
        }:
            # 16bit activation and fp4x2 packed weight
            assert hidden_states.size(1) == w1.size(2) * 2, "hidden size mismatch"
        elif ocp_mx_scheme in {
            "w_mxfp6_e3m2_a_mxfp6_e3m2",
            "w_mxfp6_e2m3_a_mxfp6_e2m3",
        }:
            assert hidden_states.size(1) == (w1.size(2) * 4) // 3, (
                "hidden size mismatch"
            )
        else:
            raise NotImplementedError(f"Unsupported ocp_mx_scheme={ocp_mx_scheme}")
    else:
        assert hidden_states.size(1) == w1.size(2), (
            f"Hidden size mismatch {hidden_states.size(1)} != {w1.size(2)}"
        )

    assert topk_weights.size() == topk_ids.size(), "topk shape mismatch"
    assert hidden_states.is_contiguous(), "Hidden_states must be contiguous"
    assert w1.stride(-1) == 1, "Stride of last dimension must be 1"
    assert w2.stride(-1) == 1, "Stride of last dimension must be 1"
    assert hidden_states.dtype in [torch.float32, torch.float16, torch.bfloat16]

    num_tokens = hidden_states.size(0)
    E, N, _ = w1.size()
    K = w2.size(1)
    if global_num_experts == -1:
        global_num_experts = E
    top_k_num = topk_ids.size(1)

    M = num_tokens

    if use_fp8_w8a8:
        w1_scale = _maybe_expand_fp8_moe_per_tensor_scale(w1_scale, w1)
        w2_scale = _maybe_expand_fp8_moe_per_tensor_scale(w2_scale, w2)

    _maybe_record_deepseek_v4_moe_shape_inventory(
        hidden_states=hidden_states,
        w1=w1,
        w2=w2,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        a1_scale=a1_scale,
        a2_scale=a2_scale,
        block_shape=block_shape,
        activation=activation,
        apply_router_weight_on_input=apply_router_weight_on_input,
        use_fp8_w8a8=use_fp8_w8a8,
        use_int8_w8a8=use_int8_w8a8,
        use_int8_w8a16=use_int8_w8a16,
        use_int4_w4a16=use_int4_w4a16,
        ocp_mx_scheme=ocp_mx_scheme,
        per_channel_quant=per_channel_quant,
        global_num_experts=global_num_experts,
    )

    # Preserve the base implementation's direct-call semantics.  The
    # dispatcher disables this only when it has explicitly selected native
    # GEMV, so a GEMV diagnostic cannot silently turn into DeepGEMM at a large
    # M.  The normal local implementation remains the established large-prefill
    # path for callers that bypass the dispatcher.
    if _allow_deepgemm_prefill:
        deepgemm_prefill_output = _maybe_moe_deepgemm_prefill(
            hidden_states=hidden_states,
            w1=w1,
            w2=w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            inplace=inplace,
            activation=activation,
            apply_router_weight_on_input=apply_router_weight_on_input,
            use_fp8_w8a8=use_fp8_w8a8,
            use_int8_w8a8=use_int8_w8a8,
            use_int8_w8a16=use_int8_w8a16,
            use_int4_w4a16=use_int4_w4a16,
            ocp_mx_scheme=ocp_mx_scheme,
            per_channel_quant=per_channel_quant,
            expert_map=expert_map,
            w1_scale=w1_scale,
            w2_scale=w2_scale,
            a1_scale=a1_scale,
            a2_scale=a2_scale,
            block_shape=block_shape,
            w1_bias=w1_bias,
            w2_bias=w2_bias,
            swiglu_limit=_swiglu_limit,
            musa_optimization_features=musa_optimization_features,
        )
        if deepgemm_prefill_output is not None:
            return deepgemm_prefill_output

    intermediate_cache3 = torch.empty(
        (M, top_k_num, K), device=hidden_states.device, dtype=hidden_states.dtype
    )

    # The first GEMV writes activation input to cache2; the second GEMV writes
    # top-k outputs to cache3 for moe_sum.
    intermediate_cache2 = torch.empty(
        (M * top_k_num, N // 2), device=hidden_states.device, dtype=hidden_states.dtype
    )

    if inplace and not disable_inplace():
        out_hidden_states = hidden_states
    else:
        out_hidden_states = torch.empty_like(hidden_states)

    if ocp_mx_scheme is not None:
        # TODO: On platforms for which `current_platform.supports_mx()` is True
        # and for which we have a native OCP mx fused MOE kernel,
        # this dequantization step should not be done.
        if ocp_mx_scheme in {
            OCP_MX_Scheme.w_mxfp4_a_mxfp4,
            OCP_MX_Scheme.w_mxfp4_a_mxfp6_e3m2,
            OCP_MX_Scheme.w_mxfp4_a_mxfp6_e2m3,
        }:
            # Weight has to be dequantized for mxfp4 emulation.
            w1 = dequant_mxfp4(w1, w1_scale, hidden_states.dtype)
            w1_scale = None
            w2 = dequant_mxfp4(w2, w2_scale, hidden_states.dtype)
            w2_scale = None
        elif ocp_mx_scheme == OCP_MX_Scheme.w_mxfp6_e3m2_a_mxfp6_e3m2:
            w1 = dequant_mxfp6(
                w1, w1_scale, quant_dtype="fp6_e3m2", float_dtype=hidden_states.dtype
            )
            w1_scale = None
            w2 = dequant_mxfp6(
                w2, w2_scale, quant_dtype="fp6_e3m2", float_dtype=hidden_states.dtype
            )
            w2_scale = None
        elif ocp_mx_scheme == OCP_MX_Scheme.w_mxfp6_e2m3_a_mxfp6_e2m3:
            w1 = dequant_mxfp6(
                w1, w1_scale, quant_dtype="fp6_e2m3", float_dtype=hidden_states.dtype
            )
            w1_scale = None
            w2 = dequant_mxfp6(
                w2, w2_scale, quant_dtype="fp6_e2m3", float_dtype=hidden_states.dtype
            )
            w2_scale = None
        else:
            raise NotImplementedError(f"Unsupported ocp_mx_scheme={ocp_mx_scheme}")

    # ==================== MUSA ADAPTATION ====================
    # Due to the implementation of 0.20.0 relying on per_token_group_quant,
    # which is currently not supported by Musa, please refer to setup.py for details.
    # The version used here is 0.18.0
    logger.info_once(
        "MUSA fused MoE uses native GEMV block selection; skipping upstream "
        "Triton MoE JSON config lookup.",
        scope="global",
    )
    gemv_block_n, gemv_block_k = _gemv_block
    CHUNK_SIZE = 16384
    M = min(num_tokens, CHUNK_SIZE)
    for chunk in range((num_tokens // CHUNK_SIZE) + 1):
        begin_chunk_idx, end_chunk_idx = (
            chunk * CHUNK_SIZE,
            min((chunk + 1) * CHUNK_SIZE, num_tokens),
        )
        curr_hidden_states = hidden_states[begin_chunk_idx:end_chunk_idx]
        tokens_in_chunk, _ = curr_hidden_states.size()

        if tokens_in_chunk == 0:
            break

        curr_intermediate_cache2 = intermediate_cache2[
            : tokens_in_chunk * topk_ids.size(1)
        ]
        curr_intermediate_cache3 = intermediate_cache3[:tokens_in_chunk]
        curr_out_hidden_states = out_hidden_states[begin_chunk_idx:end_chunk_idx]

        curr_topk_ids = topk_ids[begin_chunk_idx:end_chunk_idx]
        curr_topk_weights = topk_weights[begin_chunk_idx:end_chunk_idx]

        musa_ops.musa_fused_gemv_moe(
            curr_hidden_states,
            w1,
            curr_intermediate_cache2,
            None,
            w1_scale,
            curr_topk_weights,
            curr_topk_ids,
            apply_router_weight_on_input,
            topk_ids.shape[1],
            use_int4_w4a16,
            use_swigelu=True,
            block_n=gemv_block_n,
            block_k=gemv_block_k,
            swiglu_limit=_swiglu_limit or 0.0,
        )
        musa_ops.musa_fused_gemv_moe(
            curr_intermediate_cache2,
            w2,
            curr_intermediate_cache3,
            None,
            w2_scale,
            curr_topk_weights,
            curr_topk_ids,
            not apply_router_weight_on_input,
            1,
            use_int4_w4a16,
            use_swigelu=False,
            block_n=gemv_block_n,
            block_k=gemv_block_k,
        )
        # ========================== END ====================
        moe_sum_input = curr_intermediate_cache3.view(*curr_intermediate_cache3.size())
        if not maybe_fast_moe_sum(moe_sum_input, curr_out_hidden_states):
            ops.moe_sum(moe_sum_input, curr_out_hidden_states)

    return out_hidden_states


import vllm.model_executor.layers.fused_moe.fused_moe  # noqa: E402

_upstream_fused_moe = vllm.model_executor.layers.fused_moe.fused_moe
if not hasattr(_upstream_fused_moe, "_musa_original_fused_experts_impl"):
    _upstream_fused_moe._musa_original_fused_experts_impl = (
        _upstream_fused_moe.fused_experts_impl
    )


@contextlib.contextmanager
def _upstream_triton_config_scope(config: dict[str, int] | None):
    """Override the upstream fused-MoE Triton config for one call."""
    if config is None:
        yield
        return
    # MUSA: upstream override_config() leaves the override in place when the
    # body raises, so restore the previous config explicitly.
    from vllm.model_executor.layers import fused_moe as upstream_fused_moe_pkg

    previous = upstream_fused_moe_pkg.get_config()
    upstream_fused_moe_pkg._config = config
    try:
        yield
    finally:
        upstream_fused_moe_pkg._config = previous


def _musa_fused_experts_impl_dispatch(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    activation: str = "silu",
    apply_router_weight_on_input: bool = False,
    use_fp8_w8a8: bool = False,
    use_int8_w8a8: bool = False,
    use_int8_w8a16: bool = False,
    use_int4_w4a16: bool = False,
    ocp_mx_scheme: str | None = None,
    per_channel_quant: bool = False,
    global_num_experts: int = -1,
    expert_map: torch.Tensor | None = None,
    w1_scale: torch.Tensor | None = None,
    w2_scale: torch.Tensor | None = None,
    w1_zp: torch.Tensor | None = None,
    w2_zp: torch.Tensor | None = None,
    a1_scale: torch.Tensor | None = None,
    a2_scale: torch.Tensor | None = None,
    block_shape: list[int] | None = None,
    w1_bias: torch.Tensor | None = None,
    w2_bias: torch.Tensor | None = None,
    per_out_ch_quant: bool | None = None,
    gemm1_clamp_limit: float | None = None,
    *,
    musa_optimization_features: int = 0,
) -> torch.Tensor:
    if gemm1_clamp_limit is not None and gemm1_clamp_limit <= 0:
        raise ValueError(f"gemm1_clamp_limit must be positive, got {gemm1_clamp_limit}")
    if per_out_ch_quant is not None and per_out_ch_quant != per_channel_quant:
        return _upstream_fused_moe._musa_original_fused_experts_impl(
            hidden_states,
            w1,
            w2,
            topk_weights,
            topk_ids,
            activation=activation,
            apply_router_weight_on_input=apply_router_weight_on_input,
            use_fp8_w8a8=use_fp8_w8a8,
            use_int8_w8a8=use_int8_w8a8,
            use_int8_w8a16=use_int8_w8a16,
            use_int4_w4a16=use_int4_w4a16,
            ocp_mx_scheme=ocp_mx_scheme,
            per_channel_quant=per_channel_quant,
            global_num_experts=global_num_experts,
            expert_map=expert_map,
            w1_scale=w1_scale,
            w2_scale=w2_scale,
            w1_zp=w1_zp,
            w2_zp=w2_zp,
            a1_scale=a1_scale,
            a2_scale=a2_scale,
            block_shape=block_shape,
            w1_bias=w1_bias,
            w2_bias=w2_bias,
            per_out_ch_quant=per_out_ch_quant,
            gemm1_clamp_limit=gemm1_clamp_limit,
        )
    if _MUSA_FUSED_MOE_REQUESTED_BACKEND != MusaFusedMoeBackend.UPSTREAM and (
        _can_use_musa_fp8_block_moe_gemv(
            hidden_states=hidden_states,
            w1=w1,
            w2=w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=activation,
            apply_router_weight_on_input=apply_router_weight_on_input,
            use_fp8_w8a8=use_fp8_w8a8,
            use_int8_w8a8=use_int8_w8a8,
            use_int8_w8a16=use_int8_w8a16,
            use_int4_w4a16=use_int4_w4a16,
            ocp_mx_scheme=ocp_mx_scheme,
            per_channel_quant=per_channel_quant,
            expert_map=expert_map,
            w1_scale=w1_scale,
            w2_scale=w2_scale,
            w1_zp=w1_zp,
            w2_zp=w2_zp,
            a1_scale=a1_scale,
            a2_scale=a2_scale,
            block_shape=block_shape,
            w1_bias=w1_bias,
            w2_bias=w2_bias,
            gemm1_clamp_limit=gemm1_clamp_limit,
            musa_optimization_features=musa_optimization_features,
        )
    ):
        logger.info_once(
            "MUSA fused MoE uses the FP8 block GEMV for %s scale blocks at small M.",
            tuple(block_shape),
        )
        return _musa_fp8_block_moe_gemv(
            hidden_states,
            w1,
            w2,
            topk_weights,
            topk_ids,
            w1_scale,
            w2_scale,
            block_shape,
            gemm1_clamp_limit,
            musa_optimization_features,
        )
    backend = MusaFusedMoeBackend.UPSTREAM
    policy = None
    shape = None
    requested_gemv_block = (0, 0)

    # Keep the expensive contract matcher off unrelated MoE calls.  The
    # tensor geometry is the runtime half of the Qwen3.5/3.6 model contract;
    # all non-matching models take the old upstream path.
    qwen35_bf16_decode_gemv = False
    musa_bf16_decode_gemv = False
    if (
        hidden_states.ndim == 2
        and 0 < hidden_states.shape[0] <= 12
        and w1.ndim == 3
        and w1.shape[0] in (256, 257)
        and hidden_states.dtype == torch.bfloat16
        and w1.dtype == torch.bfloat16
        and w2.dtype == torch.bfloat16
    ):
        qwen35_bf16_decode_gemv = _can_use_qwen35_bf16_moe_decode_gemv(
            hidden_states=hidden_states,
            w1=w1,
            w2=w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=activation,
            use_fp8_w8a8=use_fp8_w8a8,
            use_int8_w8a8=use_int8_w8a8,
            use_int8_w8a16=use_int8_w8a16,
            use_int4_w4a16=use_int4_w4a16,
            ocp_mx_scheme=ocp_mx_scheme,
            per_channel_quant=per_channel_quant,
            global_num_experts=global_num_experts,
            expert_map=expert_map,
            w1_scale=w1_scale,
            w2_scale=w2_scale,
            w1_zp=w1_zp,
            w2_zp=w2_zp,
            a1_scale=a1_scale,
            a2_scale=a2_scale,
            w1_bias=w1_bias,
            w2_bias=w2_bias,
        )
        musa_bf16_decode_gemv = _can_use_musa_native_bf16_moe_gemv(
            hidden_states=hidden_states,
            w1=w1,
            w2=w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=activation,
            apply_router_weight_on_input=apply_router_weight_on_input,
            use_fp8_w8a8=use_fp8_w8a8,
            use_int8_w8a8=use_int8_w8a8,
            use_int8_w8a16=use_int8_w8a16,
            use_int4_w4a16=use_int4_w4a16,
            ocp_mx_scheme=ocp_mx_scheme,
            per_channel_quant=per_channel_quant,
            global_num_experts=global_num_experts,
            expert_map=expert_map,
            w1_scale=w1_scale,
            w2_scale=w2_scale,
            w1_zp=w1_zp,
            w2_zp=w2_zp,
            a1_scale=a1_scale,
            a2_scale=a2_scale,
            w1_bias=w1_bias,
            w2_bias=w2_bias,
        )

    # Skip all shape construction and capture queries for unsupported callers
    # and for the explicit rollback path. This wrapper sits on every MoE layer.
    if (
        _MUSA_FUSED_MOE_REQUESTED_BACKEND != MusaFusedMoeBackend.UPSTREAM
        and (use_fp8_w8a8 or qwen35_bf16_decode_gemv or musa_bf16_decode_gemv)
        and not use_int8_w8a8
        and not use_int8_w8a16
        and not use_int4_w4a16
        and ocp_mx_scheme is None
        and (
            _MUSA_FUSED_MOE_REQUESTED_BACKEND != MusaFusedMoeBackend.AUTO
            or (
                hidden_states.dim() == 2
                and w1.dim() == 3
                and w2.dim() == 3
                and topk_ids.dim() == 2
                and has_calibrated_dimensions(
                    local_experts=w1.shape[0],
                    w1_output_size=w1.shape[1],
                    w2_input_size=w2.shape[2],
                    hidden_size=w1.shape[2],
                    top_k=topk_ids.shape[1],
                )
            )
        )
    ):
        device_index = hidden_states.device.index
        if device_index is None:
            try:
                device_index = torch.musa.current_device()
            except Exception:
                device_index = 0
        device_capability, multiprocessor_count = _musa_device_fingerprint(device_index)

        # The policy is calibrated only for S5000/MP31. Other MUSA
        # architectures retain the established upstream implementation.
        if device_capability == (3, 1):
            # The calibrated GEMV sweeps use router weights after the expert
            # projection.  Fail closed for the alternate input-weighting
            # contract until it has its own exact policy key and evidence.
            qwen4_gemv_allowed = w1.dim() != 3 or qwen4_fused_moe_gemv_allowed(
                hidden_size=w1.shape[2],
                intermediate_size=w1.shape[1] // 2,
                block_shape=block_shape,
                musa_optimization_features=musa_optimization_features,
            )
            can_use_gemv = (
                qwen4_gemv_allowed
                and not apply_router_weight_on_input
                and _can_use_musa_native_fp8_moe_gemv(
                    hidden_states=hidden_states,
                    w1=w1,
                    w2=w2,
                    topk_weights=topk_weights,
                    topk_ids=topk_ids,
                    activation=activation,
                    use_fp8_w8a8=use_fp8_w8a8,
                    use_int8_w8a8=use_int8_w8a8,
                    use_int8_w8a16=use_int8_w8a16,
                    use_int4_w4a16=use_int4_w4a16,
                    ocp_mx_scheme=ocp_mx_scheme,
                    per_channel_quant=per_channel_quant,
                    global_num_experts=global_num_experts,
                    expert_map=expert_map,
                    w1_scale=w1_scale,
                    w2_scale=w2_scale,
                    w1_zp=w1_zp,
                    w2_zp=w2_zp,
                    a1_scale=a1_scale,
                    a2_scale=a2_scale,
                    w1_bias=w1_bias,
                    w2_bias=w2_bias,
                )
                or (
                    not apply_router_weight_on_input
                    and (qwen35_bf16_decode_gemv or musa_bf16_decode_gemv)
                )
            )
            can_use_grouped_gemm = _can_use_musa_fp8_moe_grouped_gemm(
                hidden_states=hidden_states,
                w1=w1,
                w2=w2,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                activation=activation,
                apply_router_weight_on_input=apply_router_weight_on_input,
                use_fp8_w8a8=use_fp8_w8a8,
                use_int8_w8a8=use_int8_w8a8,
                use_int8_w8a16=use_int8_w8a16,
                use_int4_w4a16=use_int4_w4a16,
                ocp_mx_scheme=ocp_mx_scheme,
                per_channel_quant=per_channel_quant,
                global_num_experts=global_num_experts,
                expert_map=expert_map,
                w1_scale=w1_scale,
                w2_scale=w2_scale,
                w1_zp=w1_zp,
                w2_zp=w2_zp,
                a1_scale=a1_scale,
                a2_scale=a2_scale,
                block_shape=block_shape,
                w1_bias=w1_bias,
                w2_bias=w2_bias,
            )
            if (
                can_use_gemv
                or can_use_grouped_gemm
                or has_triton_only_calibration(
                    local_experts=w1.shape[0],
                    w1_output_size=w1.shape[1],
                    w2_input_size=w2.shape[2],
                    hidden_size=w1.shape[2],
                    top_k=topk_ids.shape[1],
                )
            ):
                stream_is_capturing = _musa_stream_is_capturing()
                shape = _musa_fused_moe_shape(
                    hidden_states=hidden_states,
                    w1=w1,
                    w2=w2,
                    topk_ids=topk_ids,
                    w1_scale=w1_scale,
                    w2_scale=w2_scale,
                    block_shape=block_shape,
                    activation=activation,
                    expert_map=expert_map,
                    stream_is_capturing=stream_is_capturing,
                    device_capability=device_capability,
                    multiprocessor_count=multiprocessor_count,
                )
                policy = thresholds_for_shape(shape)
                backend = select_fused_moe_backend(
                    shape=shape,
                    num_tokens=hidden_states.shape[0],
                    can_use_gemv=can_use_gemv,
                    can_use_grouped_gemm=can_use_grouped_gemm,
                    stream_is_capturing=stream_is_capturing,
                    requested=_MUSA_FUSED_MOE_REQUESTED_BACKEND,
                    thresholds=policy,
                )
                if backend == MusaFusedMoeBackend.GEMV:
                    requested_gemv_block = _requested_gemv_block(shape)

    # Native GEMV records inside ``fused_experts_impl`` after expanding any
    # per-tensor scales.  Record every other dispatcher outcome here so the
    # opt-in inventory also observes unknown shapes that remain on upstream.
    if backend != MusaFusedMoeBackend.GEMV and _MOE_SHAPE_INVENTORY_ENABLED:
        _maybe_record_deepseek_v4_moe_shape_inventory(
            hidden_states=hidden_states,
            w1=w1,
            w2=w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            w1_scale=w1_scale,
            w2_scale=w2_scale,
            a1_scale=a1_scale,
            a2_scale=a2_scale,
            block_shape=block_shape,
            activation=activation,
            apply_router_weight_on_input=apply_router_weight_on_input,
            use_fp8_w8a8=use_fp8_w8a8,
            use_int8_w8a8=use_int8_w8a8,
            use_int8_w8a16=use_int8_w8a16,
            use_int4_w4a16=use_int4_w4a16,
            ocp_mx_scheme=ocp_mx_scheme,
            per_channel_quant=per_channel_quant,
            global_num_experts=global_num_experts,
        )

    if backend != MusaFusedMoeBackend.UPSTREAM:
        assert policy is not None
        assert shape is not None
        logger.info_once(
            "MUSA fused-MoE dispatcher selected backend=%s policy=%s for "
            "shape=(E=%d,N=%d,K=%d,topk=%d,graph=%s,mp=%d,gemv_block=%s).",
            backend.value,
            policy.source,
            shape.local_experts,
            shape.w1_output_size,
            shape.hidden_size,
            shape.top_k,
            shape.graph_mode,
            shape.multiprocessor_count,
            shape.gemv_block,
        )

    if backend == MusaFusedMoeBackend.GROUPED_GEMM:
        grouped_output = _maybe_musa_fp8_moe_grouped_gemm(
            hidden_states=hidden_states,
            w1=w1,
            w2=w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            inplace=False,
            activation=activation,
            apply_router_weight_on_input=apply_router_weight_on_input,
            use_fp8_w8a8=use_fp8_w8a8,
            use_int8_w8a8=use_int8_w8a8,
            use_int8_w8a16=use_int8_w8a16,
            use_int4_w4a16=use_int4_w4a16,
            ocp_mx_scheme=ocp_mx_scheme,
            per_channel_quant=per_channel_quant,
            global_num_experts=global_num_experts,
            expert_map=expert_map,
            w1_scale=w1_scale,
            w2_scale=w2_scale,
            w1_zp=w1_zp,
            w2_zp=w2_zp,
            a1_scale=a1_scale,
            a2_scale=a2_scale,
            block_shape=block_shape,
            w1_bias=w1_bias,
            w2_bias=w2_bias,
            swiglu_limit=gemm1_clamp_limit,
        )
        if grouped_output is not None:
            return grouped_output
    elif backend == MusaFusedMoeBackend.GEMV:
        gemv_kwargs = {
            "inplace": False,
            "_allow_deepgemm_prefill": False,
            "_swiglu_limit": gemm1_clamp_limit,
        }
        if requested_gemv_block != (0, 0):
            gemv_kwargs["_gemv_block"] = requested_gemv_block
        return fused_experts_impl(
            hidden_states,
            w1,
            w2,
            topk_weights,
            topk_ids,
            activation,
            apply_router_weight_on_input,
            use_fp8_w8a8,
            use_int8_w8a8,
            use_int8_w8a16,
            use_int4_w4a16,
            ocp_mx_scheme,
            per_channel_quant,
            global_num_experts,
            expert_map,
            w1_scale,
            w2_scale,
            w1_zp,
            w2_zp,
            a1_scale,
            a2_scale,
            block_shape,
            w1_bias,
            w2_bias,
            **gemv_kwargs,
        )

    prefer_upstream_qwen_prefill = (
        _MUSA_FUSED_MOE_REQUESTED_BACKEND == MusaFusedMoeBackend.AUTO
        and _is_calibrated_qwen_moe_bf16_prefill_shape(
            hidden_states,
            w1,
            w2,
            topk_weights,
            topk_ids,
            global_num_experts,
        )
        and _can_use_moe_deepgemm_bf16_prefill(
            hidden_states=hidden_states,
            w1=w1,
            w2=w2,
            topk_ids=topk_ids,
            activation=activation,
            apply_router_weight_on_input=apply_router_weight_on_input,
            use_fp8_w8a8=use_fp8_w8a8,
            use_int8_w8a8=use_int8_w8a8,
            use_int8_w8a16=use_int8_w8a16,
            use_int4_w4a16=use_int4_w4a16,
            ocp_mx_scheme=ocp_mx_scheme,
            per_channel_quant=per_channel_quant,
            expert_map=expert_map,
            w1_scale=w1_scale,
            w2_scale=w2_scale,
            a1_scale=a1_scale,
            a2_scale=a2_scale,
            block_shape=block_shape,
            w1_bias=w1_bias,
            w2_bias=w2_bias,
        )
    )
    if prefer_upstream_qwen_prefill:
        logger.info_once(
            "Using the upstream fused MoE path for large BF16 "
            "Qwen3.5/3.6-35B-A3B prefill batches."
        )

    bf16_prefill_candidate = (
        _MUSA_FUSED_MOE_REQUESTED_BACKEND == MusaFusedMoeBackend.AUTO
        and gemm1_clamp_limit is None
        and not prefer_upstream_qwen_prefill
        and not use_fp8_w8a8
        and hidden_states.shape[0] >= _DEEPGEMM_BF16_PREFILL_MIN_TOKENS
        and w1.dim() == 3
        and w1.shape[0] in (256, 257)
    )
    if bf16_prefill_candidate and not _musa_stream_is_capturing():
        bf16_prefill_output = _maybe_moe_deepgemm_bf16_prefill(
            hidden_states=hidden_states,
            w1=w1,
            w2=w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            inplace=False,
            activation=activation,
            apply_router_weight_on_input=apply_router_weight_on_input,
            use_fp8_w8a8=use_fp8_w8a8,
            use_int8_w8a8=use_int8_w8a8,
            use_int8_w8a16=use_int8_w8a16,
            use_int4_w4a16=use_int4_w4a16,
            ocp_mx_scheme=ocp_mx_scheme,
            per_channel_quant=per_channel_quant,
            expert_map=expert_map,
            w1_scale=w1_scale,
            w2_scale=w2_scale,
            a1_scale=a1_scale,
            a2_scale=a2_scale,
            block_shape=block_shape,
            w1_bias=w1_bias,
            w2_bias=w2_bias,
        )
        if bf16_prefill_output is not None:
            return bf16_prefill_output

    # The default-on contiguous DeepGEMM is the large-M/prefill backend of the
    # established base path. Keep it after the small-M auto decision:
    # GEMV wins only in its calibrated decode window; large prefill must not
    # silently fall through to Triton because dispatch now owns this wrapper.
    deepgemm_prefill_candidate = (
        not _env_flag_disabled(_DEEPGEMM_PREFILL_ENV)
        and w1.dim() == 3
        and topk_ids.dim() == 2
        and _moe_deepgemm_prefill_shape_supported(
            hidden_tokens=hidden_states.shape[0],
            local_experts=w1.shape[0],
            w1_output_size=w1.shape[1],
            hidden_size=w1.shape[2],
            top_k=topk_ids.size(1),
            block_shape=block_shape,
            musa_optimization_features=musa_optimization_features,
        )
    )
    if (
        _MUSA_FUSED_MOE_REQUESTED_BACKEND == MusaFusedMoeBackend.AUTO
        and deepgemm_prefill_candidate
        and not _musa_stream_is_capturing()
    ):
        try:
            deepgemm_w1_scale = _maybe_expand_fp8_moe_per_tensor_scale(w1_scale, w1)
            deepgemm_w2_scale = _maybe_expand_fp8_moe_per_tensor_scale(w2_scale, w2)
        except ValueError:
            # Unsupported expansion layouts may still be valid upstream.
            # Preserve their scales so the complete DeepGEMM gate declines.
            deepgemm_w1_scale = w1_scale
            deepgemm_w2_scale = w2_scale
        deepgemm_prefill_output = _maybe_moe_deepgemm_prefill(
            hidden_states=hidden_states,
            w1=w1,
            w2=w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            inplace=False,
            activation=activation,
            apply_router_weight_on_input=apply_router_weight_on_input,
            use_fp8_w8a8=use_fp8_w8a8,
            use_int8_w8a8=use_int8_w8a8,
            use_int8_w8a16=use_int8_w8a16,
            use_int4_w4a16=use_int4_w4a16,
            ocp_mx_scheme=ocp_mx_scheme,
            per_channel_quant=per_channel_quant,
            expert_map=expert_map,
            w1_scale=deepgemm_w1_scale,
            w2_scale=deepgemm_w2_scale,
            a1_scale=a1_scale,
            a2_scale=a2_scale,
            block_shape=block_shape,
            w1_bias=w1_bias,
            w2_bias=w2_bias,
            swiglu_limit=gemm1_clamp_limit,
            musa_optimization_features=musa_optimization_features,
        )
        if deepgemm_prefill_output is not None:
            return deepgemm_prefill_output

    triton_config = (
        triton_config_for_shape(shape, hidden_states.shape[0])
        if backend == MusaFusedMoeBackend.UPSTREAM and shape is not None
        else None
    )
    with _upstream_triton_config_scope(triton_config):
        return _upstream_fused_moe._musa_original_fused_experts_impl(
            hidden_states,
            w1,
            w2,
            topk_weights,
            topk_ids,
            activation,
            apply_router_weight_on_input,
            use_fp8_w8a8,
            use_int8_w8a8,
            use_int8_w8a16,
            use_int4_w4a16,
            ocp_mx_scheme,
            per_channel_quant,
            global_num_experts,
            expert_map,
            w1_scale,
            w2_scale,
            w1_zp,
            w2_zp,
            a1_scale,
            a2_scale,
            block_shape,
            w1_bias,
            w2_bias,
            per_out_ch_quant=per_out_ch_quant,
            gemm1_clamp_limit=gemm1_clamp_limit,
        )


_HOOKS_INSTALLED = False


def _patch_triton_experts_quant_scheme() -> None:
    """Patch the Triton MoE expert class across vLLM fused-MoE layouts."""
    try:
        from vllm.model_executor.layers.fused_moe.experts.triton_moe import (
            TritonExperts,
        )
    except ImportError:
        TritonExperts = getattr(_upstream_fused_moe, "TritonExperts", None)

    if TritonExperts is None:
        logger.warning(
            "Skipping MUSA TritonExperts quant-scheme patch: class not found."
        )
        return

    if getattr(TritonExperts._supports_quant_scheme, "_musa_patched", False):
        return

    upstream_supports_quant_scheme = TritonExperts._supports_quant_scheme

    def supports_quant_scheme(weight_key, activation_key) -> bool:
        # v0.30 accepts refined FP8 block grids (e.g. 64x64 for TP-sharded
        # DeepSeek-V2-Lite). Keep that support alongside the MUSA keys below.
        return upstream_supports_quant_scheme(
            weight_key, activation_key
        ) or _supports_quant_scheme(weight_key, activation_key)

    supports_quant_scheme._musa_patched = True  # type: ignore[attr-defined]
    TritonExperts._supports_quant_scheme = staticmethod(supports_quant_scheme)


def install_hooks() -> None:
    """Install MUSA fused-MoE dispatch and TritonExperts quant-scheme hooks."""
    global _HOOKS_INSTALLED
    if _HOOKS_INSTALLED:
        return
    _upstream_fused_moe.fused_experts_impl = _musa_fused_experts_impl_dispatch
    # Keep the upstream quant keys and extend them with MUSA's supported keys.
    _patch_triton_experts_quant_scheme()
    _HOOKS_INSTALLED = True
