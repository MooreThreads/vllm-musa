# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import contextlib
import math
import threading
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, Any

import torch
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.math_utils import round_up

from vllm_musa.utils.graph import is_current_stream_capturing

if TYPE_CHECKING:
    from vllm.v1.worker.workspace import WorkspaceManager

logger = init_logger(__name__)

_FLASHMLA_IMPORT_ERROR: Exception | None = None
try:
    import flash_mla as _flash_mla
except Exception as exc:
    _FLASHMLA_IMPORT_ERROR = exc
    _flash_mla = None
else:
    _REQUIRED_FLASHMLA_ATTRS = (
        "FlashMLASchedMeta",
        "flash_mla_sparse_fwd",
        "flash_mla_with_kvcache",
        "get_mla_metadata",
    )
    for _attr in _REQUIRED_FLASHMLA_ATTRS:
        if not hasattr(_flash_mla, _attr):
            _FLASHMLA_IMPORT_ERROR = AttributeError(
                f"flash_mla is missing required attribute {_attr!r}"
            )
            _flash_mla = None
            break


def _identity_decorator(func: Callable[..., Any]) -> Callable[..., Any]:
    return func


_MATE_SPARSE_DIRECT_OUT_IMPORT_ERROR: Exception | None = None
_MATE_SPARSE_PACK8_IMPORT_ERROR: Exception | None = None
_mate_skip_kernel_launch_if_dry_run = None
_mate_prep_strided_tensor = None
_mate_validate_prefill_attn_sink = None
_mate_validate_token_lengths = None
_mate_jit_for_tensor_addressing = None
_mate_tensor_byte_span = None
_mate_use_model1_persistence = None
_mate_sparse_pack8_fwd = None
try:
    from mate.api_logging import mate_api as _mate_api
    from mate.execution_context import (
        skip_kernel_launch_if_dry_run as _mate_skip_kernel_launch_if_dry_run,
    )
    from mate.mate_runtime import resolve_num_mps as _mate_resolve_num_mps
    from mate.sparse_mla.tilelang.sparse_mla_index_type import (
        jit_for_tensor_addressing as _mate_jit_for_tensor_addressing,
    )
    from mate.sparse_mla.tilelang.sparse_mla_index_type import (
        tensor_byte_span as _mate_tensor_byte_span,
    )
    from mate.sparse_mla.tilelang.sparse_mla_model1_fwd_pipelined import (
        sparse_attention_fwd_kernel_model1 as _mate_sparse_model1_kernel,
    )
    from mate.sparse_mla.tilelang.sparse_mla_prefill import (
        _use_model1_persistence as _mate_use_model1_persistence,
    )
    from mate.sparse_mla.tilelang.sparse_mla_prefill_common import (
        prepare_sparse_mla_strided_tensor as _mate_prep_strided_tensor,
    )
    from mate.sparse_mla.tilelang.sparse_mla_prefill_common import (
        validate_prefill_attn_sink as _mate_validate_prefill_attn_sink,
    )
    from mate.sparse_mla.tilelang.sparse_mla_prefill_common import (
        validate_token_lengths as _mate_validate_token_lengths,
    )
except Exception as exc:
    # This is an optional private fast path. Missing symbols, shared libraries,
    # or incompatible TileLang/MATE imports must leave the public path usable.
    _MATE_SPARSE_DIRECT_OUT_IMPORT_ERROR = exc
    _mate_api = _identity_decorator
    _mate_resolve_num_mps = None
    _mate_sparse_model1_kernel = None

try:
    from mate.flashmla import (
        flash_mla_sparse_fwd_pack8 as _mate_sparse_pack8_fwd,
    )
except Exception as exc:
    _MATE_SPARSE_PACK8_IMPORT_ERROR = exc
    _mate_sparse_pack8_fwd = None

try:
    import tvm_ffi as _tvm_ffi
except Exception:
    _tvm_ffi = None

try:
    from mate.sparse_mla.tilelang import (
        sparse_mla_decode_scheduled_common as _mate_decode_common,
    )
except Exception:
    _mate_decode_common = None

_MATE_SPARSE_PREFILL_LOG2E = 1.44269504
_PREFILL_COMPRESSED_KV_CACHE_BYTES = 1 << 30  # 1 GiB per forward on this rank

_MATE_SPARSE_DIRECT_OUT_SINK_PARAM_NAMES = (
    "q_handle",
    "kv_handle",
    "indices_handle",
    "output_handle",
    "max_logits_out_handle",
    "lse_handle",
    "topk_length_handle",
    "attn_sink_handle",
    "sm_scale",
    "persistent_blocks",
    "kv_span_bytes",
)
_MATE_SPARSE_DIRECT_OUT_NOSINK_PARAM_NAMES = (
    "q_handle",
    "kv_handle",
    "indices_handle",
    "output_handle",
    "max_logits_out_handle",
    "lse_handle",
    "topk_length_handle",
    "sm_scale",
    "persistent_blocks",
    "kv_span_bytes",
)
_MATE_SPARSE_DIRECT_OUT_RESULT_INDICES = (3, 4, 5)


class _UnavailableFlashMLASchedMeta:
    def __init__(
        self,
        tile_scheduler_metadata: torch.Tensor | None = None,
        num_splits: torch.Tensor | None = None,
    ) -> None:
        self.tile_scheduler_metadata = tile_scheduler_metadata
        self.num_splits = num_splits


FlashMLASchedMeta = (
    _flash_mla.FlashMLASchedMeta
    if _flash_mla is not None
    else _UnavailableFlashMLASchedMeta
)


def _flashmla_unavailable_reason() -> str:
    if _FLASHMLA_IMPORT_ERROR is None:
        return "flash_mla is not available."
    return (
        "flash_mla is not available: "
        f"{type(_FLASHMLA_IMPORT_ERROR).__name__}: {_FLASHMLA_IMPORT_ERROR}"
    )


def _raise_flashmla_unavailable(*_args, **_kwargs):
    raise RuntimeError(_flashmla_unavailable_reason())


def _require_flashmla():
    if _flash_mla is None:
        _raise_flashmla_unavailable()
    return _flash_mla


def _is_flashmla_available() -> tuple[bool, str | None]:
    if _flash_mla is None:
        return False, _flashmla_unavailable_reason()
    return True, None


def is_flashmla_dense_supported() -> tuple[bool, str | None]:
    is_available, reason = _is_flashmla_available()
    if not is_available:
        return False, reason
    if not current_platform.is_musa():
        return False, "FlashMLA Dense is only supported on MUSA devices."
    device_capability = current_platform.get_device_capability()
    if device_capability is None or device_capability[0] != 3:
        return False, "FlashMLA Dense is only supported on MUSA 3.x devices."
    return True, None


def is_flashmla_sparse_supported() -> tuple[bool, str | None]:
    is_available, reason = _is_flashmla_available()
    if not is_available:
        return False, reason
    device_capability = current_platform.get_device_capability()
    if device_capability is None or device_capability[0] != 3:
        return False, "FlashMLA Sparse is only supported on MUSA devices."
    return True, None


def _coerce_flashmla_sched_meta(
    tile_scheduler_metadata: FlashMLASchedMeta | torch.Tensor,
    num_splits: torch.Tensor | None,
) -> FlashMLASchedMeta:
    if isinstance(tile_scheduler_metadata, FlashMLASchedMeta):
        if num_splits is not None:
            tile_scheduler_metadata.num_splits = num_splits
        return tile_scheduler_metadata

    return FlashMLASchedMeta(
        tile_scheduler_metadata=tile_scheduler_metadata,
        num_splits=num_splits,
    )


def get_mla_metadata(*args, **kwargs):
    flash_mla = _require_flashmla()
    return flash_mla.get_mla_metadata(*args, **kwargs)


def shared_decode_plan(key: object, sched_meta: FlashMLASchedMeta) -> FlashMLASchedMeta:
    """The first decode plan seen for ``key`` in the current forward pass.

    Each KV-cache group builds its own plan objects, so same-type layers in
    different groups would each run the tile-scheduler planner. ``key`` must
    hold everything the plan depends on besides the step's lengths (the layer
    type and the cache block sizes).
    """
    from vllm.forward_context import get_forward_context, is_forward_context_available

    if sched_meta is None or not is_forward_context_available():
        return sched_meta
    context = get_forward_context()
    plans = getattr(context, "_musa_decode_plans", None)
    if plans is None:
        plans = {}
        context._musa_decode_plans = plans
    return plans.setdefault(key, sched_meta)


def shared_global_topk(
    key: object, compute: Callable[[], tuple[torch.Tensor, torch.Tensor]]
) -> tuple[torch.Tensor, torch.Tensor]:
    """The global top-k indices and lengths computed first for ``key`` in the
    current forward pass.

    Layers that share an index source and a compressed cache map the same local
    indices through the same block table. ``key`` must identify both, and the
    shared index buffer must not be rewritten between the layers of a key.
    """
    from vllm.forward_context import get_forward_context, is_forward_context_available

    if not is_forward_context_available():
        return compute()
    context = get_forward_context()
    results = getattr(context, "_musa_global_topk", None)
    if results is None:
        results = {}
        context._musa_global_topk = results
    result = results.get(key)
    if result is None:
        result = compute()
        results[key] = result
    return result


def get_prefill_workspace(
    workspace_manager: "WorkspaceManager",
    max_num_batched_tokens: int,
    combined_topk: int,
    kv_shape: tuple[int, int, int],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Place prefill indices and lengths at the front and KV at the workspace tail."""
    idx_dtype = torch.int32
    kv_dtype = torch.bfloat16
    indices_bytes = max_num_batched_tokens * combined_topk * idx_dtype.itemsize
    lens_bytes = max_num_batched_tokens * idx_dtype.itemsize
    kv_bytes = math.prod(kv_shape) * kv_dtype.itemsize
    tail_pad_bytes = max(
        0,
        workspace_manager.current_workspace_usable_bytes()
        - round_up(indices_bytes, 256)
        - round_up(lens_bytes, 256)
        - round_up(kv_bytes, 256),
    )
    indices, lens, _, kv = workspace_manager.get_simultaneous(
        ((max_num_batched_tokens, combined_topk), idx_dtype),
        ((max_num_batched_tokens,), idx_dtype),
        ((tail_pad_bytes,), torch.uint8),
        (kv_shape, kv_dtype),
    )
    return indices, lens, kv


def _tensor_view_signature(
    tensor: torch.Tensor,
) -> tuple[torch.device, torch.dtype, int, tuple[int, ...], tuple[int, ...]]:
    return (
        tensor.device,
        tensor.dtype,
        tensor.data_ptr(),
        tuple(tensor.shape),
        tuple(tensor.stride()),
    )


class CompressedPrefixLease:
    """Zero-allocation lease tracking an unchanged compressed prefix of a KV workspace.

    When multiple attention layers in one forward pass share the same compressed
    KV source and write into the disjoint slice ``kv[:chunk_size, :chunk_N]``
    (while SWA gathers overwrite only ``kv[:chunk_size, chunk_N:]``), consumer
    layers reuse the already-dequantized compressed prefix in place without
    cloning or D2D copying.
    """

    def __init__(self) -> None:
        self.invalidate()

    def invalidate(self) -> None:
        self._signature: tuple[object, ...] | None = None
        # Keep the storage behind `_signature`'s `data_ptr()` alive across layers.
        self._storage_owners: tuple[torch.Tensor, ...] | None = None
        self._prefix_start_offset: int | None = None

    def refresh(
        self,
        key: tuple[str, int, int, int, int],
        kv_prefix: torch.Tensor,
        populate: Callable[[torch.Tensor], None],
        *,
        source_written: bool = False,
        capturing: bool = False,
        prefix_start_offset: int | None = None,
        intervening_high_water: int = 0,
    ) -> bool:
        """Populate ``kv_prefix`` on a miss; return ``True`` when reused in place.

        ``kv_prefix`` must report a non-None byte ``prefix_start_offset`` from the
        start of the shared ``WorkspaceManager`` buffer; missing introspection fails
        closed by repopulating. Any intervening ``get_simultaneous`` call whose byte
        footprint stays at or below ``prefix_start_offset`` leaves ``kv_prefix``
        untouched in place.
        """
        if capturing:
            self.invalidate()
            populate(kv_prefix)
            return False
        signature = (key, _tensor_view_signature(kv_prefix))
        region_untouched = prefix_start_offset is not None and (
            self._prefix_start_offset == prefix_start_offset
            and intervening_high_water <= prefix_start_offset
        )
        if not source_written and region_untouched and self._signature == signature:
            return True
        self.invalidate()
        populate(kv_prefix)
        self._signature = signature
        self._storage_owners = (kv_prefix,)
        self._prefix_start_offset = prefix_start_offset
        return False


def invalidate_prefill_compressed_kv_lease() -> None:
    """Invalidate the active forward pass's in-place compressed KV prefix lease."""
    from vllm.forward_context import get_forward_context, is_forward_context_available

    if not is_forward_context_available():
        return
    context = get_forward_context()
    lease = getattr(context, "_musa_prefill_compressed_kv_lease", None)
    if lease is not None:
        lease.invalidate()


def _consume_workspace_intervening_high_water(
    mgr: Any, kv_prefix: torch.Tensor
) -> tuple[int | None, int]:
    """Read and reset ``mgr.consume_intervening_high_water(kv_prefix)`` when
    available; return ``(None, 0)`` so ``CompressedPrefixLease`` fails closed."""
    consume = getattr(mgr, "consume_intervening_high_water", None)
    if not callable(consume):
        return None, 0
    return consume(kv_prefix)


def shared_prefill_compressed_kv_gather(
    key: tuple[str, int, int, int, int],
    kv_prefix: torch.Tensor,
    populate: Callable[[torch.Tensor], None],
    *,
    in_place_reuse: bool = False,
    source_written: bool = False,
    prefix_start_offset: int | None = None,
    intervening_high_water: int = 0,
) -> None:
    """Reuse compressed KV across same-source consumer layers.

    When ``in_place_reuse=True`` (e.g. a single-chunk prefill step where no
    intervening layer overwrites the workspace region holding ``kv_prefix``),
    reuses ``kv_prefix`` in place via ``CompressedPrefixLease`` with zero extra
    allocation and zero D2D copy. Otherwise falls back to the byte-budgeted
    clone cache for multi-chunk prefill steps.
    """
    from vllm.forward_context import get_forward_context, is_forward_context_available

    if kv_prefix.numel() == 0 or not is_forward_context_available():
        populate(kv_prefix)
        return
    context = get_forward_context()
    if in_place_reuse:
        if prefix_start_offset is None:
            from vllm.v1.worker.workspace import (
                current_workspace_manager,
                is_workspace_manager_initialized,
            )

            if is_workspace_manager_initialized():
                prefix_start_offset, intervening_high_water = (
                    _consume_workspace_intervening_high_water(
                        current_workspace_manager(), kv_prefix
                    )
                )
        lease = getattr(context, "_musa_prefill_compressed_kv_lease", None)
        if lease is None:
            lease = CompressedPrefixLease()
            context._musa_prefill_compressed_kv_lease = lease
        lease.refresh(
            key,
            kv_prefix,
            populate,
            source_written=source_written,
            capturing=is_current_stream_capturing(),
            prefix_start_offset=prefix_start_offset,
            intervening_high_water=intervening_high_water,
        )
        return

    invalidate_prefill_compressed_kv_lease()
    cached = getattr(context, "_musa_prefill_compressed_kv", None)
    source = key[0]
    if cached is None or cached[0] != source:
        cached = (source, {}, _PREFILL_COMPRESSED_KV_CACHE_BYTES)
        context._musa_prefill_compressed_kv = cached
    _, chunks, remaining_bytes = cached
    cache_key = (key, kv_prefix.shape, kv_prefix.dtype, kv_prefix.device)
    cached_kv = chunks.get(cache_key)
    if cached_kv is not None:
        kv_prefix.copy_(cached_kv)
        return

    populate(kv_prefix)
    if kv_prefix.nbytes <= remaining_bytes:
        chunks[cache_key] = kv_prefix.clone()
        context._musa_prefill_compressed_kv = (
            source,
            chunks,
            remaining_bytes - kv_prefix.nbytes,
        )


def _is_musa_tensor(tensor: torch.Tensor) -> bool:
    is_musa = getattr(current_platform, "is_musa", None)
    return bool(callable(is_musa) and is_musa()) and tensor.device.type == "musa"


def _tensors_overlap(left: torch.Tensor, right: torch.Tensor) -> bool:
    if left.device != right.device or left.numel() == 0 or right.numel() == 0:
        return False
    left_start = left.data_ptr()
    left_end = left_start + left.numel() * left.element_size()
    right_start = right.data_ptr()
    right_end = right_start + right.numel() * right.element_size()
    return left_start < right_end and right_start < left_end


def _out_overlaps_inputs(
    out: torch.Tensor,
    *inputs: torch.Tensor | None,
) -> bool:
    return any(
        input_tensor is not None and _tensors_overlap(out, input_tensor)
        for input_tensor in inputs
    )


def _has_mate_sparse_direct_out_helpers() -> bool:
    return (
        _mate_skip_kernel_launch_if_dry_run is not None
        and _mate_prep_strided_tensor is not None
        and _mate_validate_prefill_attn_sink is not None
        and _mate_validate_token_lengths is not None
        and _mate_jit_for_tensor_addressing is not None
        and _mate_tensor_byte_span is not None
    )


def _can_use_sparse_direct_out(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    attn_sink: torch.Tensor | None,
    topk_length: torch.Tensor | None,
    out: torch.Tensor | None,
    d_v: int,
    allow_sparse_direct_out: bool,
) -> bool:
    return (
        allow_sparse_direct_out
        and _MATE_SPARSE_DIRECT_OUT_IMPORT_ERROR is None
        and _mate_resolve_num_mps is not None
        and _mate_sparse_model1_kernel is not None
        and _has_mate_sparse_direct_out_helpers()
        and out is not None
        and topk_length is not None
        and _is_musa_tensor(q)
        and not is_current_stream_capturing()
        and d_v == 512
        and q.ndim == 3
        and q.shape[0] > 0
        and q.shape[1:] == (64, 512)
        and q.dtype == torch.bfloat16
        and q.is_contiguous()
        and out.shape == q.shape
        and out.dtype == q.dtype
        and out.device == q.device
        and out.is_contiguous()
        and kv.ndim == 3
        and kv.shape[1:] == (1, 512)
        and kv.dtype == torch.bfloat16
        and kv.device == q.device
        and kv.is_contiguous()
        and indices.ndim == 3
        and indices.shape[0] == q.shape[0]
        and indices.shape[1] == 1
        and indices.shape[2] % 64 == 0
        and indices.dtype == torch.int32
        and indices.device == q.device
        and indices.is_contiguous()
        and topk_length.shape == (q.shape[0],)
        and topk_length.dtype == torch.int32
        and topk_length.device == q.device
        and (
            attn_sink is None
            or (
                attn_sink.shape == (64,)
                and attn_sink.dtype == torch.float32
                and attn_sink.device == q.device
                and attn_sink.is_contiguous()
            )
        )
        and not _out_overlaps_inputs(
            out,
            q,
            kv,
            indices,
            topk_length,
            attn_sink,
        )
    )


def _resolve_mate_sparse_direct_out_executable(
    adapter: Any, device: torch.device | None = None
) -> Callable[..., Any] | None:
    executable = getattr(adapter, "executable", None)
    if callable(executable):
        return executable
    get_executable = getattr(adapter, "_get_executable", None)
    if callable(get_executable):
        try:
            resolved = get_executable(device)
        except Exception:
            return None
        if callable(resolved):
            return resolved
    return None


@contextlib.contextmanager
def _musa_tvm_ffi_stream_context(device: torch.device) -> Iterator[None]:
    if _tvm_ffi is None or device.type != "musa":
        yield
        return
    device_id = (
        device.index if device.index is not None else torch.musa.current_device()
    )
    raw_stream = torch.musa.current_stream(device_id).musa_stream
    ffi_device = _tvm_ffi.device("ext_dev", device_id)
    with _tvm_ffi.use_raw_stream(ffi_device, int(raw_stream)):
        yield


def _has_expected_mate_sparse_direct_out_abi(
    kernel: Any,
    *,
    has_attn_sink: bool | None = None,
    device: torch.device | None = None,
) -> bool:
    adapter = getattr(kernel, "adapter", None)
    prim_func = getattr(kernel, "prim_func", None)
    params = getattr(prim_func, "params", ())
    param_names = tuple(getattr(param, "name", None) for param in params)
    result_indices = tuple(getattr(adapter, "result_idx", ()))
    if getattr(kernel, "execution_backend", None) != "tvm_ffi":
        return False
    if _resolve_mate_sparse_direct_out_executable(adapter, device) is None:
        return False
    if result_indices != _MATE_SPARSE_DIRECT_OUT_RESULT_INDICES:
        return False
    if has_attn_sink is True:
        return param_names == _MATE_SPARSE_DIRECT_OUT_SINK_PARAM_NAMES
    if has_attn_sink is False:
        return param_names == _MATE_SPARSE_DIRECT_OUT_NOSINK_PARAM_NAMES
    return param_names in (
        _MATE_SPARSE_DIRECT_OUT_SINK_PARAM_NAMES,
        _MATE_SPARSE_DIRECT_OUT_NOSINK_PARAM_NAMES,
    )


@_mate_api
def _flash_mla_sparse_fwd_direct_out(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    attn_sink: torch.Tensor | None,
    topk_length: torch.Tensor,
    out: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    assert _mate_resolve_num_mps is not None
    assert _mate_sparse_model1_kernel is not None
    assert _mate_skip_kernel_launch_if_dry_run is not None
    assert _mate_prep_strided_tensor is not None
    assert _mate_validate_prefill_attn_sink is not None
    assert _mate_validate_token_lengths is not None
    assert _mate_jit_for_tensor_addressing is not None
    assert _mate_tensor_byte_span is not None
    assert _mate_use_model1_persistence is not None

    seq_len, heads, dim = q.shape
    is_persistence = _mate_use_model1_persistence(seq_len, heads, topk_length)
    persistent_blocks = _mate_resolve_num_mps(q.device, None) if is_persistence else 0

    q_norm, _ = _mate_prep_strided_tensor("q", q, multiple=8)
    kv_norm, _ = _mate_prep_strided_tensor("kv", kv, multiple=8)
    indices_norm, _ = _mate_prep_strided_tensor("indices", indices, multiple=8)
    normalized_topk_length = _mate_validate_token_lengths(
        topk_length, seq_len, "topk_length"
    )
    normalized_attn_sink = _mate_validate_prefill_attn_sink(attn_sink, heads)
    has_attn_sink = normalized_attn_sink is not None

    kernel_factory = _mate_jit_for_tensor_addressing(
        _mate_sparse_model1_kernel,
        q_norm,
        kv_norm,
        indices_norm,
    )
    kernel = kernel_factory(
        heads,
        dim,
        kv_group=kv.shape[1],
        is_causal=True,
        threads=640,
        has_attn_sink=has_attn_sink,
        has_topk_length=True,
        is_persistence=is_persistence,
        fused_groups=0,
    )
    if not _has_expected_mate_sparse_direct_out_abi(
        kernel, has_attn_sink=has_attn_sink, device=q.device
    ):
        logger.warning_once(
            "MATE sparse-prefill private ABI does not match expected layout; "
            "using the public FlashMLA path."
        )
        return None

    executable = _resolve_mate_sparse_direct_out_executable(kernel.adapter, q.device)
    if executable is None:
        return None

    max_logits = torch.empty((seq_len, heads), dtype=torch.float32, device=q.device)
    lse = torch.empty((seq_len, heads), dtype=torch.float32, device=q.device)
    if _mate_skip_kernel_launch_if_dry_run():
        return out, max_logits, lse

    runtime_sm_scale = float(sm_scale) * _MATE_SPARSE_PREFILL_LOG2E
    exec_args: list[Any] = [
        q_norm,
        kv_norm,
        indices_norm,
        out,
        max_logits,
        lse,
        normalized_topk_length,
    ]
    if normalized_attn_sink is not None:
        exec_args.append(normalized_attn_sink)
    exec_args.extend(
        (
            runtime_sm_scale,
            int(persistent_blocks),
            int(_mate_tensor_byte_span(kv_norm)),
        )
    )
    with _musa_tvm_ffi_stream_context(q.device):
        if _tvm_ffi is not None and q.device.type == "musa":
            call_args = [
                _tvm_ffi.from_dlpack(arg)
                if isinstance(arg, torch.Tensor) and arg.device.type == "musa"
                else arg
                for arg in exec_args
            ]
        else:
            call_args = exec_args
        executable(*call_args)
    logger.info_once("Using caller-owned output for DeepSeek-V4 MATE sparse prefill.")
    return out, max_logits, lse


def _build_pack8_swa_continuation_inputs(
    q_len: int,
    kv_len: int,
    causal_window: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build per-pack ``(indices, topk_length, row_masks)`` for SWA continuation.

    Query rows ``0..q_len-1`` sit at KV coordinates ``prefix_w..prefix_w+q_len-1``
    where ``prefix_w = kv_len - q_len > 0``; tail padding rows ``q_len..padded_q_len-1``
    have zero row-mask bits so they never read valid keys.
    """
    pack_s = 8
    padded_q_len = round_up(q_len, pack_s)
    packed_seq = padded_q_len // pack_s
    prefix_w = kv_len - q_len
    max_pack_k = min(kv_len, causal_window + pack_s - 1)
    topk = max(64, round_up(max_pack_k, 64))

    pack_ids = torch.arange(packed_seq, dtype=torch.int32, device=device)
    pack_q_starts = pack_ids * pack_s
    pack_q_ends = torch.clamp(pack_q_starts + pack_s - 1, max=q_len - 1)

    pack_kv_starts = torch.clamp(
        prefix_w + pack_q_starts - (causal_window - 1),
        min=0,
    )
    pack_kv_ends = torch.clamp(prefix_w + pack_q_ends, min=0, max=kv_len - 1)
    topk_length = torch.clamp(pack_kv_ends - pack_kv_starts + 1, min=0, max=topk)

    offsets = torch.arange(topk, dtype=torch.int32, device=device)
    kv_pos = pack_kv_starts[:, None] + offsets[None, :]
    valid_col = offsets[None, :] < topk_length[:, None]
    indices_2d = torch.where(
        valid_col,
        kv_pos,
        torch.full_like(kv_pos, -1),
    )

    row_j = torch.arange(pack_s, dtype=torch.int32, device=device)
    q_idx = pack_q_starts[:, None, None] + row_j[None, :, None]
    row_kv_pos = prefix_w + q_idx
    kv_3d = kv_pos[:, None, :]
    bit_valid = (
        valid_col[:, None, :]
        & (q_idx < q_len)
        & (kv_3d <= row_kv_pos)
        & (kv_3d >= row_kv_pos - (causal_window - 1))
    )
    bit_weights = (1 << row_j).to(torch.int32)[None, :, None]
    row_masks_2d = (bit_valid.to(torch.int32) * bit_weights).sum(
        dim=1, dtype=torch.int32
    )
    return (
        indices_2d[:, None, :].contiguous(),
        topk_length.contiguous(),
        row_masks_2d[:, None, :].contiguous(),
    )


def _run_pack8_single_request_swa(
    q: torch.Tensor,
    kv: torch.Tensor,
    sm_scale: float,
    sink_local: torch.Tensor | None,
    out: torch.Tensor,
    *,
    local_heads: int,
    causal_window: int,
    kv_len: int,
) -> None:
    assert _mate_sparse_pack8_fwd is not None
    q_len = int(q.shape[0])
    pad_q = (-q_len) % 8
    q_local = q[:, :local_heads, :].contiguous()
    if pad_q > 0:
        padded_q = torch.zeros(
            (q_len + pad_q, local_heads, 512),
            dtype=q.dtype,
            device=q.device,
        )
        padded_q[:q_len].copy_(q_local)
        q_local = padded_q

    if kv_len == q_len:
        if pad_q > 0:
            kv_contig = torch.zeros(
                (q_len + pad_q, 1, 512),
                dtype=kv.dtype,
                device=kv.device,
            )
            kv_contig[:q_len].copy_(kv[:q_len])
        else:
            kv_contig = kv[:q_len].contiguous()
        indices = None
        topk_length = None
        row_masks = None
    else:
        kv_contig = kv[:kv_len].contiguous()
        indices, topk_length, row_masks = _build_pack8_swa_continuation_inputs(
            q_len=q_len,
            kv_len=kv_len,
            causal_window=causal_window,
            device=q.device,
        )

    result, _, _ = _mate_sparse_pack8_fwd(
        q=q_local,
        kv=kv_contig,
        indices=indices,
        topk_length=topk_length,
        row_masks=row_masks,
        sm_scale=sm_scale,
        d_v=512,
        attn_sink=sink_local,
        causal_window=causal_window,
        compressed_kv_len=0,
        compress_ratio=1,
    )
    out[:, :local_heads, :].copy_(result[:q_len])


def maybe_flash_mla_swa_only_prefill_pack8(
    q: torch.Tensor,
    kv: torch.Tensor,
    sm_scale: float,
    attn_sink: torch.Tensor | None,
    out: torch.Tensor,
    *,
    local_heads: int,
    causal_window: int,
    query_lens: list[int] | tuple[int, ...] | None = None,
    kv_lens: list[int] | tuple[int, ...] | None = None,
) -> bool:
    """Run MATE's H=8 sequence-pack prefill on SWA-only chunks.

    ``flash_mla_sparse_fwd_pack8`` packs 8 adjacent query tokens of 8 local
    heads into one BM64 tile without padding Q/output to 64 heads or running
    ``combine_topk_swa_indices``. Supports:
    - single-request and multi-request prefill chunks (``kv`` shaped either
      ``[kv_len, 1, 512]`` or ``[num_reqs, chunk_M, 512]``),
    - non-multiple-of-8 query lengths via zero-padded tail rows, and
    - chunked-prefill continuations (``kv_len > q_len``) via packed 8-bit
      ``row_masks``.
    """
    if (
        local_heads != 8
        or causal_window <= 0
        or not _is_musa_tensor(q)
        or is_current_stream_capturing()
        or q.ndim != 3
        or q.shape[0] <= 0
        or q.shape[1] < local_heads
        or q.shape[2] != 512
        or q.dtype != torch.bfloat16
        or kv.ndim != 3
        or kv.shape[2] != 512
        or kv.dtype != torch.bfloat16
        or kv.device != q.device
        or out.shape != q.shape
        or out.dtype != q.dtype
        or out.device != q.device
        or (
            attn_sink is not None
            and (
                attn_sink.ndim != 1
                or attn_sink.shape[0] < local_heads
                or attn_sink.dtype != torch.float32
                or attn_sink.device != q.device
            )
        )
        or _out_overlaps_inputs(out, q, kv, attn_sink)
    ):
        return False

    if query_lens is None and kv_lens is None:
        if kv.shape[1] != 1 or kv.shape[0] < q.shape[0]:
            return False
        req_q_lens = [int(q.shape[0])]
        req_kv_lens = [int(kv.shape[0])]
        batched_kv = False
    else:
        if query_lens is None or kv_lens is None or len(query_lens) != len(kv_lens):
            return False
        req_q_lens = [int(v) for v in query_lens]
        req_kv_lens = [int(v) for v in kv_lens]
        if not req_q_lens or sum(req_q_lens) != q.shape[0]:
            return False
        if len(req_q_lens) == 1 and kv.shape[1] == 1 and kv.shape[0] >= req_kv_lens[0]:
            batched_kv = False
        elif kv.shape[0] >= len(req_q_lens) and all(
            0 < q_l <= kv_l <= kv.shape[1] for q_l, kv_l in zip(req_q_lens, req_kv_lens)
        ):
            batched_kv = True
        else:
            return False

    if any(q_l <= 0 or kv_l < q_l for q_l, kv_l in zip(req_q_lens, req_kv_lens)):
        return False

    if _mate_sparse_pack8_fwd is None:
        logger.warning_once(
            "MATE pack8 is unavailable (%s); using sparse prefill.",
            _MATE_SPARSE_PACK8_IMPORT_ERROR,
        )
        return False

    sink_local = attn_sink[:local_heads].contiguous() if attn_sink is not None else None
    q_offset = 0
    for req_idx, (q_len, kv_len) in enumerate(zip(req_q_lens, req_kv_lens)):
        req_q = q[q_offset : q_offset + q_len]
        req_out = out[q_offset : q_offset + q_len]
        req_kv = kv[req_idx, :kv_len].unsqueeze(1) if batched_kv else kv[:kv_len]
        _run_pack8_single_request_swa(
            q=req_q,
            kv=req_kv,
            sm_scale=sm_scale,
            sink_local=sink_local,
            out=req_out,
            local_heads=local_heads,
            causal_window=causal_window,
            kv_len=kv_len,
        )
        q_offset += q_len

    logger.info_once(
        "Using MATE flash_mla_sparse_fwd_pack8 for SWA-only prefill with 8 local heads."
    )
    return True


def flash_mla_sparse_fwd(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    d_v: int = 512,
    attn_sink: torch.Tensor | None = None,
    topk_length: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    allow_sparse_direct_out: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    flash_mla = _require_flashmla()

    if allow_sparse_direct_out and _MATE_SPARSE_DIRECT_OUT_IMPORT_ERROR is not None:
        logger.warning_once(
            "MATE sparse direct-out is unavailable (%s); using the "
            "public FlashMLA path.",
            _MATE_SPARSE_DIRECT_OUT_IMPORT_ERROR,
        )

    can_use_direct_out = _can_use_sparse_direct_out(
        q,
        kv,
        indices,
        attn_sink,
        topk_length,
        out,
        d_v,
        allow_sparse_direct_out,
    )
    if can_use_direct_out:
        assert topk_length is not None
        assert out is not None
        direct_result = _flash_mla_sparse_fwd_direct_out(
            q,
            kv,
            indices,
            sm_scale,
            attn_sink,
            topk_length,
            out,
        )
        if direct_result is not None:
            return direct_result

    result, max_logits, lse = flash_mla.flash_mla_sparse_fwd(
        q=q,
        kv=kv,
        indices=indices,
        sm_scale=sm_scale,
        d_v=d_v,
        attn_sink=attn_sink,
        topk_length=topk_length,
    )
    if out is not None:
        out.copy_(result)
        result = out
    return result, max_logits, lse


_DECODE_OUT_STATE = threading.local()
_DECODE_ALLOC_HOOK_LOCK = threading.Lock()
_DECODE_ALLOC_ACTIVE_COUNT = 0
_DECODE_ALLOC_HOOK_TARGET: Any = None
_ORIG_ALLOCATE_SCHEDULED_DECODE_OUTPUTS: Callable[..., Any] | None = None


def _acquire_decode_alloc_hook() -> bool:
    """Install a ref-counted thread-local wrapper on MATE's decode allocator."""
    global _DECODE_ALLOC_ACTIVE_COUNT
    global _DECODE_ALLOC_HOOK_TARGET
    global _ORIG_ALLOCATE_SCHEDULED_DECODE_OUTPUTS
    if _mate_decode_common is None:
        return False
    with _DECODE_ALLOC_HOOK_LOCK:
        target = _mate_decode_common
        current = getattr(target, "allocate_scheduled_decode_outputs", None)
        if current is None:
            return False
        if not getattr(current, "_musa_thread_local_hook", False):
            orig = current

            def _thread_local_allocate(*args, **kwargs):
                outputs = orig(*args, **kwargs)
                wanted = getattr(_DECODE_OUT_STATE, "pending", None)
                if wanted is not None and len(outputs) == 4:
                    glse, out_partial, own, lse = outputs
                    if (own.shape, own.dtype, own.device) == (
                        wanted.shape,
                        wanted.dtype,
                        wanted.device,
                    ):
                        _DECODE_OUT_STATE.pending = None
                        return glse, out_partial, wanted, lse
                return outputs

            _thread_local_allocate._musa_thread_local_hook = True  # type: ignore[attr-defined]
            _thread_local_allocate._musa_orig_allocate = orig  # type: ignore[attr-defined]
            target.allocate_scheduled_decode_outputs = _thread_local_allocate
            _DECODE_ALLOC_HOOK_TARGET = target
            _ORIG_ALLOCATE_SCHEDULED_DECODE_OUTPUTS = orig
            _DECODE_ALLOC_ACTIVE_COUNT = 1
            return True

        _DECODE_ALLOC_ACTIVE_COUNT += 1
        return True


def _release_decode_alloc_hook() -> None:
    """Restore the unwrapped allocator once all active contexts have exited."""
    global _DECODE_ALLOC_ACTIVE_COUNT
    global _DECODE_ALLOC_HOOK_TARGET
    global _ORIG_ALLOCATE_SCHEDULED_DECODE_OUTPUTS
    with _DECODE_ALLOC_HOOK_LOCK:
        if _DECODE_ALLOC_ACTIVE_COUNT > 0:
            _DECODE_ALLOC_ACTIVE_COUNT -= 1
        if (
            _DECODE_ALLOC_ACTIVE_COUNT == 0
            and _DECODE_ALLOC_HOOK_TARGET is not None
            and _ORIG_ALLOCATE_SCHEDULED_DECODE_OUTPUTS is not None
        ):
            current = getattr(
                _DECODE_ALLOC_HOOK_TARGET, "allocate_scheduled_decode_outputs", None
            )
            if getattr(current, "_musa_thread_local_hook", False):
                _DECODE_ALLOC_HOOK_TARGET.allocate_scheduled_decode_outputs = (
                    _ORIG_ALLOCATE_SCHEDULED_DECODE_OUTPUTS
                )
            _DECODE_ALLOC_HOOK_TARGET = None
            _ORIG_ALLOCATE_SCHEDULED_DECODE_OUTPUTS = None


@contextlib.contextmanager
def _decode_writes_into(
    out: torch.Tensor | None, *inputs: torch.Tensor | None
) -> Iterator[None]:
    """MATE's scheduled sparse decode writes its output into ``out`` instead of a
    buffer of its own when that buffer would have the same shape, dtype and device."""
    # An inner decode must mask the outer buffer even without a usable output.
    previous = getattr(_DECODE_OUT_STATE, "pending", None)
    acquired = (
        out is not None
        and out.is_contiguous()
        and not _out_overlaps_inputs(out, *inputs)
        and _acquire_decode_alloc_hook()
    )
    _DECODE_OUT_STATE.pending = out if acquired else None
    try:
        yield
    finally:
        _DECODE_OUT_STATE.pending = previous
        if acquired:
            _release_decode_alloc_hook()


def flash_mla_with_kvcache(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    block_table: torch.Tensor | None,
    cache_seqlens: torch.Tensor | None,
    head_dim_v: int,
    tile_scheduler_metadata: FlashMLASchedMeta | torch.Tensor,
    num_splits: torch.Tensor | None = None,
    softmax_scale: float | None = None,
    causal: bool = False,
    is_fp8_kvcache: bool = False,
    indices: torch.Tensor | None = None,
    attn_sink: torch.Tensor | None = None,
    extra_k_cache: torch.Tensor | None = None,
    extra_indices_in_kvcache: torch.Tensor | None = None,
    topk_length: torch.Tensor | None = None,
    extra_topk_length: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    flash_mla = _require_flashmla()
    scheduler_metadata = _coerce_flashmla_sched_meta(
        tile_scheduler_metadata, num_splits
    )
    with _decode_writes_into(
        out,
        q,
        k_cache,
        indices,
        attn_sink,
        extra_k_cache,
        extra_indices_in_kvcache,
        topk_length,
        extra_topk_length,
    ):
        result, softmax_lse = flash_mla.flash_mla_with_kvcache(
            q=q,
            k_cache=k_cache,
            block_table=block_table,
            cache_seqlens=cache_seqlens,
            head_dim_v=head_dim_v,
            tile_scheduler_metadata=scheduler_metadata,
            num_splits=None,
            softmax_scale=softmax_scale,
            causal=causal,
            is_fp8_kvcache=is_fp8_kvcache,
            indices=indices,
            attn_sink=attn_sink,
            extra_k_cache=extra_k_cache,
            extra_indices_in_kvcache=extra_indices_in_kvcache,
            topk_length=topk_length,
            extra_topk_length=extra_topk_length,
        )
    if out is not None and (result.data_ptr(), result.shape) != (
        out.data_ptr(),
        out.shape,
    ):
        out.copy_(result)
        result = out
    return result, softmax_lse


def get_mla_metadata_dense_fp8(
    cache_seqlens: torch.Tensor,
    num_q_tokens_per_head_k: int,
    num_heads_k: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if _flash_mla is None:
        _raise_flashmla_unavailable()
    scheduler_metadata, _ = get_mla_metadata(
        cache_seqlens,
        num_q_tokens_per_head_k,
        num_heads_k,
        is_fp8_kvcache=True,
    )
    if (
        scheduler_metadata.tile_scheduler_metadata is None
        or scheduler_metadata.num_splits is None
    ):
        raise RuntimeError("FlashMLA FP8 decode metadata was not initialized.")
    return scheduler_metadata.tile_scheduler_metadata, scheduler_metadata.num_splits


def flash_mla_with_kvcache_fp8(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    head_dim_v: int,
    tile_scheduler_metadata: torch.Tensor,
    num_splits: torch.Tensor,
    softmax_scale: float | None = None,
    causal: bool = False,
    descale_q: torch.Tensor | None = None,
    descale_k: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if descale_q is not None or descale_k is not None:
        raise NotImplementedError(
            "MUSA FlashMLA FP8 dense path does not support explicit descale tensors."
        )
    return flash_mla_with_kvcache(
        q=q,
        k_cache=k_cache,
        block_table=block_table,
        cache_seqlens=cache_seqlens,
        head_dim_v=head_dim_v,
        tile_scheduler_metadata=FlashMLASchedMeta(
            tile_scheduler_metadata=tile_scheduler_metadata,
            num_splits=num_splits,
        ),
        num_splits=num_splits,
        softmax_scale=softmax_scale,
        causal=causal,
        is_fp8_kvcache=True,
    )
