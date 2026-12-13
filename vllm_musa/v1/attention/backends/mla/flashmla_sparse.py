# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MUSA FlashMLA sparse backend shim.

Registers the sparse-MLA backend so the MLA selector can pick it for DSA
(index_topk) models such as GLM-5.2, and routes the sparse FlashMLA ops
(metadata + kernels) from the CUDA `vllm._flashmla_C` path to the MUSA
`flash_mla` library.
"""

from dataclasses import dataclass
from os import getenv

import torch

# MUSA: the upstream sparse backend imports FlashMLA ops from the core module,
# which is backed by the CUDA `vllm._flashmla_C` (not built on MUSA). Rebind
# those names in the core sparse module to the MUSA `flash_mla` equivalents so
# the sparse metadata builder and impl execute on MUSA.
import vllm.v1.attention.backends.mla.flashmla_sparse as _core_sparse
from vllm.config.cache import CacheDType
from vllm.logger import init_logger
from vllm.platforms.interface import DeviceCapability
from vllm.v1.attention.backends.mla.flashmla_sparse import FlashMLASparseBackend
from vllm.v1.attention.backends.mla.sparse_utils import (
    align_blocks_to_rows,
    flat_kv_row_view,
)
from vllm.v1.attention.backends.registry import AttentionBackendEnum, register_backend
from vllm.v1.kv_cache_interface import AttentionSpec, KVQuantMode

from vllm_musa.v1.attention.ops.flashmla import FlashMLASchedMeta as _musa_sched_meta
from vllm_musa.v1.attention.ops.flashmla import (
    flash_mla_sparse_fwd as _musa_flash_mla_sparse_fwd,
)
from vllm_musa.v1.attention.ops.flashmla import (
    flash_mla_with_kvcache as _musa_mla_kvcache,
)
from vllm_musa.v1.attention.ops.flashmla import (
    get_mla_metadata as _musa_get_mla_metadata,
)
from vllm_musa.v1.attention.ops.flashmla import (
    is_flashmla_sparse_supported,
)

logger = init_logger(__name__)


def _is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def _can_use_tilelang_sparse_prefill(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    d_v: int,
    attn_sink: torch.Tensor | None,
    topk_length: torch.Tensor | None,
) -> bool:
    if getenv("VLLM_MUSA_SPARSE_MLA_TILELANG", "1") != "1":
        return False
    if attn_sink is not None:
        return False
    if q.dtype != torch.bfloat16 or kv.dtype != torch.bfloat16:
        return False
    if indices.dtype != torch.int32:
        return False
    if q.dim() != 3 or kv.dim() != 3 or indices.dim() != 3:
        return False
    if q.device != kv.device or q.device != indices.device:
        return False
    if not q.is_contiguous() or not kv.is_contiguous() or not indices.is_contiguous():
        return False
    if indices.shape[1] != 1 or kv.shape[1] != 1:
        return False
    if q.shape[1] <= 0 or (q.shape[0] > 0 and kv.shape[0] <= 0):
        return False
    if q.shape[0] != indices.shape[0] or q.shape[2] != kv.shape[2]:
        return False
    if d_v != 512 or indices.shape[-1] != 2048:
        return False
    tail_dim = q.shape[2] - d_v
    if not _is_power_of_two(tail_dim):
        return False
    if topk_length is not None:
        if topk_length.dtype != torch.int32:
            return False
        if topk_length.device != indices.device:
            return False
        if topk_length.numel() != indices.shape[0] * indices.shape[1]:
            return False
    return True


def _can_use_glm_mate_sparse_prefill(
    is_glm_dsa: bool,
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    d_v: int,
    attn_sink: torch.Tensor | None,
    topk_length: torch.Tensor | None,
) -> bool:
    """Keep the MATE adapter to the validated GLM-5.x prefill contract."""
    return (
        is_glm_dsa
        and _can_use_tilelang_sparse_prefill(
            q, kv, indices, d_v, attn_sink, topk_length
        )
        and q.shape[1] == 64
        and q.shape[2] == 576
        and kv.shape[2] == 576
    )


def _musa_backend_sparse_fwd(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    d_v: int = 512,
    attn_sink: torch.Tensor | None = None,
    topk_length: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    is_glm_dsa: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    sparse_mla_fwd_bf16 = None
    if _can_use_glm_mate_sparse_prefill(
        is_glm_dsa, q, kv, indices, d_v, attn_sink, topk_length
    ):
        logger.info_once("Using GLM DSA MATE sparse-MLA adapter.")
        from vllm_musa.v1.attention.ops.sparse_mla_mate import sparse_mla_fwd_bf16
    elif _can_use_tilelang_sparse_prefill(q, kv, indices, d_v, attn_sink, topk_length):
        # Preserve the pre-existing generic TileLang route for non-GLM MLA
        # models; it has a different implementation contract from MATE v32.
        from vllm_musa.v1.attention.ops.sparse_mla_tilelang import sparse_mla_fwd_bf16

    if sparse_mla_fwd_bf16 is not None:
        # This monkeypatch is private to FlashMLASparseImpl._bf16_flash_mla_kernel,
        # which consumes the output and LSE. Keep the public op on the
        # native flash_mla path so callers that need aux tensors keep that contract.
        result = sparse_mla_fwd_bf16(
            q, kv, indices, sm_scale, d_v=d_v, topk_length=topk_length
        )
        if isinstance(result, tuple):
            result, max_logits, lse = result
        else:
            max_logits = lse = q.new_empty(0)
        if out is not None:
            out.copy_(result)
            result = out
        return result, max_logits, lse

    return _musa_flash_mla_sparse_fwd(
        q=q,
        kv=kv,
        indices=indices,
        sm_scale=sm_scale,
        d_v=d_v,
        attn_sink=attn_sink,
        topk_length=topk_length,
        out=out,
    )


_ORIG_FP8_KV_PAGES = _core_sparse._fp8_kv_pages


def _musa_fp8_kv_pages(
    kv_cache: torch.Tensor, block_size: int
) -> tuple[torch.Tensor, int | None]:
    """Flatten non-contiguous 64-token FP8 sparse MLA caches to row views.

    Upstream short-circuits ``block_size == 64`` assuming contiguous blocks,
    which breaks shared block-outermost (BLHNC/BLNHC) pools where consecutive
    blocks are separated by other layers' pages and ``kv_cache.view(-1, 1, 656)``
    fails on non-contiguous outer strides.
    """
    if block_size == 64 and not kv_cache.is_contiguous():
        rows, block_stride_rows = flat_kv_row_view(kv_cache, block_size)
        return rows.view(-1, 64, rows.shape[-1]), block_stride_rows
    return _ORIG_FP8_KV_PAGES(kv_cache, block_size)


_HOOKS_INSTALLED = False


def install_hooks() -> None:
    """Rebind core sparse FlashMLA ops to MUSA ``flash_mla`` equivalents
    (idempotent)."""
    global _HOOKS_INSTALLED
    if _HOOKS_INSTALLED:
        return
    _core_sparse.get_mla_metadata = _musa_get_mla_metadata
    _core_sparse.flash_mla_sparse_fwd = _musa_backend_sparse_fwd
    _core_sparse.flash_mla_with_kvcache = _musa_mla_kvcache
    _core_sparse.FlashMLASchedMeta = _musa_sched_meta
    _core_sparse._fp8_kv_pages = _musa_fp8_kv_pages
    _HOOKS_INSTALLED = True


@register_backend(AttentionBackendEnum.FLASHMLA_SPARSE)
class MUSAFlashMLASparseBackend(FlashMLASparseBackend):
    @classmethod
    def customize_spec(cls, spec: AttentionSpec) -> AttentionSpec:
        if spec.kv_quant_mode != KVQuantMode.NONE:
            return align_blocks_to_rows(spec, rows=64)
        return super().customize_spec(spec)

    @staticmethod
    def get_builder_cls() -> type["MUSAFlashMLASparseMetadataBuilder"]:
        return MUSAFlashMLASparseMetadataBuilder

    @staticmethod
    def get_impl_cls() -> type["MUSAFlashMLASparseImpl"]:
        return MUSAFlashMLASparseImpl

    @classmethod
    def supports_compute_capability(cls, capability: DeviceCapability) -> bool:
        return capability.major == 3 and is_flashmla_sparse_supported()[0]

    @classmethod
    def supports_combination(
        cls,
        head_size: int,
        dtype: torch.dtype,
        kv_cache_dtype: CacheDType | None,
        block_size: int | None,
        use_mla: bool,
        has_sink: bool,
        use_sparse: bool,
        use_mm_prefix: bool,
        device_capability: DeviceCapability,
    ) -> str | None:
        return is_flashmla_sparse_supported()[1]


@dataclass(kw_only=True)
class MUSAFlashMLASparseMetadata(_core_sparse.FlashMLASparseMetadata):
    pp_topk_rows: torch.Tensor | None = None


class MUSAFlashMLASparseMetadataBuilder(_core_sparse.FlashMLASparseMetadataBuilder):
    metadata_cls = MUSAFlashMLASparseMetadata

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        layers = self.vllm_config.compilation_config.static_forward_context
        self.reads_full_topk = self.use_shardq and any(
            getattr(layers[name].impl, "reads_full_topk", False)
            for name in self.layer_names
        )

    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        metadata = super().build(common_prefix_len, common_attn_metadata, fast_build)
        plan = metadata.shardq
        if self.reads_full_topk and plan is not None:
            plan.attn_metadata.pp_topk_rows = (
                plan.local_token_ids + plan.num_decode_tokens
            )
        return metadata


class MUSAFlashMLASparseImpl(_core_sparse.FlashMLASparseImpl):
    reads_full_topk = False

    def __init__(self, *args, **kwargs):
        from vllm.distributed import get_tensor_model_parallel_world_size

        super().__init__(*args, **kwargs)
        self.use_shardq = (
            self.use_shardq
            and self.kv_cache_dtype == "fp8_ds_mla"
            and self.num_heads * get_tensor_model_parallel_world_size() <= 128
            and self.q_head_size == 576
        )

    def _forward_fp8_kv_mixed_batch(
        self, q, kv_c_and_k_pe_cache, topk_indices, attn_metadata, kernel_metadata=None
    ):
        if self.reads_full_topk and attn_metadata.pp_topk_rows is not None:
            topk_indices = self.topk_indices_buffer.index_select(
                0, attn_metadata.pp_topk_rows
            )
        return super()._forward_fp8_kv_mixed_batch(
            q, kv_c_and_k_pe_cache, topk_indices, attn_metadata, kernel_metadata
        )
