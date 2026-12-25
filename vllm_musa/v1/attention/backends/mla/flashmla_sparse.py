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
from vllm.config import get_current_vllm_config
from vllm.config.cache import CacheDType
from vllm.logger import init_logger
from vllm.platforms.interface import DeviceCapability
from vllm.v1.attention.backends.mla.flashmla_sparse import FlashMLASparseBackend
from vllm.v1.attention.backends.registry import AttentionBackendEnum, register_backend

from vllm_musa.optimization_contract import OptimizationFeature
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
            # FlashMLASparseImpl._bf16_flash_mla_kernel slices
            # lse[:, :actual_num_heads], which requires a 2D tensor rather
            # than a 1D (0,) tensor; (0, num_heads) allocates zero bytes
            # while remaining 2D-sliceable.
            max_logits = lse = q.new_empty((0, q.shape[1]))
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


_HOOKS_INSTALLED = False


def install_hooks() -> None:
    """Install the MUSA sparse FlashMLA and ShardQ output operations."""
    global _HOOKS_INSTALLED
    if _HOOKS_INSTALLED:
        return
    from vllm.model_executor.layers.attention import mla_attention

    from vllm_musa.v1.attention.ops.shardq import unshard_out

    mla_attention.unshard_out = unshard_out
    _core_sparse.get_mla_metadata = _musa_get_mla_metadata
    _core_sparse.flash_mla_sparse_fwd = _musa_backend_sparse_fwd
    _core_sparse.flash_mla_with_kvcache = _musa_mla_kvcache
    _core_sparse.FlashMLASchedMeta = _musa_sched_meta
    _HOOKS_INSTALLED = True


@register_backend(AttentionBackendEnum.FLASHMLA_SPARSE)
class MUSAFlashMLASparseBackend(FlashMLASparseBackend):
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
    head_major_output: bool = False


class MUSAFlashMLASparseMetadataBuilder(_core_sparse.FlashMLASparseMetadataBuilder):
    metadata_cls = MUSAFlashMLASparseMetadata

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        layers = self.vllm_config.compilation_config.static_forward_context
        self.head_major_output = (
            self.use_shardq
            and self.vllm_config.attention_config.sparse_mla_head_major_output
        )
        self.reads_full_topk = self.use_shardq and any(
            getattr(layers[name].impl, "reads_full_topk", False)
            for name in self.layer_names
        )

    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        metadata = super().build(common_prefix_len, common_attn_metadata, fast_build)
        plan = metadata.shardq
        if plan is not None:
            plan.attn_metadata.head_major_output = self.head_major_output
            if self.reads_full_topk:
                plan.attn_metadata.pp_topk_rows = (
                    plan.local_token_ids + plan.num_decode_tokens
                )
        return metadata


class MUSAFlashMLASparseImpl(_core_sparse.FlashMLASparseImpl):
    reads_full_topk = False

    def __init__(self, *args, **kwargs):
        from vllm.distributed import get_tensor_model_parallel_world_size

        super().__init__(*args, **kwargs)
        config = get_current_vllm_config().attention_config
        contract = self._musa_optimization_contract
        self.pack_mla_weights = config.sparse_mla_pack_weights and contract.prefers(
            OptimizationFeature.SPARSE_MLA_PACK_WEIGHTS
        )
        self.direct_v_up = config.sparse_mla_direct_v_up and contract.prefers(
            OptimizationFeature.SPARSE_MLA_DIRECT_V_UP
        )
        self.pack_decode_query = (
            config.sparse_mla_pack_decode_query
            and contract.prefers(OptimizationFeature.SPARSE_MLA_PACK_DECODE_QUERY)
            and self.kv_cache_dtype == "fp8_ds_mla"
            and self.qk_rope_head_dim > 0
        )
        self.use_shardq = (
            self.use_shardq
            and self.kv_cache_dtype == "fp8_ds_mla"
            and self.num_heads * get_tensor_model_parallel_world_size() <= 128
            and self.q_head_size == 576
        )

    def forward_mqa(self, q, kv_c_and_k_pe_cache, attn_metadata, layer):
        if (
            self.pack_decode_query
            and isinstance(q, tuple)
            and not attn_metadata.num_prefills
        ):
            from vllm_musa.v1.attention.ops.pack_sparse_query import pack_query

            nope, rope = q
            heads = nope.size(1)
            # DCP needs LSE in the original head layout.
            padded = (
                heads
                if self.need_to_return_lse_for_decode
                else self.fp8_decode_padded_heads
            )
            q = pack_query(nope, rope, padded)
            out, lse = super().forward_mqa(q, kv_c_and_k_pe_cache, attn_metadata, layer)
            return out[:, :heads], lse
        return super().forward_mqa(q, kv_c_and_k_pe_cache, attn_metadata, layer)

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
