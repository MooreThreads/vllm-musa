# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MUSA CAR-RMSNorm fused custom-op bindings.

This module exposes opaque custom ops to Inductor and routes runtime execution
to the MUSA JIT fused custom-allreduce + RMSNorm implementations. The graph-level
ABIs return both the RMSNorm output and the tensor preserved for downstream graph
users: all-reduced tensor for the no-residual path; residual output plus raw
all-reduced tensor for the residual path.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.distributed as dist
import vllm.ir.ops
from vllm.logger import init_logger
from vllm.utils.torch_utils import direct_register_custom_op

from vllm_musa.distributed.device_communicators.musa_jit_custom_all_reduce import (
    get_musa_jit_custom_allreduce_comm,
)

logger = init_logger(__name__)


def _collective_all_reduce_fallback(
    comm: Any, input: torch.Tensor
) -> torch.Tensor | None:
    if getattr(comm, "_IS_CAPTURING", False):
        return None
    contig = input.contiguous().clone()
    custom_ar = getattr(comm, "custom_all_reduce", None)
    if callable(custom_ar):
        reduced = custom_ar(contig)
        if reduced is not None:
            return reduced
    try:
        from vllm.distributed.communication_op import tensor_model_parallel_all_reduce
        from vllm.distributed.parallel_state import model_parallel_is_initialized

        if model_parallel_is_initialized():
            return tensor_model_parallel_all_reduce(contig)
    except Exception:
        pass
    device_group = getattr(comm, "device_group", None)
    if device_group is not None:
        dist.all_reduce(contig, group=device_group)
        return contig
    return None


def _musa_fused_allreduce_rms_norm_impl(
    input: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    comm_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Runtime implementation: use the registered MUSA JIT fused kernel."""
    comm = get_musa_jit_custom_allreduce_comm(comm_id)
    result = comm.fused_allreduce_rmsnorm(input, weight, float(eps))
    if result is not None:
        return result
    reduced = _collective_all_reduce_fallback(comm, input)
    if reduced is not None:
        rms = vllm.ir.ops.rms_norm(reduced, weight, float(eps))
        return rms, reduced
    raise RuntimeError(
        "MUSA fused allreduce-rmsnorm requires the registered communicator "
        "to accept this tensor for fused custom all-reduce + RMSNorm"
    )


def _musa_fused_allreduce_rms_norm_fake(
    input: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    comm_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    del weight, eps, comm_id
    return torch.empty_like(input), torch.empty_like(input)


def _musa_fused_allreduce_residual_rms_norm_impl(
    input: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    comm_id: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Runtime implementation: use the registered MUSA JIT residual fused kernel."""
    comm = get_musa_jit_custom_allreduce_comm(comm_id)
    result = comm.fused_allreduce_residual_rmsnorm(input, residual, weight, float(eps))
    if result is not None:
        return result
    reduced = _collective_all_reduce_fallback(comm, input)
    if reduced is not None:
        rms, residual_out = vllm.ir.ops.fused_add_rms_norm(
            reduced.clone(), residual.clone(), weight, float(eps)
        )
        return rms, residual_out, reduced
    reason_fn = getattr(comm, "reject_fused_allreduce_residual_rmsnorm_reason", None)
    reason = (
        reason_fn(input, residual, weight)
        if callable(reason_fn)
        else "registered communicator did not provide a rejection reason"
    )
    raise RuntimeError(
        "MUSA fused allreduce-residual-rmsnorm requires the registered "
        "communicator to accept these tensors for fused custom all-reduce + "
        f"residual + RMSNorm; rejection reason: {reason}"
    )


def _musa_fused_allreduce_residual_rms_norm_no_raw_impl(
    input: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    comm_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Runtime implementation for residual fused kernel without raw CAR output."""
    comm = get_musa_jit_custom_allreduce_comm(comm_id)
    result = comm.fused_allreduce_residual_rmsnorm_no_raw(
        input, residual, weight, float(eps)
    )
    if result is not None:
        return result
    reduced = _collective_all_reduce_fallback(comm, input)
    if reduced is not None:
        rms, residual_out = vllm.ir.ops.fused_add_rms_norm(
            reduced, residual.clone(), weight, float(eps)
        )
        return rms, residual_out
    reason_fn = getattr(comm, "reject_fused_allreduce_residual_rmsnorm_reason", None)
    reason = (
        reason_fn(input, residual, weight)
        if callable(reason_fn)
        else "registered communicator did not provide a rejection reason"
    )
    raise RuntimeError(
        "MUSA fused allreduce-residual-rmsnorm no-raw requires the registered "
        "communicator to accept these tensors for fused custom all-reduce + "
        f"residual + RMSNorm; rejection reason: {reason}"
    )


def _musa_fused_allreduce_residual_rms_norm_fake(
    input: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    comm_id: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del residual, weight, eps, comm_id
    return torch.empty_like(input), torch.empty_like(input), torch.empty_like(input)


def _musa_fused_allreduce_residual_rms_norm_no_raw_fake(
    input: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    comm_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    del residual, weight, eps, comm_id
    return torch.empty_like(input), torch.empty_like(input)


try:
    direct_register_custom_op(
        op_name="musa_fused_allreduce_rms_norm",
        op_func=_musa_fused_allreduce_rms_norm_impl,
        fake_impl=_musa_fused_allreduce_rms_norm_fake,
    )
except RuntimeError as exc:
    # The module can be imported more than once in plugin-heavy processes.
    if "musa_fused_allreduce_rms_norm" not in str(exc):
        raise
    logger.debug("MUSA fused allreduce-rmsnorm custom op already registered")


try:
    direct_register_custom_op(
        op_name="musa_fused_allreduce_residual_rms_norm",
        op_func=_musa_fused_allreduce_residual_rms_norm_impl,
        fake_impl=_musa_fused_allreduce_residual_rms_norm_fake,
    )
except RuntimeError as exc:
    # The module can be imported more than once in plugin-heavy processes.
    if "musa_fused_allreduce_residual_rms_norm" not in str(exc):
        raise
    logger.debug("MUSA fused allreduce-residual-rmsnorm custom op already registered")


try:
    direct_register_custom_op(
        op_name="musa_fused_allreduce_residual_rms_norm_no_raw",
        op_func=_musa_fused_allreduce_residual_rms_norm_no_raw_impl,
        fake_impl=_musa_fused_allreduce_residual_rms_norm_no_raw_fake,
    )
except RuntimeError as exc:
    # The module can be imported more than once in plugin-heavy processes.
    if "musa_fused_allreduce_residual_rms_norm_no_raw" not in str(exc):
        raise
    logger.debug(
        "MUSA fused allreduce-residual-rmsnorm no-raw custom op already registered"
    )


def musa_fused_allreduce_rms_norm(
    input: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    comm_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.ops.vllm.musa_fused_allreduce_rms_norm(
        input,
        weight,
        eps,
        comm_id,
    )


def musa_fused_allreduce_residual_rms_norm(
    input: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    comm_id: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return torch.ops.vllm.musa_fused_allreduce_residual_rms_norm(
        input,
        residual,
        weight,
        eps,
        comm_id,
    )


def musa_fused_allreduce_residual_rms_norm_no_raw(
    input: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    comm_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.ops.vllm.musa_fused_allreduce_residual_rms_norm_no_raw(
        input,
        residual,
        weight,
        eps,
        comm_id,
    )
