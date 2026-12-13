# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MATE-backed W4A16 mixed-precision linear kernel for vLLM-MUSA.

Registration runs through ``vllm_musa.model_executor.kernels.linear.mixed_precision``,
invoked from ``vllm_musa.model_executor.register_model_executor_adapters()``.
Upstream selects W4A16 kernels through the ``MPLinearKernel`` ABC, keeping
``TritonW4A16LinearKernel`` registered behind ``MateW4A16LinearKernel`` for
configurations outside MATE's Marlin constraints.

Load-bearing invariants:
* ``can_implement`` requires ``act_type == torch.float16``, ``group_size == 128``,
  and ``K % 256 == 0`` because MATE's K256 mainloop tile pairs two K128 scale
  blocks over ``int4 x fp16`` SQMMA.
* ``process_weights_after_loading`` replaces the packed checkpoint buffers in
  place with MATE's repacked frame tensors so only one weight layout stays
  resident in device memory.
* ``apply_weights`` has no Python branch on ``M``; decode and prefill share one
  entry point and remain trace-safe under ``torch.compile``.
* ``g_idx`` / ``desc_act`` checkpoints materialize the activation-order
  permutation into the prepared frame at load time.
"""

from __future__ import annotations

import torch
from mate.marlin import (
    apply_gptq_marlin_linear,
    prepare_w4a16_from_gptq_frame,
    unpack_zero_points,
)
from torch.nn import Parameter
from vllm.model_executor.kernels.linear.mixed_precision.MPLinearKernel import (
    MPLinearKernel,
    MPLinearLayerConfig,
)
from vllm.scalar_type import scalar_types

MARLIN_GROUP_SIZE = 128
SUPPORTED_WEIGHT_TYPES = (scalar_types.uint4, scalar_types.uint4b8)


def _packed_zero_point_dim(shape: tuple[int, ...], num_groups: int, size_n: int) -> int:
    """Identify which axis packs 8 N-nibbles per 32-bit zero-point word.

    GPTQ checkpoints store ``(num_groups, N // 8)`` while vLLM's AWQ-to-standard
    conversion produces ``(N // 8, num_groups)``.
    """
    if shape == (num_groups, size_n // 8):
        return 1
    if shape == (size_n // 8, num_groups):
        return 0
    raise ValueError(
        f"zero points of shape {shape} are neither (num_groups, N/8)="
        f"{(num_groups, size_n // 8)} nor (N/8, num_groups)="
        f"{(size_n // 8, num_groups)} for N={size_n}, K/groups={num_groups}"
    )


class MateW4A16LinearKernel(MPLinearKernel):
    """W4A16 GEMM served by MATE's dense Marlin-class kernel on mp_31."""

    @classmethod
    def get_min_capability(cls) -> int:
        return 31

    @classmethod
    def can_implement(cls, c: MPLinearLayerConfig) -> tuple[bool, str | None]:
        if c.act_type != torch.float16:
            return (
                False,
                "MATE W4A16 needs an fp16 activation: the atom is int4 x fp16 SQMMA",
            )
        if c.weight_type not in SUPPORTED_WEIGHT_TYPES:
            return False, f"unsupported weight type {c.weight_type}"
        if c.group_size != MARLIN_GROUP_SIZE:
            return (
                False,
                "MATE's K256 tile holds two K128 weight-scale blocks, so group size "
                f"is structurally 128, not {c.group_size}",
            )
        if c.partition_weight_shape[0] % 256:
            return (
                False,
                "MATE's K256 mainloop tile needs K % 256 == 0 (group 128 x two scale "
                f"blocks), got K={c.partition_weight_shape[0]}",
            )
        if c.out_type not in (None, torch.float16, torch.bfloat16):
            return False, f"unsupported output type {c.out_type}"
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        """Prepare MATE's W4A16 frame and replace pre-repack parameters in place."""
        c = self.config
        size_k, size_n = c.partition_weight_shape

        # Read zero points only when the config declares asymmetric quantization
        # (e.g. AWQ uint4 with zero_points=True); symmetric auto_gptq checkpoints
        # register a dummy qzeros buffer with zero_points=False.
        zero_points = None
        if c.zero_points:
            assert self.w_zp_name is not None
            num_groups = size_k // c.group_size
            zp = getattr(layer, self.w_zp_name)
            packed_dim = _packed_zero_point_dim(tuple(zp.shape), num_groups, size_n)
            zero_points = unpack_zero_points(zp, num_groups, size_n, packed_dim)

        # Read g_idx only when c.has_g_idx is True; non-desc_act GPTQ layers
        # still allocate an uninitialized g_idx parameter.
        g_idx = None
        if self.w_gidx_name is not None and c.has_g_idx:
            g_idx = getattr(layer, self.w_gidx_name)

        prepared = prepare_w4a16_from_gptq_frame(
            getattr(layer, self.w_q_name),
            getattr(layer, self.w_s_name),
            zero_points,
            size_k=size_k,
            size_n=size_n,
            group_size=c.group_size,
            g_idx=g_idx,
        )
        self._frame = prepared

        setattr(
            layer,
            self.w_q_name,
            Parameter(prepared.weight_b.contiguous(), requires_grad=False),
        )
        setattr(
            layer,
            self.w_s_name,
            Parameter(prepared.scale_b.contiguous(), requires_grad=False),
        )
        if prepared.zero_points_b is not None and self.w_zp_name is not None:
            setattr(
                layer,
                self.w_zp_name,
                Parameter(prepared.zero_points_b.contiguous(), requires_grad=False),
            )

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Execute decode and prefill through MATE's unified Marlin entry point."""
        del layer
        pre = self._frame
        out = apply_gptq_marlin_linear(x, pre, bias=bias)
        return pre.unpad_output(out)
