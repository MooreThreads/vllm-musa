# SPDX-License-Identifier: Apache-2.0
"""Load standard AWQ GEMM checkpoints directly into the MUSA Triton W4A16 layout."""

import torch


def _awq_to_sequential(x: torch.Tensor) -> torch.Tensor:
    # Each int32 holds eight output columns. Swap the middle two bytes,
    # then the middle two nibbles per halfword to read lanes 0,4,1,5,2,6,3,7.
    swap = x >> 8
    swap.bitwise_xor_(x).bitwise_and_(0x0000FF00)
    out = x ^ swap
    out.bitwise_xor_(swap.bitwise_left_shift_(8))

    # Only the output and scratch storage are writable. Keep x intact.
    torch.bitwise_right_shift(out, 4, out=swap)
    swap.bitwise_xor_(out).bitwise_and_(0x00F000F0)
    out.bitwise_xor_(swap)
    out.bitwise_xor_(swap.bitwise_left_shift_(4))
    return out


def try_load_awq(layer: torch.nn.Module, kernel: object, pack_order: list[int]) -> bool:
    # These two swaps implement exactly the permutation owned by auto_awq.
    # If the checkpoint convention changes, let the upstream loader handle it.
    if tuple(pack_order) != (0, 4, 1, 5, 2, 6, 3, 7):
        return False

    from vllm.model_executor.kernels.linear.mixed_precision.triton_w4a16 import (
        TritonW4A16LinearKernel,
    )
    from vllm.model_executor.parameter import PackedvLLMParameter
    from vllm.model_executor.utils import replace_parameter

    if type(kernel) is not TritonW4A16LinearKernel:
        return False
    if kernel.config.weight_type.size_bits != 4 or not kernel.config.zero_points:
        return False
    # Transposing a singleton zero-point axis in the generic loader can
    # leave a different (but contiguous) stride on the size-one dimension.
    if min(layer.qzeros.shape) <= 1:
        return False
    if not all(t.is_contiguous() for t in (layer.qweight, layer.qzeros, layer.scales)):
        return False

    # AWQ and Triton both pack N. Keep the same parameter metadata as the
    # standard AWQ -> GPTQ -> Triton conversion, without materializing K x N.
    for name, input_dim in (("qweight", 0), ("qzeros", 1)):
        param = PackedvLLMParameter(
            data=_awq_to_sequential(getattr(layer, name).data),
            input_dim=input_dim,
            output_dim=1 - input_dim,
            packed_dim=0,
            packed_factor=8,
            # replace_parameter keeps the original loader, which may be unset.
            weight_loader=lambda *args, **kwargs: None,
        )
        replace_parameter(layer, name, param)
    return True
