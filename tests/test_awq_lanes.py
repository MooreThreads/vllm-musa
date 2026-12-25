# SPDX-License-Identifier: Apache-2.0
"""CPU-only coverage of packed AWQ conversion. No device or vLLM build required."""

import torch

from vllm_musa.kernels.triton_w4a16 import _awq_to_sequential, try_load_awq


def test_awq_integer_lanes():
    # AWQ stores even columns first, then odd columns. Build the checkpoint
    # independently from logical codes and compare with sequential N packing.
    gen = torch.Generator().manual_seed(460)
    codes = torch.randint(16, (4096, 8), generator=gen, dtype=torch.int32)
    # Include each individual bit, including the sign bit of the packed word.
    bits = torch.eye(8, dtype=torch.int32).repeat(4, 1)
    bits *= torch.tensor([1, 2, 4, 8]).repeat_interleave(8)[:, None]
    codes = torch.cat((codes, bits, torch.zeros_like(bits), torch.full_like(bits, 15)))

    def pack(x):
        shifts = torch.arange(0, 32, 4, dtype=torch.int32)
        return (x << shifts).sum(-1, dtype=torch.int32).view(-1, 8)

    awq = pack(torch.cat((codes[:, ::2], codes[:, 1::2]), dim=1))
    original = awq.clone()
    actual = _awq_to_sequential(awq)
    assert actual.dtype == torch.int32
    assert torch.equal(actual, pack(codes))
    assert torch.equal(awq, original)


def test_other_awq_pack_order_falls_back():
    assert not try_load_awq(torch.nn.Module(), object(), list(range(8)))
