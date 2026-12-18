# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MUSA rejection-sampler top-p mask reference parity test."""

import numpy as np
import pytest


def test_musa_rejection_top_p_mask_matches_pytorch_reference() -> None:
    """Keep MUSA rejection sampling off the divergent Triton top-p mask."""
    pytest.importorskip("torchada")
    import torch
    from vllm.platforms import current_platform
    from vllm.v1.worker.gpu.sample.states import SamplingStates

    from vllm_musa.v1.sample.topk_topp_sampler import install_hooks

    if not current_platform.is_musa():
        pytest.skip("requires a MUSA device")
    current_platform.import_kernels()
    device_type = current_platform.device_type
    vocab_size = 100
    batch_size = 100
    num_draft_tokens = 3
    num_tokens = batch_size * num_draft_tokens
    top_p = 0.5

    generator = torch.Generator(device=device_type).manual_seed(0)
    target_logits = torch.randn(
        (num_tokens, vocab_size),
        generator=generator,
        device=device_type,
    )
    install_hooks()
    states = SamplingStates(batch_size, vocab_size)
    states.top_p.np.fill(top_p)
    states.top_p.copy_to_uva()
    mapping = np.arange(batch_size, dtype=np.int32)
    expanded = torch.as_tensor(np.repeat(mapping, num_draft_tokens), device=device_type)
    actual = states.apply_top_k_top_p(target_logits.clone(), expanded, mapping)

    logits_sort, logits_idx = target_logits.sort(dim=-1, descending=False)
    probs_sum = logits_sort.softmax(dim=-1).cumsum(dim=-1)
    top_p_mask = probs_sum <= 1 - top_p
    top_p_mask[:, -1] = False
    logits_sort.masked_fill_(top_p_mask, -float("inf"))
    expected = target_logits.clone().scatter_(
        dim=-1,
        index=logits_idx,
        src=logits_sort,
    )

    assert torch.equal(torch.isfinite(actual), torch.isfinite(expected))
