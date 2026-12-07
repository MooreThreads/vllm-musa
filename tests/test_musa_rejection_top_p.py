# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MUSA rejection-sampler top-p mask reference parity test."""

import pytest
import torch
from vllm.platforms import current_platform
from vllm.v1.sample.logits_processor import LogitsProcessors
from vllm.v1.sample.metadata import SamplingMetadata
from vllm.v1.sample.rejection_sampler import apply_sampling_constraints


@pytest.mark.skipif(
    not (
        callable(getattr(current_platform, "is_musa", None))
        and current_platform.is_musa()
    ),
    reason="MUSA rejection sampling uses a platform-specific top-p fallback",
)
def test_musa_rejection_top_p_mask_matches_pytorch_reference() -> None:
    """Keep MUSA rejection sampling off the divergent Triton top-p mask."""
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
    temperature = torch.ones(batch_size, dtype=torch.float32, device=device_type)
    sampling_metadata = SamplingMetadata(
        temperature=temperature,
        all_greedy=False,
        all_random=True,
        top_p=torch.full((batch_size,), top_p, dtype=torch.float32, device=device_type),
        top_k=None,
        generators={},
        max_num_logprobs=None,
        no_penalties=True,
        prompt_token_ids=None,
        frequency_penalties=torch.tensor([]),
        presence_penalties=torch.tensor([]),
        repetition_penalties=torch.tensor([]),
        output_token_ids=[],
        spec_token_ids=[],
        allowed_token_ids_mask=None,
        bad_words_token_ids={},
        logitsprocs=LogitsProcessors(),
    )
    cu_num_draft_tokens = torch.arange(
        num_draft_tokens,
        num_tokens + 1,
        num_draft_tokens,
        dtype=torch.int32,
        device=device_type,
    )

    actual = apply_sampling_constraints(
        target_logits.clone(),
        cu_num_draft_tokens,
        sampling_metadata,
    )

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
