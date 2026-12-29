# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
from typing import Any

import numpy as np
import torch
import vllm.v1.sample.ops.topk_topp_sampler as vllm_topk_topp_sampler
import vllm.v1.worker.gpu.sample.sampler as vllm_worker_sampler
import vllm.v1.worker.gpu.sample.states as vllm_worker_states
from vllm.config.model import LogprobsMode
from vllm.platforms import current_platform
from vllm.v1.worker.gpu.sample.logits_processor.interface import LogitsContext

from vllm_musa import _custom_ops as _ops
from vllm_musa.optimization_contract import (
    OptimizationFeature,
    prefers_optimization,
)

_upstream_apply_top_k_top_p = vllm_topk_topp_sampler.apply_top_k_top_p

_SAMPLING_EPS = 1e-5
_MUSA_QWEN_SAMPLER_VOCAB_SIZES = frozenset((151936, 152064, 248320))
# Below this batch size the probability-domain radix mask is still cheaper than
# the logits-domain kernel; the crossover measured on MTT S5000 at
# vocab=248320 is 32 rows (0.67 vs 0.97 ms) and 128 rows (1.74 vs 1.31 ms).
_QWEN_NATIVE_LOGITS_MASK_MIN_ROWS = 64
# A top-p-only row cannot cache survivors, so each radix level rescans the whole
# vocabulary. That is a win from 128 rows (1.52x, 1.68x at 256) and a loss at or
# below 64 rows (0.98x at 64, 0.32x at 16), where one block per row leaves the
# device idle and the sort path hides better in the launch.
_QWEN_NATIVE_TOPP_ONLY_MIN_ROWS = 128


def _is_qwen_sampler_vocab(logits: torch.Tensor) -> bool:
    """Limit scalar sampler specializations to validated Qwen vocabularies."""
    return logits.ndim == 2 and logits.shape[1] in _MUSA_QWEN_SAMPLER_VOCAB_SIZES


def _is_uniform_top_k_50(top_k: np.ndarray) -> bool:
    """Whether existing CPU sampling state selects the k=50 specialization."""
    return top_k.size > 0 and bool(np.all(top_k == 50))


def _uniform_active_min_p(min_p: np.ndarray) -> float | None:
    """Return a uniform active min-p value from the existing CPU state."""
    if min_p.size == 0 or not bool(np.all(min_p == min_p[0])):
        return None
    value = float(min_p[0])
    return value if value != 0.0 else None


def is_musa_tensor(tensor: torch.Tensor) -> bool:
    return tensor.device.type == "musa"


def _squeeze_filter_tensor(value: torch.Tensor | None) -> torch.Tensor | None:
    if value is None:
        return None
    if value.ndim > 1 and value.shape[-1] == 1:
        value = value.squeeze(-1)
    return value.contiguous()


def sample_from_probs(
    probs: torch.Tensor,
    top_k: torch.Tensor | int | None,
    top_p: torch.Tensor | float | None,
    min_p: torch.Tensor | float | None = None,
) -> torch.Tensor:
    top_k = _squeeze_filter_tensor(top_k) if isinstance(top_k, torch.Tensor) else top_k
    top_p = _squeeze_filter_tensor(top_p) if isinstance(top_p, torch.Tensor) else top_p
    min_p = _squeeze_filter_tensor(min_p) if isinstance(min_p, torch.Tensor) else min_p

    # Sampling metadata already uses valid sentinel values for inactive
    # filters (vocab_size, 1.0, and 0.0). Keep those tensors on device and let
    # the native sampler consume them instead of calling .item(), which
    # synchronizes the host with the preceding decode graph.
    use_top_k = top_k is not None
    use_top_p = top_p is not None
    use_min_p = min_p is not None

    if use_min_p:
        if use_top_k:
            probs = _ops.top_k_renorm_probs(probs, top_k)
        if use_top_p:
            probs = _ops.top_p_renorm_probs(probs, top_p)
        return _ops.min_p_sampling_from_probs(probs, min_p).long().view(-1)

    if use_top_k and use_top_p:
        return (
            _ops.top_k_top_p_sampling_from_probs(
                probs, top_k, top_p, filter_apply_order="joint"
            )
            .long()
            .view(-1)
        )

    if use_top_k:
        return (
            _ops.top_k_top_p_sampling_from_probs(
                probs, top_k, 1.0, filter_apply_order="joint"
            )
            .long()
            .view(-1)
        )

    if use_top_p:
        return _ops.top_p_sampling_from_probs(probs, top_p).long().view(-1)

    return _ops.top_p_sampling_from_probs(probs, 1.0).long().view(-1)


def sample_from_logits(
    logits: torch.Tensor,
    top_k: torch.Tensor | int | None,
    top_p: torch.Tensor | float | None,
    min_p: torch.Tensor | float | None = None,
) -> torch.Tensor:
    probs = logits.softmax(dim=-1, dtype=torch.float32).contiguous()
    return sample_from_probs(probs, top_k, top_p, min_p)


def sample_probs_seeded_multinomial(
    probs: torch.Tensor,
    generators: dict[int, torch.Generator],
) -> torch.Tensor:
    samples = []
    for row_idx in range(probs.shape[0]):
        generator = generators.get(row_idx)
        if generator is None:
            sample = torch.multinomial(probs[row_idx], num_samples=1, replacement=True)
        else:
            sample = torch.multinomial(
                probs[row_idx],
                num_samples=1,
                replacement=True,
                generator=generator,
            )
        samples.append(sample)
    return torch.cat(samples, dim=0).to(dtype=torch.long).view(-1)


def _apply_top_k_top_p_musa_topk_prefilter(
    logits: torch.Tensor, k: torch.Tensor, p: torch.Tensor
) -> torch.Tensor:
    vocab_size = logits.shape[1]
    k_long = k.to(torch.long)
    if bool((k_long >= vocab_size).any().item()):
        return vllm_topk_topp_sampler.apply_top_k_top_p_pytorch(logits, k, p)

    max_top_k = int(k_long.max().item())
    if max_top_k <= 0 or max_top_k > 1024:
        return vllm_topk_topp_sampler.apply_top_k_top_p_pytorch(logits, k, p)

    values, indices = logits.topk(max_top_k, dim=-1, largest=True, sorted=True)
    gather_idx = (k_long.clamp_min(1) - 1).unsqueeze(1)
    threshold = values.gather(1, gather_idx)

    num_ge = (logits >= threshold).sum(dim=-1)
    if bool((num_ge != k_long).any().item()):
        return vllm_topk_topp_sampler.apply_top_k_top_p_pytorch(logits, k, p)

    valid = torch.arange(max_top_k, device=logits.device).unsqueeze(0)
    values = values.masked_fill(~(valid < k_long.unsqueeze(1)), -float("inf"))
    logits_sort = values.flip(dims=(-1,))
    logits_idx = indices.flip(dims=(-1,))

    probs_sort = logits_sort.softmax(dim=-1)
    probs_sum = torch.cumsum(probs_sort, dim=-1, out=probs_sort)
    top_p_mask = probs_sum <= 1 - p.unsqueeze(dim=1)
    top_p_mask[:, -1] = False
    logits_sort.masked_fill_(top_p_mask, -float("inf"))

    # ``values`` and ``indices`` do not alias ``logits``. Reuse the input
    # buffer instead of allocating a full-vocabulary output and copying it
    # back after the scatter.
    logits.fill_(-float("inf"))
    return logits.scatter_(dim=-1, index=logits_idx, src=logits_sort)


def _apply_top_k_top_p_musa_uniform_k_prefilter(
    logits: torch.Tensor, k: int, p: torch.Tensor
) -> torch.Tensor:
    """Apply uniform top-k/top-p without reading sampling state from MUSA.

    The CPU sampling state has already proved that every active row uses the
    same ``k``. The only host read is the post-topk tie check: it preserves the
    upstream rule that all values tied at the kth boundary remain eligible.
    """
    values, indices = logits.topk(k, dim=-1, largest=True, sorted=True)
    threshold = values[:, -1:]
    num_ge = (logits >= threshold).sum(dim=-1)
    if bool((num_ge != k).any().item()):
        k_tensor = torch.full(
            (logits.shape[0],), k, dtype=torch.int32, device=logits.device
        )
        return vllm_topk_topp_sampler.apply_top_k_top_p_pytorch(logits, k_tensor, p)

    logits_sort = values.flip(dims=(-1,))
    logits_idx = indices.flip(dims=(-1,))
    probs_sort = logits_sort.softmax(dim=-1)
    probs_sum = torch.cumsum(probs_sort, dim=-1, out=probs_sort)
    top_p_mask = probs_sum <= 1 - p.unsqueeze(dim=1)
    top_p_mask[:, -1] = False
    logits_sort.masked_fill_(top_p_mask, -float("inf"))

    logits.fill_(-float("inf"))
    return logits.scatter_(dim=-1, index=logits_idx, src=logits_sort)


def _apply_top_k_top_p(
    logits: torch.Tensor,
    k: torch.Tensor | int | None,
    p: torch.Tensor | None,
) -> torch.Tensor:
    if p is None and k is None:
        return logits

    # Uniform k=50 is already known from CPU sampling state. Keep the exact
    # upstream threshold/tie semantics without materializing a device k tensor
    # or synchronizing it back to the CPU before submitting topk.
    if isinstance(k, int):
        if k <= 0 or k >= logits.shape[1]:
            return logits
        if p is None:
            # Radix selection resolves the k-th largest value several times
            # cheaper than torch.topk on MUSA. The logits-domain kernel skips
            # the softmax pass but needs enough rows to fill the device, so
            # small batches stay on the probability-domain specialization.
            if logits.shape[0] >= _QWEN_NATIVE_LOGITS_MASK_MIN_ROWS:
                native_masked = _ops.top_k_mask_logits(logits, k)
                if native_masked is not None:
                    return native_masked
            radix_masked = _ops.top_k_mask_logits_radix(logits, k)
            if radix_masked is not None:
                return radix_masked
            threshold = logits.topk(k, dim=1).values[:, -1:]
            return logits.masked_fill_(logits < threshold, -float("inf"))
        # The fused native mask resolves both cuts by radix selection, so the
        # top-k slice never goes through topk/softmax/cumsum/scatter. It already
        # wins at a single row (1.5x, 2.8x at 16, 10.4x at 64, 15.1x at 256 on
        # S5000 at vocab=248320), because the fused cut caches the k survivors
        # and never sorts the vocabulary.
        native_p = _ops.top_p_mask_logits(logits, p, top_k=k)
        if native_p is not None:
            return native_p
        return _apply_top_k_top_p_musa_uniform_k_prefilter(logits, k, p)

    if current_platform.is_musa():
        if isinstance(k, torch.Tensor) and logits.shape[0] >= 16:
            if p is None and logits.shape[1] >= 65536:
                max_top_k = int(k.to(torch.long).max().item())
                if 0 < max_top_k <= 1024:
                    native_k = _ops.top_k_mask_logits(logits, k)
                    if native_k is not None:
                        return native_k
                    return vllm_topk_topp_sampler.apply_top_k_only(logits, k)
            elif logits.shape[1] >= 65536:
                native_p = _ops.top_p_mask_logits(logits, p, top_k=k)
                if native_p is not None:
                    return native_p
                return _apply_top_k_top_p_musa_topk_prefilter(logits, k, p)
        elif p is not None and logits.shape[0] >= _QWEN_NATIVE_TOPP_ONLY_MIN_ROWS:
            native_p = _ops.top_p_mask_logits(logits, p, top_k=None)
            if native_p is not None:
                return native_p

    if (
        vllm_topk_topp_sampler.HAS_TRITON
        and logits.shape[0] >= 8
        and not current_platform.is_musa()
    ):
        return _upstream_apply_top_k_top_p(logits, k, p)

    return vllm_topk_topp_sampler.apply_top_k_top_p_pytorch(logits, k, p)


def has_worker_user_seed(sampling_states: Any, idx_mapping_np: np.ndarray) -> bool:
    has_user_seed = getattr(sampling_states, "has_user_seed", None)
    if has_user_seed is None:
        return True
    return bool(np.any(has_user_seed[idx_mapping_np]))


def has_worker_all_user_seeds(sampling_states: Any, idx_mapping_np: np.ndarray) -> bool:
    has_user_seed = getattr(sampling_states, "has_user_seed", None)
    if has_user_seed is None or idx_mapping_np.size == 0:
        return False
    return bool(np.all(has_user_seed[idx_mapping_np]))


def can_use_qwen_v2_gumbel(
    sampler: Any,
    logits: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    idx_mapping_np: np.ndarray,
    pos: torch.Tensor,
    return_logprobs: bool,
) -> bool:
    """Gate the pinned V2 Gumbel sampler to one validated Qwen contract."""
    if (
        not prefers_optimization(sampler, OptimizationFeature.QWEN_V2_GUMBEL)
        or not current_platform.is_musa()
        or not is_musa_tensor(logits)
    ):
        return False
    if not _is_qwen_sampler_vocab(logits) or logits.stride(-1) != 1:
        return False
    if idx_mapping_np.ndim != 1 or logits.shape[0] != idx_mapping_np.size:
        return False
    if (
        expanded_idx_mapping.ndim != 1
        or expanded_idx_mapping.numel() != logits.shape[0]
    ):
        return False
    if pos.ndim != 1 or pos.numel() != logits.shape[0]:
        return False
    if getattr(sampler, "num_speculative_tokens", 1) != 1:
        return False
    if sampler.use_fp64_gumbel or sampler.logprobs_mode != "raw_logprobs":
        return False
    if return_logprobs or not has_worker_all_user_seeds(
        sampler.sampling_states, idx_mapping_np
    ):
        return False

    states = sampler.sampling_states
    if not np.all(states.temperature.np[idx_mapping_np] == np.float32(1.0)):
        return False
    if not np.all(states.top_k.np[idx_mapping_np] == 50):
        return False
    if not np.all(states.top_p.np[idx_mapping_np] == np.float32(1.0)):
        return False
    return bool(np.all(states.min_p.np[idx_mapping_np] == np.float32(0.05)))


def can_use_qwen_v2_unfiltered_gumbel(
    sampler: Any,
    logits: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    idx_mapping_np: np.ndarray,
    pos: torch.Tensor,
    return_logprobs: bool,
) -> bool:
    """Gate direct logits-domain Gumbel to an unfiltered Qwen contract."""
    if (
        not prefers_optimization(sampler, OptimizationFeature.QWEN_V2_GUMBEL)
        or not current_platform.is_musa()
        or not is_musa_tensor(logits)
    ):
        return False
    if (
        logits.dtype != torch.bfloat16
        or not _is_qwen_sampler_vocab(logits)
        or logits.stride(-1) != 1
    ):
        return False
    if idx_mapping_np.ndim != 1 or logits.shape[0] != idx_mapping_np.size:
        return False
    if (
        expanded_idx_mapping.ndim != 1
        or expanded_idx_mapping.numel() != logits.shape[0]
    ):
        return False
    if pos.ndim != 1 or pos.numel() != logits.shape[0]:
        return False
    if getattr(sampler, "num_speculative_tokens", 1) != 1:
        return False
    if sampler.use_fp64_gumbel or sampler.logprobs_mode != "raw_logprobs":
        return False
    if return_logprobs:
        return False

    states = sampler.sampling_states
    if has_worker_user_seed(states, idx_mapping_np):
        return False
    if not (
        np.all(states.temperature.np[idx_mapping_np] == np.float32(1.0))
        and np.all(states.top_k.np[idx_mapping_np] == logits.shape[1])
        and np.all(states.top_p.np[idx_mapping_np] == np.float32(1.0))
        and np.all(states.min_p.np[idx_mapping_np] == np.float32(0.0))
    ):
        return False

    return not np.any(sampler.needs_logits_processing[idx_mapping_np])


def can_use_worker_seeded_gumbel(
    sampler: Any,
    logits: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    idx_mapping_np: np.ndarray,
    pos: torch.Tensor,
) -> bool:
    """Gate MRV2 user-seeded requests to batched stateless Gumbel sampling."""
    if os.environ.get("VLLM_MUSA_MRV2_SEEDED_GUMBEL", "1") == "0":
        return False
    if not current_platform.is_musa() or not is_musa_tensor(logits):
        return False
    if logits.ndim != 2 or logits.shape[0] <= 0 or logits.stride(-1) != 1:
        return False
    if logits.shape[0] != idx_mapping_np.shape[0]:
        return False
    if (
        expanded_idx_mapping.ndim != 1
        or expanded_idx_mapping.numel() != logits.shape[0]
        or pos.ndim != 1
        or pos.numel() != logits.shape[0]
    ):
        return False
    if getattr(sampler, "use_fp64_gumbel", False):
        return False
    if getattr(sampler, "logprobs_mode", "raw_logprobs") in (
        "processed_logits",
        "processed_logprobs",
    ):
        return False
    sampling_states = getattr(sampler, "sampling_states", None)
    if sampling_states is None:
        return False
    if getattr(getattr(sampling_states, "seeds", None), "gpu", None) is None:
        return False
    if getattr(getattr(sampling_states, "temperature", None), "gpu", None) is None:
        return False
    if not has_worker_user_seed(sampling_states, idx_mapping_np):
        return False
    return not np.any(sampling_states.temperature.np[idx_mapping_np] <= _SAMPLING_EPS)


def can_use_worker_seeded_multinomial(
    logits: torch.Tensor,
    logprobs_mode: LogprobsMode,
    sampling_states: Any,
    idx_mapping_np: np.ndarray,
) -> bool:
    if not current_platform.is_musa() or not is_musa_tensor(logits):
        return False
    if logprobs_mode == "processed_logprobs":
        return False
    if not has_worker_user_seed(sampling_states, idx_mapping_np):
        return False
    if np.any(sampling_states.temperature.np[idx_mapping_np] <= _SAMPLING_EPS):
        return False
    return getattr(sampling_states, "musa_generators", None) is not None


def can_use_worker_sampler(
    logits: torch.Tensor,
    logprobs_mode: LogprobsMode,
    sampling_states: Any,
    idx_mapping_np: np.ndarray,
) -> bool:
    if not current_platform.is_musa() or not is_musa_tensor(logits):
        return False
    if logprobs_mode == "processed_logprobs":
        return False
    if has_worker_user_seed(sampling_states, idx_mapping_np):
        return False
    return not np.any(sampling_states.temperature.np[idx_mapping_np] <= _SAMPLING_EPS)


def sample_worker_logits(
    logits: torch.Tensor,
    sampling_states: Any,
    expanded_idx_mapping: torch.Tensor,
    idx_mapping_np: np.ndarray,
    is_qwen_family: bool,
) -> torch.Tensor:
    vocab_size = sampling_states.vocab_size
    top_k_np = sampling_states.top_k.np[idx_mapping_np]
    min_p_np = sampling_states.min_p.np[idx_mapping_np]
    use_top_k = np.any(top_k_np != vocab_size)
    use_top_p = np.any(sampling_states.top_p.np[idx_mapping_np] != 1.0)
    use_min_p = np.any(min_p_np != 0.0)

    # Select the scalar from existing CPU sampling state so the decode path
    # never copies a device tensor to the host merely to choose a kernel.
    if (
        use_top_k
        and is_qwen_family
        and _is_uniform_top_k_50(top_k_np)
        and _is_qwen_sampler_vocab(logits)
        and (not use_top_p or logits.shape[0] >= 4)
    ):
        top_k = 50
    else:
        top_k = sampling_states.top_k.gpu[expanded_idx_mapping] if use_top_k else None
    top_p = sampling_states.top_p.gpu[expanded_idx_mapping] if use_top_p else None
    uniform_min_p = _uniform_active_min_p(min_p_np)
    if uniform_min_p is not None:
        min_p = uniform_min_p
    else:
        min_p = sampling_states.min_p.gpu[expanded_idx_mapping] if use_min_p else None
    return sample_from_logits(logits, top_k, top_p, min_p)


def sample_worker_logits_seeded_multinomial(
    logits: torch.Tensor,
    sampling_states: Any,
    idx_mapping_np: np.ndarray,
) -> torch.Tensor:
    probs = logits.softmax(dim=-1, dtype=torch.float32)
    generators: dict[int, torch.Generator] = {}
    has_user_seed = getattr(sampling_states, "has_user_seed", None)
    seeds_np = getattr(getattr(sampling_states, "seeds", None), "np", None)
    for row_idx, req_idx in enumerate(idx_mapping_np):
        req_slot = int(req_idx)
        generator = sampling_states.musa_generators.get(req_slot)
        if (
            generator is None
            and has_user_seed is not None
            and bool(has_user_seed[req_slot])
            and seeds_np is not None
        ):
            generator = torch.Generator(device=probs.device)
            generator.manual_seed(int(seeds_np[req_slot]))
            sampling_states.musa_generators[req_slot] = generator
        generators[row_idx] = generator
    return sample_probs_seeded_multinomial(probs, generators)


def sample_worker_logits_seeded_gumbel(
    sampler: Any,
    logits: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    idx_mapping: torch.Tensor,
    idx_mapping_np: np.ndarray,
    pos: torch.Tensor,
    input_ids: torch.Tensor,
    expanded_local_pos: torch.Tensor,
    seq_lens_upper_bound_np: np.ndarray,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batch MRV2 user-seeded sampling via stateless 32-bit Murmur3 Gumbel-max."""
    needs_processing = getattr(sampler, "needs_logits_processing", None)
    if needs_processing is not None and not np.any(needs_processing[idx_mapping_np]):
        sampled = vllm_worker_sampler.gumbel_sample(
            logits,
            expanded_idx_mapping,
            sampler.sampling_states.temperature.gpu,
            sampler.sampling_states.seeds.gpu,
            pos,
            apply_temperature=False,
            is_drafting=False,
            use_fp64=False,
        )
        return sampled, logits

    processed_logits = _apply_worker_sampling_params_defer_filters(
        sampler,
        logits,
        expanded_idx_mapping,
        idx_mapping,
        idx_mapping_np,
        pos,
        input_ids,
        expanded_local_pos,
        seq_lens_upper_bound_np,
    )
    sampling_logits = _apply_worker_sampling_filters_for_seeded_multinomial(
        sampler,
        processed_logits,
        expanded_idx_mapping,
        idx_mapping_np,
        preserve_processed_logits=False,
    )
    sampled = vllm_worker_sampler.gumbel_sample(
        sampling_logits,
        expanded_idx_mapping,
        sampler.sampling_states.temperature.gpu,
        sampler.sampling_states.seeds.gpu,
        pos,
        apply_temperature=False,
        is_drafting=False,
        use_fp64=False,
    )
    return sampled, sampling_logits


def sample_worker_logits_qwen_v2_gumbel(
    sampler: Any,
    logits: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    idx_mapping: torch.Tensor,
    idx_mapping_np: np.ndarray,
    pos: torch.Tensor,
    input_ids: torch.Tensor,
    expanded_local_pos: torch.Tensor,
    seq_lens_upper_bound_np: np.ndarray,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run pinned V2 Gumbel with CPU-proven uniform Qwen top-k state."""
    processed_logits = sampler.apply_sampling_params(
        logits,
        expanded_idx_mapping,
        idx_mapping,
        idx_mapping_np,
        pos,
        input_ids,
        expanded_local_pos,
        seq_lens_upper_bound_np,
        skip_top_k_top_p=True,
    )
    processed_logits = _apply_top_k_top_p(processed_logits, 50, None)
    sampled = vllm_worker_sampler.gumbel_sample(
        processed_logits,
        expanded_idx_mapping,
        sampler.sampling_states.temperature.gpu,
        sampler.sampling_states.seeds.gpu,
        pos,
        apply_temperature=False,
        is_drafting=False,
        use_fp64=False,
    )
    return sampled, processed_logits


def sample_worker_logits_qwen_v2_unfiltered_gumbel(
    sampler: Any,
    logits: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    pos: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample unfiltered categorical Qwen logits without materializing probs."""
    sampled = vllm_worker_sampler.gumbel_sample(
        logits,
        expanded_idx_mapping,
        sampler.sampling_states.temperature.gpu,
        sampler.sampling_states.seeds.gpu,
        pos,
        apply_temperature=False,
        is_drafting=False,
        use_fp64=False,
    )
    return sampled, logits


def _sampling_states_init(
    self: Any, max_num_reqs: int, vocab_size: int, speculative_config: Any = None
):
    original_init = vllm_worker_states.SamplingStates._musa_original_init
    original_init(self, max_num_reqs, vocab_size, speculative_config)
    self.has_user_seed = self.seeds_set
    self.musa_generators = {}


def _sampling_states_add_request(self: Any, req_idx: int, sampling_params: Any) -> bool:
    original_add_request = vllm_worker_states.SamplingStates._musa_original_add_request
    needs_processing = original_add_request(self, req_idx, sampling_params)
    # Evict any cached fallback generator on slot reuse; batched stateless
    # Gumbel reads ``self.seeds.gpu`` directly and only the multinomial
    # fallback lazily materializes a ``torch.Generator`` if reached.
    self.musa_generators.pop(req_idx, None)
    return needs_processing


def _apply_worker_sampling_params_defer_filters(
    sampler: Any,
    logits: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    idx_mapping: torch.Tensor,
    idx_mapping_np: np.ndarray,
    pos: torch.Tensor,
    input_ids: torch.Tensor,
    expanded_local_pos: torch.Tensor,
    seq_lens_upper_bound_np: np.ndarray,
) -> torch.Tensor:
    """Sampler.apply_sampling_params up to the temperature; the MUSA sampler
    applies min_p, top-k and top-p."""
    logits = torch.empty_like(logits, dtype=torch.float32).copy_(logits)
    if not np.any(sampler.needs_logits_processing[idx_mapping_np]):
        return logits
    ctx = LogitsContext(
        expanded_idx_mapping=expanded_idx_mapping,
        idx_mapping=idx_mapping,
        idx_mapping_np=idx_mapping_np,
        expanded_local_pos=expanded_local_pos,
        input_ids=input_ids,
        pos=pos,
        seq_lens_upper_bound_np=seq_lens_upper_bound_np,
    )
    for processor in sampler.logits_processors:
        logits = processor.apply(logits, ctx)
    sampler.thinking_budget_state.apply(logits, ctx)
    sampler.sampling_states.apply_temperature(
        logits, expanded_idx_mapping, idx_mapping_np
    )
    return logits


def _apply_worker_sampling_filters_for_seeded_multinomial(
    sampler: Any,
    logits: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    idx_mapping_np: np.ndarray,
    preserve_processed_logits: bool = True,
) -> torch.Tensor:
    if preserve_processed_logits:
        logits = torch.empty_like(logits, dtype=torch.float32).copy_(logits)

    vocab_size = sampler.sampling_states.vocab_size
    top_k_np = sampler.sampling_states.top_k.np[idx_mapping_np]
    use_top_k = np.any(top_k_np != vocab_size)
    use_top_p = np.any(sampler.sampling_states.top_p.np[idx_mapping_np] != 1.0)
    use_min_p = np.any(sampler.sampling_states.min_p.np[idx_mapping_np] != 0.0)
    if (
        use_top_k
        and prefers_optimization(sampler, OptimizationFeature.QWEN_V2_GUMBEL)
        and _is_uniform_top_k_50(top_k_np)
        and _is_qwen_sampler_vocab(logits)
        and (not use_top_p or logits.shape[0] >= 4)
    ):
        top_k = 50
    else:
        top_k = (
            sampler.sampling_states.top_k.gpu[expanded_idx_mapping]
            if use_top_k
            else None
        )
    top_p = (
        sampler.sampling_states.top_p.gpu[expanded_idx_mapping] if use_top_p else None
    )
    logits = _apply_top_k_top_p(logits, top_k, top_p)
    if use_min_p:
        sampler.sampling_states.apply_min_p(
            logits, expanded_idx_mapping, idx_mapping_np
        )
    return logits


def _worker_sample(
    self: Any,
    logits: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    idx_mapping: torch.Tensor,
    idx_mapping_np: np.ndarray,
    pos: torch.Tensor,
    input_ids: torch.Tensor,
    expanded_local_pos: torch.Tensor,
    seq_lens_upper_bound_np: np.ndarray,
    return_logprobs: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    if can_use_qwen_v2_unfiltered_gumbel(
        self,
        logits,
        expanded_idx_mapping,
        idx_mapping_np,
        pos,
        return_logprobs,
    ):
        vllm_topk_topp_sampler.logger.info_once(
            "Using the gated MUSA unfiltered Gumbel sampler for Qwen requests.",
            scope="global",
        )
        return sample_worker_logits_qwen_v2_unfiltered_gumbel(
            self,
            logits,
            expanded_idx_mapping,
            pos,
        )

    if can_use_qwen_v2_gumbel(
        self,
        logits,
        expanded_idx_mapping,
        idx_mapping_np,
        pos,
        return_logprobs,
    ):
        vllm_topk_topp_sampler.logger.info_once(
            "Using the gated MUSA V2 Gumbel sampler for Qwen requests.",
            scope="global",
        )
        return sample_worker_logits_qwen_v2_gumbel(
            self,
            logits,
            expanded_idx_mapping,
            idx_mapping,
            idx_mapping_np,
            pos,
            input_ids,
            expanded_local_pos,
            seq_lens_upper_bound_np,
        )

    if can_use_worker_seeded_gumbel(
        self,
        logits,
        expanded_idx_mapping,
        idx_mapping_np,
        pos,
    ):
        vllm_topk_topp_sampler.logger.info_once(
            "Using MUSA batched Gumbel sampling for user-seeded requests.",
            scope="global",
        )
        return sample_worker_logits_seeded_gumbel(
            self,
            logits,
            expanded_idx_mapping,
            idx_mapping,
            idx_mapping_np,
            pos,
            input_ids,
            expanded_local_pos,
            seq_lens_upper_bound_np,
        )

    if logits.shape[0] == idx_mapping_np.shape[0] and can_use_worker_seeded_multinomial(
        logits, self.logprobs_mode, self.sampling_states, idx_mapping_np
    ):
        vllm_topk_topp_sampler.logger.info_once(
            "Using MUSA seeded multinomial sampling for user-seeded requests.",
            scope="global",
        )
        processed_logits = _apply_worker_sampling_params_defer_filters(
            self,
            logits,
            expanded_idx_mapping,
            idx_mapping,
            idx_mapping_np,
            pos,
            input_ids,
            expanded_local_pos,
            seq_lens_upper_bound_np,
        )
        sampling_logits = _apply_worker_sampling_filters_for_seeded_multinomial(
            self,
            processed_logits,
            expanded_idx_mapping,
            idx_mapping_np,
            preserve_processed_logits=return_logprobs,
        )
        sampled = sample_worker_logits_seeded_multinomial(
            sampling_logits, self.sampling_states, idx_mapping_np
        )
        return sampled, processed_logits

    if can_use_worker_sampler(
        logits, self.logprobs_mode, self.sampling_states, idx_mapping_np
    ):
        processed_logits = _apply_worker_sampling_params_defer_filters(
            self,
            logits,
            expanded_idx_mapping,
            idx_mapping,
            idx_mapping_np,
            pos,
            input_ids,
            expanded_local_pos,
            seq_lens_upper_bound_np,
        )
        sampled = sample_worker_logits(
            processed_logits,
            self.sampling_states,
            expanded_idx_mapping,
            idx_mapping_np,
            prefers_optimization(self, OptimizationFeature.QWEN_V2_GUMBEL),
        )
        return sampled, processed_logits

    original_sample = vllm_worker_sampler.Sampler._musa_original_sample
    return original_sample(
        self,
        logits,
        expanded_idx_mapping,
        idx_mapping,
        idx_mapping_np,
        pos,
        input_ids,
        expanded_local_pos,
        seq_lens_upper_bound_np,
        return_logprobs=return_logprobs,
    )


def install_hooks() -> None:
    vllm_topk_topp_sampler.apply_top_k_top_p = _apply_top_k_top_p
    vllm_worker_states.apply_top_k_top_p = _apply_top_k_top_p
    vllm_worker_sampler.apply_top_k_top_p = _apply_top_k_top_p

    states_cls = vllm_worker_states.SamplingStates
    if not getattr(states_cls, "_musa_sampling_hooks_installed", False):
        states_cls._musa_original_init = states_cls.__init__
        states_cls._musa_original_add_request = states_cls.add_request
        states_cls.__init__ = _sampling_states_init
        states_cls.add_request = _sampling_states_add_request
        states_cls._musa_sampling_hooks_installed = True

    worker_cls = vllm_worker_sampler.Sampler
    if not getattr(worker_cls, "_musa_sampling_hooks_installed", False):
        worker_cls._musa_original_sample = worker_cls.sample
        worker_cls.sample = _worker_sample
        worker_cls._musa_sampling_hooks_installed = True
