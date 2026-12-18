# SPDX-License-Identifier: Apache-2.0
"""Source contract for uniform single-token decode logits indices."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATCH = (
    ROOT
    / "vllm_musa"
    / "patches"
    / "series"
    / "00-foundation/vllm/v1/worker/gpu/model_runner.py.patch"
)
CONTRACT = ROOT / "vllm_musa" / "optimization_contract" / "qwen.py"
RUNNER = ROOT / "third_party/vllm/vllm/v1/worker/gpu/model_runner.py"
SELECTOR = ROOT / "vllm_musa/v1/worker/qwen_identity_logits_view.py"


def test_uniform_decode_selector_requires_identity_indices() -> None:
    source = SELECTOR.read_text()
    contract = CONTRACT.read_text()

    assert "current_platform.is_musa()" in source
    assert "not execution.has_speculative_config" in contract
    assert "not execution.is_pooling_model" in contract
    for architecture in (
        "Qwen2ForCausalLM",
        "Qwen2MoeForCausalLM",
        "Qwen3ForCausalLM",
        "Qwen3MoeForCausalLM",
        "Qwen3_5ForConditionalGeneration",
        "Qwen3_5MoeForConditionalGeneration",
    ):
        assert architecture in contract
    assert "VLLM_MUSA_QWEN_UNIFORM_DECODE_LOGITS_INDICES" not in source
    assert "OptimizationFeature.QWEN_UNIFORM_DECODE_VIEWS" in source
    assert "input_batch.num_draft_tokens != 0" in source
    assert "logits_indices.shape[0] != num_reqs" in source
    assert "num_scheduled_tokens.shape != (num_reqs,)" in source
    assert "not np.all(num_scheduled_tokens == 1)" in source
    assert "return hidden_states[:num_reqs]" in source


def test_uniform_decode_gate_is_exact_for_positive_query_lengths() -> None:
    cases = (
        [1],
        [1] * 4,
        [1] * 16,
        [1] * 64,
        [2],
        [1, 2],
        [4, 1, 1],
        [0, 2],
    )

    for query_lens in cases:
        use_fast_path = all(length == 1 for length in query_lens)

        query_start_loc = [0]
        for query_len in query_lens:
            assert query_len >= 0
            query_start_loc.append(query_start_loc[-1] + query_len)
        baseline = [end - 1 for end in query_start_loc[1:]]
        request_indices = [
            req_idx
            for req_idx, query_len in enumerate(query_lens)
            for _ in range(query_len)
        ]

        if use_fast_path:
            assert request_indices == baseline
        else:
            assert request_indices != baseline


def test_uniform_decode_hidden_view_patch_preserves_fallbacks() -> None:
    source = PATCH.read_text()

    assert 'getattr(self, "_musa_select_sample_hidden_states", None)' in source
    assert (
        "None if selector is None else selector(hidden_states, input_batch)" in source
    )
    assert "GPUModelRunner._musa_select_sample_hidden_states =" in SELECTOR.read_text()


def test_final_runner_selects_identity_and_fallback_hidden_rows() -> None:
    source = RUNNER.read_text()

    select = source.index("selector(hidden_states, input_batch)")
    fallback = source.index("if sample_hidden_states is None:", select)
    gather = source.index(
        "sample_hidden_states = hidden_states[input_batch.logits_indices]", fallback
    )
    project = source.index(
        "self.model_state.compute_sample_logits(sample_hidden_states)", gather
    )
    assert select < fallback < gather < project


def test_identity_hidden_selection_preserves_padding_and_fallback_semantics() -> None:
    def select_hidden_states(
        hidden_states: list[str],
        num_reqs: int,
        logits_indices: list[int],
        use_cached_decode_logits_indices: bool,
    ) -> list[str]:
        if use_cached_decode_logits_indices:
            if len(hidden_states) == num_reqs:
                return hidden_states
            return hidden_states[:num_reqs]
        return [hidden_states[index] for index in logits_indices]

    for num_reqs, padded_reqs in ((1, 1), (4, 4), (16, 16), (63, 64), (64, 64)):
        hidden_states = [f"row-{index}" for index in range(padded_reqs)]
        selected = select_hidden_states(
            hidden_states,
            num_reqs,
            list(range(num_reqs)),
            use_cached_decode_logits_indices=True,
        )
        assert selected == hidden_states[:num_reqs]
        if num_reqs == padded_reqs:
            assert selected is hidden_states

    hidden_states = ["row-0", "row-1", "row-2", "row-3"]
    assert select_hidden_states(
        hidden_states,
        num_reqs=2,
        logits_indices=[3, 1],
        use_cached_decode_logits_indices=False,
    ) == ["row-3", "row-1"]
