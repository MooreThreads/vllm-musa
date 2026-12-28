import types

import pytest
import torch


def _merged_linear(weight: torch.Tensor):
    from vllm.model_executor.layers.linear import MergedColumnParallelLinear

    class DummyMergedColumnParallelLinear(MergedColumnParallelLinear):
        def __init__(self, weight: torch.Tensor) -> None:
            torch.nn.Module.__init__(self)
            self.weight = weight

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.nn.functional.linear(x, self.weight)

    return DummyMergedColumnParallelLinear(weight)


def _replicated_linear(weight: torch.Tensor):
    from vllm.model_executor.layers.linear import ReplicatedLinear

    class DummyReplicatedLinear(ReplicatedLinear):
        def __init__(self, weight: torch.Tensor) -> None:
            torch.nn.Module.__init__(self)
            self.weight = weight

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.nn.functional.linear(x, self.weight)

    return DummyReplicatedLinear(weight)


class _WrappedLinear:
    def __init__(self, weight: torch.Tensor) -> None:
        self.weight = weight
        self.calls = 0

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        return torch.nn.functional.linear(x, self.weight)


def test_musa_down_fused_gate_rejects_lora_wrapper(monkeypatch):
    from vllm.models.qwen4_exp.nvidia import hyperconnection
    from vllm.models.qwen4_exp.nvidia.hyperconnection import GatedResidual

    x = torch.zeros((1, 8), dtype=torch.float32)
    weight = torch.zeros((8, 8), dtype=torch.float32)
    down = _WrappedLinear(weight)
    residual = types.SimpleNamespace(
        use_combine=True,
        _use_hc_down_silu=False,
        _use_hc_down_silu_sm100=False,
        _use_hc_down_silu_triton=False,
        _use_musa_hc_down_silu=True,
        input_mix_weight_down_block_inject=down,
        lora_rank=4,
        hc_lowrank=4,
        hc_count=2,
        pad_size=2,
    )
    monkeypatch.setattr(hyperconnection, "hc_silu", lambda value, _: value)
    monkeypatch.setattr(
        hyperconnection,
        "_musa_supports_hc_down_silu",
        lambda *args, **kwargs: pytest.fail("wrapped down must use fallback"),
    )
    monkeypatch.setattr(
        hyperconnection,
        "_musa_hc_down_silu",
        lambda *args, **kwargs: pytest.fail("wrapped down must use fallback"),
    )

    lora, injection = GatedResidual._down_and_inject(residual, x)

    assert down.calls == 1
    assert lora.shape == (1, 4)
    assert injection.shape == (1, 2)


@pytest.mark.parametrize(
    ("wrapped_down", "wrapped_up"),
    [(True, False), (False, True)],
)
def test_musa_mix_fused_gate_rejects_lora_wrappers(
    monkeypatch, wrapped_down, wrapped_up
):
    from vllm.models.qwen4_exp.nvidia import hyperconnection
    from vllm.models.qwen4_exp.nvidia.hyperconnection import GatedResidual

    down_weight = torch.zeros((6, 8), dtype=torch.float32)
    up_weight = torch.zeros((8, 4), dtype=torch.float32)
    down = _WrappedLinear(down_weight) if wrapped_down else _merged_linear(down_weight)
    up = _WrappedLinear(up_weight) if wrapped_up else _replicated_linear(up_weight)
    lowrank = torch.zeros((1, 4), dtype=torch.float32)
    injection = torch.zeros((1, 2), dtype=torch.float32)
    block_input = torch.zeros((1, 8), dtype=torch.float32)
    residual = types.SimpleNamespace(
        use_combine=True,
        input_mix_weight_down_block_inject=down,
        input_mix_weight_up=up,
        hc_lowrank=4,
        hc_count=2,
        _down_and_inject=lambda x: (lowrank, injection),
        _up_gate_mix=lambda lowrank_value, x: block_input,
    )
    monkeypatch.setattr(hyperconnection.current_platform, "is_musa", lambda: True)
    monkeypatch.setattr(
        hyperconnection.envs,
        "VLLM_BATCH_INVARIANT",
        False,
        raising=False,
    )
    monkeypatch.setattr(
        hyperconnection,
        "_musa_supports_hc_mix_prefill",
        lambda *args, **kwargs: pytest.fail("wrapped module must use fallback"),
    )
    monkeypatch.setattr(
        hyperconnection,
        "_musa_hc_mix_prefill",
        lambda *args, **kwargs: pytest.fail("wrapped module must use fallback"),
    )

    result = GatedResidual._mix_projection(residual, torch.zeros((1, 8)))

    assert result[0] is block_input
    assert result[1] is injection


def test_musa_mix_fused_gate_accepts_base_linear_types(monkeypatch):
    from vllm.models.qwen4_exp.nvidia import hyperconnection
    from vllm.models.qwen4_exp.nvidia.hyperconnection import GatedResidual

    down = _merged_linear(torch.zeros((6, 8), dtype=torch.float32))
    up = _replicated_linear(torch.zeros((8, 4), dtype=torch.float32))
    residual = types.SimpleNamespace(
        use_combine=True,
        input_mix_weight_down_block_inject=down,
        input_mix_weight_up=up,
        hc_lowrank=4,
        hc_count=2,
    )
    sentinel = (object(), object())
    monkeypatch.setattr(hyperconnection.current_platform, "is_musa", lambda: True)
    monkeypatch.setattr(
        hyperconnection.envs,
        "VLLM_BATCH_INVARIANT",
        False,
        raising=False,
    )
    monkeypatch.setattr(
        hyperconnection,
        "_musa_supports_hc_mix_prefill",
        lambda *args, **kwargs: True,
    )
    monkeypatch.setattr(
        hyperconnection,
        "_musa_hc_mix_prefill",
        lambda *args, **kwargs: sentinel,
    )

    result = GatedResidual._mix_projection(residual, torch.zeros((1, 8)))

    assert result is sentinel
