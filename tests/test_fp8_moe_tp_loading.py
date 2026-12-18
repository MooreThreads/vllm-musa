"""Check the MUSA FP8 adapter and the applied TP weight loader together."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

pytest.importorskip("torchada")
torch = pytest.importorskip("torch")


@pytest.fixture
def musa_fp8(monkeypatch):
    from vllm.model_executor.layers.quantization import fp8
    from vllm.platforms import current_platform

    adapter = sys.modules.get("vllm_musa.model_executor.layers.quantization.fp8")
    if adapter is None:
        source = (
            Path(__file__).parents[1]
            / "vllm_musa/model_executor/layers/quantization/fp8.py"
        )
        spec = importlib.util.spec_from_file_location("musa_fp8_adapter", source)
        adapter = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(adapter)
    monkeypatch.setattr(current_platform, "is_musa", lambda: True)
    for method in (
        "maybe_roundup_sizes",
        "create_weights",
        "process_weights_after_loading",
        "apply",
    ):
        monkeypatch.setattr(fp8.Fp8MoEMethod, method, getattr(adapter, method))
    return adapter


@pytest.fixture
def make_experts(monkeypatch):
    import vllm.distributed as distributed
    from vllm.model_executor.layers.fused_moe import RoutedExperts
    from vllm.model_executor.layers.fused_moe import config as moe
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.quantization import fp8

    def make(
        width, tp, rank, *, backend="auto", block=(128, 128), dp=1, pcp=1, device="cpu"
    ):
        if device == "cpu":
            from vllm.model_executor.layers.fused_moe.experts.triton_moe import (
                TritonExperts,
            )
            from vllm.model_executor.layers.fused_moe.oracle.fp8 import Fp8MoeBackend

            monkeypatch.setattr(
                fp8,
                "select_fp8_moe_backend",
                lambda **kwargs: (Fp8MoeBackend.TRITON, TritonExperts),
            )
        group_rank, tp_rank = divmod(rank, tp)
        dp_rank, pcp_rank = divmod(group_rank, pcp)
        monkeypatch.setattr(moe, "get_tensor_model_parallel_rank", lambda: tp_rank)
        monkeypatch.setattr(
            moe, "get_dp_group", lambda: SimpleNamespace(rank_in_group=dp_rank)
        )
        monkeypatch.setattr(
            moe, "get_pcp_group", lambda: SimpleNamespace(rank_in_group=pcp_rank)
        )
        for module in (distributed, fp8):
            monkeypatch.setattr(
                module,
                "get_tensor_model_parallel_world_size",
                lambda: tp,
                raising=False,
            )
        parallel = moe.FusedMoEParallelConfig.make(
            tp,
            pcp,
            dp,
            1,
            SimpleNamespace(
                enable_expert_parallel=False,
                all2all_backend="allgather_reducescatter",
                enable_eplb=False,
                mori_ep_v2=False,
            ),
        )
        assert (parallel.tp_size, parallel.tp_rank) == (tp * dp * pcp, rank)
        config = moe.FusedMoEConfig(
            num_experts=2,
            num_logical_experts=2,
            num_local_experts=2,
            experts_per_token=2,
            hidden_dim=256,
            intermediate_size=width,
            moe_parallel_config=parallel,
            activation=MoEActivation.SILU,
            routing_method=moe.RoutingMethodType.RenormalizeNaive,
            in_dtype=torch.bfloat16,
            device=device,
            moe_backend=backend,
        )
        return RoutedExperts(
            "model.layers.0.mlp.experts",
            torch.bfloat16,
            config,
            fp8.Fp8Config(weight_block_size=list(block)),
            expert_map_manager=SimpleNamespace(
                local_num_experts=2,
                num_fused_shared_experts=0,
                placement_strategy="linear",
                expert_map=None,
                expert_mask=None,
                routing_tables=None,
                map_global_to_local=lambda index: index,
            ),
        )

    return make


@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("width,rank", [(640, 5), (1152, 4)])
@pytest.mark.usefixtures("musa_fp8")
def test_fp8_tp_reload_clears_empty_and_partial_shards(
    make_experts, width, rank, batched
):
    layer = make_experts(width, 8, rank)
    generator = torch.Generator().manual_seed(42)
    extent = layer.moe_config.intermediate_size_per_partition
    start = min(width, rank * extent)
    valid = min(width - start, extent)
    assert layer.moe_config.tp_shard_with_padding
    assert extent == (128 if width == 640 else 256)
    for name, dim in (("w1", 1), ("w3", 1), ("w2", 2)):
        prefix = "w2" if name == "w2" else "w13"
        for suffix, divisor, pad in (("weight", 1, 0), ("weight_scale_inv", 128, 1)):
            key = f"{prefix}_{suffix}"
            param = getattr(layer, key)
            target = (
                param.data if name == "w2" else param.data.chunk(2, 1)[name == "w3"]
            )
            shape = list(target.shape)
            shape[dim] = width // divisor
            checkpoint = torch.randn(shape, generator=generator).to(target.dtype)
            target.view(torch.uint8).fill_(7)
            for expert in range(1 if batched else 2):
                data = checkpoint if batched else checkpoint[expert]
                assert param.weight_loader(
                    param, data, key, name, expert, return_success=True
                )
            split = valid // divisor
            expected = checkpoint.narrow(dim, start // divisor, split)
            assert torch.equal(target.narrow(dim, 0, split).float(), expected.float())
            assert torch.all(
                target.narrow(dim, split, extent // divisor - split).float() == pad
            )


@pytest.mark.parametrize("world,block", [(2, 64), (4, 32), (5, 128)])
@pytest.mark.usefixtures("musa_fp8")
def test_fp8_tp_refined_or_aligned_shards_do_not_pad(make_experts, world, block):
    layer = make_experts(640, world, 0)
    assert layer.quant_method.moe_block_shape == [block, block]
    assert layer.moe_config.intermediate_size_per_partition == 640 // world
    assert not layer.moe_config.tp_shard_with_padding


@pytest.mark.usefixtures("musa_fp8")
def test_fp8_tp_padding_rejects_unaligned_checkpoint(make_experts):
    with pytest.raises(ValueError, match="Block-aligned FP8 TP sharding requires"):
        make_experts(672, 8, 0)


@pytest.mark.parametrize("dp,pcp", [(2, 1), (1, 2)])
@pytest.mark.usefixtures("musa_fp8")
def test_fp8_tp_refines_both_scale_axes_across_groups(make_experts, dp, pcp):
    layer = make_experts(640, 1, 1, block=(64, 128), dp=dp, pcp=pcp)
    assert layer.quant_method.weight_scale_refine == (1, 2)
    assert layer.quant_method.scale_block_size == [64, 64]
    assert not layer.moe_config.tp_shard_with_padding
    for name, shape, dim in (("w1", (2, 10, 2), 1), ("w2", (2, 4, 5), 2)):
        key = "w13_weight_scale_inv" if name == "w1" else "w2_weight_scale_inv"
        param = getattr(layer, key)
        checkpoint = torch.arange(40, dtype=param.dtype).reshape(shape)
        assert param.weight_loader(param, checkpoint, key, name, 0, return_success=True)
        expected = checkpoint.repeat_interleave(2, dim=2).chunk(2, dim)[1]
        actual = param.chunk(2, 1)[0] if name == "w1" else param
        assert torch.equal(actual, expected)


def _load_partial_shard(layer, block):
    assert layer.moe_config.tp_shard_with_padding
    generator = torch.Generator().manual_seed(42)
    checkpoint = {}
    expected = {}
    for name, rows, columns, axis in (
        ("gate_proj", 1152, 256, 1),
        ("up_proj", 1152, 256, 1),
        ("down_proj", 256, 1152, 2),
    ):
        weight = torch.randn(2, rows, columns, generator=generator).to(
            layer.w13_weight.dtype
        )
        scale = (
            torch.rand(2, rows // block[0], columns // block[1], generator=generator)
            / 16
        )
        for expert in range(2):
            checkpoint[f"{expert}.{name}.weight"] = weight[expert]
            checkpoint[f"{expert}.{name}.weight_scale_inv"] = scale[expert]
        dequantized = weight.float() * scale.repeat_interleave(
            block[0], 1
        ).repeat_interleave(block[1], 2)
        valid = dequantized.narrow(axis, 1024, 128)
        expected[name] = torch.cat((valid, torch.zeros_like(valid)), dim=axis)
    assert set(layer.load_weights(checkpoint.items())) == {
        "w13_weight",
        "w2_weight",
        "w13_weight_scale_inv",
        "w2_weight_scale_inv",
    }
    layer.quant_method.process_weights_after_loading(layer)
    return expected


@pytest.mark.parametrize("block", [(64, 128), (128, 64)])
def test_fp8_tp_checkpoint_to_dispatch(make_experts, musa_fp8, monkeypatch, block):
    layer = make_experts(1152, 8, 4, block=block)
    expected = _load_partial_shard(layer, block)
    dispatch = Mock(return_value=torch.zeros(1, 256))
    monkeypatch.setattr(musa_fp8, "fused_experts", dispatch)
    layer.quant_method.apply(
        layer, torch.ones(1, 256), torch.tensor([[0.5, 0.5]]), torch.tensor([[0, 1]])
    )
    dispatch.assert_called_once()
    args = dispatch.call_args.kwargs
    config = args["quant_config"]
    assert config.block_shape == list(block)
    for key, scale, reference in (
        (
            "w1",
            config.w1_scale,
            torch.cat((expected["gate_proj"], expected["up_proj"]), dim=1),
        ),
        ("w2", config.w2_scale, expected["down_proj"]),
    ):
        actual = args[key].float() * scale.repeat_interleave(
            block[0], 1
        ).repeat_interleave(block[1], 2)
        assert torch.equal(actual, reference)


@pytest.fixture
def musa_device():
    if not getattr(torch.version, "musa", None) or not torch.musa.is_available():
        pytest.skip("requires a MUSA device")
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.platforms import current_platform

    import vllm_musa

    assert current_platform.is_musa()
    vllm_musa.register_out_of_tree()
    with set_current_vllm_config(VllmConfig()):
        yield "musa"


def test_fp8_tp_padded_musa_forward(musa_device, make_experts):
    with torch.device(musa_device):
        layer = make_experts(1152, 8, 4, device=musa_device)
    expected = _load_partial_shard(layer, (128, 128))
    inputs = torch.randn(
        8, 256, generator=torch.Generator().manual_seed(17), dtype=torch.bfloat16
    )
    routes = torch.tensor([[0.25, 0.75]]).expand(8, -1).contiguous()
    indices = torch.tensor([[0, 1]], dtype=torch.int32).expand(8, -1).contiguous()
    actual = layer.quant_method.apply(
        layer, inputs.to(musa_device), routes.to(musa_device), indices.to(musa_device)
    )
    gate = inputs.float() @ expected["gate_proj"].transpose(1, 2)
    up = inputs.float() @ expected["up_proj"].transpose(1, 2)
    experts = (torch.nn.functional.silu(gate) * up) @ expected["down_proj"].transpose(
        1, 2
    )
    reference = (experts * routes.T.unsqueeze(-1)).sum(0)
    assert actual.shape == reference.shape
    relative_error = (
        actual.cpu().float() - reference
    ).abs().sum() / reference.abs().sum()
    assert relative_error < 0.08


def test_fp8_tp_padded_musa_weight_fill(musa_device, make_experts):
    with torch.device(musa_device):
        layer = make_experts(1152, 8, 4, device=musa_device)
    param = layer.w13_weight
    assert param.device.type == "musa"
    param.data.view(torch.uint8).fill_(7)
    checkpoint = torch.ones(2, 1152, 256).to(param.dtype)
    assert param.weight_loader(
        param, checkpoint, "w13_weight", "w3", 0, return_success=True
    )
    gate, up = param.data.cpu().chunk(2, 1)
    assert torch.all(gate.view(torch.uint8) == 7)
    assert torch.all(up[:, :128].float() == 1)
    assert torch.all(up[:, 128:].float() == 0)


@pytest.mark.usefixtures("musa_fp8")
def test_fp8_tp_preserves_explicit_backend_padding(make_experts):
    layer = make_experts(640, 4, 0, backend="flashinfer_trtllm")
    assert layer.moe_config.tp_shard_with_padding
    assert layer.moe_config.intermediate_size_per_partition == 256
    param = layer.w13_weight
    with pytest.raises(ValueError, match="unsharded checkpoint"):
        param.weight_loader(param, torch.empty(160, 256), "w13_weight", "w1", 0)
