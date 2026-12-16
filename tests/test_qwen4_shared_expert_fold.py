from types import SimpleNamespace

import torch

from vllm_musa.model_executor.layers.fused_moe.shared_expert_fold import (
    prepare_shared_expert_weights_for_fp8_fold,
    qwen4_shared_expert_fold_requested,
    qwen_shared_expert_foldable,
)


class UnquantizedLinearMethod:
    pass


class _BlockFP8LinearMethod:
    block_quant = True
    weight_block_size = [128, 128]


def _projection(shape: tuple[int, int], method: object) -> SimpleNamespace:
    return SimpleNamespace(
        weight=torch.nn.Parameter(torch.randn(shape, dtype=torch.bfloat16)),
        quant_method=method,
    )


def test_qwen4_fold_request_matches_outer_or_text_schema() -> None:
    outer = SimpleNamespace(
        architectures=["Qwen4ExpForConditionalGeneration"],
        hf_config=SimpleNamespace(
            architectures=["Qwen4ExpForConditionalGeneration"],
            model_type="qwen4_exp",
            text_config=SimpleNamespace(model_type="qwen4_exp_text"),
        ),
    )
    assert qwen4_shared_expert_fold_requested(SimpleNamespace(model_config=outer))

    text_only = SimpleNamespace(
        architectures=["UnknownModel"],
        hf_config=SimpleNamespace(
            architectures=[],
            model_type="qwen4_exp",
            text_config=SimpleNamespace(model_type="qwen4_exp_text"),
        ),
    )
    assert qwen4_shared_expert_fold_requested(
        SimpleNamespace(model_config=text_only)
    )

    qwen35 = SimpleNamespace(
        architectures=["Qwen3_5MoeForConditionalGeneration"],
        hf_config=SimpleNamespace(
            architectures=["Qwen3_5MoeForConditionalGeneration"],
            model_type="qwen3_5_moe",
            text_config=SimpleNamespace(model_type="qwen3_5_moe_text"),
        ),
    )
    assert not qwen4_shared_expert_fold_requested(
        SimpleNamespace(model_config=qwen35)
    )


def test_qwen_shared_expert_accepts_excluded_bf16_for_routed_block_fp8() -> None:
    shared = SimpleNamespace(
        gate_up_proj=_projection((160, 256), UnquantizedLinearMethod()),
        down_proj=_projection((256, 80), UnquantizedLinearMethod()),
    )
    quant_config = SimpleNamespace(
        get_name=lambda: "fp8",
        is_checkpoint_fp8_serialized=True,
        weight_block_size=[128, 128],
    )

    assert qwen_shared_expert_foldable(shared, quant_config)

    quant_config.weight_block_size = [64, 128]
    assert not qwen_shared_expert_foldable(shared, quant_config)


def test_qwen_shared_expert_requires_matching_linear_formats() -> None:
    shared = SimpleNamespace(
        gate_up_proj=_projection((160, 256), UnquantizedLinearMethod()),
        down_proj=_projection((256, 80), _BlockFP8LinearMethod()),
    )
    quant_config = SimpleNamespace(
        get_name=lambda: "fp8",
        is_checkpoint_fp8_serialized=True,
        weight_block_size=[128, 128],
    )

    assert not qwen_shared_expert_foldable(shared, quant_config)
    assert qwen_shared_expert_foldable(shared, None) is False


def test_prepare_qwen4_shared_expert_quantizes_and_pads_each_tp_shard() -> None:
    torch.manual_seed(100069)
    gate_up = torch.randn((160, 256), dtype=torch.bfloat16)
    down = torch.randn((256, 80), dtype=torch.bfloat16)
    shared = SimpleNamespace(
        gate_up_proj=SimpleNamespace(weight=gate_up),
        down_proj=SimpleNamespace(weight=down),
    )

    w13, s13, w2, s2 = prepare_shared_expert_weights_for_fp8_fold(
        shared,
        target_w13_shape=(256, 256),
        target_w2_shape=(256, 128),
        block_shape=[128, 128],
        fp8_dtype=torch.float8_e4m3fn,
    )

    assert w13.shape == (256, 256)
    assert s13.shape == (2, 2)
    assert w2.shape == (256, 128)
    assert s2.shape == (2, 1)
    # Each merged gate/up shard keeps only its real rows. Padding must be zero.
    assert torch.count_nonzero(w13[80:128].float()) == 0
    assert torch.count_nonzero(w13[128 + 80 :].float()) == 0
    assert torch.count_nonzero(w2[:, 80:].float()) == 0

    dequant13 = w13.float() * s13.repeat_interleave(128, dim=0).repeat_interleave(
        128, dim=1
    )
    dequant2 = w2.float() * s2.repeat_interleave(128, dim=0).repeat_interleave(
        128, dim=1
    )
    real_gate_up = dequant13.view(2, 128, 256)[:, :80].reshape(160, 256)
    assert torch.nn.functional.mse_loss(real_gate_up, gate_up.float()) < 0.003
    assert torch.nn.functional.mse_loss(dequant2[:, :80], down.float()) < 0.003


def test_prepare_preserves_an_already_quantized_shared_expert() -> None:
    gate_up = torch.randn((160, 256), dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    down = torch.randn((256, 80), dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    gate_up_scale = torch.rand((2, 2), dtype=torch.float32) + 0.1
    down_scale = torch.rand((2, 1), dtype=torch.float32) + 0.1
    shared = SimpleNamespace(
        gate_up_proj=SimpleNamespace(
            weight=gate_up,
            weight_scale_inv=gate_up_scale,
        ),
        down_proj=SimpleNamespace(
            weight=down,
            weight_scale_inv=down_scale,
        ),
    )

    w13, s13, w2, s2 = prepare_shared_expert_weights_for_fp8_fold(
        shared,
        target_w13_shape=(256, 256),
        target_w2_shape=(256, 128),
        block_shape=[128, 128],
        fp8_dtype=torch.float8_e4m3fn,
    )

    assert torch.equal(w13.view(2, 128, 256)[:, :80].reshape(160, 256), gate_up)
    assert torch.equal(w2[:, :80], down)
    assert torch.equal(s13, gate_up_scale)
    assert torch.equal(s2, down_scale)
    assert torch.count_nonzero(w13[80:128].float()) == 0
    assert torch.count_nonzero(w13[128 + 80 :].float()) == 0
    assert torch.count_nonzero(w2[:, 80:].float()) == 0
