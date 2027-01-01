# SPDX-License-Identifier: Apache-2.0
"""Default attention and RoPE paths for S4000 BF16 serving."""

import pytest


@pytest.mark.parametrize(
    "arch, backend", [((2, 2), "TRITON_ATTN"), ((3, 1), "FLASH_ATTN")]
)
def test_default_bf16_backend(monkeypatch, arch, backend):
    pytest.importorskip("torchada")
    import torch
    from vllm.platforms.interface import DeviceCapability
    from vllm.v1.attention.backends.registry import AttentionBackendEnum
    from vllm.v1.attention.selector import AttentionSelectorConfig

    from vllm_musa.platform import MUSAPlatformBase

    monkeypatch.setattr(
        MUSAPlatformBase,
        "get_device_capability",
        classmethod(lambda cls: DeviceCapability(*arch)),
    )
    config = AttentionSelectorConfig(128, torch.bfloat16, "auto", 32)
    selected = MUSAPlatformBase.get_attn_backend_cls(None, config, num_heads=32)
    assert selected == AttentionBackendEnum[backend].get_path()
    if arch == (2, 2):
        with pytest.raises(ValueError, match="FLASH_ATTN"):
            MUSAPlatformBase.get_attn_backend_cls(
                AttentionBackendEnum.FLASH_ATTN, config
            )


@pytest.mark.parametrize("tokens, width", [(1, 128), (512, 64)])
def test_mp22_rope_auto(monkeypatch, tokens, width):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_musa")
    if not torch.musa.is_available() or torch.musa.get_device_capability() != (2, 2):
        pytest.skip("Requires MP22")
    from vllm_musa.jit_kernel.csrc.rope import rotary_embedding

    # Exercise both auto hints. A quarter turn has an exact BF16 reference.
    monkeypatch.delenv("VLLM_MUSA_ROPE_STORE_HINT", raising=False)
    positions = torch.arange(tokens, device="musa")
    cache = torch.zeros((tokens, width), device="musa", dtype=torch.bfloat16)
    cache[:, width // 2 :] = 1
    q = torch.randn(tokens, 4, width, device="musa", dtype=cache.dtype)
    k = torch.randn(tokens, 2, width, device="musa", dtype=cache.dtype)
    originals = q.cpu(), k.cpu()
    rotary_embedding(positions, q, k, width, cache, is_neox=True)
    for actual, original in zip((q, k), originals):
        x, y = original.chunk(2, dim=-1)
        torch.testing.assert_close(
            actual.cpu(), torch.cat((-y, x), dim=-1), atol=0, rtol=0
        )
