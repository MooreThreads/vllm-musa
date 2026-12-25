# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest

# isort: off
import vllm_musa  # noqa: F401  # Initialize torchada before torch if available.
# isort: on

import torch
from vllm.model_executor import parameter
from vllm.model_executor.kernels.linear.mixed_precision.MPLinearKernel import (
    MPLinearLayerConfig,
)
from vllm.model_executor.kernels.linear.mixed_precision.triton_w4a16 import (
    TritonW4A16LinearKernel,
)
from vllm.model_executor.layers.quantization import auto_awq
from vllm.platforms import current_platform
from vllm.scalar_type import scalar_types

from vllm_musa.kernels.triton_w4a16 import try_load_awq


def _layer(qweight, qzeros, scales):
    layer = torch.nn.Module()
    kwargs = dict(input_dim=0, output_dim=1, weight_loader=lambda p, t: p.data.copy_(t))
    for name, t in (("qweight", qweight), ("qzeros", qzeros)):
        param = parameter.PackedvLLMParameter(
            data=t.clone(), packed_factor=8, packed_dim=1, **kwargs
        )
        layer.register_parameter(name, param)
    layer.scales = parameter.GroupQuantScaleParameter(data=scales.clone(), **kwargs)
    return layer


@pytest.mark.parametrize("n,group", [(32, 64), (96, 128), (8, 64), (96, 256)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("device", ["cpu", "musa"])
def test_awq_triton_load(monkeypatch, n, group, dtype, device):
    if device == "cpu":
        # Use the applied vLLM classes, only simulate platform selection.
        monkeypatch.setattr(current_platform, "is_musa", lambda: True)
        monkeypatch.setattr(current_platform, "is_cuda_alike", lambda: True)
    elif not getattr(torch.version, "musa", None) or not torch.musa.is_available():
        pytest.skip("requires a MUSA device")

    monkeypatch.setattr(parameter, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(parameter, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(auto_awq, "is_weights_pre_processed", lambda: False)
    k = 256
    config = MPLinearLayerConfig((k, n), (k, n), scalar_types.uint4, dtype, group, True)
    kernel = TritonW4A16LinearKernel(config, "qweight", "scales", "qzeros")
    method = SimpleNamespace(
        kernel=kernel, quant_config=SimpleNamespace(quant_type=scalar_types.uint4)
    )
    gen = torch.Generator().manual_seed(17)

    def words(rows):
        return torch.randint(
            -(2**31), 2**31, (rows, n // 8), generator=gen, dtype=torch.int32
        ).to(device)

    weights = (words(k), words(k // group), torch.ones(k // group, n).to(device, dtype))
    ref = _layer(*weights)
    auto_awq._convert_awq_to_standard_format(ref, "qweight", "qzeros", 4)
    kernel.process_weights_after_loading(ref)
    test = _layer(*weights)
    if n == 96 and group == 128:
        # This exact layer and kernel must then take the shortcut below.
        # A wrong order alone must reject it before either tensor is modified.
        assert not try_load_awq(test, kernel, list(range(8)))
        assert torch.equal(test.qweight, weights[0])
        assert torch.equal(test.qzeros, weights[1])
        del test.qzeros.weight_loader
    addresses = [p.data_ptr() for p in test.parameters()]
    calls = []
    original = auto_awq._convert_awq_to_standard_format

    def track(*args):
        calls.append(True)
        return original(*args)

    monkeypatch.setattr(auto_awq, "_convert_awq_to_standard_format", track)
    auto_awq.AutoAWQMarlinLinearMethod.process_weights_after_loading(method, test)
    assert bool(calls) == (n == 8 or group == k)
    assert [p.data_ptr() for p in test.parameters()] == addresses
    for name, p in test.named_parameters():
        other = getattr(ref, name)
        assert torch.equal(p, other)
        assert p.stride() == other.stride()
        if name == "qzeros" and n == 96 and group == 128:
            assert not hasattr(p, "weight_loader")
        else:
            assert p.weight_loader is not None
        if name != "scales":
            assert p.input_dim == other.input_dim
            assert p.packed_factor == other.packed_factor
            assert p.packed_dim == other.packed_dim
            assert p.output_dim == other.output_dim
    assert not try_load_awq(test, object(), auto_awq._REVERSE_AWQ_PACK_ORDER)
