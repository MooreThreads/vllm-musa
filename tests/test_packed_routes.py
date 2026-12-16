import os

import pytest


@pytest.mark.parametrize("routes", ["remote", "skew", "mixed"])
def test_pack_routes(routes):
    pytest.importorskip("triton")
    if os.environ.get("TRITON_INTERPRET") == "1":
        torch = pytest.importorskip("torch")
        device = "cpu"
    else:
        pytest.importorskip("torchada")
        torch = pytest.importorskip("torch")
        if not torch.musa.is_available():
            pytest.skip("requires MUSA")
        device = "musa"

    from vllm_musa.kernels.packed_routes import pack_routes

    count, width, alignment = 67, 384, 16
    mapping = torch.tensor([-1, 2, -1, 0, 1, -1], dtype=torch.int32)
    ids = torch.arange(count * 4, dtype=torch.int32).view(count, 4) % 8 - 1
    if routes == "remote":
        ids.fill_(0)
    elif routes == "skew":
        ids.fill_(3)
    source = torch.arange(count * width, dtype=torch.int32).to(torch.uint8)
    source = source.view(count, width).to(device)
    scales = torch.arange(count * 3, dtype=torch.float32).to(device).view(3, count).t()
    output = source.new_empty((ids.numel() + 3 * alignment, width))
    factors, layout, inverse = pack_routes(
        source, scales, ids.to(device), mapping.to(device), 3, output, alignment
    )
    start = 0
    for expert in range(3):
        valid = (ids >= 0) & (ids < len(mapping))
        slots = (valid & (mapping[ids.clamp(0, len(mapping) - 1)] == expert)).nonzero()
        dest = inverse.cpu()[slots[:, 0], slots[:, 1]].long()
        assert sorted(dest.tolist()) == list(range(start, start + len(slots)))
        aligned = (len(slots) + alignment - 1) // alignment * alignment
        assert layout.cpu()[expert].item() == aligned
        assert torch.equal(output.cpu()[dest], source.cpu()[slots[:, 0]])
        assert torch.equal(factors.cpu()[dest], scales.cpu()[slots[:, 0]])
        start += aligned
