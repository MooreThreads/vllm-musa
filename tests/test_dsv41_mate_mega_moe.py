# SPDX-License-Identifier: Apache-2.0
"""CPU reference checks for the DeepSeek-V4.1 MATE MegaMoE and MegaGate adapter."""

import ast
import importlib.util
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

torch = pytest.importorskip("torch")


@pytest.fixture(scope="module")
def adapter():
    source = (
        Path(__file__).resolve().parents[1]
        / "vllm_musa/model_executor/layers/fused_moe/mega_moe.py"
    )
    spec = importlib.util.spec_from_file_location("mega_moe_adapter", source)
    module = importlib.util.module_from_spec(spec)
    quant_utils = SimpleNamespace(kFp8Dynamic128Sym=object())
    with patch.dict(
        sys.modules,
        {
            "vllm.logger": SimpleNamespace(init_logger=Mock()),
            "vllm.model_executor.layers.quantization.utils.quant_utils": quant_utils,
        },
    ):
        spec.loader.exec_module(module)
    return module


class _FakeDevice:
    def __init__(self, dev_type: str = "musa", index: int = 0) -> None:
        self.type = dev_type
        self.index = index

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, _FakeDevice)
            and self.type == other.type
            and self.index == other.index
        )


class _FakeGateTensor:
    def __init__(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype = torch.bfloat16,
        *,
        dev_type: str = "musa",
        index: int = 0,
        contiguous: bool = True,
        ptr: int = 0x1000,
    ) -> None:
        self.shape = shape
        self.ndim = len(shape)
        self.dtype = dtype
        self.device = _FakeDevice(dev_type, index)
        self._contiguous = contiguous
        self._ptr = ptr

    def is_contiguous(self) -> bool:
        return self._contiguous

    def data_ptr(self) -> int:
        return self._ptr


@pytest.mark.parametrize("dtype", [torch.uint8, torch.int8])
def test_mxfp4_expansion_preserves_nibbles_and_scales_across_chunks(adapter, dtype):
    num_experts = adapter.MEGA_MOE_EXPANSION_EXPERT_CHUNK + 2
    packed = (
        torch.arange(256)
        .to(dtype)
        .repeat(num_experts * 128)
        .reshape(num_experts, 256, 128)
    )
    gen = torch.Generator().manual_seed(42)
    scales = torch.randint(116, 127, (num_experts, 256, 8), generator=gen)
    scales[1::2] += 4
    scales = scales.byte()
    data, blocks = adapter.expand_mxfp4_for_mega_moe(packed, scales)
    assert data.dtype == torch.float8_e4m3fn
    assert blocks.shape == (num_experts, 2, 2)
    assert blocks.dtype == torch.float32
    reference = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6]
    )
    expected = torch.empty(num_experts, 256, 256)
    expected[..., ::2] = reference[(packed.long() % 16)]
    expected[..., 1::2] = reference[packed.byte().long() // 16]
    expected *= torch.exp2(scales.float() - 127).repeat_interleave(32, -1)
    actual = data.float() * blocks.repeat_interleave(128, 1).repeat_interleave(128, 2)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("code", [90, 255])
def test_unrepresentable_mxfp4_is_not_silently_rounded(adapter, code):
    packed = torch.full((1, 128, 64), 0x11, dtype=torch.uint8)
    scales = torch.full((1, 128, 4), 127, dtype=torch.uint8)
    scales[0, 0, 0] = code
    with pytest.raises(ValueError, match="lossless"):
        adapter.expand_mxfp4_for_mega_moe(packed, scales)


def test_underflowing_block_scale_is_rejected(adapter):
    # Verify code=0 against a large block max (shift = 0 - 160 + 6 = -154 < -149)
    # raises cleanly instead of flushing non-zero weights to 0.
    packed = torch.full((1, 128, 64), 0x11, dtype=torch.uint8)
    scales = torch.full((1, 128, 4), 160, dtype=torch.uint8)
    scales[0, 0, 0] = 0
    with pytest.raises(ValueError, match="lossless"):
        adapter.expand_mxfp4_for_mega_moe(packed, scales)


def test_mate_dispatch_and_routing_order(adapter, monkeypatch):
    ids = torch.tensor([[3, 4]])
    weights = torch.tensor([[0.75, 0.25]])
    gate = Mock(return_value=(ids, weights))
    kernel = Mock()
    symm_alloc = Mock(return_value="symm_buf")
    support = Mock(return_value=(True, "ok"))
    provider = SimpleNamespace(
        MEGA_MOE_TOKEN_ALIGNMENT=256,
        MEGA_MOE_SUPPORTED_ACTIVATIONS=("swiglu", "situ"),
        check_mega_moe_support=support,
        get_symm_buffer_for_mega_moe=symm_alloc,
        transform_weights_for_mega_moe=Mock(
            side_effect=lambda gate_w, down_w: (gate_w, down_w)
        ),
        fp8_fp8_mega_moe=kernel,
    )
    monkeypatch.setitem(sys.modules, "mate", SimpleNamespace(mega_gate=gate))
    monkeypatch.setitem(sys.modules, "mate.mega_moe", provider)
    experts = SimpleNamespace(
        max_num_tokens=257,
        num_experts=256,
        num_local_experts=32,
        top_k=8,
        hidden_size=5120,
        intermediate_size=2048,
        activation=SimpleNamespace(name="swiglu"),
        w13_weight=torch.empty(0),
    )
    backend = adapter.MusaMegaMoE(experts)
    assert support.call_args.kwargs["num_max_tokens_per_rank"] == 512
    assert support.call_args.kwargs["num_ranks"] == 8
    assert support.call_args.kwargs["activation"] == "swiglu"
    assert not backend.supports_shared_experts()

    symm = backend.get_symm_buffer(
        group="ep_group",
        num_experts=256,
        max_num_tokens=384,
        top_k=8,
        hidden_size=5120,
        intermediate_size=2048,
    )
    assert symm == "symm_buf"
    symm_alloc.assert_called_once_with(
        "ep_group",
        256,
        384,
        8,
        5120,
        2048,
        activation="swiglu",
        num_shared_experts=0,
        mma_type="fp8xfp8",
    )
    with pytest.raises(ValueError, match="shared experts"):
        backend.get_symm_buffer(
            group="ep_group",
            num_experts=256,
            max_num_tokens=384,
            top_k=8,
            hidden_size=5120,
            intermediate_size=2048,
            num_shared_experts=1,
        )

    small_experts = SimpleNamespace(
        max_num_tokens=256,
        num_experts=256,
        num_local_experts=1,
        top_k=8,
        hidden_size=128,
        intermediate_size=128,
        activation=SimpleNamespace(name="swiglu"),
        w13_weight=torch.empty(0),
    )
    small_backend = adapter.MusaMegaMoE(small_experts)
    gate_up, down = small_backend.transform_weights(
        w13_weight=torch.full((1, 256, 64), 0x42, dtype=torch.int8),
        w13_weight_scale=torch.full((1, 256, 4), 127, dtype=torch.uint8),
        w2_weight=torch.full((1, 128, 64), 0x24, dtype=torch.int8),
        w2_weight_scale=torch.full((1, 128, 4), 128, dtype=torch.uint8),
    )
    assert gate_up[0].shape == (1, 256, 128)
    assert down[0].shape == (1, 128, 128)
    assert gate_up[0][0, 0, :2].float().tolist() == [64.0, 128.0]
    assert down[0][0, 0, :2].float().tolist() == [128.0, 64.0]
    assert gate_up[1][0, 0, 0] == 1 / 64
    assert down[1][0, 0, 0] == 1 / 32
    assert backend.supports_bf16_mega_gate()
    actual_weights, actual_ids = backend.bf16_mega_gate(ep_rank=2, num_topk=2)
    assert actual_weights is weights and actual_ids is ids
    assert gate.call_args.kwargs["num_shared_experts"] == 0
    assert not gate.call_args.kwargs["use_shared_as_routed"]
    output = torch.empty(1, 5120, dtype=torch.bfloat16)
    backend.run_mega_moe(
        y=output,
        l1_weights="gate_up",
        l2_weights="down",
        symm_buffer="buffer",
        activation_clamp=7.0,
        fast_math=False,
    )
    kernel.assert_called_once_with(
        output,
        "gate_up",
        "down",
        "buffer",
        activation="swiglu",
        activation_clamp=7.0,
        fast_math=False,
    )

    with pytest.raises(ValueError, match="shared-expert"):
        backend.run_mega_moe(
            y=output,
            l1_weights="gate_up",
            l2_weights="down",
            symm_buffer="buffer",
            shared_l1_weights=("w", "s"),
            activation_clamp=7.0,
            fast_math=False,
        )
    with pytest.raises(ValueError, match="Unsupported MATE MegaMoE activation"):
        backend.run_mega_moe(
            y=output,
            l1_weights="gate_up",
            l2_weights="down",
            symm_buffer="buffer",
            activation="gelu",
            activation_clamp=7.0,
            fast_math=False,
        )

    support.return_value = (False, "unsupported topology")
    with pytest.raises(ValueError, match="unsupported topology"):
        adapter.MusaMegaMoE(experts)


def test_redundant_eplb_and_mega_gate_eligibility_contracts(adapter, monkeypatch):
    provider = SimpleNamespace(
        MEGA_MOE_TOKEN_ALIGNMENT=256,
        MEGA_MOE_SUPPORTED_ACTIVATIONS=("swiglu", "situ"),
        check_mega_moe_support=Mock(return_value=(True, "ok")),
    )
    monkeypatch.setitem(sys.modules, "mate.mega_moe", provider)

    eplb_experts = SimpleNamespace(
        max_num_tokens=256,
        num_experts=288,
        num_logical_experts=256,
        num_local_experts=36,
        top_k=8,
        hidden_size=5120,
        intermediate_size=2048,
        activation=SimpleNamespace(name="swiglu"),
        w13_weight=torch.empty(0),
    )
    with pytest.raises(NotImplementedError, match="EPLB"):
        adapter.MusaMegaMoE(eplb_experts)

    experts = SimpleNamespace(
        max_num_tokens=256,
        num_experts=256,
        num_logical_experts=256,
        num_local_experts=32,
        top_k=8,
        hidden_size=5120,
        intermediate_size=2048,
        activation=SimpleNamespace(name="swiglu"),
        w13_weight=torch.empty(0),
    )
    backend = adapter.MusaMegaMoE(experts)

    x = _FakeGateTensor((4, 5120))
    w = _FakeGateTensor((256, 5120))
    assert backend.can_use_bf16_mega_gate(x=x, weight=w)

    # Misaligned 16-byte pointer falls back cleanly.
    assert not backend.can_use_bf16_mega_gate(
        x=_FakeGateTensor((4, 5120), ptr=0x1002),
        weight=w,
    )
    # Non-MUSA or non-contiguous tensor falls back.
    assert not backend.can_use_bf16_mega_gate(
        x=_FakeGateTensor((4, 5120), dev_type="cpu"),
        weight=w,
    )
    assert not backend.can_use_bf16_mega_gate(
        x=_FakeGateTensor((4, 5120), contiguous=False),
        weight=w,
    )
    # Unpaired image_bias / image_token_mask falls back.
    assert not backend.can_use_bf16_mega_gate(
        x=x,
        weight=w,
        image_bias=_FakeGateTensor((256,), torch.float32),
        image_token_mask=None,
    )
    # A present auxiliary tensor still has to match MATE's shape and dtype.
    assert not backend.can_use_bf16_mega_gate(
        x=x,
        weight=w,
        image_bias=_FakeGateTensor((8,), torch.float32),
        image_token_mask=_FakeGateTensor((4,), torch.bool),
    )
    assert not backend.can_use_bf16_mega_gate(
        x=x,
        weight=w,
        fix_routing_mask=_FakeGateTensor((4,), torch.bool),
        unmapped_topk_idx=_FakeGateTensor((4, 4), torch.int64),
    )
    assert backend.can_use_bf16_mega_gate(
        x=x,
        weight=w,
        fix_routing_mask=_FakeGateTensor((4,), torch.bool),
        unmapped_topk_idx=_FakeGateTensor((4, 8), torch.int64),
    )
    for rows in (1, 1 << 20):
        assert backend.can_use_bf16_mega_gate(x=_FakeGateTensor((rows, 5120)), weight=w)
    for rows in (0, (1 << 20) + 1):
        assert not backend.can_use_bf16_mega_gate(
            x=_FakeGateTensor((rows, 5120)), weight=w
        )

    # Static MegaGate limits: hidden % 256 != 0 or experts > 512 disables MegaGate.
    unaligned_hidden_experts = SimpleNamespace(
        **{**experts.__dict__, "hidden_size": 5248}
    )
    assert not adapter.MusaMegaMoE(unaligned_hidden_experts).supports_bf16_mega_gate()
    too_many_experts = SimpleNamespace(
        **{**experts.__dict__, "num_experts": 1024, "num_logical_experts": 1024}
    )
    assert not adapter.MusaMegaMoE(too_many_experts).supports_bf16_mega_gate()


def _applied_source(relative_patch: str, relative_source: str) -> str:
    pin = os.environ.get("PIN_REPO")
    if not pin:
        pytest.skip("PIN_REPO is not set")
    upstream = Path(pin) / relative_source
    if not upstream.is_file():
        pytest.skip("clean v0.36 source is not available")
    import subprocess
    import tempfile

    patch = (
        Path(__file__).resolve().parents[1]
        / "vllm_musa/patches/series"
        / relative_patch
    )
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        dest = root / relative_source
        dest.parent.mkdir(parents=True)
        dest.write_bytes(upstream.read_bytes())
        subprocess.run(
            ["git", "apply", "--recount", "-p1", str(patch)], cwd=root, check=True
        )
        return dest.read_text()


def test_declined_mega_gate_uses_fused_topk_with_the_same_arguments() -> None:
    source = _applied_source(
        "02-models/vllm/models/deepseek_v4/nvidia/model.py.patch",
        "vllm/models/deepseek_v4/nvidia/model.py",
    )
    tree = ast.parse(source)
    fn = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
        and node.name == "forward"
        and any(
            isinstance(d, ast.arg) and d.arg == "mega_gate_metadata"
            for d in node.args.args
        )
    )
    tree.body = [fn]
    calls = {}

    def bf16_mega_gate(*args, **kwargs):
        calls["mega"] = kwargs
        return None

    def fused_topk_bias(**kwargs):
        calls["fallback"] = kwargs
        return ("weights", "ids")

    hidden = SimpleNamespace(shape=(4, 5120))
    weight = SimpleNamespace(shape=(256, 5120))
    bias = object()
    metadata = SimpleNamespace(
        image_token_mask=None, safe_hash_input_ids=None, hash_token_mask=None
    )

    class Gate:
        def __init__(self):
            self.weight = weight
            self.e_score_correction_bias = SimpleNamespace(data=bias)
            self.tid2eid = None

        def __call__(self, hidden_states):
            return hidden_states, None

    layer = SimpleNamespace(
        gate=Gate(),
        experts=type(
            "Experts",
            (),
            {
                "can_use_bf16_mega_gate": staticmethod(lambda **kwargs: True),
                "__call__": lambda self, *args: SimpleNamespace(
                    view=lambda shape: "out"
                ),
            },
        )(),
        shared_experts=object(),
        n_activated_experts=6,
        scoring_func="sqrtsoftplus",
        renormalize=True,
        hash_indices_dtype=torch.int64,
        routed_scaling_factor=1.5,
        image_sentinel_lo=0,
        ep_rank=3,
        n_experts=256,
        use_native_mega_moe=True,
        use_mega_gate=True,
    )
    namespace = {
        "MegaGateRoutingMetadata": object,
        "bf16_mega_gate": bf16_mega_gate,
        "fused_topk_bias": fused_topk_bias,
        "current_platform": SimpleNamespace(is_musa=lambda: True),
        "torch": torch,
    }
    exec(compile(tree, "applied-model", "exec"), namespace)
    namespace["forward"](layer, hidden, mega_gate_metadata=metadata, input_ids=None)
    assert calls["fallback"]["hidden_states"] is hidden
    assert calls["fallback"]["e_score_correction_bias"] is bias
    assert calls["fallback"]["topk"] == 6
    assert calls["fallback"]["indices_type"] is torch.int64
    assert calls["fallback"]["routed_scaling_factor"] == 1.5
    assert calls["fallback"]["bias_vl"] is None


def test_musa_weight_finish_keeps_the_packed_parameters() -> None:
    source = _applied_source(
        "01-components/vllm/model_executor/layers/fused_moe/deep_gemm_mega_moe.py.patch",
        "vllm/model_executor/layers/fused_moe/deep_gemm_mega_moe.py",
    )
    tree = ast.parse(source)
    fn = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "_finish_musa_weights"
    )
    tree.body = [fn]
    packed = {
        name: object()
        for name in ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale")
    }
    transformed = object()

    class Backend:
        def transform_weights(self, **kwargs):
            return transformed

    layer = SimpleNamespace(_musa=Backend(), _musa_weights=None, **packed)
    namespace = {}
    exec(compile(tree, "applied-moe", "exec"), namespace)
    namespace["_finish_musa_weights"](layer)
    assert layer._musa_weights is transformed
    for name, value in packed.items():
        assert getattr(layer, name) is value
