import ast
import importlib.util
import itertools
import sys
from pathlib import Path

POLICY_PATH = (
    Path(__file__).parents[1]
    / "vllm_musa/model_executor/layers/fused_moe/dispatch_policy.py"
)
SPEC = importlib.util.spec_from_file_location(
    "musa_fused_moe_dispatch_policy", POLICY_PATH
)
assert SPEC is not None and SPEC.loader is not None
POLICY = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = POLICY
SPEC.loader.exec_module(POLICY)

MUSA_FUSED_MOE_DISPATCH_ENV = POLICY.MUSA_FUSED_MOE_DISPATCH_ENV
MusaFusedMoeBackend = POLICY.MusaFusedMoeBackend
MusaFusedMoeShape = POLICY.MusaFusedMoeShape
MusaFusedMoeThresholds = POLICY.MusaFusedMoeThresholds
parse_dispatch_backend = POLICY.parse_dispatch_backend
select_fused_moe_backend = POLICY.select_fused_moe_backend
thresholds_for_shape = POLICY.thresholds_for_shape
FUSED_MOE_PATH = (
    Path(__file__).parents[1] / "vllm_musa/model_executor/layers/fused_moe/fused_moe.py"
)
PLATFORM_PATH = Path(__file__).parents[1] / "vllm_musa/platform.py"


def _shape(**overrides):
    values = {
        "device_capability": (3, 1),
        "multiprocessor_count": 64,
        "local_experts": 128,
        "w1_output_size": 768,
        "w2_input_size": 384,
        "hidden_size": 4096,
        "top_k": 8,
        "block_n": 128,
        "block_k": 128,
        "activation": "silu",
        "expert_parallel": False,
        "hidden_dtype": "torch.bfloat16",
        "weight_dtype": "torch.float8_e4m3fn",
        "scale_dtype": "torch.float32",
        "w1_scale_shape": (128, 6, 32),
        "w2_scale_shape": (128, 32, 3),
        "gemv_block": "auto",
        "graph_mode": "eager",
    }
    values.update(overrides)
    return MusaFusedMoeShape(**values)


def test_unknown_shape_stays_on_upstream_path():
    shape = _shape()

    assert thresholds_for_shape(shape).source == "uncalibrated-shape"
    assert (
        select_fused_moe_backend(
            shape=shape,
            num_tokens=4,
            can_use_gemv=True,
            can_use_grouped_gemm=True,
            stream_is_capturing=False,
        )
        == MusaFusedMoeBackend.UPSTREAM
    )
    assert (
        select_fused_moe_backend(
            shape=shape,
            num_tokens=16,
            can_use_gemv=True,
            can_use_grouped_gemm=True,
            stream_is_capturing=False,
        )
        == MusaFusedMoeBackend.UPSTREAM
    )


def test_mp48_dsv4_native_gemv_boundary_and_shape_isolation():
    for graph_mode in ("eager", "capture"):
        shape = _shape(
            multiprocessor_count=48,
            local_experts=256,
            w1_output_size=512,
            w2_input_size=256,
            top_k=6,
            w1_scale_shape=(256, 4, 32),
            w2_scale_shape=(256, 32, 2),
            gemv_block="16x8",
            graph_mode=graph_mode,
        )
        for num_tokens in (1, 2, 8, 11, 12, 13, 16):
            backend = select_fused_moe_backend(
                shape=shape,
                num_tokens=num_tokens,
                can_use_gemv=True,
                can_use_grouped_gemm=True,
                stream_is_capturing=graph_mode == "capture",
            )
            expected = (
                MusaFusedMoeBackend.GEMV
                if num_tokens <= 12
                else MusaFusedMoeBackend.UPSTREAM
            )
            assert backend == expected
        for override in (
            {"top_k": 8},
            {"local_experts": 128},
            {"expert_parallel": True},
        ):
            unrelated = _shape(**{**shape.__dict__, **override})
            assert thresholds_for_shape(unrelated).source == "uncalibrated-shape"


def test_mp56_dsv4_native_gemv_boundary():
    for graph_mode in ("eager", "capture"):
        shape = _shape(
            multiprocessor_count=56,
            local_experts=256,
            w1_output_size=512,
            w2_input_size=256,
            top_k=6,
            w1_scale_shape=(256, 4, 32),
            w2_scale_shape=(256, 32, 2),
            gemv_block="16x8",
            graph_mode=graph_mode,
        )
        assert thresholds_for_shape(shape).gemv_max_tokens == 8
        for num_tokens in (1, 2, 5, 8, 9, 10, 12, 13, 16):
            backend = select_fused_moe_backend(
                shape=shape,
                num_tokens=num_tokens,
                can_use_gemv=True,
                can_use_grouped_gemm=True,
                stream_is_capturing=graph_mode == "capture",
            )
            expected = (
                MusaFusedMoeBackend.GEMV
                if num_tokens <= 8
                else MusaFusedMoeBackend.UPSTREAM
            )
            assert backend == expected


def test_qwen3_30b_a3b_tp1_native_gemv_boundary_and_shape_isolation():
    for multiprocessor_count, graph_mode in itertools.product(
        (56, 60), ("eager", "capture")
    ):
        shape = _shape(
            multiprocessor_count=multiprocessor_count,
            local_experts=128,
            w1_output_size=1536,
            w2_input_size=768,
            hidden_size=2048,
            top_k=8,
            w1_scale_shape=(128, 12, 16),
            w2_scale_shape=(128, 16, 6),
            graph_mode=graph_mode,
        )
        thresholds = thresholds_for_shape(shape)
        assert thresholds.gemv_max_tokens == 3
        assert thresholds.grouped_gemm_min_tokens is None
        assert thresholds.source.startswith(f"s5000-mp{multiprocessor_count}-")
        for num_tokens in (1, 2, 3, 4, 8, 16, 64, 4096):
            backend = select_fused_moe_backend(
                shape=shape,
                num_tokens=num_tokens,
                can_use_gemv=True,
                can_use_grouped_gemm=True,
                stream_is_capturing=graph_mode == "capture",
            )
            expected = (
                MusaFusedMoeBackend.GEMV
                if num_tokens <= 3
                else MusaFusedMoeBackend.UPSTREAM
            )
            assert backend == expected
        for override in (
            {"multiprocessor_count": 48},
            {"expert_parallel": True},
            {
                "local_experts": 16,
                "w1_scale_shape": (16, 12, 16),
                "w2_scale_shape": (16, 16, 6),
            },
            {
                "w1_output_size": 768,
                "w2_input_size": 384,
                "w1_scale_shape": (128, 6, 16),
                "w2_scale_shape": (128, 16, 3),
            },
        ):
            unrelated = _shape(**{**shape.__dict__, **override})
            assert thresholds_for_shape(unrelated).source == "uncalibrated-shape"


def _dsv4_tp8_shape(multiprocessor_count, graph_mode):
    return _shape(
        multiprocessor_count=multiprocessor_count,
        local_experts=256,
        w1_output_size=512,
        w2_input_size=256,
        top_k=6,
        w1_scale_shape=(256, 4, 32),
        w2_scale_shape=(256, 32, 2),
        gemv_block="16x8",
        graph_mode=graph_mode,
    )


def test_mp56_dsv4_triton_configs_cover_the_upstream_decode_ladder():
    for graph_mode in ("eager", "capture"):
        shape = _dsv4_tp8_shape(56, graph_mode)
        # Every calibrated target (5R) and draft (4R) decode shape.
        for num_tokens in sorted(POLICY._DSV4_TP8_MP56_TRITON_CONFIGS):
            config = POLICY.triton_config_for_shape(shape, num_tokens)
            assert config is not None, num_tokens
            assert config["BLOCK_SIZE_M"] in (16, 32)
            assert config["BLOCK_SIZE_K"] == 128
            assert config["GROUP_SIZE_M"] == 1
            assert config["num_stages"] == 1
        # 64 DSpark-4 requests are 320 target tokens.
        assert max(POLICY._DSV4_TP8_MP56_TRITON_CONFIGS) == 320
        # Outside the calibrated range the tuned-folder lookup is kept.
        for num_tokens in (1, 8, 9, 321, 4096):
            assert POLICY.triton_config_for_shape(shape, num_tokens) is None


def _dsv41_folded_shape(local_experts, top_k, multiprocessor_count, graph_mode):
    return _shape(
        multiprocessor_count=multiprocessor_count,
        local_experts=local_experts,
        w1_output_size=576,
        w2_input_size=288,
        hidden_size=5120,
        top_k=top_k,
        block_n=32,
        block_k=32,
        w1_scale_shape=(local_experts, 18, 160),
        w2_scale_shape=(local_experts, 160, 9),
        graph_mode=graph_mode,
    )


def test_mp56_dsv41_folded_triton_configs_cover_verify_and_prefill_batches():
    # Target experts: from past the expert-dedup MMA range (9 tokens) to the
    # 4096-token prefill chunk. Draft experts: from past its 16 tokens.
    for (experts, top_k), first, last in (((385, 7), 10, 4096), ((129, 4), 17, 256)):
        table = POLICY._DSV41_TP8_FOLDED_MP56_TABLES[(experts, top_k)]
        assert (min(table), max(table)) == (first, last)
        for graph_mode in ("eager", "capture"):
            shape = _dsv41_folded_shape(experts, top_k, 56, graph_mode)
            for num_tokens in sorted(table):
                config = POLICY.triton_config_for_shape(shape, num_tokens)
                assert config == table[num_tokens], num_tokens
                # One tile shape for every batch size: the per-row rounding then
                # matches the default config above 64 tokens at any batch size.
                tile = (
                    config["BLOCK_SIZE_M"],
                    config["BLOCK_SIZE_N"],
                    config["BLOCK_SIZE_K"],
                )
                assert tile == (32, 32, 32)
                assert config["num_warps"] == 4
                assert config["num_stages"] == 1
            for num_tokens in (first - 1, last + 1):
                assert POLICY.triton_config_for_shape(shape, num_tokens) is None
        assert POLICY.has_triton_only_calibration(
            local_experts=experts,
            w1_output_size=576,
            w2_input_size=288,
            hidden_size=5120,
            top_k=top_k,
        )


def test_dsv41_folded_triton_configs_fallback_across_full_s5000_bins_and_reject_mpx():
    expected = POLICY._DSV41_TP8_FOLDED_MP56_TABLES[(385, 7)][40]
    for multiprocessor_count in (48, 56, 60, 64):
        shape = _dsv41_folded_shape(385, 7, multiprocessor_count, "capture")
        assert POLICY.triton_config_for_shape(shape, 40) == expected
    # Virtualized <48-MP MPX slices and non-(3, 1) capabilities must not inherit
    # full-card S5000 launch configs.
    for mpx_count in (16, 24, 30):
        mpx_shape = _dsv41_folded_shape(385, 7, mpx_count, "capture")
        assert POLICY.triton_config_for_shape(mpx_shape, 40) is None
    other_arch = _shape(
        **{
            **_dsv41_folded_shape(385, 7, 60, "capture").__dict__,
            "device_capability": (4, 0),
        }
    )
    assert POLICY.triton_config_for_shape(other_arch, 40) is None
    # Unfolded top-6 on MP56 resolves the unfolded MP60 table, never the folded
    # (385, 7) table; mismatched (384, 7) stays uncalibrated.
    unfolded = _dsv41_folded_shape(384, 6, 56, "capture")
    unfolded = _shape(
        **{
            **unfolded.__dict__,
            "w1_scale_shape": (384, 18, 160),
            "w2_scale_shape": (384, 160, 9),
        }
    )
    assert (
        POLICY.triton_config_for_shape(unfolded, 40)
        == POLICY._DSV41_TP8_MP60_TRITON_CONFIGS[32]
    )
    mismatched = _shape(**{**unfolded.__dict__, "top_k": 7})
    assert POLICY.triton_config_for_shape(mismatched, 40) is None


def test_triton_config_lookup_uses_nearest_entry_and_returns_a_copy():
    shape = _dsv4_tp8_shape(56, "capture")
    table = POLICY._CALIBRATED_TRITON_CONFIGS[shape]
    assert POLICY.triton_config_for_shape(shape, 30) == table[28]
    assert POLICY.triton_config_for_shape(shape, 70) == table[65]
    config = POLICY.triton_config_for_shape(shape, 25)
    config["BLOCK_SIZE_M"] = 64
    assert table[25]["BLOCK_SIZE_M"] == 16


def test_triton_configs_fallback_across_full_s5000_bins_and_reject_mpx():
    expected = POLICY._CALIBRATED_TRITON_CONFIGS[_dsv4_tp8_shape(56, "eager")][25]
    for multiprocessor_count in (48, 56, 60, 64):
        for graph_mode in ("eager", "capture"):
            shape = _dsv4_tp8_shape(multiprocessor_count, graph_mode)
            assert POLICY.triton_config_for_shape(shape, 25) == expected
    for mpx_count in (24, 32):
        assert (
            POLICY.triton_config_for_shape(_dsv4_tp8_shape(mpx_count, "eager"), 25)
            is None
        )
    unrelated = _shape(**{**_dsv4_tp8_shape(56, "eager").__dict__, "top_k": 8})
    assert POLICY.triton_config_for_shape(unrelated, 25) is None


def test_upstream_fallback_applies_calibrated_triton_config_only():
    source = FUSED_MOE_PATH.read_text()
    assert "triton_config_for_shape(shape, hidden_states.shape[0])" in source
    assert "if backend == MusaFusedMoeBackend.UPSTREAM and shape is not None" in source
    assert "with _upstream_triton_config_scope(triton_config):" in source
    tree = ast.parse(source)
    scope = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
        and node.name == "_upstream_triton_config_scope"
    )
    # The previous config is restored even when the fused-experts call raises.
    tries = [node for node in ast.walk(scope) if isinstance(node, ast.Try)]
    assert tries and any(
        "_config = previous" in ast.unparse(stmt)
        for node in tries
        for stmt in node.finalbody
    )


def test_fused_experts_dispatch_rejects_non_positive_clamp_limit():
    source = FUSED_MOE_PATH.read_text()
    assert "if gemm1_clamp_limit is not None and gemm1_clamp_limit <= 0:" in source


def test_grouped_gemm_is_never_selected_during_capture():
    shape = _shape()

    assert (
        select_fused_moe_backend(
            shape=shape,
            num_tokens=4096,
            can_use_gemv=True,
            can_use_grouped_gemm=True,
            stream_is_capturing=True,
            requested=MusaFusedMoeBackend.GROUPED_GEMM,
        )
        == MusaFusedMoeBackend.UPSTREAM
    )


def test_calibrated_threshold_boundaries_and_device_identity(monkeypatch):
    shape = _shape()
    thresholds = MusaFusedMoeThresholds(
        gemv_max_tokens=4,
        grouped_gemm_min_tokens=16,
        source="test-calibration",
    )
    monkeypatch.setattr(POLICY, "_CALIBRATED_THRESHOLDS", {shape: thresholds})

    assert (
        select_fused_moe_backend(
            shape=shape,
            num_tokens=4,
            can_use_gemv=True,
            can_use_grouped_gemm=True,
            stream_is_capturing=False,
        )
        == MusaFusedMoeBackend.GEMV
    )
    assert (
        select_fused_moe_backend(
            shape=shape,
            num_tokens=5,
            can_use_gemv=True,
            can_use_grouped_gemm=True,
            stream_is_capturing=False,
        )
        == MusaFusedMoeBackend.UPSTREAM
    )
    assert (
        select_fused_moe_backend(
            shape=shape,
            num_tokens=16,
            can_use_gemv=True,
            can_use_grouped_gemm=True,
            stream_is_capturing=False,
        )
        == MusaFusedMoeBackend.GROUPED_GEMM
    )
    assert thresholds_for_shape(_shape(device_capability=(4, 0))).source == (
        "uncalibrated-shape"
    )
    assert thresholds_for_shape(_shape(multiprocessor_count=24)).source == (
        "uncalibrated-shape"
    )
    fallback_mp56 = thresholds_for_shape(_shape(multiprocessor_count=56))
    assert fallback_mp56.gemv_max_tokens == 4
    assert fallback_mp56.grouped_gemm_min_tokens == 16
    assert fallback_mp56.source == "test-calibration-mp64-fallback-mp56"


def test_every_calibrated_shape_passes_the_dimension_prefilter():
    for shape in (*POLICY._CALIBRATED_THRESHOLDS, *POLICY._CALIBRATED_TRITON_CONFIGS):
        assert POLICY.has_calibrated_dimensions(
            local_experts=shape.local_experts,
            w1_output_size=shape.w1_output_size,
            w2_input_size=shape.w2_input_size,
            hidden_size=shape.hidden_size,
            top_k=shape.top_k,
        ), shape


def test_calibrated_dimension_prefilter(monkeypatch):
    dimensions = frozenset({(128, 512, 256, 4096, 6)})
    monkeypatch.setattr(POLICY, "_CALIBRATED_DIMENSIONS", dimensions)
    assert POLICY.has_calibrated_dimensions(
        local_experts=128,
        w1_output_size=512,
        w2_input_size=256,
        hidden_size=4096,
        top_k=6,
    )
    assert not POLICY.has_calibrated_dimensions(
        local_experts=64,
        w1_output_size=512,
        w2_input_size=256,
        hidden_size=4096,
        top_k=6,
    )


def test_s5000_calibrated_shapes_use_route_worst_boundaries():
    qwen = _shape(
        multiprocessor_count=60,
        local_experts=256,
        w1_output_size=256,
        w2_input_size=128,
        hidden_size=2048,
        top_k=8,
        w1_scale_shape=(256, 2, 16),
        w2_scale_shape=(256, 16, 1),
    )
    dsv4 = _shape(
        multiprocessor_count=60,
        local_experts=256,
        w1_output_size=512,
        w2_input_size=256,
        hidden_size=4096,
        top_k=6,
        w1_scale_shape=(256, 4, 32),
        w2_scale_shape=(256, 32, 2),
        gemv_block="32x8",
    )
    dsv2 = _shape(
        multiprocessor_count=60,
        local_experts=64,
        w1_output_size=2816,
        w2_input_size=1408,
        hidden_size=2048,
        top_k=6,
        w1_scale_shape=(64, 22, 16),
        w2_scale_shape=(64, 16, 11),
    )

    assert thresholds_for_shape(qwen).gemv_max_tokens == 13
    assert thresholds_for_shape(qwen).grouped_gemm_min_tokens is None
    assert thresholds_for_shape(dsv4).gemv_max_tokens == 5
    dsv4_block16 = _shape(
        multiprocessor_count=60,
        local_experts=256,
        w1_output_size=512,
        w2_input_size=256,
        hidden_size=4096,
        top_k=6,
        w1_scale_shape=(256, 4, 32),
        w2_scale_shape=(256, 32, 2),
        gemv_block="16x8",
    )
    assert thresholds_for_shape(dsv4_block16).gemv_max_tokens == 12
    dsv4_block16_capture = _shape(
        multiprocessor_count=60,
        local_experts=256,
        w1_output_size=512,
        w2_input_size=256,
        hidden_size=4096,
        top_k=6,
        w1_scale_shape=(256, 4, 32),
        w2_scale_shape=(256, 32, 2),
        gemv_block="16x8",
        graph_mode="capture",
    )
    assert thresholds_for_shape(dsv4_block16_capture).gemv_max_tokens == 12
    dsv4_block16_mp56 = _shape(
        multiprocessor_count=56,
        local_experts=256,
        w1_output_size=512,
        w2_input_size=256,
        hidden_size=4096,
        top_k=6,
        w1_scale_shape=(256, 4, 32),
        w2_scale_shape=(256, 32, 2),
        gemv_block="16x8",
    )
    assert thresholds_for_shape(dsv4_block16_mp56).gemv_max_tokens == 8
    dsv4_block16_mp56_capture = _shape(
        multiprocessor_count=56,
        local_experts=256,
        w1_output_size=512,
        w2_input_size=256,
        hidden_size=4096,
        top_k=6,
        w1_scale_shape=(256, 4, 32),
        w2_scale_shape=(256, 32, 2),
        gemv_block="16x8",
        graph_mode="capture",
    )
    assert thresholds_for_shape(dsv4_block16_mp56_capture).gemv_max_tokens == 8
    assert thresholds_for_shape(dsv4).grouped_gemm_min_tokens is None
    assert thresholds_for_shape(dsv2).gemv_max_tokens == 3
    assert thresholds_for_shape(dsv2).grouped_gemm_min_tokens is None

    dsv2_capture = _shape(**{**dsv2.__dict__, "graph_mode": "capture"})
    assert thresholds_for_shape(dsv2_capture).gemv_max_tokens == 1
    assert thresholds_for_shape(dsv2_capture).grouped_gemm_min_tokens is None


def test_s5000_calibration_full_card_mp_fallback_and_layout_isolation():
    shape = _shape(
        multiprocessor_count=60,
        local_experts=64,
        w1_output_size=2816,
        w2_input_size=1408,
        hidden_size=2048,
        top_k=6,
        w1_scale_shape=(64, 22, 16),
        w2_scale_shape=(64, 16, 11),
    )

    for mp_bin in (48, 56, 64):
        resolved = thresholds_for_shape(
            _shape(**{**shape.__dict__, "multiprocessor_count": mp_bin})
        )
        assert resolved.gemv_max_tokens == 3
        assert resolved.source.endswith(f"-mp60-fallback-mp{mp_bin}")
    # Exact MP entries always take precedence over adjacent full-card bins.
    assert thresholds_for_shape(_dsv4_tp8_shape(48, "eager")).gemv_max_tokens == 12
    assert thresholds_for_shape(_dsv4_tp8_shape(56, "eager")).gemv_max_tokens == 8
    assert thresholds_for_shape(_dsv4_tp8_shape(60, "eager")).gemv_max_tokens == 12
    mp64_dsv4 = thresholds_for_shape(_dsv4_tp8_shape(64, "eager"))
    assert mp64_dsv4.gemv_max_tokens == 12
    assert mp64_dsv4.source.endswith("-mp60-fallback-mp64")
    # 24-MP MPX slices and transposed scale layouts stay uncalibrated.
    assert thresholds_for_shape(
        _shape(**{**shape.__dict__, "multiprocessor_count": 24})
    ).source == ("uncalibrated-shape")
    assert thresholds_for_shape(
        _shape(**{**shape.__dict__, "w1_scale_shape": (64, 16, 22)})
    ).source == ("uncalibrated-shape")


def test_pr113_folded_qwen_fp8_shapes_use_measured_tp1_tp2_tp4_boundaries():
    expected_by_tp_w1 = {
        1024: 3,  # TP1
        512: 7,  # TP2
        256: 13,  # TP4
    }
    for w1_output_size, expected_max in expected_by_tp_w1.items():
        w2_input_size = w1_output_size // 2
        for mp_bin in (48, 56, 60, 64):
            for graph_mode in ("eager", "capture"):
                folded_qwen = _shape(
                    multiprocessor_count=mp_bin,
                    local_experts=257,
                    w1_output_size=w1_output_size,
                    w2_input_size=w2_input_size,
                    hidden_size=2048,
                    top_k=9,
                    w1_scale_shape=(257, w1_output_size // 128, 16),
                    w2_scale_shape=(257, 16, w2_input_size // 128),
                    graph_mode=graph_mode,
                )
                policy = thresholds_for_shape(folded_qwen)
                assert policy.gemv_max_tokens == expected_max
                assert policy.grouped_gemm_min_tokens is None
                if mp_bin == 64:
                    assert policy.source.startswith(
                        f"s5000-mp64-20261127-folded-e257-n{w1_output_size}-k2048-{graph_mode}-"
                    )
                else:
                    assert policy.source.endswith(f"-mp64-fallback-mp{mp_bin}")
        # 24-MP MPX slices and mismatched top-k stay uncalibrated.
        mpx_qwen = _shape(
            multiprocessor_count=24,
            local_experts=257,
            w1_output_size=w1_output_size,
            w2_input_size=w2_input_size,
            hidden_size=2048,
            top_k=9,
            w1_scale_shape=(257, w1_output_size // 128, 16),
            w2_scale_shape=(257, 16, w2_input_size // 128),
        )
        assert thresholds_for_shape(mpx_qwen).source == "uncalibrated-shape"
        wrong_topk = _shape(
            **{**mpx_qwen.__dict__, "multiprocessor_count": 64, "top_k": 8}
        )
        assert thresholds_for_shape(wrong_topk).source == "uncalibrated-shape"


def test_qwen35_bf16_decode_gemv_uses_tp4_local_crossover():
    shape = _shape(
        multiprocessor_count=60,
        local_experts=257,
        w1_output_size=256,
        w2_input_size=128,
        hidden_size=2048,
        top_k=9,
        block_n=0,
        block_k=0,
        weight_dtype="torch.bfloat16",
        scale_dtype="none",
        w1_scale_shape=(),
        w2_scale_shape=(),
    )

    assert thresholds_for_shape(shape).gemv_max_tokens == 12
    for token_count in (1, 4, 8, 12):
        assert (
            select_fused_moe_backend(
                shape=shape,
                num_tokens=token_count,
                can_use_gemv=True,
                can_use_grouped_gemm=False,
                stream_is_capturing=False,
            )
            == MusaFusedMoeBackend.GEMV
        )
    assert (
        select_fused_moe_backend(
            shape=shape,
            num_tokens=16,
            can_use_gemv=True,
            can_use_grouped_gemm=False,
            stream_is_capturing=False,
        )
        == MusaFusedMoeBackend.UPSTREAM
    )
    capture_shape = _shape(**{**shape.__dict__, "graph_mode": "capture"})
    assert thresholds_for_shape(capture_shape).gemv_max_tokens == 12

    unfolded = _shape(
        multiprocessor_count=60,
        local_experts=256,
        w1_output_size=256,
        w2_input_size=128,
        hidden_size=2048,
        top_k=8,
        block_n=0,
        block_k=0,
        weight_dtype="torch.bfloat16",
        scale_dtype="none",
        w1_scale_shape=(),
        w2_scale_shape=(),
    )
    assert thresholds_for_shape(unfolded).gemv_max_tokens == 12


def test_force_modes_preserve_eligibility_checks():
    shape = _shape()

    assert (
        select_fused_moe_backend(
            shape=shape,
            num_tokens=64,
            can_use_gemv=True,
            can_use_grouped_gemm=False,
            stream_is_capturing=False,
            requested=MusaFusedMoeBackend.GROUPED_GEMM,
        )
        == MusaFusedMoeBackend.UPSTREAM
    )
    assert (
        select_fused_moe_backend(
            shape=shape,
            num_tokens=64,
            can_use_gemv=False,
            can_use_grouped_gemm=False,
            stream_is_capturing=False,
            requested=MusaFusedMoeBackend.GEMV,
        )
        == MusaFusedMoeBackend.UPSTREAM
    )


def test_forced_gemv_preserves_capture_calibration_boundary(monkeypatch):
    eager_shape = _shape(graph_mode="eager")
    capture_shape = _shape(graph_mode="capture")
    capture_thresholds = MusaFusedMoeThresholds(
        gemv_max_tokens=4,
        grouped_gemm_min_tokens=None,
        source="capture-test",
    )
    monkeypatch.setattr(
        POLICY,
        "_CALIBRATED_THRESHOLDS",
        {capture_shape: capture_thresholds},
    )

    # Eager force remains a diagnostic override outside calibrated shapes.
    assert (
        select_fused_moe_backend(
            shape=eager_shape,
            num_tokens=64,
            can_use_gemv=True,
            can_use_grouped_gemm=False,
            stream_is_capturing=False,
            requested=MusaFusedMoeBackend.GEMV,
        )
        == MusaFusedMoeBackend.GEMV
    )
    assert (
        select_fused_moe_backend(
            shape=capture_shape,
            num_tokens=4,
            can_use_gemv=True,
            can_use_grouped_gemm=False,
            stream_is_capturing=True,
            requested=MusaFusedMoeBackend.GEMV,
        )
        == MusaFusedMoeBackend.GEMV
    )
    assert (
        select_fused_moe_backend(
            shape=capture_shape,
            num_tokens=5,
            can_use_gemv=True,
            can_use_grouped_gemm=False,
            stream_is_capturing=True,
            requested=MusaFusedMoeBackend.GEMV,
        )
        == MusaFusedMoeBackend.UPSTREAM
    )
    assert (
        select_fused_moe_backend(
            shape=_shape(graph_mode="capture", local_experts=127),
            num_tokens=1,
            can_use_gemv=True,
            can_use_grouped_gemm=False,
            stream_is_capturing=True,
            requested=MusaFusedMoeBackend.GEMV,
        )
        == MusaFusedMoeBackend.UPSTREAM
    )


def test_generic_override_parser(monkeypatch):
    monkeypatch.setenv(MUSA_FUSED_MOE_DISPATCH_ENV, "grouped")
    assert parse_dispatch_backend() == MusaFusedMoeBackend.GROUPED_GEMM

    monkeypatch.setenv(MUSA_FUSED_MOE_DISPATCH_ENV, "invalid")
    try:
        parse_dispatch_backend()
    except ValueError as exc:
        assert MUSA_FUSED_MOE_DISPATCH_ENV in str(exc)
    else:
        raise AssertionError("invalid override must fail closed")


def test_upstream_fallback_does_not_forward_removed_inplace_keyword():
    tree = ast.parse(FUSED_MOE_PATH.read_text())
    dispatch = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "_musa_fused_experts_impl_dispatch"
    )
    upstream_calls = [
        node
        for node in ast.walk(dispatch)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "_musa_original_fused_experts_impl"
    ]

    assert len(upstream_calls) == 1
    assert "inplace" not in {keyword.arg for keyword in upstream_calls[0].keywords}


def test_model_specific_dispatch_environment_is_removed_from_production_code():
    legacy_names = (
        "VLLM_MUSA_DEEPSEEK_V4_FUSED_MOE_GEMV",
        "VLLM_MUSA_DEEPSEEK_V4_MOE_DEEPGEMM_PREFILL",
    )
    source = FUSED_MOE_PATH.read_text() + PLATFORM_PATH.read_text()

    assert all(name not in source for name in legacy_names)
