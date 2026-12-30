import ast
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
DEEP_GEMM = (
    ROOT
    / "third_party/vllm/vllm/model_executor/layers/fused_moe/experts/deep_gemm_moe.py"
)


@pytest.mark.parametrize("routes", ["remote", "skew", "mixed"])
def test_pack_routes(routes):
    pytest.importorskip("triton")
    if os.environ.get("TRITON_INTERPRET") == "1":
        torch = pytest.importorskip("torch")
        device = "cpu"
    else:
        pytest.importorskip("torchada")
        torch = pytest.importorskip("torch")
        if not (hasattr(torch, "musa") and torch.musa.is_available()):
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


def test_packed_routes_wiring_in_deep_gemm_experts():
    tree = ast.parse(DEEP_GEMM.read_text(encoding="utf-8"))
    cls = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "DeepGemmExperts"
    )
    apply = next(
        node
        for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name == "apply"
    )
    branch = next(
        node
        for node in ast.walk(apply)
        if isinstance(node, ast.If)
        and any(
            isinstance(child, ast.Attribute) and child.attr == "pack_routes"
            for child in ast.walk(node.test)
        )
    )

    condition = compile(ast.Expression(branch.test), str(DEEP_GEMM), "eval")

    def enabled(use_per_expert, pack_routes, expert_map, expert_tokens_meta):
        return eval(
            condition,
            {
                "use_per_expert": use_per_expert,
                "self": SimpleNamespace(
                    moe_config=SimpleNamespace(pack_routes=pack_routes)
                ),
                "expert_map": expert_map,
                "expert_tokens_meta": expert_tokens_meta,
            },
        )

    assert enabled(True, True, object(), None)
    assert not enabled(False, True, object(), None)
    assert not enabled(True, False, object(), None)
    assert not enabled(True, True, None, None)
    assert not enabled(True, True, object(), object())

    import_node = next(
        node
        for stmt in branch.body
        for node in ast.walk(stmt)
        if isinstance(node, ast.ImportFrom)
        and node.module == "vllm_musa.kernels.packed_routes"
    )
    assert [alias.name for alias in import_node.names] == ["pack_routes"]

    call = next(
        node
        for stmt in branch.body
        for node in ast.walk(stmt)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "pack_routes"
    )
    assert [ast.unparse(arg) for arg in call.args] == [
        "a1q",
        "a1q_scale",
        "topk_ids",
        "expert_map",
        "local_num_experts",
        "a1q_perm",
        "align_used",
    ]

    unpacked = next(
        node
        for stmt in branch.body
        for node in ast.walk(stmt)
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Tuple)
        and [ast.unparse(t) for t in node.targets[0].elts]
        == ["a1q_scale", "grouped_layout", "inv_perm"]
    )
    assert unpacked.value is call
    moved = next(
        node
        for stmt in branch.body
        for node in ast.walk(stmt)
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == "a1q"
    )
    assert ast.unparse(moved.value) == "a1q_perm"

    fallback = next(
        node
        for stmt in branch.orelse
        for node in ast.walk(stmt)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "deepgemm_moe_permute"
    )
    keywords = {kw.arg: ast.unparse(kw.value) for kw in fallback.keywords}
    assert keywords["aq_out"] == "a1q_perm"
    assert keywords["use_expert_counts"] == "use_per_expert"

    aligned = next(
        node
        for node in ast.walk(apply)
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Tuple)
        and [ast.unparse(t) for t in node.targets[0].elts] == ["M_sum", "align_used"]
        and isinstance(node.value, ast.Call)
        and getattr(node.value.func, "id", None) == "compute_aligned_M_and_alignment"
    )
    assert aligned is not None
