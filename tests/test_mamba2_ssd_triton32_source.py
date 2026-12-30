from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SERIES = ROOT / "vllm_musa" / "patches" / "series"
TARGETS = (
    "01-components/vllm/model_executor/layers/mamba/ops/ssd_chunk_scan.py.patch",
    "01-components/vllm/model_executor/layers/mamba/ops/ssd_chunk_state.py.patch",
)


def _post_image(source: str) -> str:
    lines = []
    for line in source.splitlines():
        if line.startswith(("+++", "---")):
            continue
        if line.startswith(("+", " ")):
            lines.append(line[1:])
    return "\n".join(lines)


def test_mamba2_ssd_tensor_descriptors_are_hashable_on_musa_triton32() -> None:
    for relative in TARGETS:
        source = (SERIES / relative).read_text()
        assert 'hasattr(tl, "make_tensor_descriptor")' in source
        assert 'hasattr(tl, "_experimental_make_tensor_descriptor")' in source
        assert "def make_tensor_descriptor(" in source
        assert "tl.make_tensor_descriptor(" not in _post_image(source)
