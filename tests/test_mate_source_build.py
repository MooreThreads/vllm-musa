"""Contract checks for the pinned MATE wrapper build stage."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCKERFILE = ROOT / "docker/musa.Dockerfile"
BUILDER = ROOT / "docker/build_mate_packages.py"
PRIVATE_REQUIREMENTS = ROOT / "requirements/musa_private.txt"
SOURCE_REQUIREMENTS = ROOT / "requirements/mate_source.txt"


def test_mate_source_pin_and_wrapper_builder_are_tracked() -> None:
    pins = (ROOT / "third_party/PINS").read_text(encoding="utf-8")
    assert "MATE_TAG=v0.2.8.post1" in pins
    assert "MATE_COMMIT=234a3b946484920ef25230541216c58789881c72" in pins
    assert BUILDER.is_file()
    assert "_verify_source_version" in BUILDER.read_text(encoding="utf-8")
    assert "submodule" in BUILDER.read_text(encoding="utf-8")
    assert "update" in BUILDER.read_text(encoding="utf-8")


def test_builder_covers_mate_and_every_source_built_wrapper() -> None:
    source = BUILDER.read_text(encoding="utf-8")
    private_requirements = PRIVATE_REQUIREMENTS.read_text(encoding="utf-8")
    source_requirements = SOURCE_REQUIREMENTS.read_text(encoding="utf-8")
    for distribution in (
        "mate",
        "flash_attn_3",
        "flash_mla",
        "deep-gemm",
        "flashinfer-python",
        "sageattention",
    ):
        assert distribution in source_requirements
        assert not re.search(
            rf"^{re.escape(distribution)}==", private_requirements, re.M
        )
    for wrapper in (
        "_CORE_PROJECT",
        "wrappers/flash-attention",
        "wrappers/FlashMLA",
        "wrappers/FlashInfer",
        "wrappers/DeepGEMM",
        "wrappers/SageAttention",
    ):
        assert wrapper in source
    assert "mate-mubin" not in source


def test_docker_keeps_core_mate_and_mubin_binary_only() -> None:
    dockerfile = DOCKERFILE.read_text(encoding="utf-8")
    assert "FROM vllm_musa_deps AS mate_packages" in dockerfile
    assert "build_mate_packages.py" in dockerfile
    assert '--index-url "${MUSA_PIP_INDEX_URL}"' in dockerfile
    assert "FROM vllm_musa_deps AS vllm_runtime" in dockerfile
    assert "COPY --from=mate_packages /tmp/mate-wheels/" in dockerfile
    assert "mate-mubin" in dockerfile or "musa_private.txt" in dockerfile
    assert "mate-mubin" in PRIVATE_REQUIREMENTS.read_text(encoding="utf-8")
    assert "mate-mubin" not in SOURCE_REQUIREMENTS.read_text(encoding="utf-8")


def test_docker_excludes_only_source_built_wrappers_from_index_install() -> None:
    dockerfile = DOCKERFILE.read_text(encoding="utf-8")
    assert "requirements/mate_source.txt" in dockerfile
    assert (
        "--requirements /tmp/vllm-runtime-requirements/requirements/mate_source.txt"
        in dockerfile
    )
    assert "mate-mubin" in PRIVATE_REQUIREMENTS.read_text(encoding="utf-8")
