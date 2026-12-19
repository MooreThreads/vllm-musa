"""Contract checks for the pinned MATE wrapper build stage."""

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCKERFILE = ROOT / "docker/musa.Dockerfile"
BUILDER = ROOT / "docker/build_mate_packages.py"
MANIFEST = ROOT / "MANIFEST.in"
PRIVATE_REQUIREMENTS = ROOT / "requirements/musa_private.txt"


def test_mate_source_pin_and_wrapper_builder_are_tracked() -> None:
    pins = (ROOT / "third_party/PINS").read_text(encoding="utf-8")
    assert "MATE_TAG=v0.2.9" in pins
    assert "MATE_COMMIT=d266318599834bb071d2fd629c52150774198fb7" in pins
    assert BUILDER.is_file()
    assert "_verify_source_version" in BUILDER.read_text(encoding="utf-8")
    assert "submodule" in BUILDER.read_text(encoding="utf-8")
    assert "update" in BUILDER.read_text(encoding="utf-8")
    assert "include docker/build_mate_packages.py" in MANIFEST.read_text(
        encoding="utf-8"
    )


def test_builder_covers_mate_and_every_source_built_wrapper() -> None:
    source = BUILDER.read_text(encoding="utf-8")
    private_requirements = PRIVATE_REQUIREMENTS.read_text(encoding="utf-8")
    for distribution in (
        "mate",
        "flash_attn_3",
        "flash_mla",
        "deep-gemm",
        "flashinfer-python",
        "sageattention",
    ):
        assert not re.search(
            rf"^{re.escape(distribution)}==", private_requirements, re.M
        )
    assert "_discover_projects" in source
    assert "_EXCLUDED_PROJECTS" in source


def test_docker_keeps_only_mubin_binary_only() -> None:
    dockerfile = DOCKERFILE.read_text(encoding="utf-8")
    assert "FROM vllm_musa_deps AS mate_packages" in dockerfile
    assert "build_mate_packages.py" in dockerfile
    assert '--index-url "${MUSA_PIP_INDEX_URL}"' in dockerfile
    assert "FROM vllm_musa_deps AS vllm_runtime" in dockerfile
    assert "COPY --from=mate_packages /tmp/mate-wheels/" in dockerfile
    assert "requirements/musa_private.txt" in dockerfile
    assert "mate-mubin" in PRIVATE_REQUIREMENTS.read_text(encoding="utf-8")
    assert "tilelang-musa" not in PRIVATE_REQUIREMENTS.read_text(encoding="utf-8")
    assert "mate-build-private-dependencies.txt" in dockerfile
    assert "mate-build-tilelang-dependencies.txt" in dockerfile
    assert "mate-build-public-dependencies.txt" in dockerfile


def test_builder_extracts_tilelang_from_pinned_mate_metadata(tmp_path: Path) -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location("build_mate_packages", BUILDER)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    source = tmp_path / "mate"
    source.mkdir()
    (source / "pyproject.toml").write_text(
        '[project]\nname = "mate"\ndependencies = ["torch>=2.7.0", '
        '"tilelang-musa==0.1.12+musa.5", "new-dependency>=1"]\n',
        encoding="utf-8",
    )
    output = tmp_path / "mate-build-dependencies.txt"
    module._write_dependency_requirements(source, output)
    assert output.read_text(encoding="utf-8") == (
        "torch>=2.7.0\ntilelang-musa==0.1.12+musa.5\nnew-dependency>=1\n"
    )


def test_builder_partitions_metadata_dependencies_by_index(tmp_path: Path) -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location("build_mate_packages", BUILDER)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    source = tmp_path / "mate"
    source.mkdir()
    (source / "pyproject.toml").write_text(
        '[project]\nname = "mate"\ndependencies = ["torch>=2.7.0", '
        '"tilelang-musa==0.1.12+musa.5", "new-dependency>=1"]\n',
        encoding="utf-8",
    )
    private = tmp_path / "musa_private.txt"
    private.write_text("torch==2.13.0.post1+musa5.2.0\n", encoding="utf-8")
    output = tmp_path / "mate-build-dependencies.txt"
    module._write_dependency_requirements(source, output, private)
    assert (tmp_path / "mate-build-private-dependencies.txt").read_text(
        encoding="utf-8"
    ) == "torch>=2.7.0\n"
    assert (tmp_path / "mate-build-tilelang-dependencies.txt").read_text(
        encoding="utf-8"
    ) == "tilelang-musa==0.1.12+musa.5\n"
    assert (tmp_path / "mate-build-public-dependencies.txt").read_text(
        encoding="utf-8"
    ) == "new-dependency>=1\n"


def test_builder_verifies_expected_source_wheel_versions(tmp_path: Path) -> None:
    import importlib.util
    from zipfile import ZipFile

    spec = importlib.util.spec_from_file_location("build_mate_packages", BUILDER)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    wheel_dir = tmp_path / "wheels"
    wheel_dir.mkdir()
    versions = {
        "mate": "0.2.9",
        "flash_attn_3": "0.2.9+musa",
        "flash_mla": "0.2.9+musa",
        "deep_gemm": "0.2.9+musa",
        "flashinfer_python": "0.2.9+musa",
        "sageattention": "0.2.9+musa",
    }
    for distribution, version in versions.items():
        normalized = distribution.replace("-", "_")
        filename = f"{normalized}-{version}-py3-none-any.whl"
        metadata = (
            f"Metadata-Version: 2.1\nName: {normalized}\nVersion: {version}\n"
        ).encode()
        with ZipFile(wheel_dir / filename, "w") as wheel:
            wheel.writestr(f"{normalized}-{version}.dist-info/METADATA", metadata)
    # The parser is the production gate used after all source builds finish.
    source = tmp_path / "source"
    source.mkdir()
    for distribution in versions:
        project = source / distribution
        project.mkdir()
        project_name = distribution.replace("_", "-")
        (project / "pyproject.toml").write_text(
            f'[project]\nname = "{project_name}"\n', encoding="utf-8"
        )
    requirements = tmp_path / "requirements.txt"
    module._verify_wheels(wheel_dir, requirements, source, "0.2.9")


def test_builder_builds_fixture_projects(tmp_path: Path) -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location("build_mate_packages", BUILDER)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    source = tmp_path / "mate"
    source.mkdir()
    projects = {
        ".": ("mate", "0.2.9"),
        "wrappers/flash-attention": ("flash_attn_3", "0.2.9+musa"),
        "wrappers/FlashMLA": ("flash_mla", "0.2.9+musa"),
        "wrappers/FlashInfer": ("flashinfer-python", "0.2.9+musa"),
        "wrappers/DeepGEMM": ("deep-gemm", "0.2.9+musa"),
        "wrappers/SageAttention": ("sageattention", "0.2.9+musa"),
    }
    for relative, (name, version) in projects.items():
        project = source / relative
        project.mkdir(parents=True, exist_ok=True)
        (project / "pyproject.toml").write_text(
            f'[project]\nname = "{name}"\nversion = "{version}"\n'
            '[build-system]\nrequires = ["setuptools"]\n'
            'build-backend = "setuptools.build_meta"\n',
            encoding="utf-8",
        )
        (project / "setup.py").write_text(
            "from setuptools import setup\n"
            f'setup(name="{name}", version="{version}")\n',
            encoding="utf-8",
        )
    wheel_dir = tmp_path / "wheels"
    module._build_packages(source, wheel_dir)
    module._verify_wheels(wheel_dir, tmp_path / "requirements.txt", source, "0.2.9")
    assert len(tuple(wheel_dir.glob("*.whl"))) == 6


def test_builder_collects_dependencies_from_all_projects(tmp_path: Path) -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location("build_mate_packages", BUILDER)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "mate"\ndependencies = ["torch>=2.7"]\n',
        encoding="utf-8",
    )
    wrapper = tmp_path / "wrappers" / "new"
    wrapper.mkdir(parents=True)
    (wrapper / "pyproject.toml").write_text(
        '[project]\nname = "new-wrapper"\ndependencies = ["new-runtime>=1"]\n',
        encoding="utf-8",
    )
    assert module._read_declared_dependencies(tmp_path) == [
        "torch>=2.7",
        "new-runtime>=1",
    ]


def test_builder_materializes_file_backed_pinned_checkout(tmp_path: Path) -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location("build_mate_packages", BUILDER)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    repository = tmp_path / "mate-repository"
    repository.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repository, check=True)
    (repository / "version.txt").write_text("0.2.9\n", encoding="utf-8")
    subprocess.run(["git", "add", "version.txt"], cwd=repository, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=fixture",
            "-c",
            "user.email=fixture@example.invalid",
            "commit",
            "-qm",
            "fixture",
        ],
        cwd=repository,
        check=True,
    )
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=repository, text=True
    ).strip()
    checkout = tmp_path / "checkout"
    module._materialize_source(
        checkout, repository.as_uri(), commit, initialize_mutlass=False
    )
    module._verify_source_version(checkout, "v0.2.9")
    assert (checkout / "version.txt").read_text(encoding="utf-8") == "0.2.9\n"


def test_docker_excludes_only_source_built_wrappers_from_index_install() -> None:
    dockerfile = DOCKERFILE.read_text(encoding="utf-8")
    assert "/tmp/mate-built-requirements.txt" in dockerfile
    assert "--requirements /tmp/mate-built-requirements.txt" in dockerfile
    assert "mate-mubin" in PRIVATE_REQUIREMENTS.read_text(encoding="utf-8")
