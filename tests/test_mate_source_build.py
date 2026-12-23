"""Contract checks for the pinned MATE wheel build stage."""

import importlib.util
import subprocess
from pathlib import Path
from zipfile import ZipFile

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCKERFILE = ROOT / "docker/musa.Dockerfile"
BUILDER = ROOT / "docker/build_mate_packages.py"
MANIFEST = ROOT / "MANIFEST.in"
PRIVATE_REQUIREMENTS = ROOT / "requirements/musa_private.txt"


def load_builder():
    spec = importlib.util.spec_from_file_location("build_mate_packages", BUILDER)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_wheel(directory: Path, name: str, version: str, requires=()) -> Path:
    normalized = name.replace("-", "_")
    wheel = directory / f"{normalized}-{version}-py3-none-any.whl"
    metadata = f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n" + "".join(
        f"Requires-Dist: {requirement}\n" for requirement in requires
    )
    with ZipFile(wheel, "w") as archive:
        archive.writestr(f"{normalized}-{version}.dist-info/METADATA", metadata)
    return wheel


def test_mate_source_pin_and_builder_are_tracked() -> None:
    pins = (ROOT / "third_party/PINS").read_text(encoding="utf-8")
    source = BUILDER.read_text(encoding="utf-8")
    assert "MATE_TAG=" not in pins
    assert "MATE_COMMIT=d266318599834bb071d2fd629c52150774198fb7" in pins
    assert BUILDER.is_file()
    assert "submodule" in source and "update" in source
    assert "_discover_projects" in source
    assert "MATE_MUBIN_SOURCE_DIR" in source
    assert "_mate_wrapper_requirements" not in source
    assert "include docker/build_mate_packages.py" in MANIFEST.read_text(
        encoding="utf-8"
    )


def test_builder_builds_mubin_and_future_wrappers() -> None:
    source = BUILDER.read_text(encoding="utf-8")
    private = PRIVATE_REQUIREMENTS.read_text(encoding="utf-8")
    assert "mate-mubin" not in private
    assert "_EXCLUDED_PROJECTS" not in source
    assert 'source_dir / "wrappers"' in source
    assert 'source_dir.rglob("pyproject.toml")' not in source


def test_docker_builds_all_mate_wheels_without_source_requirement_file() -> None:
    dockerfile = DOCKERFILE.read_text(encoding="utf-8")
    assert "FROM vllm_musa_deps AS mate_packages" in dockerfile
    assert "--wheel-requirements /tmp/mate-built-wheel-requirements.txt" in dockerfile
    assert "--private-requirements" in dockerfile
    assert "ARG PYPI_INDEX_URL\nARG MUSA_PIP_INDEX_URL" in dockerfile
    assert (
        "--force-reinstall --no-deps --no-cache-dir /tmp/mate-wheels/*.whl"
        in dockerfile
    )
    assert "requirements/mate_source.txt" not in dockerfile
    assert "MATE_WHEEL_REQUIREMENTS_FILE" in dockerfile
    assert "/vllm-workspace/requirements/mate_source.txt" not in dockerfile
    assert "--extra-index-url" not in dockerfile


def test_builder_reads_dependencies_from_final_wheel_metadata(tmp_path: Path) -> None:
    module = load_builder()
    wheels = tmp_path / "wheels"
    wheels.mkdir()
    make_wheel(wheels, "mate", "0.2.9", ["torch>=2.7", "tilelang-musa==0.1.12+musa.5"])
    make_wheel(wheels, "mate-mubin", "0.2.9")
    make_wheel(wheels, "new-wrapper", "0.2.9+custom", ["mate==0.2.9", "new-runtime>=1"])
    output = tmp_path / "dependencies.txt"
    private = tmp_path / "private.txt"
    private.write_text("torch==2.13.0.post1+musa5.2.0\n", encoding="utf-8")

    module._write_dependency_requirements(wheels, output, private)

    assert output.read_text(encoding="utf-8") == (
        "torch>=2.7\ntilelang-musa==0.1.12+musa.5\nnew-runtime>=1\n"
    )
    assert (
        tmp_path / "mate-build-private-dependencies.txt"
    ).read_text() == "torch>=2.7\n"
    assert (tmp_path / "mate-build-tilelang-dependencies.txt").read_text() == (
        "tilelang-musa==0.1.12+musa.5\n"
    )
    assert (tmp_path / "mate-build-public-dependencies.txt").read_text() == (
        "new-runtime>=1\n"
    )


def test_builder_writes_all_wheel_versions_without_musa_suffix_assumption(
    tmp_path: Path,
) -> None:
    module = load_builder()
    wheels = tmp_path / "wheels"
    wheels.mkdir()
    make_wheel(wheels, "mate", "0.2.9.post1")
    make_wheel(wheels, "mate-mubin", "0.2.9.post1")
    make_wheel(wheels, "flash-attn-3", "0.2.9.post1+musa")
    source = tmp_path / "source"
    source.mkdir()
    (source / "version.txt").write_text("0.2.9.post1\n", encoding="utf-8")
    for relative, name in (
        (".", "mate"),
        ("mate-mubin", "mate-mubin"),
        ("wrappers/FlashAttention", "flash-attn-3"),
    ):
        directory = source / relative
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "pyproject.toml").write_text(
            f'[project]\nname = "{name}"\n', encoding="utf-8"
        )
    module._verify_wheels(wheels, source)
    output = tmp_path / "wheel-requirements.txt"
    module._write_wheel_requirements(wheels, output)
    assert output.read_text() == (
        "flash-attn-3==0.2.9.post1+musa\nmate==0.2.9.post1\nmate-mubin==0.2.9.post1\n"
    )


def test_builder_rejects_wheel_version_drift(tmp_path: Path) -> None:
    module = load_builder()
    wheels = tmp_path / "wheels"
    wheels.mkdir()
    make_wheel(wheels, "mate", "0.2.8")
    make_wheel(wheels, "mate-mubin", "0.2.9")
    make_wheel(wheels, "flash-attn-3", "0.2.9+musa")
    source = tmp_path / "source"
    source.mkdir()
    (source / "version.txt").write_text("0.2.9\n", encoding="utf-8")
    for relative, name in (
        (".", "mate"),
        ("mate-mubin", "mate-mubin"),
        ("wrappers/FlashAttention", "flash-attn-3"),
    ):
        project = source / relative
        project.mkdir(parents=True, exist_ok=True)
        (project / "pyproject.toml").write_text(
            f'[project]\nname = "{name}"\n', encoding="utf-8"
        )
    with pytest.raises(RuntimeError, match="versions drifted"):
        module._verify_wheels(wheels, source)


def test_builder_builds_fixture_projects(tmp_path: Path) -> None:
    module = load_builder()
    source = tmp_path / "mate"
    source.mkdir()
    projects = {
        ".": ("mate", "0.2.9"),
        "mate-mubin": ("mate-mubin", "0.2.9"),
        "wrappers/DeepSelect": ("deep_select", "0.2.9+custom"),
    }
    for relative, (name, version) in projects.items():
        project = source / relative
        project.mkdir(parents=True, exist_ok=True)
        if relative != "wrappers/DeepSelect":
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
    wheel_dir.mkdir()
    unrelated = make_wheel(wheel_dir, "torch", "2.7.0")
    built = module._build_packages(source, wheel_dir)
    module._verify_wheels(wheel_dir, source, built)
    assert unrelated.is_file()
    assert {wheel.name.split("-")[0] for wheel in wheel_dir.glob("*.whl")} == {
        "mate",
        "mate_mubin",
        "deep_select",
        "torch",
    }


def test_setup_rejects_missing_generated_mate_requirements() -> None:
    setup = (ROOT / "setup.py").read_text(encoding="utf-8")
    assert "if generated_path:" in setup
    assert "raise FileNotFoundError(generated_file)" in setup


def test_builder_materializes_file_backed_pinned_checkout(tmp_path: Path) -> None:
    module = load_builder()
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
    assert module._read_source_version(checkout) == "0.2.9"
    (checkout / "version.txt").write_text("0.2.9.post3\n", encoding="utf-8")
    assert module._read_source_version(checkout) == "0.2.9.post3"
