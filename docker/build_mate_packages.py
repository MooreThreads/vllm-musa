#!/usr/bin/env python3
"""Build every wheel exposed by one pinned MATE checkout."""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from email.parser import Parser
from pathlib import Path
from zipfile import ZipFile

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name, parse_wheel_filename
from packaging.version import InvalidVersion, Version

_REPO_ROOT = Path(__file__).resolve().parents[1]
if (_REPO_ROOT / "build_utils").is_dir():
    sys.path.insert(0, str(_REPO_ROOT))

try:
    from build_utils.git_proxy import candidate_commands
except ModuleNotFoundError:
    try:
        from git_proxy import candidate_commands
    except ModuleNotFoundError:

        def candidate_commands(command: list[str]) -> list[list[str]]:
            return [command]


_MATE_REPOSITORY = "https://github.com/MooreThreads/mate.git"


def _read_pins(path: Path) -> dict[str, str]:
    pins: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            pins[key.strip()] = value.split("#", 1)[0].strip()
    return pins


def _run_git(command: list[str], *, cwd: Path) -> None:
    attempts = candidate_commands(command)
    last_error: subprocess.CalledProcessError | None = None
    for attempt in attempts:
        try:
            subprocess.run(attempt, cwd=cwd, check=True)
            return
        except subprocess.CalledProcessError as error:
            last_error = error
            if len(attempts) == 1:
                raise
            print(f"git command failed, retrying directly: {' '.join(command)}")
    assert last_error is not None
    raise last_error


def _materialize_source(
    source_dir: Path,
    repository: str,
    commit: str,
    *,
    initialize_mutlass: bool = True,
) -> None:
    if source_dir.exists():
        raise RuntimeError(f"MATE source directory already exists: {source_dir}")
    source_dir.parent.mkdir(parents=True, exist_ok=True)
    source_dir.mkdir()
    _run_git(["git", "init", "-q"], cwd=source_dir)
    _run_git(["git", "remote", "add", "origin", repository], cwd=source_dir)
    _run_git(["git", "fetch", "--depth", "1", "origin", commit], cwd=source_dir)
    _run_git(["git", "checkout", "--detach", "FETCH_HEAD"], cwd=source_dir)
    actual = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=source_dir, text=True
    ).strip()
    if actual != commit:
        raise RuntimeError(f"MATE checkout drifted: expected {commit}, got {actual}")
    if initialize_mutlass:
        _run_git(
            [
                "git",
                "submodule",
                "update",
                "--init",
                "--depth",
                "1",
                "--",
                "3rdparty/mutlass",
            ],
            cwd=source_dir,
        )
        if not (source_dir / "3rdparty/mutlass/include").is_dir():
            raise RuntimeError("pinned MATE mutlass submodule is missing")


def _read_source_version(source_dir: Path) -> str:
    version_file = source_dir / "version.txt"
    if not version_file.is_file():
        raise RuntimeError(f"pinned MATE checkout has no version.txt: {version_file}")
    version = version_file.read_text(encoding="utf-8").strip()
    try:
        Version(version)
    except InvalidVersion as exc:
        raise RuntimeError(f"invalid MATE source version: {version!r}") from exc
    return version


def _discover_projects(source_dir: Path) -> list[Path]:
    """Discover MATE core, MUBIN, and direct wrapper projects only."""
    projects = [source_dir, source_dir / "mate-mubin"]
    wrappers = source_dir / "wrappers"
    if wrappers.is_dir():
        projects.extend(
            sorted(
                path
                for path in wrappers.iterdir()
                if path.is_dir()
                and (
                    (path / "pyproject.toml").is_file() or (path / "setup.py").is_file()
                )
            )
        )
    for project_dir in projects:
        if not (
            (project_dir / "pyproject.toml").is_file()
            or (project_dir / "setup.py").is_file()
        ):
            raise RuntimeError(f"MATE project has no build entrypoint: {project_dir}")
    return projects


def _expected_project_names(source_dir: Path) -> set[str]:
    names = set()
    for project_dir in _discover_projects(source_dir):
        pyproject = project_dir / "pyproject.toml"
        match = (
            re.search(
                r'^name\s*=\s*["\']([^"\']+)["\']',
                pyproject.read_text(encoding="utf-8"),
                re.MULTILINE,
            )
            if pyproject.is_file()
            else None
        )
        if match:
            names.add(canonicalize_name(match.group(1)))
            continue
        setup_py = project_dir / "setup.py"
        setup_match = (
            re.search(
                r"setup\s*\([^)]*?name\s*=\s*[\"']([^\"']+)[\"']",
                setup_py.read_text(encoding="utf-8"),
                re.DOTALL,
            )
            if setup_py.is_file()
            else None
        )
        project_name = setup_match.group(1) if setup_match else project_dir.name
        names.add(canonicalize_name(project_name))
    return names


def _build_packages(
    source_dir: Path, wheel_dir: Path, *, mubin_source_dir: Path | None = None
) -> set[str]:
    wheel_dir.mkdir(parents=True, exist_ok=True)
    projects = _discover_projects(source_dir)
    env = os.environ.copy()
    if mubin_source_dir is not None:
        env["MATE_MUBIN_SOURCE_DIR"] = str(mubin_source_dir)
    with tempfile.TemporaryDirectory(
        prefix=f".{wheel_dir.name}.build-", dir=wheel_dir.parent
    ) as staging:
        staging_dir = Path(staging)
        for project_dir in projects:
            print(f"Building MATE project from {project_dir}", flush=True)
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "build",
                    "--wheel",
                    "--no-isolation",
                    "--outdir",
                    str(staging_dir),
                ],
                cwd=project_dir,
                check=True,
                env=env,
            )
        _verify_wheels(staging_dir, source_dir)
        wheel_names = {wheel.name for wheel in staging_dir.glob("*.whl")}
        for wheel in staging_dir.glob("*.whl"):
            shutil.copy2(wheel, wheel_dir / wheel.name)
    return wheel_names


def _wheel_metadata(wheel: Path):
    with ZipFile(wheel) as archive:
        metadata_files = [
            name for name in archive.namelist() if name.endswith(".dist-info/METADATA")
        ]
        if len(metadata_files) != 1:
            raise RuntimeError(f"wheel has no unique METADATA file: {wheel}")
        return Parser().parsestr(archive.read(metadata_files[0]).decode("utf-8"))


def _read_wheel_dependencies(
    wheel_dir: Path, wheel_names: set[str] | None = None
) -> list[str]:
    dependencies: list[str] = []
    for wheel in _wheel_paths(wheel_dir, wheel_names):
        dependencies.extend(_wheel_metadata(wheel).get_all("Requires-Dist", []))
    return list(dict.fromkeys(dependencies))


def _wheel_paths(wheel_dir: Path, wheel_names: set[str] | None = None) -> list[Path]:
    if wheel_names is None:
        return sorted(wheel_dir.glob("*.whl"))
    return sorted(wheel_dir / name for name in wheel_names)


def _requirement_name(requirement: str) -> str:
    try:
        return canonicalize_name(Requirement(requirement).name)
    except Exception as error:
        raise RuntimeError(f"unable to parse dependency: {requirement!r}") from error


def _pinned_names(path: Path) -> set[str]:
    names: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        try:
            names.add(canonicalize_name(Requirement(line).name))
        except Exception:
            continue
    return names


def _write_dependency_requirements(
    wheel_dir: Path,
    output: Path,
    private_requirements: Path | None = None,
    wheel_names: set[str] | None = None,
) -> None:
    """Write dependencies from final wheel metadata, excluding local wheels."""
    local_names = set()
    wheels = _wheel_paths(wheel_dir, wheel_names)
    for wheel in wheels:
        name, _, _, _ = parse_wheel_filename(wheel.name)
        local_names.add(canonicalize_name(str(name)))

    dependencies = [
        dependency
        for dependency in _read_wheel_dependencies(wheel_dir, wheel_names)
        if _requirement_name(dependency) not in local_names
    ]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "".join(f"{dependency}\n" for dependency in dependencies), encoding="utf-8"
    )
    if private_requirements is None:
        return

    private_names = _pinned_names(private_requirements)
    tilelang = [
        dependency
        for dependency in dependencies
        if _requirement_name(dependency) == canonicalize_name("tilelang-musa")
    ]
    for dependency in tilelang:
        requirement = Requirement(dependency)
        if len(requirement.specifier) != 1 or not str(requirement.specifier).startswith(
            "=="
        ):
            raise RuntimeError(f"tilelang-musa must be exactly pinned: {dependency}")

    private = [
        dependency
        for dependency in dependencies
        if _requirement_name(dependency) in private_names
        and _requirement_name(dependency) != canonicalize_name("tilelang-musa")
    ]
    public = [
        dependency
        for dependency in dependencies
        if _requirement_name(dependency) not in private_names
        and _requirement_name(dependency) != canonicalize_name("tilelang-musa")
    ]
    output.with_name("mate-build-private-dependencies.txt").write_text(
        "".join(f"{dependency}\n" for dependency in private), encoding="utf-8"
    )
    output.with_name("mate-build-tilelang-dependencies.txt").write_text(
        "".join(f"{dependency}\n" for dependency in tilelang), encoding="utf-8"
    )
    output.with_name("mate-build-public-dependencies.txt").write_text(
        "".join(f"{dependency}\n" for dependency in public), encoding="utf-8"
    )


def _write_wheel_requirements(
    wheel_dir: Path, output: Path, wheel_names: set[str] | None = None
) -> None:
    records = []
    for wheel in _wheel_paths(wheel_dir, wheel_names):
        name, version, _, _ = parse_wheel_filename(wheel.name)
        records.append((canonicalize_name(str(name)), str(version)))
    if not records:
        raise RuntimeError(f"no MATE wheels found in {wheel_dir}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "".join(f"{name}=={version}\n" for name, version in records),
        encoding="utf-8",
    )


def _verify_wheels(
    wheel_dir: Path, source_dir: Path, wheel_names: set[str] | None = None
) -> None:
    expected_names = _expected_project_names(source_dir)
    version_file = source_dir / "version.txt"
    mate_version = _read_source_version(source_dir) if version_file.is_file() else None
    wheels = _wheel_paths(wheel_dir, wheel_names)
    actual = {}
    for wheel in wheels:
        name, version, _, _ = parse_wheel_filename(wheel.name)
        normalized = canonicalize_name(str(name))
        if normalized in actual:
            raise RuntimeError(f"duplicate MATE wheel: {normalized}")
        actual[normalized] = str(version)
    if set(actual) != expected_names:
        raise RuntimeError(
            f"MATE project wheel set drifted: expected {sorted(expected_names)}, "
            f"got {sorted(actual)}"
        )
    if mate_version is not None:
        valid_versions = {mate_version, f"{mate_version}+musa"}
        invalid = {
            name: version
            for name, version in actual.items()
            if version not in valid_versions
        }
        if invalid:
            raise RuntimeError(
                "MATE wheel versions drifted: expected one of "
                f"{sorted(valid_versions)}, "
                f"got {invalid}"
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pins", type=Path, required=True)
    parser.add_argument("--requirements", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--wheel-dir", type=Path, required=True)
    parser.add_argument("--private-requirements", type=Path)
    parser.add_argument("--wheel-requirements", type=Path)
    parser.add_argument("--mubin-source-dir", type=Path)
    parser.add_argument(
        "--repository", default=os.environ.get("MATE_REPOSITORY", _MATE_REPOSITORY)
    )
    args = parser.parse_args()

    pins = _read_pins(args.pins)
    commit = pins.get("MATE_COMMIT", "")
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise RuntimeError(f"MATE_COMMIT must be a 40-character SHA, got {commit!r}")
    _materialize_source(args.source_dir, args.repository, commit)
    source_version = _read_source_version(args.source_dir)
    built_wheels = _build_packages(
        args.source_dir, args.wheel_dir, mubin_source_dir=args.mubin_source_dir
    )
    _verify_wheels(args.wheel_dir, args.source_dir, built_wheels)
    _write_dependency_requirements(
        args.wheel_dir,
        args.requirements,
        args.private_requirements,
        built_wheels,
    )
    if args.wheel_requirements:
        _write_wheel_requirements(args.wheel_dir, args.wheel_requirements, built_wheels)
    print(
        f"PASS MATE source build commit={commit} source_version={source_version} "
        "wheels="
        + ", ".join(wheel.name for wheel in _wheel_paths(args.wheel_dir, built_wheels))
    )


if __name__ == "__main__":
    main()
