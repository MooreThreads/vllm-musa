#!/usr/bin/env python3
"""Build every wheel exposed by one pinned MATE checkout."""

from __future__ import annotations

import argparse
import ast
import os
import re
import subprocess
import sys
from email.parser import Parser
from pathlib import Path
from zipfile import ZipFile

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10 build images
    import tomli as tomllib

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name, parse_wheel_filename
from packaging.version import InvalidVersion, Version

_REPO_ROOT = Path(__file__).resolve().parents[1]
if (_REPO_ROOT / "build_utils").is_dir():
    sys.path.insert(0, str(_REPO_ROOT))

try:
    from build_utils.git_proxy import candidate_commands
except ModuleNotFoundError:
    from git_proxy import candidate_commands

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


def _project_name(project_dir: Path) -> str:
    pyproject = project_dir / "pyproject.toml"
    if pyproject.is_file():
        with pyproject.open("rb") as pyproject_file:
            metadata = tomllib.load(pyproject_file)
        name = metadata.get("project", {}).get("name")
        if isinstance(name, str):
            return name
        raise RuntimeError(f"MATE project has no static project name: {pyproject}")

    setup_py = project_dir / "setup.py"
    tree = ast.parse(setup_py.read_text(encoding="utf-8"), filename=str(setup_py))
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if not (isinstance(node.func, ast.Name) and node.func.id == "setup"):
            continue
        for keyword in node.keywords:
            if (
                keyword.arg == "name"
                and isinstance(keyword.value, ast.Constant)
                and isinstance(keyword.value.value, str)
            ):
                return keyword.value.value
    raise RuntimeError(f"MATE setup.py has no static project name: {setup_py}")


def _discover_projects(source_dir: Path) -> list[tuple[Path, str]]:
    """Discover projects using MATE's pyproject.toml or setup.py entrypoints."""
    project_dirs = {path.parent for path in source_dir.rglob("pyproject.toml")}
    project_dirs.update(
        path.parent
        for path in source_dir.rglob("setup.py")
        if path.parent not in project_dirs
    )
    project_dirs = sorted(
        project_dirs,
        key=lambda path: (path != source_dir, str(path)),
    )
    projects = [
        (project_dir, _project_name(project_dir)) for project_dir in project_dirs
    ]
    if not projects:
        raise RuntimeError(
            f"pinned MATE checkout has no buildable projects: {source_dir}"
        )
    return projects


def _build_packages(
    source_dir: Path, wheel_dir: Path, *, mubin_source_dir: Path | None = None
) -> None:
    wheel_dir.mkdir(parents=True, exist_ok=True)
    for wheel in wheel_dir.glob("*.whl"):
        wheel.unlink()
    env = os.environ.copy()
    if mubin_source_dir is not None:
        env["MATE_MUBIN_SOURCE_DIR"] = str(mubin_source_dir)
    for project_dir, name in _discover_projects(source_dir):
        print(f"Building MATE project {name} from {project_dir}", flush=True)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "build",
                "--wheel",
                "--no-isolation",
                "--outdir",
                str(wheel_dir),
            ],
            cwd=project_dir,
            check=True,
            env=env,
        )


def _wheel_metadata(wheel: Path):
    with ZipFile(wheel) as archive:
        metadata_files = [
            name for name in archive.namelist() if name.endswith(".dist-info/METADATA")
        ]
        if len(metadata_files) != 1:
            raise RuntimeError(f"wheel has no unique METADATA file: {wheel}")
        return Parser().parsestr(archive.read(metadata_files[0]).decode("utf-8"))


def _read_wheel_dependencies(wheel_dir: Path) -> list[str]:
    dependencies: list[str] = []
    for wheel in sorted(wheel_dir.glob("*.whl")):
        dependencies.extend(_wheel_metadata(wheel).get_all("Requires-Dist", []))
    return list(dict.fromkeys(dependencies))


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
    wheel_dir: Path, output: Path, private_requirements: Path | None = None
) -> None:
    """Write dependencies from final wheel metadata, excluding local wheels."""
    local_names = set()
    for wheel in wheel_dir.glob("*.whl"):
        name, _, _, _ = parse_wheel_filename(wheel.name)
        local_names.add(canonicalize_name(str(name)))

    dependencies = [
        dependency
        for dependency in _read_wheel_dependencies(wheel_dir)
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


def _write_wheel_requirements(wheel_dir: Path, output: Path) -> None:
    records = []
    for wheel in sorted(wheel_dir.glob("*.whl")):
        name, version, _, _ = parse_wheel_filename(wheel.name)
        records.append((canonicalize_name(str(name)), str(version)))
    if not records:
        raise RuntimeError(f"no MATE wheels found in {wheel_dir}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "".join(f"{name}=={version}\n" for name, version in records),
        encoding="utf-8",
    )


def _verify_wheels(wheel_dir: Path, source_dir: Path) -> None:
    expected_names = {
        canonicalize_name(name) for _, name in _discover_projects(source_dir)
    }
    wheels = sorted(wheel_dir.glob("*.whl"))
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
    _build_packages(
        args.source_dir, args.wheel_dir, mubin_source_dir=args.mubin_source_dir
    )
    _verify_wheels(args.wheel_dir, args.source_dir)
    _write_dependency_requirements(
        args.wheel_dir,
        args.requirements,
        args.private_requirements,
    )
    if args.wheel_requirements:
        _write_wheel_requirements(args.wheel_dir, args.wheel_requirements)
    print(
        f"PASS MATE source build commit={commit} source_version={source_version} "
        "wheels="
        + ", ".join(wheel.name for wheel in sorted(args.wheel_dir.glob("*.whl")))
    )


if __name__ == "__main__":
    main()
