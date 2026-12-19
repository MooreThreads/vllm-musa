#!/usr/bin/env python3
"""Fetch the pinned MATE checkout and build MATE plus its wrappers.

The MUBIN package remains a private pre-generated wheel. Keeping the source
checkout and wheel build in one small, testable command makes the Docker stage
reproducible without putting a ``git+`` requirement into package metadata.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10 build images
    import tomli as tomllib
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if (_REPO_ROOT / "build_utils").is_dir():
    sys.path.insert(0, str(_REPO_ROOT))

try:
    from build_utils.git_proxy import candidate_commands
except ModuleNotFoundError:
    # The Docker stage copies this helper next to git_proxy.py instead of
    # copying the whole repository's build_utils package.
    from git_proxy import candidate_commands

_MATE_REPOSITORY = "https://github.com/MooreThreads/mate.git"
_EXCLUDED_PROJECTS = {"mate-mubin"}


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
    source_dir: Path, repository: str, commit: str, *, initialize_mutlass: bool = True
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
        mutlass_headers = source_dir / "3rdparty/mutlass/include"
        if not mutlass_headers.is_dir():
            raise RuntimeError(f"MATE mutlass submodule is missing: {mutlass_headers}")


def _verify_source_version(source_dir: Path, tag: str) -> None:
    version_file = source_dir / "version.txt"
    if not version_file.is_file():
        raise RuntimeError(f"pinned MATE checkout has no version.txt: {version_file}")
    expected = tag.removeprefix("v")
    actual = version_file.read_text(encoding="utf-8").strip()
    if actual != expected:
        raise RuntimeError(
            f"MATE source version drifted: expected {expected}, got {actual}"
        )


def _requirements(path: Path) -> dict[str, str]:
    requirements: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = re.fullmatch(r"([^=<>!~\s]+)==([^\s]+)", line)
        if match:
            requirements[match.group(1).lower().replace("_", "-")] = match.group(2)
    return requirements


def _requirement_name(requirement: str) -> str:
    match = re.match(r"^([A-Za-z0-9][A-Za-z0-9_.-]*)", requirement.strip())
    if not match:
        raise RuntimeError(f"unable to parse dependency name: {requirement!r}")
    return match.group(1).lower().replace("_", "-")


def _normalize_distribution_name(name: str) -> str:
    return name.lower().replace("_", "-").replace(".", "-")


def _discover_projects(source_dir: Path) -> list[tuple[Path, str]]:
    projects: list[tuple[Path, str]] = []
    for pyproject in sorted(source_dir.rglob("pyproject.toml")):
        with pyproject.open("rb") as pyproject_file:
            metadata = tomllib.load(pyproject_file)
        name = metadata.get("project", {}).get("name")
        if not isinstance(name, str):
            raise RuntimeError(f"MATE project has no static project name: {pyproject}")
        if name not in _EXCLUDED_PROJECTS:
            projects.append((pyproject.parent, name))
    if not projects:
        raise RuntimeError(
            f"pinned MATE checkout has no buildable projects: {source_dir}"
        )
    return projects


def _build_packages(source_dir: Path, wheel_dir: Path) -> None:
    wheel_dir.mkdir(parents=True, exist_ok=True)
    for project_dir, _ in _discover_projects(source_dir):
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
        )


def _read_declared_dependencies(source_dir: Path) -> list[str]:
    """Read runtime dependencies from every buildable pinned MATE project."""
    dependencies: list[str] = []
    for project_dir, _ in _discover_projects(source_dir):
        with (project_dir / "pyproject.toml").open("rb") as pyproject_file:
            metadata = tomllib.load(pyproject_file)
        project_dependencies = metadata.get("project", {}).get("dependencies", [])
        if not isinstance(project_dependencies, list) or not all(
            isinstance(dependency, str) for dependency in project_dependencies
        ):
            raise RuntimeError(
                f"MATE project dependencies must be a list of strings: {project_dir}"
            )
        dependencies.extend(project_dependencies)
    return list(dict.fromkeys(dependencies))


def _write_dependency_requirements(
    source_dir: Path, output: Path, private_requirements: Path | None = None
) -> None:
    dependencies = _read_declared_dependencies(source_dir)
    tilelang = [
        dependency
        for dependency in dependencies
        if re.match(r"^tilelang-musa(?:\[[^]]*\])?==", dependency)
    ]
    if len(tilelang) != 1:
        raise RuntimeError(
            "pinned MATE metadata must declare exactly one tilelang-musa pin, "
            f"found {tilelang}"
        )
    # Keep the complete dependency list from the pinned checkout. TileLang is
    # required to be an exact pin, while the other entries are intentionally
    # carried through unchanged so a future MATE release cannot silently add a
    # runtime dependency that this image never installs.
    output.write_text("\n".join(dependencies) + "\n", encoding="utf-8")
    if private_requirements is None:
        return

    private_names = set(_requirements(private_requirements))
    # TileLang is discovered from MATE metadata and is intentionally not a
    # static requirement in musa_private.txt. It must resolve from the MUSA
    # index, with its transitive dependencies allowed from public PyPI.
    private = [
        dependency
        for dependency in dependencies
        if _requirement_name(dependency) in private_names
        and _requirement_name(dependency) != "tilelang-musa"
    ]
    tilelang_dependencies = [
        dependency
        for dependency in dependencies
        if _requirement_name(dependency) == "tilelang-musa"
    ]
    public = [
        dependency
        for dependency in dependencies
        if _requirement_name(dependency) not in private_names
        and _requirement_name(dependency) != "tilelang-musa"
    ]
    output.with_name("mate-build-private-dependencies.txt").write_text(
        "\n".join(private) + ("\n" if private else ""), encoding="utf-8"
    )
    output.with_name("mate-build-tilelang-dependencies.txt").write_text(
        "\n".join(tilelang_dependencies) + "\n", encoding="utf-8"
    )
    output.with_name("mate-build-public-dependencies.txt").write_text(
        "\n".join(public) + ("\n" if public else ""), encoding="utf-8"
    )


def _prepare_source(args: argparse.Namespace) -> str:
    pins = _read_pins(args.pins)
    commit = pins.get("MATE_COMMIT", "")
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise RuntimeError(f"MATE_COMMIT must be a 40-character SHA, got {commit!r}")
    tag = pins.get("MATE_TAG", "")
    if not re.fullmatch(r"v[0-9]+\.[0-9]+\.[0-9]+(?:\.[0-9]+)?", tag):
        raise RuntimeError(f"MATE_TAG must be a release tag, got {tag!r}")
    _materialize_source(args.source_dir, args.repository, commit)
    _verify_source_version(args.source_dir, tag)
    _write_dependency_requirements(
        args.source_dir,
        args.wheel_dir.parent / "mate-build-dependencies.txt",
        args.private_requirements,
    )
    return commit


def _verify_wheels(
    wheel_dir: Path, requirements_file: Path, source_dir: Path, mate_version: str
) -> None:
    expected = {
        _normalize_distribution_name(name): (
            mate_version if name == "mate" else f"{mate_version}+musa"
        )
        for _, name in _discover_projects(source_dir)
    }
    wheels = sorted(wheel_dir.glob("*.whl"))
    if len(wheels) != len(expected):
        raise RuntimeError(
            f"expected {len(expected)} MATE wrapper wheels, found {len(wheels)}: "
            f"{[wheel.name for wheel in wheels]}"
        )
    # Wheel filenames are normalized, so comparing their distribution/version
    # fields avoids importing a package in the GPU-less build stage.
    from packaging.utils import parse_wheel_filename

    actual: dict[str, str] = {}
    for wheel in wheels:
        name, version, _, _ = parse_wheel_filename(wheel.name)
        actual[_normalize_distribution_name(str(name))] = str(version)
    if actual != expected:
        raise RuntimeError(
            f"MATE project wheel versions drifted: expected {expected}, got {actual}"
        )
    requirements_file.write_text(
        "".join(f"{name}=={version}\n" for name, version in sorted(actual.items())),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pins", type=Path, required=True)
    parser.add_argument("--requirements", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--wheel-dir", type=Path, required=True)
    parser.add_argument("--private-requirements", type=Path)
    parser.add_argument(
        "--repository", default=os.environ.get("MATE_REPOSITORY", _MATE_REPOSITORY)
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true")
    mode.add_argument("--build-only", action="store_true")
    args = parser.parse_args()

    if args.build_only:
        pins = _read_pins(args.pins)
        commit = pins["MATE_COMMIT"]
        _build_packages(args.source_dir, args.wheel_dir)
    else:
        commit = _prepare_source(args)
        if args.prepare_only:
            _write_dependency_requirements(
                args.source_dir,
                args.requirements,
                args.private_requirements,
            )
            print(f"PASS MATE source prepared commit={commit}")
            return
        _build_packages(args.source_dir, args.wheel_dir)
    mate_tag = _read_pins(args.pins)["MATE_TAG"].lstrip("v")
    _verify_wheels(args.wheel_dir, args.requirements, args.source_dir, mate_tag)
    print(
        f"PASS MATE wrappers commit={commit} wheels="
        f"{', '.join(wheel.name for wheel in sorted(args.wheel_dir.glob('*.whl')))}"
    )


if __name__ == "__main__":
    main()
