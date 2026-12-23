#!/usr/bin/env python3
"""Emit missing public dependencies of an installed MATE distribution."""

from __future__ import annotations

import argparse
from importlib.metadata import distributions, requires
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from packaging.version import Version


def installed_versions() -> dict[str, Version]:
    return {
        canonicalize_name(dist.metadata["Name"]): Version(dist.version)
        for dist in distributions()
        if dist.metadata.get("Name")
    }


def pinned_names(path: Path | None) -> set[str]:
    if path is None:
        return set()
    names = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        names.add(canonicalize_name(Requirement(line).name))
    return names


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--distribution", required=True)
    parser.add_argument("--private-requirements", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    installed = installed_versions()
    private = pinned_names(args.private_requirements)
    missing: list[str] = []
    for raw_requirement in requires(args.distribution) or ():
        requirement = Requirement(raw_requirement)
        if requirement.marker and not requirement.marker.evaluate():
            continue
        name = canonicalize_name(requirement.name)
        current = installed.get(name)
        if current is not None and requirement.specifier.contains(
            current, prereleases=True
        ):
            continue
        if name in private:
            raise RuntimeError(
                f"installed private dependency does not satisfy {requirement}"
            )
        missing.append(raw_requirement)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "".join(f"{requirement}\n" for requirement in dict.fromkeys(missing)),
        encoding="utf-8",
    )
    print(f"PASS {args.distribution} public_dependencies={len(missing)}")


if __name__ == "__main__":
    main()
