# SPDX-License-Identifier: Apache-2.0
"""Path-agnostic helpers for offline tests inspecting the build-time patch series."""

from __future__ import annotations

import fnmatch
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SERIES_DIR = ROOT / "vllm_musa" / "patches" / "series"


def _load_build_apply():
    ba_path = ROOT / "vllm_musa" / "patches" / "build_apply.py"
    spec = importlib.util.spec_from_file_location("_test_build_apply_helper", ba_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def series_patch_files(series_dir: Path = SERIES_DIR) -> list[Path]:
    """Return all ordered ``.patch`` files in ``series_dir``."""
    return _load_build_apply().series_files(series_dir)


def read_patch_text(path: Path) -> str:
    """Decode patch bytes preserving surrogate-escaped payloads."""
    return path.read_bytes().decode("utf-8", errors="surrogateescape")


def patch_section(text: str, target_path: str) -> str:
    """Extract the ``diff --git a/<target_path>`` section from ``text``."""
    marker = f"diff --git a/{target_path} b/{target_path}"
    start = text.find(marker)
    if start < 0:
        start = text.find("diff --git a/" + target_path)
    assert start >= 0, f"{target_path} not found in patch"
    end = text.find("\ndiff --git ", start + 10)
    return text[start:] if end < 0 else text[start:end]


def sections_for_target(
    target_path: str,
    *,
    contains: str | tuple[str, ...] | None = None,
    series_dir: Path = SERIES_DIR,
) -> list[tuple[Path, str]]:
    """Return ``[(patch_path, file_diff_section)]`` for every patch touching ``target_path``."""
    needles = (
        ()
        if contains is None
        else ((contains,) if isinstance(contains, str) else tuple(contains))
    )
    matches: list[tuple[Path, str]] = []
    marker = f"diff --git a/{target_path} b/{target_path}"
    for p in series_patch_files(series_dir):
        text = read_patch_text(p)
        if marker not in text and f"diff --git a/{target_path}" not in text:
            continue
        sec = patch_section(text, target_path)
        if all(n in sec for n in needles):
            matches.append((p, sec))
    return matches


def combined_target_diff(
    target_path: str,
    *,
    contains: str | tuple[str, ...] | None = None,
    series_dir: Path = SERIES_DIR,
) -> str:
    """Concatenate all diff sections touching ``target_path`` (optionally filtered)."""
    hits = sections_for_target(target_path, contains=contains, series_dir=series_dir)
    assert hits, f"no series patch touches {target_path!r} matching {contains!r}"
    return "\n".join(sec for _, sec in hits)


def find_series_patch(
    *,
    glob_pattern: str | None = None,
    target_path: str | None = None,
    contains: str | tuple[str, ...] | None = None,
    series_dir: Path = SERIES_DIR,
) -> Path:
    """Locate a patch in ``series_dir`` across flat or layered layouts."""
    needles = (
        ()
        if contains is None
        else ((contains,) if isinstance(contains, str) else tuple(contains))
    )
    candidates: list[Path] = []
    for p in series_patch_files(series_dir):
        rel = p.relative_to(series_dir).as_posix()
        if glob_pattern is not None and not (
            fnmatch.fnmatch(p.name, glob_pattern) or fnmatch.fnmatch(rel, glob_pattern)
        ):
            continue
        text = read_patch_text(p)
        if target_path is not None:
            marker = f"diff --git a/{target_path} b/{target_path}"
            if marker not in text and f"diff --git a/{target_path}" not in text:
                continue
            haystack = patch_section(text, target_path)
        else:
            haystack = text
        if all(n in haystack for n in needles):
            candidates.append(p)
    assert candidates, (
        f"no patch in {series_dir} matched glob={glob_pattern!r} "
        f"target={target_path!r} contains={needles!r}"
    )
    return candidates[0]
