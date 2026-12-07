# SPDX-License-Identifier: Apache-2.0
"""Validate directory-derived functional groups and README inventory for series/."""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path
from typing import NamedTuple


def _load_manifest():
    existing = sys.modules.get("musa_mdm_manifest")
    if existing is not None:
        return existing
    manifest_path = (
        Path(__file__).resolve().parents[1] / "vllm_musa" / "patches" / "manifest.py"
    )
    spec = importlib.util.spec_from_file_location("musa_mdm_manifest", manifest_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["musa_mdm_manifest"] = mod
    spec.loader.exec_module(mod)
    return mod


manifest = _load_manifest()

CHECKS = frozenset(
    {
        "series",
        "replay",
        "round_trip",
        "verify",
        "source_contract",
        "native_build",
        "musa_runtime",
        "model_runtime",
        "mooncake_runtime",
    }
)
TIERS = manifest.TIERS
_TIER_PATTERN = "|".join(re.escape(t) for t in TIERS)
_TIER_REQUIRED_CHECKS: dict[str, list[str]] = {
    "00-foundation": [
        "series",
        "replay",
        "round_trip",
        "source_contract",
        "native_build",
        "musa_runtime",
    ],
    "01-components": [
        "series",
        "replay",
        "round_trip",
        "source_contract",
        "musa_runtime",
    ],
    "02-models": [
        "series",
        "replay",
        "round_trip",
        "source_contract",
        "model_runtime",
    ],
    "99-upstream": [
        "series",
        "replay",
        "round_trip",
    ],
}
assert set().union(*_TIER_REQUIRED_CHECKS.values()) <= CHECKS
_TIER_PURPOSE: dict[str, str] = {
    "00-foundation": (
        "MUSA build/ABI, platform, distributed, compile/graph, and generic runner hooks"
    ),
    "01-components": (
        "MUSA operator and subsystem hooks "
        "(attention, MoE, quantization, Mamba, spec decode)"
    ),
    "02-models": "Model-family adaptations (DeepSeek-V4/V4.1, Qwen, multimodal)",
    "99-upstream": "Verbatim upstream vLLM cherry-picks predating the current pin",
}
_ENTRY = re.compile(r"([0-9]{4})-.*\.patch\Z")
_SEMANTIC_ENTRY = re.compile(rf"(?:{_TIER_PATTERN})/[A-Za-z0-9._/-]+\.patch\Z")
_CURRENT_ROW = re.compile(r"^\| `([0-9]{4}-[^`]+\.patch)` \|", re.MULTILINE)
_LAYERED_ROW = re.compile(
    rf"^\| `((?:{_TIER_PATTERN})/[^`]+\.patch)` \|",
    re.MULTILINE,
)


class Result(NamedTuple):
    errors: list[str]
    patch_count: int
    group_count: int
    groups: list[dict]


def _layered_group_id(rel: str) -> str:
    parts = rel.split("/")
    tier = parts[0]
    if tier == manifest.UPSTREAM_TIER or len(parts) < 3:
        return tier
    if parts[1] not in ("csrc", "vllm", "tests"):
        return f"{tier}/{parts[1]}"
    subpath = "/".join(parts[1:])
    if tier == "00-foundation":
        return "00-foundation/csrc" if parts[1] == "csrc" else "00-foundation/runtime"
    if tier == "01-components":
        if any(
            tok in subpath
            for tok in ("attention", "mla", "gated_qkv", "rotary_embedding")
        ):
            return "01-components/attention"
        if "moe" in subpath:
            return "01-components/moe"
        if any(tok in subpath for tok in ("quant", "scaled_mm", "deep_gemm")):
            return "01-components/quantization"
        if any(
            tok in subpath
            for tok in ("spec_decode", "draft_tokens", "rejection_sampler")
        ):
            return "01-components/spec_decode"
        if any(tok in subpath for tok in ("mamba", "gdn")):
            return "01-components/mamba"
        return "01-components/core"
    if tier == "02-models":
        if "deepseek" in subpath:
            return "02-models/deepseek_v4"
        if "qwen" in subpath:
            return "02-models/qwen"
        return "02-models/models"
    return f"{tier}/{parts[1]}"


def _derive_layered_groups(rel_paths: list[str]) -> list[dict]:
    by_group: dict[str, list[str]] = {}
    for rel in rel_paths:
        group_id = _layered_group_id(rel)
        by_group.setdefault(group_id, []).append(rel)

    groups: list[dict] = []
    seen_tiers: list[str] = []
    for group_id, owned_patches in by_group.items():
        tier = group_id.split("/", 1)[0]
        deps = [
            g["id"]
            for g in groups
            if g["id"].split("/", 1)[0] in seen_tiers
            and g["id"].split("/", 1)[0] != tier
        ]
        if tier not in seen_tiers:
            seen_tiers.append(tier)
        groups.append(
            {
                "id": group_id,
                "purpose": _TIER_PURPOSE.get(tier, f"Layered patches in {group_id}"),
                "patches": owned_patches,
                "depends_on": deps[-1:] if deps else [],
                "required_checks": list(
                    _TIER_REQUIRED_CHECKS.get(tier, ["series", "replay", "round_trip"])
                ),
            }
        )
    return groups


def _validate_layered(series: Path) -> Result:
    errors: list[str] = []
    manifest_path = series / "series"
    rel_paths: list[str] = []
    for raw in manifest_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if line and not line.startswith("#"):
            rel_paths.append(line)

    if not rel_paths:
        errors.append("series/series: manifest lists no patches")
    if len(rel_paths) != len(set(rel_paths)):
        errors.append("series/series: duplicate patch path in manifest")

    last_tier_idx = -1
    for rel in rel_paths:
        if not _SEMANTIC_ENTRY.fullmatch(rel):
            errors.append(
                f"series/series: invalid layered path {rel!r} "
                f"(expected <tier>/<slug>.patch under {TIERS})"
            )
            continue
        tier = rel.split("/", 1)[0]
        tier_idx = TIERS.index(tier)
        if tier_idx < last_tier_idx:
            errors.append(
                f"series/series: tier inversion at {rel!r} "
                f"(must follow {' -> '.join(TIERS)})"
            )
        last_tier_idx = max(last_tier_idx, tier_idx)
        if not (series / rel).is_file():
            errors.append(f"series/series: listed patch missing on disk: {rel}")

    disk_patches = {
        p.relative_to(series).as_posix() for p in series.rglob("*.patch") if p.is_file()
    }
    unlisted = sorted(disk_patches - set(rel_paths))
    if unlisted:
        errors.append(
            "series: patch files on disk missing from series/series: "
            + ", ".join(unlisted)
        )

    try:
        readme = (series / "README.md").read_text(encoding="utf-8")
        current_rows = _LAYERED_ROW.findall(readme)
    except (OSError, UnicodeError) as exc:
        errors.append(f"series README missing/unreadable: {exc}")
        current_rows = []

    if len(current_rows) != len(set(current_rows)):
        errors.append("series README: duplicate current patch row")

    expected_rows = set(rel_paths)
    missing_current_rows = sorted(expected_rows - set(current_rows))
    extra_current_rows = sorted(set(current_rows) - expected_rows)
    if missing_current_rows:
        errors.append(
            "missing current patch rows from README: "
            + ", ".join(
                name.encode("unicode_escape").decode("ascii")
                for name in missing_current_rows
            )
        )
    if extra_current_rows:
        errors.append(
            "unknown current patch rows in README: "
            + ", ".join(
                name.encode("unicode_escape").decode("ascii")
                for name in extra_current_rows
            )
        )

    groups = _derive_layered_groups(rel_paths)
    musa_count = sum(
        1 for r in rel_paths if not r.startswith(manifest.UPSTREAM_TIER + "/")
    )
    return Result(errors, musa_count, len(groups), groups)


def validate(series: Path) -> Result:
    """Check disk-derived membership, functional groups, and README inventory rows."""
    if (series / "series").is_file():
        return _validate_layered(series)

    errors: list[str] = []
    paths = sorted(series.glob("[0-9][0-9][0-9][0-9]-*.patch"))
    numbers = [path.name[:4] for path in paths if _ENTRY.fullmatch(path.name)]
    if len(numbers) != len(paths) or len(set(numbers)) != len(numbers):
        errors.append("series: invalid or duplicate patch numbers")
    try:
        readme = (series / "README.md").read_text(encoding="utf-8")
        current_rows = _CURRENT_ROW.findall(readme)
    except (OSError, UnicodeError) as exc:
        errors.append(f"series README missing/unreadable: {exc}")
        current_rows = []
    if len(current_rows) != len(set(current_rows)):
        errors.append("series README: duplicate current patch row")
    current_patch_names = {path.name for path in paths}
    missing_current_rows = sorted(current_patch_names - set(current_rows))
    extra_current_rows = sorted(set(current_rows) - current_patch_names)
    if missing_current_rows:
        errors.append(
            "missing current patch rows from README: "
            + ", ".join(
                name.encode("unicode_escape").decode("ascii")
                for name in missing_current_rows
            )
        )
    if extra_current_rows:
        errors.append(
            "unknown current patch rows in README: "
            + ", ".join(
                name.encode("unicode_escape").decode("ascii")
                for name in extra_current_rows
            )
        )
    groups = (
        [
            {
                "id": "fixture",
                "purpose": "Synthetic series",
                "patches": numbers,
                "depends_on": [],
                "required_checks": ["series"],
            }
        ]
        if numbers
        else []
    )
    return Result(errors, len(numbers), len(groups), groups)
