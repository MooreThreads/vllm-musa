# SPDX-License-Identifier: Apache-2.0
"""Validate advisory lineage and functional-group metadata for the patch series."""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from collections import Counter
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

DISPOSITIONS = frozenset(
    {
        "superseded",
        "folded",
        "upstream",
        "absent",
        "canceled",
        "unresolved",
        "performance_opportunity",
    }
)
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
_NUMBER = re.compile(r"[0-9]{4}\Z")
_ENTRY = re.compile(r"([0-9]{4})-.*\.patch\Z")
_SEMANTIC_ENTRY = re.compile(rf"(?:{_TIER_PATTERN})/[A-Za-z0-9._/-]+\.patch\Z")
_OLD_ROW = re.compile(r"^\| `([0-9]{4})` \|", re.MULTILINE)
_CURRENT_ROW = re.compile(r"^\| `([0-9]{4}-[^`]+\.patch)` \|", re.MULTILINE)
_LAYERED_ROW = re.compile(
    rf"^\| `((?:{_TIER_PATTERN})/[^`]+\.patch)` \|",
    re.MULTILINE,
)
_LINEAGE_FIELDS = frozenset(
    {"legacy_id", "disposition", "owners", "rationale", "validation_required"}
)
_GROUP_FIELDS = frozenset({"id", "purpose", "patches", "depends_on", "required_checks"})


class Result(NamedTuple):
    errors: list[str]
    patch_count: int
    omission_count: int
    group_count: int
    lineage: list[dict]
    groups: list[dict]


def _load(path: Path, errors: list[str]) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        errors.append(f"missing metadata: {path}")
        return {}
    except (OSError, UnicodeError, ValueError) as exc:
        errors.append(f"invalid JSON or unreadable metadata: {path}: {exc}")
        return {}
    if (
        not isinstance(data, dict)
        or type(data.get("schema_version")) is not int
        or data["schema_version"] != 1
    ):
        errors.append(f"{path}: expected schema_version 1")
        return {}
    return data


def _records(data: dict, field: str, path: Path, errors: list[str]) -> list[dict]:
    records = data.get(field)
    if not isinstance(records, list) or not all(
        isinstance(item, dict) for item in records
    ):
        errors.append(f"{path}: {field} must be a list of objects")
        return []
    return records


def _text(record: dict, field: str, location: str, errors: list[str]) -> None:
    if not isinstance(record.get(field), str) or not record[field].strip():
        errors.append(f"{location}: {field} must be nonempty text")


def _list(record: dict, field: str, location: str, errors: list[str]) -> list:
    value = record.get(field)
    if not isinstance(value, list):
        errors.append(f"{location}: {field} must be a list")
        return []
    return value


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


def _validate_lineage(
    lineage: list[dict],
    legacy_rows: list[str],
    present: set[str],
    errors: list[str],
) -> None:
    old_ids = []
    for i, row in enumerate(lineage):
        location = f"legacy-lineage omissions[{i}]"
        unexpected = sorted(row.keys() - _LINEAGE_FIELDS)
        if unexpected:
            errors.append(f"{location}: unknown fields {unexpected}")
        old = row.get("legacy_id")
        if not isinstance(old, str) or not _NUMBER.fullmatch(old):
            errors.append(f"{location}: invalid legacy_id {old!r}")
        else:
            old_ids.append(old)
        disposition = row.get("disposition")
        if not isinstance(disposition, str) or disposition not in DISPOSITIONS:
            errors.append(f"{location}: unknown disposition {disposition!r}")
        for field in ("rationale", "validation_required"):
            _text(row, field, location, errors)
        owners = _list(row, "owners", location, errors)
        if len(owners) != len(set(map(str, owners))):
            errors.append(f"{location}: duplicate owner")
        for owner in owners:
            if not isinstance(owner, str) or owner not in present:
                errors.append(f"{location}: unknown owner {owner!r}")
    for old, count in Counter(old_ids).items():
        if count > 1:
            errors.append(f"duplicate legacy omission {old}")
    missing = sorted(set(legacy_rows) - set(old_ids))
    extra = sorted(set(old_ids) - set(legacy_rows))
    if missing:
        errors.append(f"missing legacy omissions from metadata: {', '.join(missing)}")
    if extra:
        errors.append(f"unknown legacy omissions not in README: {', '.join(extra)}")


def _validate_layered(series: Path, metadata: Path) -> Result:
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
        legacy_rows = _OLD_ROW.findall(readme)
        current_rows = _LAYERED_ROW.findall(readme)
    except (OSError, UnicodeError) as exc:
        errors.append(f"series README missing/unreadable: {exc}")
        legacy_rows = []
        current_rows = []

    if len(legacy_rows) != len(set(legacy_rows)):
        errors.append("series README: duplicate legacy omission row")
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

    lineage_path = metadata / "legacy-lineage.json"
    lineage = _records(_load(lineage_path, errors), "omissions", lineage_path, errors)
    present = set(rel_paths)
    _validate_lineage(lineage, legacy_rows, present, errors)

    groups_path = metadata / "patch-groups.json"
    if groups_path.is_file():
        groups = _records(_load(groups_path, errors), "groups", groups_path, errors)
        _validate_groups(groups, present, errors, enforce_sorted_order=False)
    else:
        groups = _derive_layered_groups(rel_paths)

    musa_count = sum(
        1 for r in rel_paths if not r.startswith(manifest.UPSTREAM_TIER + "/")
    )
    return Result(errors, musa_count, len(lineage), len(groups), lineage, groups)


def _validate_groups(
    groups: list[dict],
    present: set[str],
    errors: list[str],
    *,
    enforce_sorted_order: bool = True,
) -> None:
    ids = []
    owned = []
    for i, group in enumerate(groups):
        location = f"patch-groups groups[{i}]"
        unexpected = sorted(group.keys() - _GROUP_FIELDS)
        if unexpected:
            errors.append(f"{location}: unknown fields {unexpected}")
        ident = group.get("id")
        _text(group, "id", location, errors)
        _text(group, "purpose", location, errors)
        if isinstance(ident, str):
            ids.append(ident)
        patches = _list(group, "patches", location, errors)
        if not patches:
            errors.append(f"{location}: empty patch group")
        if (
            enforce_sorted_order
            and all(isinstance(p, str) for p in patches)
            and patches != sorted(patches)
        ):
            errors.append(f"{location}: patch order must be ascending")
        for patch in patches:
            if not isinstance(patch, str) or patch not in present:
                errors.append(f"{location}: unknown patch {patch!r}")
            else:
                owned.append(patch)
        checks = _list(group, "required_checks", location, errors)
        if not checks:
            errors.append(f"{location}: no required checks")
        for check in checks:
            if not isinstance(check, str) or check not in CHECKS:
                errors.append(f"{location}: unknown check {check!r}")
        if len(checks) != len(set(map(str, checks))):
            errors.append(f"{location}: duplicate check")
        dependencies = _list(group, "depends_on", location, errors)
        if len(dependencies) != len(set(map(str, dependencies))):
            errors.append(f"{location}: duplicate dependency")
    if enforce_sorted_order:
        group_starts = [
            group["patches"][0]
            for group in groups
            if isinstance(group.get("patches"), list)
            and group["patches"]
            and isinstance(group["patches"][0], str)
        ]
        if group_starts != sorted(group_starts):
            errors.append("patch-groups: group order must follow first owned patch")
    for ident, count in Counter(ids).items():
        if count > 1:
            errors.append(f"duplicate group id {ident!r}")
    for group in groups:
        for dependency in (
            group.get("depends_on", [])
            if isinstance(group.get("depends_on"), list)
            else []
        ):
            if dependency not in ids or dependency == group.get("id"):
                errors.append(
                    f"{group.get('id')}: unknown dependency or self-dependency "
                    f"{dependency!r}"
                )
    remaining = {
        group["id"]: set(group["depends_on"])
        for group in groups
        if isinstance(group.get("id"), str)
        and isinstance(group.get("depends_on"), list)
        and all(isinstance(dep, str) and dep in ids for dep in group["depends_on"])
    }
    while remaining:
        ready = {
            ident
            for ident, dependencies in remaining.items()
            if not dependencies.intersection(remaining)
        }
        if not ready:
            errors.append("patch-groups: dependency cycle")
            break
        for ident in ready:
            del remaining[ident]
    for number, count in Counter(owned).items():
        if count > 1:
            errors.append(f"duplicate patch ownership: {number}")
    missing_patches = sorted(present - set(owned))
    if missing_patches:
        errors.append(f"missing patch group ownership: {', '.join(missing_patches)}")


def validate(series: Path, metadata: Path) -> Result:
    """Check disk-derived membership and the README's omission table."""
    if (series / "series").is_file():
        return _validate_layered(series, metadata)

    errors: list[str] = []
    paths = sorted(series.glob("[0-9][0-9][0-9][0-9]-*.patch"))
    numbers = [path.name[:4] for path in paths if _ENTRY.fullmatch(path.name)]
    if len(numbers) != len(paths) or len(set(numbers)) != len(numbers):
        errors.append("series: invalid or duplicate patch numbers")
    present = set(numbers)
    try:
        readme = (series / "README.md").read_text(encoding="utf-8")
        legacy_rows = _OLD_ROW.findall(readme)
        current_rows = _CURRENT_ROW.findall(readme)
    except (OSError, UnicodeError) as exc:
        errors.append(f"series README missing/unreadable: {exc}")
        legacy_rows = []
        current_rows = []
    if len(legacy_rows) != len(set(legacy_rows)):
        errors.append("series README: duplicate legacy omission row")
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

    lineage_path = metadata / "legacy-lineage.json"
    groups_path = metadata / "patch-groups.json"
    lineage = _records(_load(lineage_path, errors), "omissions", lineage_path, errors)
    groups = _records(_load(groups_path, errors), "groups", groups_path, errors)

    _validate_lineage(lineage, legacy_rows, present, errors)
    _validate_groups(groups, present, errors, enforce_sorted_order=True)
    return Result(errors, len(paths), len(lineage), len(groups), lineage, groups)
