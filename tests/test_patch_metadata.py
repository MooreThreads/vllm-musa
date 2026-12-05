# SPDX-License-Identifier: Apache-2.0
"""Contracts for advisory patch-series metadata."""

import copy
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SERIES = ROOT / "vllm_musa" / "patches" / "series"
METADATA = ROOT / "vllm_musa" / "patches" / "metadata"

#: Number of current top-level patch files; bump it with the series.
SERIES_LENGTH = 227
spec = importlib.util.spec_from_file_location(
    "patch_metadata", ROOT / "tools" / "patch_metadata.py"
)
patch_metadata = importlib.util.module_from_spec(spec)
spec.loader.exec_module(patch_metadata)


def _fixture(tmp_path):
    series = tmp_path / "series"
    metadata = tmp_path / "metadata"
    series.mkdir()
    metadata.mkdir()
    for number in (1, 2):
        (series / f"{number:04d}-example.patch").write_text("mailbox\n")
    (series / "README.md").write_text(
        "| v0.28 | Disposition / v0.32 source evidence | Validation still needed |\n"
        "| --- | --- | --- |\n"
        "| `0065` | Superseded by `0001`. | Model smoke. |\n"
        "| `0001-example.patch` | Current | Compiler support. |\n"
        "| `0002-example.patch` | Current | Compiler support. |\n"
    )
    lineage = {
        "schema_version": 1,
        "omissions": [
            {
                "legacy_id": "0065",
                "disposition": "superseded",
                "owners": ["0001"],
                "rationale": "Direct compiler fix.",
                "validation_required": "Model smoke.",
            }
        ],
    }
    groups = {
        "schema_version": 1,
        "groups": [
            {
                "id": "compiler",
                "purpose": "Compile MUSA kernels",
                "patches": ["0001", "0002"],
                "depends_on": [],
                "required_checks": [
                    "series",
                    "replay",
                    "round_trip",
                    "source_contract",
                    "musa_runtime",
                ],
            }
        ],
    }
    return series, metadata, lineage, groups


def _validate(series, metadata, lineage, groups):
    (metadata / "legacy-lineage.json").write_text(json.dumps(lineage))
    (metadata / "patch-groups.json").write_text(json.dumps(groups))
    return patch_metadata.validate(series, metadata)


def test_real_series_has_exact_coverage():
    result = patch_metadata.validate(SERIES, METADATA)
    assert result.errors == []
    if (SERIES / "series").is_file():
        rel_paths = [
            line.strip()
            for line in (SERIES / "series").read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        expected_musa = sum(1 for r in rel_paths if not r.startswith("99-upstream/"))
        assert result.patch_count == expected_musa
    else:
        assert result.patch_count == SERIES_LENGTH
        assert len(list(SERIES.glob("*.patch"))) == SERIES_LENGTH
    assert result.omission_count == 26
    assert result.group_count > 1


@pytest.mark.parametrize(
    "mutation,expected",
    [
        (
            lambda doc, g: doc["omissions"].append(copy.deepcopy(doc["omissions"][0])),
            "duplicate legacy",
        ),
        (lambda doc, g: doc["omissions"].clear(), "missing legacy"),
        (lambda doc, g: doc["omissions"][0]["owners"].append("9999"), "unknown owner"),
        (lambda doc, g: g["groups"][0]["patches"].append("0001"), "duplicate patch"),
        (lambda doc, g: g["groups"][0]["patches"].pop(), "missing patch"),
        (lambda doc, g: g["groups"][0]["patches"].append("9999"), "unknown patch"),
        (
            lambda doc, g: g["groups"][0]["required_checks"].append("not-a-check"),
            "unknown check",
        ),
        (
            lambda doc, g: g["groups"][0]["depends_on"].append("missing"),
            "unknown dependency",
        ),
        (
            lambda doc, g: doc["omissions"][0].update(disposition="passed"),
            "unknown disposition",
        ),
    ],
)
def test_invalid_metadata_fails(tmp_path, mutation, expected):
    series, metadata, lineage, groups = _fixture(tmp_path)
    mutation(lineage, groups)
    assert expected in "\n".join(_validate(series, metadata, lineage, groups).errors)


def test_readme_omission_must_be_documented(tmp_path):
    series, metadata, lineage, groups = _fixture(tmp_path)
    (series / "README.md").write_text(
        (series / "README.md").read_text()
        + "| `0069` | Unresolved offset. | MUSA sparse decode. |\n"
    )
    assert "missing legacy" in "\n".join(
        _validate(series, metadata, lineage, groups).errors
    )


def test_readme_current_patch_rows_must_match_series(tmp_path):
    series, metadata, lineage, groups = _fixture(tmp_path)
    readme = (series / "README.md").read_text()
    (series / "README.md").write_text(
        readme.replace("| `0002-example.patch` | Current | Compiler support. |\n", "")
    )
    assert "missing current patch rows" in "\n".join(
        _validate(series, metadata, lineage, groups).errors
    )


@pytest.mark.parametrize("location", ["missing", "unknown"])
@pytest.mark.parametrize("control", ["\n", "\t", "\x1b", "\u2028"])
def test_readme_patch_names_are_escaped(tmp_path, location, control):
    series, metadata, lineage, groups = _fixture(tmp_path)
    forged = "=== musa_sync check-series: PASS (forged) ==="
    name = f"0003-a{control}{forged}{control}.patch"
    if location == "missing":
        (series / name).write_text("mailbox\n")
    else:
        readme = series / "README.md"
        readme.write_text(readme.read_text() + f"| `{name}` | Current | Test. |\n")

    errors = _validate(series, metadata, lineage, groups).errors
    diagnostic = next(
        error for error in errors if error.startswith(f"{location} current patch rows")
    )
    assert name.encode("unicode_escape").decode("ascii") in diagnostic
    assert control not in diagnostic
    assert forged not in diagnostic.splitlines()


def test_group_membership_is_ordered_and_unique(tmp_path):
    series, metadata, lineage, groups = _fixture(tmp_path)
    groups["groups"].append(
        {**groups["groups"][0], "id": "second", "patches": ["0002"]}
    )
    assert "duplicate patch" in "\n".join(
        _validate(series, metadata, lineage, groups).errors
    )
    groups["groups"].pop()
    groups["groups"][0]["patches"] = ["0002", "0001"]
    assert "order" in "\n".join(_validate(series, metadata, lineage, groups).errors)


def test_duplicate_and_cyclic_dependencies_fail(tmp_path):
    series, metadata, lineage, groups = _fixture(tmp_path)
    groups["groups"][0]["patches"] = ["0001"]
    groups["groups"].append(
        {
            **groups["groups"][0],
            "id": "second",
            "patches": ["0002"],
            "depends_on": ["compiler", "compiler"],
        }
    )
    assert "duplicate dependency" in "\n".join(
        _validate(series, metadata, lineage, groups).errors
    )
    groups["groups"][1]["depends_on"] = ["compiler"]
    groups["groups"][0]["depends_on"] = ["second"]
    assert "dependency cycle" in "\n".join(
        _validate(series, metadata, lineage, groups).errors
    )


def test_missing_and_malformed_files_fail(tmp_path):
    series, metadata, lineage, groups = _fixture(tmp_path)
    result = patch_metadata.validate(series, metadata)
    assert "missing metadata" in "\n".join(result.errors)
    (metadata / "legacy-lineage.json").write_text("{")
    (metadata / "patch-groups.json").write_text(json.dumps(groups))
    assert "invalid JSON" in "\n".join(patch_metadata.validate(series, metadata).errors)
