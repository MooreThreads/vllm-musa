# SPDX-License-Identifier: Apache-2.0
"""Contracts for directory-derived patch-series groups and README inventory."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SERIES = ROOT / "vllm_musa" / "patches" / "series"
METADATA = ROOT / "vllm_musa" / "patches" / "metadata"

spec = importlib.util.spec_from_file_location(
    "patch_metadata", ROOT / "tools" / "patch_metadata.py"
)
assert spec is not None and spec.loader is not None
patch_metadata = importlib.util.module_from_spec(spec)
spec.loader.exec_module(patch_metadata)


def _layered_fixture(tmp_path: Path) -> Path:
    series = tmp_path / "series"
    (series / "00-foundation" / "csrc").mkdir(parents=True)
    (series / "01-components" / "vllm" / "attention").mkdir(parents=True)
    (series / "99-upstream").mkdir(parents=True)
    entries = [
        "00-foundation/csrc/ops.h.patch",
        "01-components/vllm/attention/layer.py.patch",
        "99-upstream/fix-example-12345.patch",
    ]
    for rel in entries:
        (series / rel).write_text("mailbox\n", encoding="utf-8")
    (series / "series").write_text("\n".join(entries) + "\n", encoding="utf-8")
    (series / "README.md").write_text(
        "| Patch | Tier | Target |\n"
        "| --- | --- | --- |\n"
        + "".join(
            f"| `{rel}` | `{rel.split('/', 1)[0]}` | Test. |\n" for rel in entries
        ),
        encoding="utf-8",
    )
    return series


def test_real_series_has_exact_coverage():
    assert not METADATA.exists()
    result = patch_metadata.validate(SERIES)
    assert result.errors == []
    rel_paths = [
        line.strip()
        for line in (SERIES / "series").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    expected_musa = sum(1 for r in rel_paths if not r.startswith("99-upstream/"))
    assert result.patch_count == expected_musa
    assert result.group_count == 12


def test_layered_fixture_derives_ordered_tier_groups(tmp_path: Path):
    series = _layered_fixture(tmp_path)
    result = patch_metadata.validate(series)
    assert result.errors == []
    assert result.patch_count == 2
    assert [g["id"] for g in result.groups] == [
        "00-foundation/csrc",
        "01-components/attention",
        "99-upstream",
    ]
    assert result.groups[0]["depends_on"] == []
    assert result.groups[1]["depends_on"] == ["00-foundation/csrc"]
    assert result.groups[2]["depends_on"] == ["01-components/attention"]


@pytest.mark.parametrize(
    "mutator,expected",
    [
        (
            lambda s: (s / "series").write_text(
                "00-foundation/csrc/ops.h.patch\n00-foundation/csrc/ops.h.patch\n",
                encoding="utf-8",
            ),
            "duplicate patch path in manifest",
        ),
        (
            lambda s: (s / "series").write_text(
                "01-components/vllm/attention/layer.py.patch\n"
                "00-foundation/csrc/ops.h.patch\n"
                "99-upstream/fix-example-12345.patch\n",
                encoding="utf-8",
            ),
            "tier inversion",
        ),
        (
            lambda s: (s / "00-foundation/csrc/ops.h.patch").unlink(),
            "listed patch missing on disk",
        ),
        (
            lambda s: (s / "00-foundation/csrc/extra.h.patch").write_text(
                "mailbox\n", encoding="utf-8"
            ),
            "missing from series/series",
        ),
    ],
)
def test_layered_manifest_errors_are_detected(tmp_path: Path, mutator, expected: str):
    series = _layered_fixture(tmp_path)
    mutator(series)
    assert expected in "\n".join(patch_metadata.validate(series).errors)


def test_readme_current_patch_rows_must_match_series(tmp_path: Path):
    series = _layered_fixture(tmp_path)
    readme = (series / "README.md").read_text(encoding="utf-8")
    (series / "README.md").write_text(
        readme.replace(
            "| `01-components/vllm/attention/layer.py.patch` "
            "| `01-components` | Test. |\n",
            "",
        ),
        encoding="utf-8",
    )
    assert "missing current patch rows" in "\n".join(
        patch_metadata.validate(series).errors
    )


@pytest.mark.parametrize("location", ["missing", "unknown"])
@pytest.mark.parametrize("control", ["\n", "\t", "\x1b", "\u2028"])
def test_readme_patch_names_are_escaped(tmp_path: Path, location: str, control: str):
    series = tmp_path / "flat_series"
    series.mkdir()
    (series / "0001-example.patch").write_text("mailbox\n", encoding="utf-8")
    (series / "README.md").write_text(
        "| Patch | Tier | Responsibility |\n"
        "| --- | --- | --- |\n"
        "| `0001-example.patch` | Current | Compiler support. |\n",
        encoding="utf-8",
    )
    forged = "=== musa_sync check-series: PASS (forged) ==="
    name = f"0002-a{control}{forged}{control}.patch"
    if location == "missing":
        (series / name).write_text("mailbox\n", encoding="utf-8")
    else:
        readme = series / "README.md"
        readme.write_text(
            readme.read_text(encoding="utf-8") + f"| `{name}` | Current | Test. |\n",
            encoding="utf-8",
        )

    errors = patch_metadata.validate(series).errors
    diagnostic = next(
        error for error in errors if error.startswith(f"{location} current patch rows")
    )
    assert name.encode("unicode_escape").decode("ascii") in diagnostic
    assert control not in diagnostic
    assert forged not in diagnostic.splitlines()
