# SPDX-License-Identifier: Apache-2.0
"""the musa_sync driver (report / verify plumbing).

Stdlib-only (musa_sync loads manifest.py + build_apply.py by file path) → runs
locally. Network-dependent paths are exercised on the MUSA container against a
real vLLM checkout; here we cover `report`, `regen`, the probe helper, and the
verify row-builder against synthetic checkouts.
"""

import importlib.util
import os
import re
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
    )


def _init_repo(repo: Path, content: str = "alpha\n") -> str:
    repo.mkdir()
    subprocess.run(
        ["git", "init", "--quiet", str(repo)],
        check=True,
        capture_output=True,
        text=True,
    )
    _git(repo, "config", "user.email", "musa-sync@example.invalid")
    _git(repo, "config", "user.name", "musa-sync test")
    (repo / "value.txt").write_text(content)
    _git(repo, "add", "value.txt")
    _git(repo, "commit", "--quiet", "-m", "fixture")
    return _git(repo, "rev-parse", "HEAD").stdout.strip()


@pytest.fixture(scope="module")
def ms():
    spec = importlib.util.spec_from_file_location(
        "musa_sync_under_test", ROOT / "tools" / "musa_sync.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["musa_sync_under_test"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_report(ms, capsys):
    rc = ms.main(["report"])
    out = capsys.readouterr().out
    assert rc == 0
    # The census follows the manifest, which grows with the base: assert the
    # shape against the manifest rather than today's numbers.
    assert f"{len(ms.manifest.ENTRIES)} divergences" in out
    by_cat = Counter(e.category for e in ms.manifest.ENTRIES)
    for category, n in sorted(by_cat.items()):
        assert f"'{category}': {n}" in out


#: Series length this branch is built on; bump it with the series.
SERIES_LENGTH = 227


def test_report_metadata_and_gate_rejects_stale_metadata(ms, capsys, monkeypatch):
    if ms._is_layered_series():
        expected_len = sum(
            1 for p in ms._series_dir_paths()[0] if not ms._is_upstream_entry(p)
        )
    else:
        assert len(list(ms.SERIES_DIR.glob("*.patch"))) == SERIES_LENGTH
        expected_len = SERIES_LENGTH
    assert ms.main(["report", "--metadata"]) == 0
    output = capsys.readouterr().out
    assert f"{expected_len} patches" in output
    assert "functional groups" in output
    assert "not pass claims" in output

    actual = ms._metadata_result()
    stale = actual._replace(errors=["unknown owner '9999'"])
    monkeypatch.setattr(ms, "_metadata_result", lambda: stale)
    assert ms.main(["report", "--metadata"]) == 1
    assert ms.main(["check-series"]) == 1
    assert ms.main(["upgrade-plan"]) == 1
    assert "FAIL (metadata)" in capsys.readouterr().out


def test_report_doc(ms, capsys):
    rc = ms.main(["report", "--doc"])
    out = capsys.readouterr().out
    assert rc == 0
    assert out.lstrip().startswith("| id | cat |")
    assert "vllm__compilation__backends" in out


def test_probe_upstream(ms, tmp_path):
    (tmp_path / "vllm").mkdir()
    (tmp_path / "vllm" / "x.py").write_text("")
    assert ms._probe_upstream(tmp_path, "vllm/x.py")
    assert not ms._probe_upstream(tmp_path, "vllm/nope.py")
    assert ms._probe_upstream(tmp_path, None)  # no declared target → vacuously present


def test_read_pin(ms):
    assert ms.read_pin("VLLM_TAG") == "v0.36.0"
    assert ms.read_pin("VLLM_COMMIT") == "770a0d5eab903ce8c34f7fd24334cb190dabae94"
    assert ms.read_pin("DOES_NOT_EXIST", "fallback") == "fallback"


def test_default_target_prefers_exact_commit(ms, monkeypatch):
    pins = {"VLLM_COMMIT": "0123456789abcdef", "VLLM_TAG": "v0.24.0"}
    monkeypatch.setattr(
        ms, "read_pin", lambda key, default=None: pins.get(key, default)
    )
    assert ms._default_target() == "0123456789abcdef"

    pins.pop("VLLM_COMMIT")
    assert ms._default_target() == "v0.24.0"


def test_series_readme_count_matches_directory():
    series_dir = ROOT / "vllm_musa" / "patches" / "series"
    if (series_dir / "series").is_file():
        entries = [
            line.strip()
            for line in (series_dir / "series").read_text().splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        patch_count = sum(1 for e in entries if not e.startswith("99-upstream/"))
        upstream_count = sum(1 for e in entries if e.startswith("99-upstream/"))
    else:
        patch_count = len(list(series_dir.glob("*.patch")))
        upstream_count = len(list((series_dir / "upstream").glob("*.patch")))
    readme = (series_dir / "README.md").read_text()
    assert f"Currently **{patch_count} patches**" in readme
    assert f"**{upstream_count} upstream entries**" in readme


def test_series_uses_documented_prefixes_and_canonical_metadata():
    series_dir = ROOT / "vllm_musa" / "patches" / "series"
    zero_commit_header = (
        b"From 0000000000000000000000000000000000000000 Mon Sep 17 00:00:00 2001"
    )
    if (series_dir / "series").is_file():
        assert list(series_dir.glob("*.patch")) == []
        rel_paths = [
            line.strip()
            for line in (series_dir / "series").read_text().splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        assert rel_paths
        assert len(rel_paths) == len(set(rel_paths))
        tiers = ("00-foundation", "01-components", "02-models", "99-upstream")
        tier_indices = [tiers.index(rel.split("/", 1)[0]) for rel in rel_paths]
        assert tier_indices == sorted(tier_indices)
        patches = [series_dir / rel for rel in rel_paths]
        for rel, p in zip(rel_paths, patches):
            assert p.is_file(), rel
            assert f"Musa-Series: {rel}".encode() in p.read_bytes()
    else:
        patches = sorted(series_dir.glob("*.patch"))
        prefixes = [p.name.split("-", 1)[0] for p in patches]
        assert all(len(prefix) == 4 and prefix.isdigit() for prefix in prefixes)
        assert [int(prefix) for prefix in prefixes] == sorted(
            int(prefix) for prefix in prefixes
        )
        duplicate_prefixes = {
            prefix for prefix, count in Counter(prefixes).items() if count > 1
        }
        assert duplicate_prefixes == set()
    headers = [p.read_bytes().splitlines()[:2] for p in patches]
    assert all(lines[0] == zero_commit_header for lines in headers)
    assert {lines[1] for lines in headers} == {b"From: musa <musa@local>"}


def test_foundation_tier_has_zero_model_family_references():
    series_dir = ROOT / "vllm_musa" / "patches" / "series"
    foundation_dir = series_dir / "00-foundation"
    if not foundation_dir.is_dir():
        pytest.skip("series is not using 00-foundation tier layout")
    forbidden = re.compile(
        r"(?i)(deepseek|qwen|glm|minimax|llama|gemma|mimo|hunyuan|baichuan|"
        r"\byi\b|internlm|mistral|mixtral|phi3|nemotron|falcon|paddleocr|dsv4|dsv3)"
    )
    # Pre-existing upstream SM90 op schema relocated in csrc/moe/torch_bindings.cpp.
    upstream_relocated_allowlist = {
        (
            "00-foundation/csrc/moe/torch_bindings.cpp.patch",
            "+  // DeepSeek V3 optimized router GEMM for SM90+",
        ),
        (
            "00-foundation/csrc/moe/torch_bindings.cpp.patch",
            (
                '+  m.def("dsv3_router_gemm(Tensor! output, '
                'Tensor mat_a, Tensor mat_b) -> ()");'
            ),
        ),
    }
    leaks: list[str] = []
    for patch_file in sorted(foundation_dir.rglob("*.patch")):
        rel = patch_file.relative_to(series_dir).as_posix()
        for lineno, line in enumerate(
            patch_file.read_text(encoding="utf-8").splitlines(), 1
        ):
            if (rel, line) in upstream_relocated_allowlist:
                continue
            if line.startswith("Subject:") or (
                line.startswith("+") and not line.startswith("+++")
            ):
                m = forbidden.search(line)
                if m:
                    leaks.append(f"{rel}:{lineno}: {m.group(0)!r} in {line[:100]}")
    assert leaks == [], "model-specific names leaked into 00-foundation:\n" + "\n".join(
        leaks
    )


def test_musa_tiers_enforce_one_to_one_file_bijection(ms):
    """Every patch in 00-foundation/, 01-components/, and 02-models/ must map 1:1
    to its single target upstream file (<tier>/<vllm-relpath>.patch), with zero
    duplicate file ownership across MUSA tiers."""
    series_dir = ROOT / "vllm_musa" / "patches" / "series"
    if not (series_dir / "series").is_file():
        pytest.skip("series is not using layered manifest layout")
    rel_paths = [
        line.strip()
        for line in (series_dir / "series").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    seen_targets: dict[str, str] = {}
    problems: list[str] = []
    for rel in rel_paths:
        tier = rel.split("/", 1)[0]
        if tier == "99-upstream":
            continue
        targets = ms.manifest.patch_targets(series_dir / rel)
        if len(targets) != 1:
            problems.append(f"{rel}: expected 1 target file, got {targets}")
            continue
        target = targets[0]
        expected_rel = ms.manifest.musa_series_path_for_file(target)
        if rel != expected_rel:
            problems.append(f"{rel}: expected canonical path {expected_rel}")
        if target in seen_targets:
            problems.append(
                f"{target}: modified by multiple MUSA patches "
                f"({seen_targets[target]}, {rel})"
            )
        else:
            seen_targets[target] = rel
    assert problems == [], "1:1 file-patch bijection violations:\n" + "\n".join(
        problems
    )
    if (ROOT / ".git").exists() and shutil.which("git") is not None:
        ign = subprocess.run(
            ["git", "-C", str(ROOT), "check-ignore", "--stdin"],
            input="\n".join(f"vllm_musa/patches/series/{r}" for r in rel_paths),
            capture_output=True,
            text=True,
        )
        assert ign.stdout.strip() == "", (
            f".gitignore must not ignore series patches:\n{ign.stdout}"
        )


def test_foundation_hook_imports_resolve_to_vllm_musa_callables():
    """Every `from vllm_musa.<mod> import <sym>` added in 00-foundation/ Python
    patches must resolve to an actual module file and exported symbol in vllm_musa/."""
    import ast

    series_dir = ROOT / "vllm_musa" / "patches" / "series" / "00-foundation"
    if not series_dir.is_dir():
        pytest.skip("00-foundation directory not present")
    checked = set()
    missing: list[str] = []
    for patch_file in sorted(series_dir.rglob("*.py.patch")):
        added_code = "\n".join(
            line[1:]
            for line in patch_file.read_text(encoding="utf-8").splitlines()
            if line.startswith("+") and not line.startswith("+++")
        )
        # Join multiline `from vllm_musa... import (\n a,\n)`
        for m in re.finditer(
            r"from\s+(vllm_musa(?:\.[A-Za-z0-9_]+)+)\s+import\s+(?:\(([^)]+)\)|([^\n#]+))",
            added_code,
        ):
            mod_name = m.group(1)
            raw_syms = m.group(2) or m.group(3)
            mod_rel = Path(*mod_name.split("."))
            mod_file = ROOT / f"{mod_rel}.py"
            if not mod_file.is_file():
                mod_file = ROOT / mod_rel / "__init__.py"
            if not mod_file.is_file():
                missing.append(f"{patch_file.name}: missing module file for {mod_name}")
                continue
            tree = ast.parse(mod_file.read_text(encoding="utf-8"))
            defined = {
                node.name
                for node in tree.body
                if isinstance(
                    node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
                )
            } | {
                t.id
                for node in tree.body
                if isinstance(node, ast.Assign)
                for t in node.targets
                if isinstance(t, ast.Name)
            }
            for part in raw_syms.split(","):
                sym = part.strip().split(" as ")[0].strip()
                if not sym:
                    continue
                checked.add(sym)
                if sym not in defined and "__all__" not in defined:
                    missing.append(
                        f"{patch_file.name}: {sym!r} not found in {mod_file}"
                    )
    assert {
        "MusaAllReduceRMSNormFusionPass",
        "MusaJitCustomAllreduce",
        "extra_kv_cache_headroom_reserve_bytes",
        "requires_eager_mccl_device_init",
        "resolve_optimization_contract",
        "select_candidate_graph",
        "sparse_indexer_context_threshold",
    } <= checked
    assert missing == [], "\n".join(missing)


def test_applied_tree_syntax_undefined_names_and_reverse_idempotency(ms, tmp_path):
    """When a pinned vLLM checkout (PIN_REPO or third_party/vllm) is available,
    apply the full series and verify:
      1. 100% py_compile across every modified .py file;
      2. ruff --select E9,F821,F823 across every modified .py file (if ruff exists);
      3. 100% git apply --reverse --check across every patch in series/series."""
    import os
    import py_compile

    pin_line = [
        line.split("=", 1)[1].strip()
        for line in (ROOT / "third_party" / "PINS")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.startswith("VLLM_COMMIT=")
    ]
    if not pin_line:
        pytest.skip("VLLM_COMMIT not found in third_party/PINS")
    pin_sha = pin_line[0]
    src_repo = (
        Path(os.environ["PIN_REPO"])
        if os.environ.get("PIN_REPO")
        else (ROOT / "third_party" / "vllm")
    )
    if not (src_repo / ".git").exists():
        pytest.skip("neither PIN_REPO nor third_party/vllm is available")
    if (
        subprocess.run(
            ["git", "-C", str(src_repo), "cat-file", "-e", f"{pin_sha}^{{commit}}"],
            capture_output=True,
        ).returncode
        != 0
    ):
        pytest.skip(f"pin {pin_sha} not present in {src_repo}")

    clone = tmp_path / "applied-vllm"
    subprocess.check_call(["git", "clone", "-q", "--shared", str(src_repo), str(clone)])
    subprocess.check_call(
        ["git", "-C", str(clone), "checkout", "-q", "-f", "--detach", pin_sha]
    )
    subprocess.check_call(["git", "-C", str(clone), "clean", "-q", "-fdx"])

    series_dir = ROOT / "vllm_musa" / "patches" / "series"
    results = ms.build_apply.apply_patch_series(clone, series_dir)
    assert all(status == "applied" for _, status in results)

    # Verify reverse-check idempotency without the stamp.
    stamp = clone / ".git" / ms.build_apply.STAMP_FILENAME
    if stamp.exists():
        stamp.unlink()
    results_rev = ms.build_apply.apply_patch_series(clone, series_dir)
    assert all(status == "already-applied" for _, status in results_rev)

    touched_py = sorted(
        {
            str(clone / target)
            for p in ms.build_apply.series_files(series_dir)
            for target in ms.manifest.patch_targets(p)
            if target.endswith(".py") and (clone / target).is_file()
        }
    )
    assert touched_py
    for py_path in touched_py:
        py_compile.compile(py_path, doraise=True)

    ruff_bin = shutil.which("ruff")
    if ruff_bin is not None:
        r = subprocess.run(
            [ruff_bin, "check", "--no-cache", "--select", "E9,F821,F823", *touched_py],
            capture_output=True,
            text=True,
        )
        assert r.returncode == 0, (
            f"ruff E9/F821/F823 failed on applied vLLM tree:\n{r.stdout}\n{r.stderr}"
        )


def test_normalize_patch_author_preserves_non_utf8_bytes(ms, tmp_path):
    patch = tmp_path / "0001-non-utf8.patch"
    patch.write_bytes(
        b"From 0000000000000000000000000000000000000000 Mon Sep 17 00:00:00 2001\n"
        b"From: contributor <contributor@example.com>\n"
        b"Subject: [PATCH] preserve bytes\n\n"
        b"non-utf8 payload: \xff\xfe\n"
    )

    ms._normalize_patch_author(patch)

    assert patch.read_bytes() == (
        b"From 0000000000000000000000000000000000000000 Mon Sep 17 00:00:00 2001\n"
        b"From: musa <musa@local>\n"
        b"Subject: [PATCH] preserve bytes\n\n"
        b"non-utf8 payload: \xff\xfe\n"
    )


def test_regen_requires_pinned_target(ms, monkeypatch, capsys):
    monkeypatch.setattr(ms, "_default_target", lambda: None)

    # A missing target is a usage/config error, not a verdict about the series:
    # exit 2 with an explicit verdict line, like every other config failure.
    # Round 4: `regen` returned 1 with no verdict line, and `rebase` raised
    # TypeError from an unresolved ref (no PINS target) instead of returning.
    assert ms.main(["regen"]) == 2
    assert "=== musa_sync regen: FAIL (usage) ===" in capsys.readouterr().out
    assert ms.main(["rebase"]) == 2
    assert "=== musa_sync rebase: FAIL (usage) ===" in capsys.readouterr().out


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")
def test_regen_rejects_noncanonical_author(ms, tmp_path, monkeypatch, capsys):
    workdir = tmp_path / "vllm"
    base = _init_repo(workdir)
    (workdir / "value.txt").write_text("beta\n")
    _git(workdir, "commit", "--all", "--quiet", "-m", "change")

    monkeypatch.setattr(ms, "WORKDIR", workdir)
    monkeypatch.setattr(ms, "SERIES_DIR", tmp_path / "series")
    monkeypatch.setattr(ms, "_default_target", lambda: base)
    monkeypatch.setattr(ms, "_normalize_patch_author", lambda _path: None)

    assert ms.main(["regen"]) == 1
    assert "non-canonical patch author headers" in capsys.readouterr().out


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")
def test_ensure_clone_accepts_exact_commit_sha(ms, tmp_path, monkeypatch):
    origin = tmp_path / "origin"
    first = _init_repo(origin)
    (origin / "value.txt").write_text("second\n")
    _git(origin, "commit", "--all", "--quiet", "-m", "second")
    latest = _git(origin, "rev-parse", "HEAD").stdout.strip()
    assert first != latest

    monkeypatch.setattr(ms, "VLLM_URL", str(origin))
    clone, temporary = ms._ensure_clone(first, None)
    try:
        assert temporary
        assert _git(clone, "rev-parse", "HEAD").stdout.strip() == first
        assert (clone / "value.txt").read_text() == "alpha\n"
        assert _git(origin, "rev-parse", "HEAD").stdout.strip() == latest
    finally:
        shutil.rmtree(clone.parent, ignore_errors=True)


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")
def test_checkout_fetches_exact_commit_sha(ms, tmp_path, monkeypatch):
    origin = tmp_path / "origin"
    first = _init_repo(origin)
    (origin / "value.txt").write_text("second\n")
    _git(origin, "commit", "--all", "--quiet", "-m", "second")
    latest = _git(origin, "rev-parse", "HEAD").stdout.strip()

    workdir = tmp_path / "checkout"
    monkeypatch.setattr(ms, "VLLM_URL", str(origin))
    monkeypatch.setattr(ms, "WORKDIR", workdir)
    assert ms._checkout(first) == 0
    assert _git(workdir, "rev-parse", "HEAD").stdout.strip() == first
    assert ms._checkout(latest) == 0
    assert _git(workdir, "rev-parse", "HEAD").stdout.strip() == latest


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")
def test_regen_replaces_series_and_prunes_stale_files(
    ms, tmp_path, monkeypatch, capsys
):
    workdir = tmp_path / "vllm"
    base = _init_repo(workdir)
    _git(workdir, "config", "user.name", "Xiaodong Ye")
    _git(workdir, "config", "user.email", "xiaodong.ye@mthreads.com")
    (workdir / "value.txt").write_text("beta\n")
    _git(workdir, "commit", "--all", "--quiet", "-m", "first change")
    _git(workdir, "config", "user.name", "musa-sync test")
    _git(workdir, "config", "user.email", "musa-sync@example.invalid")
    (workdir / "extra.txt").write_text("extra\n")
    _git(workdir, "add", "extra.txt")
    _git(workdir, "commit", "--quiet", "-m", "second change")

    series_dir = tmp_path / "series"
    series_dir.mkdir()
    (series_dir / "README.md").write_text("keep me\n")
    (series_dir / "0098-stale.patch").write_text("stale\n")
    monkeypatch.setattr(ms, "WORKDIR", workdir)
    monkeypatch.setattr(ms, "SERIES_DIR", series_dir)
    monkeypatch.setattr(ms, "_default_target", lambda: base)

    assert ms.main(["regen"]) == 0
    out = capsys.readouterr().out
    patches = sorted(series_dir.glob("*.patch"))
    assert [p.name for p in patches] == [
        "0001-first-change.patch",
        "0002-second-change.patch",
    ]
    headers = [p.read_bytes().splitlines()[:2] for p in patches]
    assert all(
        lines[0].startswith(b"From 0000000000000000000000000000000000000000 ")
        for lines in headers
    )
    assert all(lines[1] == b"From: musa <musa@local>" for lines in headers)
    assert (series_dir / "README.md").read_text() == "keep me\n"
    assert "pruned 1 stale files" in out


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")
def test_verify_rows_applies_dependent_patches_cumulatively_without_mutating_repo(
    ms, tmp_path, monkeypatch
):
    repo = tmp_path / "upstream"
    _init_repo(repo)
    project = tmp_path / "project"
    patch_dir = project / "patches"
    patch_dir.mkdir(parents=True)
    first = patch_dir / "0001-add-beta.patch"
    first.write_text("""diff --git a/value.txt b/value.txt
--- a/value.txt
+++ b/value.txt
@@ -1 +1,2 @@
 alpha
+beta
""")
    second = patch_dir / "0002-rewrite-beta.patch"
    second.write_text("""diff --git a/value.txt b/value.txt
--- a/value.txt
+++ b/value.txt
@@ -1,2 +1,2 @@
 alpha
-beta
+gamma
""")
    conflict = patch_dir / "0003-conflict.patch"
    conflict.write_text("""diff --git a/value.txt b/value.txt
--- a/value.txt
+++ b/value.txt
@@ -1 +1 @@
-not-present
+still-not-present
""")

    entries = [
        ms.manifest.DivSpec(
            id=patch.stem,
            category="1",
            path=str(patch.relative_to(project)),
            upstream_path="value.txt",
        )
        for patch in (first, second, conflict)
    ]
    monkeypatch.setattr(ms, "ROOT", project)
    monkeypatch.setattr(ms.manifest, "ENTRIES", entries)

    # The second patch cannot apply to pristine upstream; it only becomes valid
    # after the first patch advances the disposable verification checkout.
    assert ms.build_apply.apply_patch(repo, second, check_only=True) == "conflict"
    before_status = _git(repo, "status", "--porcelain=v1").stdout
    rows = ms._verify_rows(repo)

    assert [(row[0], row[2]) for row in rows] == [
        ("0001-add-beta", "clean"),
        ("0002-rewrite-beta", "clean"),
        ("0003-conflict", "conflict"),
    ]
    assert (repo / "value.txt").read_text() == "alpha\n"
    assert _git(repo, "status", "--porcelain=v1").stdout == before_status


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")
def test_verify_rows_synthetic(ms, tmp_path):
    # A synthetic checkout that has the cat-6 target files → those probe "present".
    clone = tmp_path / "vllm"
    clone.mkdir()
    for e in ms.manifest.object_entries():
        if e.upstream_path is None:  # torch.* cat-6 not probeable from the vLLM clone
            continue
        p = clone / e.upstream_path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("")
    rows = ms._verify_rows(clone)
    assert len(rows) == len(ms.manifest.ENTRIES)
    cat6 = {did: status for did, cat, status, _ in rows if cat == "6"}
    assert cat6 and all(s == "present" for s in cat6.values()), cat6
    # a cat-6 entry whose target is absent must report missing-target
    missing = clone / "vllm" / "compilation" / "backends.py"
    missing.unlink()
    rows2 = ms._verify_rows(clone)
    statuses = {did: s for did, cat, s, _ in rows2 if cat == "6"}
    assert statuses["vllm__compilation__backends"] == "missing-target", statuses


def _series_fixture(tmp_path: Path, *names: str) -> Path:
    """A series dir holding copies of one real entry under the given names."""
    series = tmp_path / "series"
    series.mkdir()
    donor = _donor_patch()
    for name in names:
        dest = series / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(donor, dest)
    return series


def _donor_patch() -> Path:
    """A real series entry, used as the template for synthetic fixtures."""
    series_dir = ROOT / "vllm_musa" / "patches" / "series"
    if (series_dir / "series").is_file():
        for line in (series_dir / "series").read_text(encoding="utf-8").splitlines():
            rel = line.strip()
            if rel and not rel.startswith("#"):
                return series_dir / rel
    return sorted(series_dir.glob("*.patch"))[0]


def _write_series(series: Path, name: str, text: bytes) -> Path:
    series.mkdir(parents=True, exist_ok=True)
    path = series / name
    path.write_bytes(text)
    return path


def _mailbox(subject: str, diff: str) -> bytes:
    """A canonical `regen` mailbox around ``diff`` (no commit-message body)."""
    return (
        b"From 0000000000000000000000000000000000000000 "
        b"Mon Sep 17 00:00:00 2001\n"
        b"From: musa <musa@local>\n"
        b"Date: Thu, 1 Jan 2026 00:00:00 +0000\n"
        b"Subject: [PATCH] " + subject.encode() + b"\n\n" + diff.encode()
    )


def _canonical_entry(slug: str, marker: str = "") -> bytes:
    """A canonical entry whose subject slug matches ``NNNN-<slug>.patch``.

    Every check in the gate passes on it, so a test can mutate exactly one
    property and attribute the resulting row to that mutation.
    """
    return _mailbox(
        slug,
        "diff --git a/value.txt b/value.txt\n"
        "index 1111111111..2222222222 100644\n"
        "--- a/value.txt\n+++ b/value.txt\n"
        "@@ -1 +1,2 @@\n alpha\n"
        f"+{slug}{marker}\n",
    )


def _canonical_series(tmp_path: Path, *slugs: str) -> Path:
    """A series of canonical entries ``0001-<slug>.patch`` with distinct bodies."""
    series = tmp_path / "series"
    for i, slug in enumerate(slugs, start=1):
        _write_series(series, f"{i:04d}-{slug}.patch", _canonical_entry(slug))
    return series


def _formatted_entry(
    tmp_path: Path, message: str = "a", content: bytes = b"alpha\nbeta\n"
):
    """``(repo, entry name, entry bytes)`` built by real ``git format-patch``.

    The entry is byte-for-byte what ``regen`` writes for that commit, so tests
    can assert both halves of the fixed point against something git itself
    produced. ``repo`` is left at the parent commit, entry unapplied.
    """
    repo = tmp_path / "upstream"
    base = _init_repo(repo)
    _git(repo, "config", "user.email", "musa@local")
    _git(repo, "config", "user.name", "musa")
    (repo / "value.txt").write_bytes(content)
    _git(repo, "commit", "--all", "--quiet", "-m", message)
    staged = tmp_path / "generated"
    subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "format-patch",
            "--no-signature",
            "--no-numbered",
            "--zero-commit",
            "-o",
            str(staged),
            base,
        ],
        check=True,
        capture_output=True,
    )
    entry = sorted(staged.glob("*.patch"))[0]
    _git(repo, "reset", "--hard", "--quiet", base)
    return repo, entry.name, entry.read_bytes()


def _cli_tree(tmp_path: Path, files: dict) -> Path:
    """A minimal repo tree whose ``tools/musa_sync.py`` is the module under test.

    ``SERIES_DIR`` is derived from the module's own location and ``manifest.py``
    reads every entry at import time, so the CLI-level findings (a chmod-000,
    symlink or directory entry killing the process before any verdict) can only
    be reproduced through a real import: an in-process load happens *before* the
    hostile file exists.
    """
    (tmp_path / "tools").mkdir(parents=True)
    (tmp_path / "vllm_musa" / "patches" / "series").mkdir(parents=True)
    shutil.copyfile(
        ROOT / "tools" / "musa_sync.py", tmp_path / "tools" / "musa_sync.py"
    )
    shutil.copyfile(
        ROOT / "tools" / "patch_metadata.py", tmp_path / "tools" / "patch_metadata.py"
    )
    (tmp_path / "vllm_musa" / "patches" / "series" / "README.md").write_text(
        "".join(f"| `{name}` | Fixture patch. |\n" for name in sorted(files))
    )
    for rel in ("vllm_musa/patches/manifest.py", "vllm_musa/patches/build_apply.py"):
        shutil.copyfile(ROOT / rel, tmp_path / rel)
    for name, text in files.items():
        (tmp_path / "vllm_musa" / "patches" / "series" / name).write_bytes(text)
    return tmp_path


def _run_cli(tree: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(tree / "tools" / "musa_sync.py"), *args],
        capture_output=True,
        text=True,
        timeout=120,
    )


def _blob_id(repo: Path, content: bytes) -> str:
    """The blob id git records for ``content`` (computed, never written)."""
    return (
        subprocess.run(
            ["git", "-C", str(repo), "hash-object", "--stdin"],
            input=content,
            capture_output=True,
            check=True,
        )
        .stdout.decode()
        .strip()
    )


def test_series_numbering_rows_reports_duplicate_and_gap(ms):
    rows = [
        ("0001-a.patch", "clean", ""),
        ("0002-b.patch", "clean", ""),
        ("0002-c.patch", "clean", ""),
        ("0004-d.patch", "clean", ""),
    ]
    assert ms._series_numbering_rows(rows) == [
        ("series/0002", "duplicate-number", "0002-b.patch, 0002-c.patch"),
        (
            "series numbering",
            "non-contiguous",
            "expected 0001..0004, missing 0003 (numbers present: 0001, 0002, 0004)",
        ),
    ]


def test_series_numbering_rows_flags_unnumbered_and_accepts_healthy(ms):
    rows = [("0001-a.patch", "clean", ""), ("fix-thing.patch", "clean", "")]
    assert [r[1] for r in ms._series_numbering_rows(rows)] == ["unnumbered"]
    healthy = [("0001-a.patch", "clean", ""), ("0002-b.patch", "clean", "")]
    assert ms._series_numbering_rows(healthy) == []
    assert ms._series_numbering_rows([]) == []  # no vacuous `0001..0000` claim


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")
def test_check_series_flags_duplicate_number(ms, tmp_path, monkeypatch, capsys):
    # Two PRs each picking "the next free number" apply cleanly, so nothing
    # else notices until a regeneration — the gate has to catch it earlier.
    monkeypatch.setattr(
        ms,
        "SERIES_DIR",
        _series_fixture(tmp_path, "0001-a.patch", "0002-b.patch", "0002-c.patch"),
    )
    rc = ms.main(["check-series"])
    out = capsys.readouterr().out
    assert rc == 1
    assert "duplicate-number" in out and "0002-b.patch, 0002-c.patch" in out
    # 0001..0002 is gapless, so the duplicate is the whole finding: the old
    # count-derived expectation also invented a `missing 0003`.
    assert "non-contiguous" not in out


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")
def test_check_series_flags_gap(ms, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(
        ms, "SERIES_DIR", _series_fixture(tmp_path, "0001-a.patch", "0003-c.patch")
    )
    rc = ms.main(["check-series"])
    out = capsys.readouterr().out
    assert rc == 1
    assert "non-contiguous" in out and "missing 0002" in out


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")
def test_check_series_accepts_unique_contiguous(ms, tmp_path, monkeypatch, capsys):
    # A canonical fixture: the numbering verdict is only reachable on entries
    # that pass every other per-entry check (see the canonical-form tests).
    monkeypatch.setattr(ms, "SERIES_DIR", _canonical_series(tmp_path, "a", "b", "c"))
    rc = ms.main(["check-series"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "numbering: 3 entries are unique and contiguous 0001..0003" in out


# ---------------------------------------------------------------- gate hardening
# One regression test per review finding on the series-format gate.


def test_subcommands_are_wired(ms):
    """patch_validate.py branches on SUBCOMMANDS, so it must match the parser."""
    assert "{" + ",".join(ms.SUBCOMMANDS) + "}" in ms._build_parser().format_help()


def test_check_series_fails_closed_without_a_series_dir(
    ms, tmp_path, monkeypatch, capsys
):
    # Globbing zero entries used to print "0 clean / 0 total / 0 need
    # attention" and exit 0: a deleted series directory stayed green.
    missing = tmp_path / "not-there"
    monkeypatch.setattr(ms, "SERIES_DIR", missing)

    rc = ms.main(["check-series"])
    out = capsys.readouterr().out
    rows = ms._series_format_rows()

    assert rc == 1
    assert [r[1] for r in rows] == ["missing-series-dir"]
    assert str(missing) in rows[0][2]  # the detail names the path
    assert "missing-series-dir" in out and str(missing) in out
    assert "--- numbering:" not in out  # no vacuous `0001..0000`
    assert out.strip().endswith(
        "=== musa_sync check-series: FAIL (series-format=1, numbering=0) ==="
    )


def test_check_series_fails_closed_on_an_empty_series_dir(
    ms, tmp_path, monkeypatch, capsys
):
    empty = tmp_path / "series"
    empty.mkdir()
    monkeypatch.setattr(ms, "SERIES_DIR", empty)

    rc = ms.main(["check-series"])
    out = capsys.readouterr().out

    assert rc == 1
    assert ms._series_format_rows() == [
        (str(empty), "empty-series", f"{empty} holds no *.patch entries")
    ]
    assert "empty-series" in out and "--- numbering:" not in out


def test_check_series_requires_the_author_header(ms, tmp_path, monkeypatch, capsys):
    # A canonical separator without a `From:` ident used to pass, and `git am`
    # then died on 'fatal: empty ident name (for <>) not allowed'.
    lines = _donor_patch().read_bytes().split(b"\n")
    assert lines[1].startswith(b"From: ")
    series = tmp_path / "series"
    _write_series(series, "0001-entry.patch", b"\n".join([lines[0], *lines[2:]]))
    monkeypatch.setattr(ms, "SERIES_DIR", series)

    rc = ms.main(["check-series"])
    out = capsys.readouterr().out

    assert rc == 1
    assert "missing-author" in out
    assert "empty ident name" in out and "git am" in out


def test_check_series_requires_an_index_line(ms, tmp_path, monkeypatch, capsys):
    # Without one, `git am -3` dies on
    # 'error: sha1 information is lacking or useless'.
    text = _donor_patch().read_bytes()
    stripped = b"\n".join(
        line for line in text.split(b"\n") if not line.startswith(b"index ")
    )
    series = tmp_path / "series"
    _write_series(series, "0001-entry.patch", stripped)
    monkeypatch.setattr(ms, "SERIES_DIR", series)

    rc = ms.main(["check-series"])
    out = capsys.readouterr().out

    assert rc == 1
    assert "no-index-line" in out and "3-way" in out


def test_index_line_detection_searches_past_the_mailbox_header(
    ms, tmp_path, monkeypatch, capsys
):
    # 34 of the shipped entries carry a commit-message body, which pushes the
    # first `index` line past line 12: a header-only scan reads them all as
    # clean no matter what their diff says. The subject slug has to match the
    # filename, or the canonical-form check answers first.
    lines = _donor_patch().read_bytes().split(b"\n")
    body = [f"commit-message body line {i}".encode() for i in range(20)]
    text = b"\n".join([*lines[:5], *body, *lines[5:]])
    first_index = next(
        i for i, line in enumerate(text.split(b"\n")) if line.startswith(b"index ")
    )
    assert first_index > 12, first_index  # the fixture is the point
    subject = next(line for line in text.split(b"\n") if line.startswith(b"Subject: "))
    text = text.replace(subject, b"Subject: [PATCH] entry")
    series = tmp_path / "series"
    _write_series(series, "0001-entry.patch", text)
    monkeypatch.setattr(ms, "SERIES_DIR", series)

    assert ms.main(["check-series"]) == 0
    assert "no-index-line" not in capsys.readouterr().out


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")
def test_repo_half_accepts_blobs_the_series_itself_produces(
    ms, tmp_path, monkeypatch, capsys
):
    """The blob half must not go red on a checkout that simply lacks the MUSA
    objects: a fresh clone at the pin resolves 0/232 postimages and 133/232
    preimages, yet `git am -3` replays all 172 entries."""
    repo = tmp_path / "upstream"
    _init_repo(repo, "alpha\n")
    base = _blob_id(repo, b"alpha\n")  # upstream content: must be resolvable
    beta = _blob_id(repo, b"alpha\nbeta\n")  # entry 0001 produces this
    gamma = _blob_id(repo, b"alpha\nbeta\ngamma\n")  # entry 0002 produces this

    series = tmp_path / "series"
    _write_series(
        series,
        "0001-add-beta.patch",
        _mailbox(
            "add beta",
            f"""diff --git a/value.txt b/value.txt
index {base}..{beta} 100644
--- a/value.txt
+++ b/value.txt
@@ -1 +1,2 @@
 alpha
+beta
""",
        ),
    )
    _write_series(
        series,
        "0002-add-gamma.patch",
        _mailbox(
            "add gamma",
            f"""diff --git a/value.txt b/value.txt
index {beta}..{gamma} 100644
--- a/value.txt
+++ b/value.txt
@@ -1,2 +1,3 @@
 alpha
 beta
+gamma
""",
        ),
    )
    monkeypatch.setattr(ms, "SERIES_DIR", series)

    # 0002 anchors on the blob 0001 creates, which this pin never had.
    assert ms.main(["check-series", "--repo", str(repo)]) == 0
    assert "missing-index-blob" not in capsys.readouterr().out

    # Anchoring on a blob no entry produced is the real rot: reported, with
    # the offending hash and the entry that declares it.
    stale = "eeeeeeeeee"
    assert len(stale) == 10
    _write_series(
        series,
        "0002-add-gamma.patch",
        _mailbox(
            "add gamma",
            f"""diff --git a/value.txt b/value.txt
index {stale}..{gamma} 100644
--- a/value.txt
+++ b/value.txt
@@ -1,2 +1,3 @@
 alpha
 beta
+gamma
""",
        ),
    )
    rc = ms.main(["check-series", "--repo", str(repo)])
    out = capsys.readouterr().out

    assert rc == 1
    assert "missing-index-blob" in out
    assert stale in out and "0002-add-gamma.patch" in out


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")
def test_repo_half_ignores_null_index_blobs(ms, tmp_path, monkeypatch, capsys):
    # `index 0000000000..` is a creation hunk (4 shipped entries have one): the
    # null id is never resolvable in any repo and never required.
    repo = tmp_path / "upstream"
    _init_repo(repo)
    blob = _blob_id(repo, b"hello\n")
    series = tmp_path / "series"
    _write_series(
        series,
        "0001-new-file.patch",
        _mailbox(
            "new file",
            f"""diff --git a/new.txt b/new.txt
new file mode 100644
index 0000000000..{blob}
--- /dev/null
+++ b/new.txt
@@ -0,0 +1 @@
+hello
""",
        ),
    )
    monkeypatch.setattr(ms, "SERIES_DIR", series)

    assert ms.main(["check-series", "--repo", str(repo)]) == 0
    assert "missing-index-blob" not in capsys.readouterr().out


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")
def test_repo_half_only_asks_for_blobs_the_series_cannot_produce(
    ms, tmp_path, monkeypatch
):
    """A blob half that demanded every declared id exist would turn the shipped
    172-entry series red on any pristine clone: a fresh clone at the pin resolves
    0/232 postimages and 133/232 preimages, yet `git am -3` replays all 172.

    So the ids handed to the repo are exactly the preimages the series does not
    already declare as the postimage of an *earlier* entry (and never a null id,
    which no repo has, and never a postimage, which the entry itself creates).
    """
    queried: list[str] = []

    def fake_types(repo, blobs):
        queried.extend(blobs)
        return {blob: "blob" for blob in blobs}  # a clone that has them all

    monkeypatch.setattr(ms, "_repo_object_types", fake_types)
    _init_repo(tmp_path / "repo")
    repo = tmp_path / "repo"

    rows = ms._series_format_rows(repo)

    assert [r[1] for r in rows if r[1] != "clean"] == []
    declared_pre = {
        pre
        for patch in ms._series_dir_paths()[0]
        for pre, _ in ms._declared_blobs(patch.read_bytes())
    }
    produced = {
        post
        for patch in ms._series_dir_paths()[0]
        for _, post in ms._declared_blobs(patch.read_bytes())
    }
    assert queried, "the blob half must still consult the repo"
    # Produced ids are *asked about* when an earlier patch's postimage is a
    # later patch's preimage; in a 100% disjoint 1:1 file-mapped series,
    # preimages and postimages never overlap.
    if declared_pre & produced:
        assert set(queried) & produced
    else:
        assert not (set(queried) & produced)
    assert not [r for r in rows if r[1] != "clean"]
    assert not [b for b in queried if ms._ZERO_BLOB.match(b.encode())]


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")
def test_repo_half_exempts_an_anchor_only_an_earlier_entry_produces(
    ms, tmp_path, monkeypatch
):
    """The ordering rule that `test_repo_half_only_asks_...` cannot state: an
    anchor a *later* entry produces is not in the odb yet when this one replays,
    and is therefore still asked for (see the F2 tests below)."""
    queried: list[str] = []

    def fake_types(repo, blobs):
        queried.extend(blobs)
        # A repo that has everything except the one anchor nothing produces.
        return {b: ("missing" if b == "eeeeeeeeee" else "blob") for b in blobs}

    monkeypatch.setattr(ms, "_repo_object_types", fake_types)
    _write_series(
        tmp_path / "series",
        "0001-first.patch",
        _mailbox(
            "first",
            "diff --git a/value.txt b/value.txt\n"
            "index eeeeeeeeee..1111111111 100644\n"
            "--- a/value.txt\n+++ b/value.txt\n"
            "@@ -1 +1,2 @@\n alpha\n+first\n",
        ),
    )
    _write_series(
        tmp_path / "series",
        "0002-second.patch",
        _mailbox(
            "second",
            "diff --git a/value.txt b/value.txt\n"
            "index 1111111111..2222222222 100644\n"
            "--- a/value.txt\n+++ b/value.txt\n"
            "@@ -1,2 +1,3 @@\n alpha\n first\n+second\n",
        ),
    )
    monkeypatch.setattr(ms, "SERIES_DIR", tmp_path / "series")
    _init_repo(tmp_path / "repo")  # --repo is validated: it must be a real checkout
    repo = tmp_path / "repo"

    rows = {
        name: (status, detail) for name, status, detail in ms._series_format_rows(repo)
    }

    # 0002 anchors on the blob 0001 produces earlier in the series: exempt. It
    # is asked about — the exemption only holds while the id really is a blob —
    # but a repo that cannot resolve it is not an error.
    assert "1111111111" in queried
    assert rows["0002-second.patch"][0] == "clean"
    # 0001's own anchor (eeeeeeeeee) has no producer before it.
    assert rows["0001-first.patch"][0] == "missing-index-blob"
    assert "eeeeeeeeee" in queried


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")
def test_repo_half_rejects_an_exempt_anchor_that_is_not_a_blob(
    ms, tmp_path, monkeypatch
):
    """Audit finding: the exemption said nothing about the id itself.

    An anchor was exempt because an *earlier entry declares* it as a postimage —
    a declaration the series need never honour, and one that can name an object
    that is not a blob at all. No replay can produce a commit id as a postimage,
    so when the id resolves here the cheap half must refuse it; ids that resolve
    to nothing are what ``--replay`` settles (see the doctored-anchor test).

    Mutation: drop the ``unusable_exempt`` filter from ``_missing_index_blobs``.
    """
    monkeypatch.setattr(
        ms,
        "_repo_object_types",
        lambda repo, blobs: {
            b: ("commit" if b == "1111111111" else "blob") for b in blobs
        },
    )
    series = tmp_path / "series"
    _write_series(
        series,
        "0001-first.patch",
        _mailbox(
            "first",
            "diff --git a/value.txt b/value.txt\n"
            "index eeeeeeeeee..1111111111 100644\n"
            "--- a/value.txt\n+++ b/value.txt\n"
            "@@ -1 +1,2 @@\n alpha\n+first\n",
        ),
    )
    _write_series(
        series,
        "0002-second.patch",
        _mailbox(
            "second",
            "diff --git a/value.txt b/value.txt\n"
            "index 1111111111..2222222222 100644\n"
            "--- a/value.txt\n+++ b/value.txt\n"
            "@@ -1,2 +1,3 @@\n alpha\n first\n+second\n",
        ),
    )
    monkeypatch.setattr(ms, "SERIES_DIR", series)

    _init_repo(tmp_path / "repo")
    rows = {
        name: status for name, status, _ in ms._series_format_rows(tmp_path / "repo")
    }

    assert rows["0002-second.patch"] == "missing-index-blob"


def test_mailbox_status_splits_real_sha_from_garbage(ms, tmp_path, monkeypatch, capsys):
    # A real-sha mailbox is perfectly replayable; only the *canonical* all-zero
    # separator is the `regen` fixed point the PR contracts on.
    donor = _donor_patch().read_bytes().split(b"\n")
    real_sha = b"From 0123456789abcdef0123456789abcdef01234567 Mon Sep 17 00:00:00 2001"
    series = tmp_path / "series"
    _write_series(series, "0001-real-sha.patch", b"\n".join([real_sha, *donor[1:]]))
    _write_series(
        series,
        "0002-bare-diff.patch",
        b"--- a/value.txt\n+++ b/value.txt\n@@ -1 +1 @@\n-alpha\n+beta\n",
    )
    monkeypatch.setattr(ms, "SERIES_DIR", series)

    rc = ms.main(["check-series"])
    out = capsys.readouterr().out
    rows = {name: (status, detail) for name, status, detail in ms._series_format_rows()}

    assert rc == 1
    assert rows["0001-real-sha.patch"][0] == "non-canonical-mailbox"
    assert "re-run `regen`" in rows["0001-real-sha.patch"][1]
    assert "cannot replay" not in rows["0001-real-sha.patch"][1]
    assert rows["0002-bare-diff.patch"][0] == "not-a-mailbox"
    assert "cannot replay it" in rows["0002-bare-diff.patch"][1]
    assert "non-canonical-mailbox" in out and "not-a-mailbox" in out


def test_numbering_uses_a_strict_ascii_prefix(ms):
    # str.isdigit() is Unicode-aware, and name[:4] mis-slices wider prefixes.
    assert ms._number_prefix("0001-b.patch") == "0001"
    assert ms._number_prefix("0001") == "0001"
    assert ms._number_prefix("00123-b.patch") is None
    assert ms._number_prefix("0001b.patch") is None
    assert ms._number_prefix("٠٠٠١-b.patch") is None  # Arabic-Indic digits

    for name in ("00123-b.patch", "٠٠٠١-b.patch", "fix-thing.patch"):
        assert [r[1] for r in ms._series_numbering_rows([(name, "clean", "")])] == [
            "unnumbered"
        ]


def test_numbering_expected_range_follows_the_numbers_present(ms):
    # `0001`+`0003` used to be reported as "expected 0001..0002, missing 0002".
    assert ms._series_numbering_rows(
        [("0001-a.patch", "clean", ""), ("0003-c.patch", "clean", "")]
    ) == [
        (
            "series numbering",
            "non-contiguous",
            "expected 0001..0003, missing 0002 (numbers present: 0001, 0003)",
        )
    ]


def test_series_gate_reports_a_missing_git_instead_of_raising(
    ms, tmp_path, monkeypatch, capsys
):
    # Canonical: the gate has to get as far as running git for the missing
    # binary to be the thing it reports.
    monkeypatch.setattr(ms, "SERIES_DIR", _canonical_series(tmp_path, "a"))
    monkeypatch.setattr(ms.shutil, "which", lambda name: None)

    def no_git(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(ms.subprocess, "run", no_git)

    rc = ms.main(["check-series"])
    out = capsys.readouterr().out

    assert rc == 1
    assert "git-unavailable" in out and "git executable not found on PATH" in out


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")
def test_series_gate_runs_git_with_an_explicit_cwd(ms, tmp_path, monkeypatch, capsys):
    # The gate used to inherit the caller's cwd for `git apply --stat`.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(ms, "SERIES_DIR", _canonical_series(tmp_path, "a"))
    seen = []
    real = ms._run_git

    def record(cwd, *args, **kwargs):
        seen.append((cwd, args[:1]))
        return real(cwd, *args, **kwargs)

    monkeypatch.setattr(ms, "_run_git", record)
    assert ms.main(["check-series"]) == 0
    assert seen and all(cwd is not None for cwd, _ in seen)


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")
def test_verify_series_gate_precedes_the_divergence_summary_and_ends_in_a_verdict(
    ms, tmp_path, monkeypatch, capsys
):
    lines = _donor_patch().read_bytes().split(b"\n")
    no_author = b"\n".join([lines[0], *lines[2:]])
    series = tmp_path / "series"
    for i in range(1, 12):  # 11 bad rows: the section truncates at 10
        _write_series(series, f"{i:04d}-entry.patch", no_author)
    monkeypatch.setattr(ms, "SERIES_DIR", series)
    _init_repo(tmp_path / "clone")
    clone = tmp_path / "clone"
    monkeypatch.setattr(ms, "_ensure_clone", lambda target, repo: (clone, False))
    # The blob half is covered elsewhere; keep this test on the output contract.
    monkeypatch.setattr(
        ms, "_repo_object_types", lambda repo, blobs: {b: "blob" for b in blobs}
    )
    monkeypatch.setattr(
        ms, "_verify_rows", lambda clone: [("entry-id", "1", "clean", "")]
    )

    rc = ms.main(["verify", "--target", "deadbeef"])
    out = capsys.readouterr().out
    printed = [line for line in out.splitlines() if line.strip()]

    assert rc == 1
    assert out.index("--- series format:") < out.index(
        "--- 1 clean / 1 total / 0 need attention (none) ---"
    )
    assert "… 1 more" in out  # truncation is marked, not silent
    assert "empty ident name" in out  # the row detail survives verify
    assert printed[-1] == (
        "=== musa_sync verify: FAIL (divergence=0, series-format=11, numbering=0) ==="
    )


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")
def test_verify_ends_in_a_pass_verdict(ms, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(ms, "SERIES_DIR", _canonical_series(tmp_path, "a"))
    _init_repo(tmp_path / "clone")
    clone = tmp_path / "clone"
    monkeypatch.setattr(ms, "_ensure_clone", lambda target, repo: (clone, False))
    # The blob half is covered elsewhere; keep this test on the output contract.
    monkeypatch.setattr(
        ms, "_repo_object_types", lambda repo, blobs: {b: "blob" for b in blobs}
    )
    monkeypatch.setattr(
        ms, "_verify_rows", lambda clone: [("entry-id", "1", "clean", "")]
    )

    rc = ms.main(["verify", "--target", "deadbeef"])
    out = capsys.readouterr().out

    assert rc == 0
    assert out.splitlines()[-1] == "=== musa_sync verify: PASS ==="


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")
def test_shipped_series_passes_the_format_gate(ms, capsys):
    rc = ms.main(["check-series"])
    out = capsys.readouterr().out

    assert rc == 0
    # The gate's contract is "every shipped entry is clean and the numbering is
    # contiguous", not a fixed size: derive the count from the directory so that
    # adding a patch to the series (which regeneration does) does not redden this
    # test.
    series_dir = ROOT / "vllm_musa" / "patches" / "series"
    expected = len(ms.build_apply.series_files(series_dir))
    assert f"--- {expected} clean / {expected} total / 0 need attention ---" in out
    assert out.splitlines()[-1] == "=== musa_sync check-series: PASS ==="


def test_patch_validate_passes_known_subcommands_through():
    validate = ROOT / "tools" / "patch_validate.py"
    passthrough = subprocess.run(
        [sys.executable, str(validate), "check-series", "--help"],
        capture_output=True,
        text=True,
    )
    default = subprocess.run(
        [sys.executable, str(validate), "--help"], capture_output=True, text=True
    )

    # `check-series` used to be mangled into `verify check-series` (argparse
    # error, exit 2); a bare flag still defaults to `verify`.
    assert passthrough.returncode == 0
    assert "musa_sync check-series" in passthrough.stdout
    assert default.returncode == 0
    assert "musa_sync verify" in default.stdout


# ---------------------------------------------------------------- audit round 2
# One regression test per adversarial-audit finding on the series gate. Each
# docstring names the mutation of tools/musa_sync.py that reddens it again.


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")
def test_check_series_replay_reports_the_entry_git_cannot_replay(
    ms, tmp_path, monkeypatch, capsys
):
    """F1: a well-formed mailbox whose hunk no longer matches anything is green
    on the format half, and only a real replay notices.

    Mutation: drop the ``_replay_rows`` call from ``_series_format_rows``.
    """
    repo, name, text = _formatted_entry(tmp_path)
    series = tmp_path / "series"
    _write_series(series, name, text.replace(b"\n alpha\n", b"\n gamma\n"))
    monkeypatch.setattr(ms, "SERIES_DIR", series)

    # The cheap half is green — it cannot see applicability, and says so.
    assert ms.main(["check-series", "--repo", str(repo)]) == 0
    capsys.readouterr()
    assert ms.main(["check-series", "--repo", str(repo), "--replay"]) == 1
    out = capsys.readouterr().out

    assert "replay-failed" in out and name in out
    assert "error:" in out  # git's own first error line survives into the row
    assert out.strip().endswith(
        "=== musa_sync check-series: FAIL (series-format=1, numbering=0) ==="
    )


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")
def test_check_series_replay_accepts_a_relative_repo_path(
    ms, tmp_path, monkeypatch, capsys
):
    """A relative ``--repo`` must work in the replay modes too.

    The replay clones ``--repo`` from a temporary directory, so a path left
    relative is resolved against that tempdir and every entry comes back
    ``repo-unusable`` ("repository ... does not exist") — while the documented
    invocation is exactly ``check-series --repo third_party/vllm``.

    Mutation: drop the ``Path(args.repo).resolve()`` in ``cmd_check_series``.
    """
    repo, name, text = _formatted_entry(tmp_path)
    series = tmp_path / "series"
    _write_series(series, name, text)
    monkeypatch.setattr(ms, "SERIES_DIR", series)
    monkeypatch.chdir(tmp_path)  # so "upstream" is a path relative to cwd

    assert ms.main(["check-series", "--repo", "upstream"]) == 0
    capsys.readouterr()
    assert ms.main(["check-series", "--repo", "upstream", "--replay"]) == 0, (
        capsys.readouterr().out
    )
    assert "repo-unusable" not in capsys.readouterr().out
    # --round-trip needs a checkout that HOLDS the series (a different state),
    # so the relative path is exercised here by the replay; the mode's own
    # contract is pinned by the round-trip tests below.
    assert (
        ms.main(["check-series", "--repo", "upstream", "--replay", "--round-trip"]) == 2
    )


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")
def test_check_series_replay_and_round_trip_need_a_repo(ms, capsys):
    """F1/F4b: both modes are opt-in and neither guesses a repository.

    Mutation: return 0 instead of 2 for a missing ``--repo``.
    """
    assert ms.main(["check-series", "--replay"]) == 2
    assert "--repo" in capsys.readouterr().out
    assert ms.main(["check-series", "--round-trip"]) == 2
    assert "--repo" in capsys.readouterr().out
    # The two modes need contradictory checkout states, so combining them is a
    # usage error rather than a silently weaker run.
    assert ms.main(["check-series", "--repo", ".", "--replay", "--round-trip"]) == 2


def _ghost_anchor_diff(ghost: str) -> str:
    """A hunk whose context matches nothing, so replay *needs* the index blob."""
    return (
        "diff --git a/value.txt b/value.txt\n"
        f"index {ghost}..{ghost} 100644\n"
        "--- a/value.txt\n+++ b/value.txt\n"
        "@@ -1 +1,2 @@\n-gamma\n+delta\n+epsilon\n"
    )


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")
def test_repo_half_rejects_an_anchor_the_entry_itself_declares_as_a_postimage(
    ms, tmp_path, monkeypatch, capsys
):
    """F2: `produced` used to be built from *all* entries' postimages, so an
    entry could exempt its own anchor (``index X..X``) and pass while git am -3
    died on `sha1 information is lacking or useless`.

    Mutation: build ``produced`` from every entry's postimages up front instead
    of only from the entries that precede the one being checked.
    """
    repo = tmp_path / "upstream"
    _init_repo(repo)
    ghost = "ab" * 5
    series = tmp_path / "series"
    entry = _write_series(
        series, "0001-ghost.patch", _mailbox("ghost", _ghost_anchor_diff(ghost))
    )
    monkeypatch.setattr(ms, "SERIES_DIR", series)

    assert ms.main(["check-series", "--repo", str(repo)]) == 1
    out = capsys.readouterr().out
    assert "missing-index-blob" in out and ghost in out and "0001-ghost.patch" in out
    # The gate now agrees with git: this entry cannot replay at that pin.
    assert (
        ms._replay_rows(repo, [entry], {entry.name: entry.read_bytes()})[0][1]
        == "replay-failed"
    )


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")
def test_repo_half_rejects_an_anchor_only_a_later_entry_produces(
    ms, tmp_path, monkeypatch, capsys
):
    """F2: a *later* entry used to exempt an earlier one's anchor, which cannot
    work — at the moment 0001 replays, 0002 has not run yet.

    Mutation: exempt any postimage the series declares, whatever its position.
    """
    repo = tmp_path / "upstream"
    _init_repo(repo)
    ghost = "cd" * 5
    series = tmp_path / "series"
    _write_series(
        series, "0001-ghost.patch", _mailbox("ghost", _ghost_anchor_diff(ghost))
    )
    base = _blob_id(repo, b"alpha\n")
    _write_series(
        series,
        "0002-producer.patch",
        _mailbox(
            "producer",
            "diff --git a/value.txt b/value.txt\n"
            f"index {base}..{ghost} 100644\n"
            "--- a/value.txt\n+++ b/value.txt\n"
            "@@ -1 +1,2 @@\n alpha\n+beta\n",
        ),
    )
    monkeypatch.setattr(ms, "SERIES_DIR", series)

    rc = ms.main(["check-series", "--repo", str(repo)])
    out = capsys.readouterr().out

    assert rc == 1
    assert "missing-index-blob" in out and ghost in out
    assert "0001-ghost.patch" in out
    # 0002 declares the ghost id as its own postimage: that is not a defect.
    assert "0002-producer.patch" not in out.split("--- 2 clean")[0]


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")
def test_repo_half_rejects_an_anchor_that_is_not_a_blob(
    ms, tmp_path, monkeypatch, capsys
):
    """F3: any `cat-file` line not ending in ` missing` used to satisfy the
    anchor check, so a commit or tree id passed and the entry then failed to
    replay. Only a blob is a usable 3-way ancestor.

    Mutation: accept any resolvable id in ``_missing_index_blobs`` again.
    """
    repo = tmp_path / "upstream"
    commit = _init_repo(repo)
    assert _git(repo, "cat-file", "-t", commit).stdout.strip() == "commit"
    series = tmp_path / "series"
    _write_series(
        series,
        "0001-commit-anchor.patch",
        _mailbox("commit anchor", _ghost_anchor_diff(commit)),
    )
    monkeypatch.setattr(ms, "SERIES_DIR", series)

    assert ms.main(["check-series", "--repo", str(repo)]) == 1
    out = capsys.readouterr().out

    assert "missing-index-blob" in out
    assert commit in out and "commit" in out and "not a blob" in out


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")
def test_check_series_rejects_a_crlf_entry(ms, tmp_path, monkeypatch, capsys):
    """F4a/F5: CRLF passed every check while the build applier rejected the old
    patch and `regen` rewrote the file.

    Mutation: delete the ``b"\\r" in text`` branch of ``_mailbox_form_problem``.
    """
    _, name, text = _formatted_entry(tmp_path)
    series = tmp_path / "series"
    _write_series(series, name, text.replace(b"\n", b"\r\n"))
    monkeypatch.setattr(ms, "SERIES_DIR", series)

    assert ms.main(["check-series"]) == 1
    out = capsys.readouterr().out
    assert "non-canonical-crlf" in out and "build/replay divergence" in out


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")
def test_crlf_entry_replays_with_git_am_but_not_with_the_build_applier(
    ms, tmp_path, monkeypatch
):
    """F5: the two paths disagree, and the gate must side with the build.

    Mutation: same as above — drop the CRLF branch.
    """
    repo, name, text = _formatted_entry(tmp_path)
    series = tmp_path / "series"
    crlf = _write_series(series, name, text.replace(b"\n", b"\r\n"))
    monkeypatch.setattr(ms, "SERIES_DIR", series)

    # git am -3 is fine with it, the build path is not — and the replay now says
    # so itself, because replaying a series the build cannot apply is the whole
    # divergence this gate exists to catch.
    rows = ms._replay_rows(repo, [crlf], {crlf.name: crlf.read_bytes()})
    # One row, and it is the true one: the build path cannot apply it at all. The
    # per-entry postimage check stays quiet here because `git am -3` lands exactly
    # the blob the entry declares (round 5 reads CRLF'd sections too, so the extra
    # row the round-4 parser produced was itself a false positive).
    assert [r[1] for r in rows] == ["build-path-conflict"]
    assert ms.build_apply.apply_patch(repo, crlf, check_only=True) == "conflict"
    assert [r[1] for r in ms._series_format_rows()] == ["non-canonical-crlf"]


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")
def test_check_series_rejects_a_bom_and_a_missing_final_newline(
    ms, tmp_path, monkeypatch, capsys
):
    """F4a: both are `regen` rewrites, and both used to be reported (at best) as
    a downstream symptom — `not-a-mailbox` and a `git apply --stat` corruption.

    Mutation: delete the BOM or the final-newline branch of
    ``_mailbox_form_problem``.
    """
    _, name, text = _formatted_entry(tmp_path)
    for label, payload, status in (
        ("bom", b"\xef\xbb\xbf" + text, "non-canonical-bom"),
        ("eof", text.rstrip(b"\n"), "non-canonical-eof"),
    ):
        series = tmp_path / label / "series"
        _write_series(series, name, payload)
        monkeypatch.setattr(ms, "SERIES_DIR", series)

        assert ms.main(["check-series"]) == 1, label
        out = capsys.readouterr().out
        assert status in out, label


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")
def test_check_series_rejects_a_missing_or_noncanonical_date(
    ms, tmp_path, monkeypatch, capsys
):
    """F4a: without the author date `regen` writes, the entry is not a fixed
    point (a missing Date silently becomes "now" on the next replay).

    Mutation: delete the `Date:` branch of ``_canonical_form_problem``.
    """
    _, name, text = _formatted_entry(tmp_path)
    stripped = b"\n".join(
        line for line in text.split(b"\n") if not line.startswith(b"Date:")
    )
    assert stripped != text
    for label, payload in (
        ("missing", stripped),
        ("edited", text.replace(b"Date: ", b"Date: whenever ", 1)),
    ):
        series = tmp_path / label / "series"
        _write_series(series, name, payload)
        monkeypatch.setattr(ms, "SERIES_DIR", series)

        assert ms.main(["check-series"]) == 1, label
        out = capsys.readouterr().out
        assert "non-canonical-date" in out, label


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")
def test_check_series_rejects_a_subject_slug_that_disagrees_with_the_filename(
    ms, tmp_path, monkeypatch, capsys
):
    """F4a: `regen` names an entry from its subject, so a filename that does not
    match the slug is a rename waiting to happen.

    Mutation: delete the slug comparison in ``_canonical_form_problem``.
    """
    _, name, text = _formatted_entry(tmp_path)
    series = tmp_path / "series"
    _write_series(series, "0001-something-else.patch", text)  # slug says "a"
    monkeypatch.setattr(ms, "SERIES_DIR", series)

    assert ms.main(["check-series"]) == 1
    out = capsys.readouterr().out
    assert "non-canonical-subject" in out
    assert "does not match the filename slug" in out
    assert "0001-a.patch" in out  # the name regen would write


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")
def test_check_series_rejects_a_numbered_subject(ms, tmp_path, monkeypatch, capsys):
    """F4a: `[PATCH 1/1]` is 1-of-1 numbering, which `--no-numbered` rewrites.

    Mutation: delete the numbered-subject branch of ``_canonical_form_problem``.
    """
    _, name, text = _formatted_entry(tmp_path)
    numbered = text.replace(b"Subject: [PATCH] a", b"Subject: [PATCH 1/1] a")
    assert numbered != text
    series = tmp_path / "series"
    _write_series(series, name, numbered)
    monkeypatch.setattr(ms, "SERIES_DIR", series)

    assert ms.main(["check-series"]) == 1
    out = capsys.readouterr().out
    assert "non-canonical-subject" in out and "numbered subject" in out


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")
def test_check_series_rejects_a_duplicated_diff_body(ms, tmp_path, monkeypatch, capsys):
    """F4a: two entries with the same body apply twice and only fall out at the
    next `regen`, which emits one entry per commit.

    Mutation: make ``_duplicate_bodies`` return an empty mapping.
    """
    _, name, text = _formatted_entry(tmp_path)
    series = tmp_path / "series"
    _write_series(series, name, text)  # 0001-a.patch
    # Same diff body, its own subject, and a filename that matches that subject.
    copy = text.replace(b"Subject: [PATCH] a", b"Subject: [PATCH] b")
    _write_series(series, "0002-b.patch", copy)
    monkeypatch.setattr(ms, "SERIES_DIR", series)

    assert ms.main(["check-series"]) == 1
    out = capsys.readouterr().out
    assert "non-canonical-duplicate" in out
    assert "0002-b.patch" in out and "byte-identical to 0001-a.patch" in out


def _maintenance_repo(tmp_path: Path, messages: tuple[str, ...] = ("a",)):
    """``(repo, base, [(name, bytes), ...])``: a checkout that HOLDS the series.

    Every entry is applied to ``repo``, so HEAD is the pin plus one commit per
    entry — the shape ``regen`` and ``check-series --round-trip`` describe.
    ``_formatted_entry`` deliberately leaves its entry *unapplied*, which is the
    shape a replay-only check needs; the two are not interchangeable. ``base``
    is the fixture's own starting commit: tests monkeypatch ``_default_target``
    to return it so the mode resolves its base the way it does in production,
    where ``third_party/PINS`` answers instead.
    """
    repo = tmp_path / "upstream"
    base = _init_repo(repo)
    _git(repo, "config", "user.email", "musa@local")
    _git(repo, "config", "user.name", "musa")
    for i, message in enumerate(messages):
        (repo / "value.txt").write_text(f"{message}\n" * (i + 1))
        _git(repo, "add", "value.txt")
        _git(repo, "commit", "--quiet", "-m", message)
    staged = tmp_path / "generated"
    subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "-c",
            "core.abbrev=10",
            "format-patch",
            "--no-signature",
            "--no-numbered",
            "--zero-commit",
            "-o",
            str(staged),
            base,
        ],
        check=True,
        capture_output=True,
    )
    return (
        repo,
        base,
        [(p.name, p.read_bytes()) for p in sorted(staged.glob("*.patch"))],
    )


def test_check_series_round_trip_reports_what_regen_would_rewrite(
    ms, tmp_path, monkeypatch, capsys
):
    """F4b: an entry can pass every cheap check and still not be a `regen` fixed
    point — a changed author ident is the clean example (git am keeps it, the
    author rewrite drops it).

    Mutation: make ``_round_trip_rows`` return [] after a successful replay.
    """
    repo, base, [(name, text)] = _maintenance_repo(tmp_path)
    monkeypatch.setattr(ms, "_default_target", lambda: base)
    series = tmp_path / "series"
    _write_series(
        series, name, text.replace(b"From: musa <musa@local>", b"From: someone <s@x>")
    )
    monkeypatch.setattr(ms, "SERIES_DIR", series)

    # The cheap half and a plain replay are both happy with it.
    assert ms.main(["check-series", "--repo", str(repo)]) == 0
    capsys.readouterr()
    assert ms.main(["check-series", "--repo", str(repo), "--round-trip"]) == 1
    out = capsys.readouterr().out

    assert "round-trip-dirty" in out and "regen writes" in out


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")
def test_check_series_round_trip_sees_a_self_consistent_doctored_entry(
    ms, tmp_path, monkeypatch, capsys
):
    """Audit finding F-roundtrip: the mode compared the series with ITSELF.

    It replayed into a clone and then format-patched those very `git am`
    commits, so any self-consistent series was a fixed point: an entry whose
    hunk was edited by hand (and whose whole diff still applies) came back
    green from all four modes, while the next real ``regen`` rewrote it — from
    the checkout's history — without a word.

    Mutation: format-patch the replay clone instead of the caller's repo.
    """
    repo, base, [(name, text)] = _maintenance_repo(tmp_path)
    monkeypatch.setattr(ms, "_default_target", lambda: base)
    # The diff still applies (only the added line changes), so a replay is
    # clean; the entry no longer describes the commit that is really there.
    doctored = text.replace(b"+a\n", b"+a-doctored\n")
    assert doctored != text
    series = tmp_path / "series"
    _write_series(series, name, doctored)
    monkeypatch.setattr(ms, "SERIES_DIR", series)

    assert ms.main(["check-series", "--repo", str(repo)]) == 0
    capsys.readouterr()
    assert ms.main(["check-series", "--repo", str(repo), "--round-trip"]) == 1
    assert "round-trip-dirty" in capsys.readouterr().out


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")
def test_check_series_round_trip_counts_entries_against_the_history(
    ms, tmp_path, monkeypatch, capsys
):
    """A series missing its last entry is not a fixed point either: `regen`
    would restore it, and the build would have shipped one patch less.

    Mutation: compare with ``zip`` alone, so the extra generated entry is
    dropped instead of rowed.
    """
    repo, base, entries = _maintenance_repo(tmp_path, ("a", "b"))
    monkeypatch.setattr(ms, "_default_target", lambda: base)
    series = tmp_path / "series"
    for name, text in entries[:-1]:  # drop the last entry
        _write_series(series, name, text)
    monkeypatch.setattr(ms, "SERIES_DIR", series)

    assert ms.main(["check-series", "--repo", str(repo), "--round-trip"]) == 1
    out = capsys.readouterr().out
    assert "round-trip-count" in out and "writes 2 entries" in out


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")
def test_check_series_round_trip_fails_closed_on_a_repo_that_lacks_the_series(
    ms, tmp_path, monkeypatch, capsys
):
    """`regen` diffs a checkout that HOLDS the series. A checkout sitting at the
    pin has nothing to compare against, and guessing an answer there is exactly
    the tautology the mode used to fall into.

    Mutation: return [] when ``_series_base`` finds no base.
    """
    # Two entries, but a checkout with a single commit and no resolvable pin:
    # nothing can tell `regen` what to diff.
    repo, _, _ = _maintenance_repo(tmp_path)
    series = tmp_path / "series"
    _write_series(series, "0001-a.patch", _canonical_entry("a"))
    _write_series(series, "0002-b.patch", _canonical_entry("b"))
    monkeypatch.setattr(ms, "_default_target", lambda: None)
    monkeypatch.setattr(ms, "SERIES_DIR", series)
    monkeypatch.setattr(ms, "SERIES_DIR", tmp_path / "series")

    assert ms.main(["check-series", "--repo", str(repo), "--round-trip"]) == 1
    out = capsys.readouterr().out
    assert "round-trip-unverifiable" in out and "rebase" in out


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")
def test_check_series_round_trip_accepts_a_regen_fixed_point(
    ms, tmp_path, monkeypatch, capsys
):
    """F4b: the mode the shipped series is held to must be green when the entry
    really is what `regen` writes.

    Mutation: make ``_round_trip_rows`` report every entry.
    """
    repo, base, entries = _maintenance_repo(tmp_path, ("a", "b"))
    monkeypatch.setattr(ms, "_default_target", lambda: base)
    series = tmp_path / "series"
    for name, text in entries:
        _write_series(series, name, text)
    monkeypatch.setattr(ms, "SERIES_DIR", series)

    assert ms.main(["check-series", "--repo", str(repo), "--round-trip"]) == 0
    assert (
        capsys.readouterr().out.strip().endswith("=== musa_sync check-series: PASS ===")
    )


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")
def test_replay_refuses_an_exemption_no_entry_earns(ms, tmp_path, monkeypatch, capsys):
    """Audit finding §1: the exemption trusted a *declaration*.

    Entry 0001's ``index`` line can name any id at all as its postimage, and a
    later entry anchoring on that id is exempt from the ``--repo`` check purely
    because the declaration precedes it. Nothing in the cheap half can tell a
    real postimage from an invented one; a replay can, because it holds the odb
    the series produced.

    Mutation: drop the ``_unearned_exemption_rows`` term from ``_replay_rows``.
    """
    repo, name, text = _formatted_entry(tmp_path)
    ghost = "deadbeefdeadbeefdeadbeefdeadbeefdeadbeef"
    # 0001 keeps its real preimage and claims an id no replay can produce.
    first = re.sub(
        rb"index ([0-9a-f]+)\.\.([0-9a-f]+)",
        rb"index \1.." + ghost.encode(),
        text,
        count=1,
    )
    assert first != text and ghost.encode() in first
    series = tmp_path / "series"
    _write_series(series, name, first)
    _write_series(
        series,
        "0002-append-gamma.patch",
        _mailbox(
            "append gamma",
            "diff --git a/value.txt b/value.txt\n"
            f"index {ghost}..2222222222 100644\n"
            "--- a/value.txt\n+++ b/value.txt\n"
            "@@ -1,2 +1,3 @@\n alpha\n beta\n+gamma\n",
        ),
    )
    monkeypatch.setattr(ms, "SERIES_DIR", series)

    # The cheap half defers: 0002's anchor is declared by 0001, which precedes it.
    assert ms.main(["check-series", "--repo", str(repo)]) == 0
    capsys.readouterr()
    assert ms.main(["check-series", "--repo", str(repo), "--replay"]) == 1
    out = capsys.readouterr().out
    assert "exemption-unearned" in out and ghost in out


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")
def test_replay_reports_a_series_the_build_path_cannot_apply(
    ms, tmp_path, monkeypatch, capsys
):
    """Audit finding §5: ``git am -3`` rescues a stale hunk with a 3-way merge,
    ``git apply --recount -p1`` (what ``build_apply.py`` runs) does not.

    A series can therefore replay green and still break the build — the one
    failure this gate exists to catch before a build does. The fixture is the
    real shape of it: an entry generated against a *different* base (a later
    state of the file), self-consistent with its own ``index`` blobs, checked
    against a checkout that never had that base.

    Mutation: drop the ``_build_path_rows`` term from ``_replay_rows``.
    """
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    subprocess.run(["git", "init", "--quiet", str(scratch)], check=True)
    _git(scratch, "config", "user.email", "musa@local")
    _git(scratch, "config", "user.name", "musa")
    (scratch / "value.txt").write_text("one\ntwo\nthree\nfour\nfive\n")
    _git(scratch, "add", "value.txt")
    _git(scratch, "commit", "--quiet", "-m", "c0")
    pin_sha = _git(scratch, "rev-parse", "HEAD").stdout.strip()
    (scratch / "value.txt").write_text("one\ntwo\nthree\nfour\nFIVE\n")
    _git(scratch, "add", "value.txt")
    _git(scratch, "commit", "--quiet", "-m", "c1")
    later = _git(scratch, "rev-parse", "HEAD").stdout.strip()
    (scratch / "value.txt").write_text("one\ntwo\nThree\nfour\nFIVE\n")
    _git(scratch, "add", "value.txt")
    _git(scratch, "commit", "--quiet", "-m", "c2")

    staged = tmp_path / "generated"
    staged.mkdir()
    subprocess.run(
        [
            "git",
            "-C",
            str(scratch),
            "format-patch",
            "--no-signature",
            "--no-numbered",
            "--zero-commit",
            "-o",
            str(staged),
            f"{later}..HEAD",
        ],
        check=True,
        capture_output=True,
    )
    entry = sorted(staged.glob("*.patch"))[0]
    pin = tmp_path / "pin"
    subprocess.run(
        ["git", "clone", "--quiet", "--local", str(scratch), str(pin)],
        check=True,
        capture_output=True,
    )
    _git(pin, "reset", "--hard", "--quiet", pin_sha)

    series = tmp_path / "series"
    _write_series(series, entry.name, entry.read_bytes())
    monkeypatch.setattr(ms, "SERIES_DIR", series)

    # The cheap half is green: this is a real format-patch entry.
    assert [r[1] for r in ms._series_format_rows()] == ["clean"]
    assert ms.main(["check-series", "--repo", str(pin), "--replay"]) == 1
    assert "build-path-conflict" in capsys.readouterr().out


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")
def test_round_trip_rows_pin_the_filename_fixed_point(ms, tmp_path, monkeypatch):
    """The *filename* half of the fixed point, which no end-to-end test can
    reach: when `regen` would rename an entry, the cheap half has already
    rowed it, so only a direct call to this helper pins the branch.

    Mutation: ``if entry.name == regen.name and want == got`` -> ``if True and
    want == got`` (verified: the whole suite still passed without this test).
    """
    repo, base, [(name, text)] = _maintenance_repo(tmp_path, ("a",))
    monkeypatch.setattr(ms, "_default_target", lambda: base)
    renamed = tmp_path / "series" / "0001-not-the-slug.patch"
    renamed.parent.mkdir()
    renamed.write_bytes(text)  # same bytes, different name

    rows = ms._round_trip_rows(repo, [renamed])

    assert rows and rows[0][1] == "round-trip-dirty"
    assert "names this entry" in rows[0][2] and name in rows[0][2]


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")
def test_replay_survives_a_non_utf8_subject(ms, tmp_path, monkeypatch, capsys):
    """Audit finding §4: one non-UTF-8 byte in a Subject ended `--replay` in a
    raw ``UnicodeDecodeError`` traceback — exit 1, no verdict line — because
    ``subprocess`` decodes git's output as UTF-8 and git echoes the subject back
    in its failure message.

    Mutation: drop ``errors="replace"`` from ``_run_git``.
    """
    repo, name, text = _formatted_entry(tmp_path)
    broken = text.replace(b"Subject: [PATCH] a", b"Subject: [PATCH] caf\xe9").replace(
        b"-alpha", b"-ghost-line"
    )
    assert broken != text
    _write_series(tmp_path / "series", name, broken)
    monkeypatch.setattr(ms, "SERIES_DIR", tmp_path / "series")

    rc = ms.main(["check-series", "--repo", str(repo), "--replay"])
    out = capsys.readouterr()
    assert rc == 1
    assert "Traceback" not in out.out + out.err
    assert "=== musa_sync check-series: FAIL" in out.out


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")
def test_series_gate_accepts_hunkless_entries(ms, tmp_path):
    """Audit finding §2b: a rename and a mode-only change carry NO ``index``
    line — that is correct `git format-patch` output, and both the replay path
    (``git am -3``) and the build path (``git apply --recount -p1``) apply them.

    The row's justification ("git am -3 cannot build its 3-way ancestor") is
    only true of an entry with a hunk, so only a hunk may require the index.

    Mutation: require an index line unconditionally again.
    """
    repo = tmp_path / "upstream"
    base = _init_repo(repo)
    _git(repo, "config", "user.email", "musa@local")
    _git(repo, "config", "user.name", "musa")
    (repo / "other.txt").write_text("one\ntwo\n")
    _git(repo, "add", "other.txt")
    _git(repo, "commit", "--quiet", "-m", "add other")
    _git(repo, "mv", "other.txt", "renamed.txt")
    _git(repo, "commit", "--quiet", "-m", "MUSA: rename other.txt")
    _git(repo, "update-index", "--chmod=+x", "renamed.txt")
    _git(repo, "commit", "--quiet", "-m", "MUSA: make it executable")
    staged = tmp_path / "generated"
    subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "format-patch",
            "--no-signature",
            "--no-numbered",
            "--zero-commit",
            "-o",
            str(staged),
            base,
        ],
        check=True,
        capture_output=True,
    )
    entries = sorted(staged.glob("*.patch"))
    assert len(entries) == 3
    hunkless = [p for p in entries if b"@@ " not in p.read_bytes()]
    assert len(hunkless) == 2, [p.name for p in entries]  # the rename and the chmod
    for patch in entries:
        text = patch.read_bytes()
        if patch in hunkless:
            assert not ms._INDEX_LINE.search(text), patch.name
        assert ms._canonical_form_problem(text, patch.name, {}) is None, patch.name
        assert ms._series_entry_problem(text, []) is None, patch.name


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")
def test_series_gate_accepts_a_cr_in_one_structural_line(ms, tmp_path, monkeypatch):
    """The narrowed CRLF rule: measured, per line, on this checkout.

    A CR on a single structural line (`From:`, `Subject:`, `diff --git`,
    `index`) is accepted by *both* paths (`git apply --recount -p1` and
    `git am -3` both rc 0), so it is not the divergence the row describes and
    must not fail the gate; only the whole-patch CRLF form is, and `regen`'s
    fixed point is `--round-trip`'s business either way.

    Mutation: widen the predicate to any CR (`all` -> `any`).
    """
    _, name, text = _formatted_entry(tmp_path)
    assert text.endswith(b"\n") and b"\r\n" not in text
    doctored = text.replace(b"Subject: [PATCH] ", b"Subject: [PATCH] ", 1)
    index_line = doctored.index(b"index ")
    end = doctored.index(b"\n", index_line)
    doctored = doctored[:end] + b"\r" + doctored[end:]
    _write_series(tmp_path / "series", name, doctored)
    monkeypatch.setattr(ms, "SERIES_DIR", tmp_path / "series")

    assert [r[1] for r in ms._series_format_rows()] == ["clean"]


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")
def test_series_gate_accepts_a_crlf_file_added_by_the_entry(
    ms, tmp_path, monkeypatch, capsys
):
    """Third audit round F1: the CRLF row fired on a legitimate entry.

    `git format-patch` writes a real CR into the *added* lines of a CRLF file,
    and that entry is a byte-for-byte `regen` fixed point which both paths
    apply (`git apply --recount -p1` and `git am -3` both rc 0). Only a CR that
    terminates a *structural* line — mailbox header, `diff --git`, `index`,
    `@@`, mode/rename line — is the hazard the row describes.

    Mutation: flag any ``b"\r"`` in the entry again.
    """
    repo = tmp_path / "upstream"
    base = _init_repo(repo)
    _git(repo, "config", "user.email", "musa@local")
    _git(repo, "config", "user.name", "musa")
    (repo / "crlf.txt").write_bytes(b"alpha\r\nbeta\r\n")
    _git(repo, "add", "crlf.txt")
    _git(repo, "commit", "--quiet", "-m", "MUSA: add a CRLF file")
    staged = tmp_path / "generated"
    subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "format-patch",
            "--no-signature",
            "--no-numbered",
            "--zero-commit",
            "-o",
            str(staged),
            base,
        ],
        check=True,
        capture_output=True,
    )
    entry = sorted(staged.glob("*.patch"))[0]
    _write_series(tmp_path / "series", entry.name, entry.read_bytes())
    monkeypatch.setattr(ms, "SERIES_DIR", tmp_path / "series")

    assert b"+alpha\r\n" in entry.read_bytes()  # the CR really is content
    assert [r[1] for r in ms._series_format_rows()] == ["clean"]
    assert ms.main(["check-series"]) == 0


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")
def test_series_gate_ignores_an_anchor_quoted_in_the_commit_message(
    ms, tmp_path, monkeypatch
):
    """Third audit round F2: prose is not an `index` line.

    A commit message that quotes an upstream anchor (`index deadbeef..cafebabe`)
    is text the author wrote on purpose; reading it as an anchor made `--repo`
    fail a perfectly good entry. Anchors come from the diff, not the message.

    Mutation: scan the whole entry again in ``_declared_blobs`` /
    ``_HUNK_RE`` / ``_INDEX_LINE``.
    """
    repo = tmp_path / "upstream"
    base = _init_repo(repo)
    _git(repo, "config", "user.email", "musa@local")
    _git(repo, "config", "user.name", "musa")
    (repo / "value.txt").write_text("alpha\nfirst\n")
    _git(repo, "add", "value.txt")
    _git(
        repo,
        "commit",
        "--quiet",
        "-m",
        "MUSA: quote the upstream anchor",
        "-m",
        "Upstream commit deadbeef says:\n\n"
        "index deadbeefdeadbeefdeadbeefdeadbeefdeadbeef.."
        "cafebabecafebabecafebabecafebabecafebabe 100644\n"
        "(that line is prose, quoted from the commit message)",
    )
    staged = tmp_path / "generated"
    subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "format-patch",
            "--no-signature",
            "--no-numbered",
            "--zero-commit",
            "-o",
            str(staged),
            base,
        ],
        check=True,
        capture_output=True,
    )
    entry = sorted(staged.glob("*.patch"))[0]
    text = entry.read_bytes()
    assert b"deadbeefdeadbeef" in text  # the quoted anchor is in the message
    _write_series(tmp_path / "series", entry.name, text)
    monkeypatch.setattr(ms, "SERIES_DIR", tmp_path / "series")
    queried: list[str] = []

    def fake_types(repo_path, blobs):
        queried.extend(blobs)
        return {blob: "blob" for blob in blobs}

    monkeypatch.setattr(ms, "_repo_object_types", fake_types)

    assert [r[1] for r in ms._series_format_rows(repo)] == ["clean"]
    assert "deadbeefdeadbeefdeadbeefdeadbeefdeadbeef" not in queried
    assert queried, "the diff's own anchors are still resolved"


def test_repo_half_fails_closed_on_an_unusable_repo_even_without_anchors(
    ms, tmp_path, monkeypatch, capsys
):
    """Third audit round F3: `--repo` must be validated even when it is never
    consulted.

    A series of creations and renames declares no non-zero preimage, so the
    `--repo` half used to return a clean sheet for `/dev/null`, a typo'd path
    or an empty repository — a green check on a checkout that does not exist,
    which the guide explicitly promises cannot happen.

    Mutation: return before validating the repo again.
    """
    _write_series(
        tmp_path / "series",
        "0001-create.patch",
        _mailbox(
            "create",
            "diff --git a/new.txt b/new.txt\n"
            "new file mode 100644\n"
            "index 0000000..2222222222\n"
            "--- /dev/null\n+++ b/new.txt\n"
            "@@ -0,0 +1,1 @@\n+new\n",
        ),
    )
    monkeypatch.setattr(ms, "SERIES_DIR", tmp_path / "series")
    empty = tmp_path / "empty-repo"
    empty.mkdir()
    subprocess.run(["git", "init", "--quiet", str(empty)], check=True)

    for bad in ("/dev/null", str(tmp_path / "does-not-exist"), str(empty)):
        capsys.readouterr()
        assert ms.main(["check-series", "--repo", bad]) == 1, bad
        out = capsys.readouterr().out
        assert "repo-unusable" in out and "PASS" not in out


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")
def test_replay_names_a_checkout_that_already_holds_the_series(
    ms, tmp_path, monkeypatch, capsys
):
    """Third audit round F4: a wrong *state* must not read as a broken entry.

    `git am -3` exits 0 and creates no commit when the entry is already present
    ("No changes -- Patch already applied."), so a replay into a checkout that
    holds the series silently applies nothing and then blames whichever entry
    first conflicts for a state reason — an entry that is green at the pin. The
    row must name the entry that applied nothing.

    Mutation: drop the HEAD-before/after comparison.
    """
    scratch = tmp_path / "scratch"
    base = _init_repo(scratch)
    _git(scratch, "config", "user.email", "musa@local")
    _git(scratch, "config", "user.name", "musa")
    (scratch / "value.txt").write_text("alpha\nfirst\n")
    _git(scratch, "add", "value.txt")
    _git(scratch, "commit", "--quiet", "-m", "MUSA: add first")
    staged = tmp_path / "generated"
    subprocess.run(
        [
            "git",
            "-C",
            str(scratch),
            "format-patch",
            "--no-signature",
            "--no-numbered",
            "--zero-commit",
            "-o",
            str(staged),
            base,
        ],
        check=True,
        capture_output=True,
    )
    entry = sorted(staged.glob("*.patch"))[0]
    _write_series(tmp_path / "series", entry.name, entry.read_bytes())
    monkeypatch.setattr(ms, "SERIES_DIR", tmp_path / "series")
    # A checkout that already holds the change (the maintenance state).
    hold = tmp_path / "hold"
    subprocess.run(
        ["git", "clone", "--quiet", "--local", str(scratch), str(hold)],
        check=True,
        capture_output=True,
    )

    rc = ms.main(["check-series", "--repo", str(hold), "--replay"])
    out = capsys.readouterr().out

    assert rc == 1
    assert "replay-noop" in out and entry.name in out
    assert "maintenance state" in out


def test_replay_rejects_a_declared_postimage_the_series_does_not_produce(
    ms, tmp_path, monkeypatch, capsys
):
    """Third audit round F5: existence in the odb is not production.

    Every clone already holds the base's own blobs, so an `index` line naming
    the *pin's* version of a file satisfied the old check even though no entry
    produces it. Reachability from the commits the replay created is the test
    that means something; measured on the shipped series, all 232 declared
    postimages are reachable, so it costs nothing there.

    Mutation: go back to asking only whether the object exists.
    """
    repo = tmp_path / "upstream"
    base = _init_repo(repo)
    _git(repo, "config", "user.email", "musa@local")
    _git(repo, "config", "user.name", "musa")
    (repo / "value.txt").write_text("beta\n")  # the pin's blob for value.txt
    _git(repo, "add", "value.txt")
    _git(repo, "commit", "--quiet", "-m", "base moves on")
    pinned_blob = _git(repo, "rev-parse", "HEAD:value.txt").stdout.strip()
    _git(repo, "reset", "--hard", "--quiet", base)

    _write_series(
        tmp_path / "series",
        "0001-change.patch",
        _mailbox(
            "change",
            "diff --git a/value.txt b/value.txt\n"
            f"index 1111111111..{pinned_blob[:10]} 100644\n"
            "--- a/value.txt\n+++ b/value.txt\n"
            "@@ -1 +1,2 @@\n alpha\n+first\n",
        ),
    )
    monkeypatch.setattr(ms, "SERIES_DIR", tmp_path / "series")

    rc = ms.main(["check-series", "--repo", str(repo), "--replay"])
    out = capsys.readouterr().out

    assert rc == 1
    assert "exemption-unearned" in out
    assert "the commit it created does not hold that blob there" in out


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")
def test_round_trip_at_the_pin_says_unverifiable_not_a_cascade(
    ms, tmp_path, monkeypatch, capsys
):
    """Third audit round F6: the pin is a *state* this mode cannot check.

    `regen` writes nothing from a checkout that has no commits above the base,
    and the per-entry comparison then emits one row per entry ("`regen` produces
    no entry with this name") plus a count row — 346 rows for the shipped
    series, all of them describing the caller's mistake as 172 broken entries.
    It is one fact, so it gets one row.

    Mutation: let the empty-`regen` case fall through to the comparison.
    """
    repo, base, entries = _maintenance_repo(tmp_path, ("a",))
    _git(repo, "reset", "--hard", "--quiet", base)  # back at the pin, series absent
    monkeypatch.setattr(ms, "_default_target", lambda: base)
    _write_series(tmp_path / "series", entries[0][0], entries[0][1])
    monkeypatch.setattr(ms, "SERIES_DIR", tmp_path / "series")

    rc = ms.main(["check-series", "--repo", str(repo), "--round-trip"])
    out = capsys.readouterr().out

    assert rc == 1
    assert out.count("round-trip-unverifiable") == 1
    assert "round-trip-count" not in out and "produces no entry" not in out
    # The series-level row is not an entry: it must not be counted as one, and
    # must not be handed to the numbering gate (which would report the series
    # *directory* as an entry with a missing NNNN- prefix — a second, false
    # problem). Mutation: drop the ``entries`` filter from ``_print_series_section``
    # or ``_series_numbering_rows``.
    assert "unnumbered" not in out
    assert "--- 1 clean / 1 total / 1 need attention ---" in out
    assert "--- numbering: 1 entries are unique and contiguous 0001..0001 ---" in out


def test_series_gate_gives_a_zero_byte_entry_its_own_row(ms, tmp_path, monkeypatch):
    """Third audit round F7: `git format-patch` writes *nothing* for an empty
    commit, so a 0-byte entry is `regen`'s own output — and the row's old
    wording ("`regen` ends every entry with one") was false for it.

    Mutation: fall back to the `non-canonical-eof` row.
    """
    _write_series(tmp_path / "series", "0001-empty.patch", b"")
    monkeypatch.setattr(ms, "SERIES_DIR", tmp_path / "series")

    rows = ms._series_format_rows()

    assert [r[1] for r in rows] == ["empty-entry"]
    assert "0 bytes" in rows[0][2]


def test_different_failure_kinds_on_one_entry_are_both_reported(ms):
    """The merge rule deduplicates findings, not names: one entry can be wrong
    in two independent ways (here `clean` → two rows of different kinds).

    Mutation: key the dedup by name only, so the second row is dropped.
    """
    rows = [("0001-a.patch", "clean", "")]
    extra = [
        ("0001-a.patch", "exemption-unearned", "no commit produces it"),
        ("0001-a.patch", "build-path-conflict", "`git apply` refuses it"),
    ]

    merged = ms._merge_replay_rows(rows, extra)

    assert [r[1] for r in merged] == ["exemption-unearned", "build-path-conflict"]


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")
def test_series_gate_accepts_subjects_git_itself_slugifies(ms, tmp_path):
    r"""The gate's slug rule must agree with the real `git format-patch` on the
    subjects that used to be rejected: a trailing '.', runs of '.', an RFC-2047
    encoded non-ASCII subject, and a subject longer than the 52-character cap.

    Mutation: strip the ``re.sub(r"\.{2,}", ...)``/``rstrip("-.")`` from
    ``_git_slug``, or drop the ``_decode_header_word`` call.
    """
    subjects = (
        "MUSA: fix the crash.",
        "MUSA: dots...runs..here",
        "MUSA: handle the caf\u00e9 path",
        "MUSA: " + "long " * 20 + "subject",
    )
    repo = tmp_path / "upstream"
    base = _init_repo(repo)
    _git(repo, "config", "user.email", "musa@local")
    _git(repo, "config", "user.name", "musa")
    for i, subject in enumerate(subjects):
        (repo / "value.txt").write_text(f"{i}\n")
        _git(repo, "add", "value.txt")
        _git(repo, "commit", "--quiet", "-m", subject)
    staged = tmp_path / "generated"
    subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "format-patch",
            "--no-signature",
            "--no-numbered",
            "--zero-commit",
            "-o",
            str(staged),
            base,
        ],
        check=True,
        capture_output=True,
    )
    entries = sorted(staged.glob("*.patch"))
    assert len(entries) == len(subjects)

    for patch in entries:
        problem = ms._canonical_form_problem(patch.read_bytes(), patch.name, {})
        assert problem is None, f"{patch.name}: {problem}"


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")
def test_check_series_flags_a_0000_prefix_and_the_observed_range(
    ms, tmp_path, monkeypatch, capsys
):
    """F6: `0000-x.patch` passed and the numbering line then claimed
    `contiguous 0001..0001`.

    Mutation: delete the ``numbered[0] == "0000"`` row, or print
    ``0001..{len(rows)}`` again in ``_numbering_line``.
    """
    _write_series(tmp_path / "series", "0000-x.patch", _canonical_entry("x"))
    monkeypatch.setattr(ms, "SERIES_DIR", tmp_path / "series")

    assert ms.main(["check-series"]) == 1
    out = capsys.readouterr().out

    assert "bad-range" in out and "series/0000" in out
    assert "contiguous 0001..0001" not in out
    assert "--- numbering: 1 problem(s) ---" in out


def test_numbering_line_reports_the_range_it_observed(ms):
    """F6: the range is the observed min..max, never `0001..<count>`.

    Mutation: print ``f"0001..{len(rows):04d}"`` again.
    """
    rows = [("0007-g.patch", "clean", ""), ("0008-h.patch", "clean", "")]
    assert ms._numbering_line(rows, []) == (
        "--- numbering: 2 entries are unique and contiguous 0007..0008 ---"
    )


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")
def test_check_series_rejects_an_empty_slug(ms, tmp_path, monkeypatch, capsys):
    """F7: `0001-.patch` passed, and `regen` renamed it.

    Mutation: delete the ``_EMPTY_SLUG`` row from ``_entry_name_problem``.
    """
    _write_series(tmp_path / "series", "0001-.patch", _canonical_entry("a"))
    monkeypatch.setattr(ms, "SERIES_DIR", tmp_path / "series")

    assert ms.main(["check-series"]) == 1
    out = capsys.readouterr().out
    assert "bad-name" in out and "empty slug" in out


def test_check_series_rejects_a_non_regular_entry(ms, tmp_path, monkeypatch, capsys):
    """F8: a symlink entry passed, and `regen` would write *through* it, outside
    series/. A directory or fifo entry used to kill or hang the CLI.

    Mutation: delete the ``stat.S_ISREG`` branch of ``_read_entry``.
    """
    target = tmp_path / "outside.patch"
    target.write_bytes(_canonical_entry("a"))
    series = tmp_path / "series"
    series.mkdir()
    os.symlink(target, series / "0001-symlink.patch")
    (series / "0002-directory.patch").mkdir()
    os.mkfifo(series / "0003-fifo.patch")
    monkeypatch.setattr(ms, "SERIES_DIR", series)

    rows = {name: status for name, status, _ in ms._series_format_rows()}

    assert rows == {
        "0001-symlink.patch": "not-regular-file",
        "0002-directory.patch": "not-regular-file",
        "0003-fifo.patch": "not-regular-file",
    }
    assert target.read_bytes() == _canonical_entry("a")  # never written through
    assert ms.main(["check-series"]) == 1
    assert "not a regular file" in capsys.readouterr().out


_IS_ROOT = hasattr(os, "geteuid") and os.geteuid() == 0


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")
@pytest.mark.parametrize(
    "kind,status",
    [
        pytest.param(
            "chmod-000",
            "unreadable",
            marks=pytest.mark.skipif(
                _IS_ROOT,
                reason="root reads mode-000 files, so the entry is never unreadable",
            ),
        ),
        ("dangling-symlink", "not-regular-file"),
        ("directory", "not-regular-file"),
        ("fifo", "not-regular-file"),
    ],
)
def test_cli_never_tracebacks_on_a_broken_entry_file(tmp_path, kind, status):
    """F8/F9: chmod-000 / dangling symlink / directory entries used to kill the
    CLI at import time (`manifest.py: _patch_target`), rc 1 with a traceback and
    no verdict line, and a fifo entry used to *hang* it there forever
    (`read_text` blocks until a writer appears).

    Mutation: let ``manifest._patch_target`` raise OSError again, or drop its
    ``stat.S_ISREG`` guard (the fifo case then hangs instead of failing).
    """
    tree = _cli_tree(tmp_path, {"0001-a.patch": _canonical_entry("a")})
    entry = tree / "vllm_musa" / "patches" / "series" / "0001-a.patch"
    if kind == "chmod-000":
        entry.chmod(0o000)
    elif kind == "dangling-symlink":
        entry.unlink()
        os.symlink("/nonexistent", entry)
    elif kind == "directory":
        entry.unlink()
        entry.mkdir()
    else:
        entry.unlink()
        os.mkfifo(entry)

    try:
        result = _run_cli(tree, "check-series")
    finally:
        if kind == "chmod-000":
            entry.chmod(0o644)  # let pytest's tmp_path cleanup succeed

    assert "Traceback" not in result.stdout + result.stderr
    assert result.returncode == 1
    assert status in result.stdout
    assert result.stdout.strip().endswith(
        "=== musa_sync check-series: FAIL (series-format=1, numbering=0) ==="
    )


def test_read_entry_rows_an_unreadable_file(ms, tmp_path, monkeypatch):
    """The chmod-000 path as a row, without needing a non-root user.

    ``chmod 000`` cannot make a file unreadable to root, so that case skips
    there; this keeps the ``read_bytes`` OSError row covered either way.

    Mutation: drop the ``except OSError`` around ``read_bytes``.
    """
    entry = tmp_path / "0001-a.patch"
    entry.write_bytes(_canonical_entry("a"))
    texts: dict[str, bytes] = {}

    def denied(self: Path) -> bytes:
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(Path, "read_bytes", denied)
    assert ms._read_entry(entry, texts) == (
        "unreadable",
        "[Errno 13] Permission denied",
    )
    assert texts == {}


def test_patch_target_returns_empty_when_the_read_fails(ms, tmp_path, monkeypatch):
    """``ENTRIES`` is built at import time, so a read that raises must not escape.

    Covers the chmod-000 entry where it cannot exist on disk: root reads
    mode-000 files, so the CLI-level case skips there.

    Mutation: drop the ``except OSError`` around ``read_text`` in
    ``manifest._patch_target``.
    """
    entry = tmp_path / "0001-a.patch"
    entry.write_bytes(_canonical_entry("a"))

    def denied(self: Path, **kwargs: object) -> str:
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(Path, "read_text", denied)
    assert ms.manifest._patch_target(entry) == ""


def test_read_entry_rows_an_unstatable_file(ms, tmp_path, monkeypatch):
    """An entry that cannot be lstat'ed is a row too, never a traceback.

    Mutation: drop the ``except OSError`` around ``lstat``.
    """
    entry = tmp_path / "0001-a.patch"
    entry.write_bytes(_canonical_entry("a"))

    def denied(self: Path) -> os.stat_result:
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(Path, "lstat", denied)
    assert ms._read_entry(entry, {}) == (
        "unreadable",
        "Permission denied: cannot stat the entry",
    )


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")
def test_check_series_fails_closed_on_a_repo_it_cannot_read(ms, tmp_path, capsys):
    """F10: an unusable ``--repo`` is a reported failure, never a green run.

    Mutation: let ``_repo_object_types`` return {} instead of raising
    ``RepoUnusable`` when git fails.
    """
    plain = tmp_path / "not-a-repo"
    plain.mkdir()
    _write_series(tmp_path / "series", "0001-a.patch", _canonical_entry("a"))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ms, "SERIES_DIR", tmp_path / "series")
        assert ms.main(["check-series", "--repo", str(plain)]) == 1
    out = capsys.readouterr().out

    assert "repo-unusable" in out and str(plain) in out
    assert out.strip().endswith(
        "=== musa_sync check-series: FAIL (series-format=1, numbering=0) ==="
    )


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")
def test_check_series_replay_fails_closed_on_a_repo_it_cannot_clone(
    ms, tmp_path, monkeypatch, capsys
):
    """F10: the replay path must fail closed too — a repo it cannot clone is a
    ``repo-unusable`` row, not a traceback or a silent pass.

    Mutation: return [] instead of raising ``RepoUnusable`` when the clone
    fails.
    """
    plain = tmp_path / "not-a-repo"
    plain.mkdir()
    entry = _write_series(tmp_path / "series", "0001-a.patch", _canonical_entry("a"))
    monkeypatch.setattr(ms, "SERIES_DIR", tmp_path / "series")

    assert ms.main(["check-series", "--repo", str(plain), "--replay"]) == 1
    assert "repo-unusable" in capsys.readouterr().out
    # ... and the clone failure itself is a RepoUnusable, not a traceback.
    with pytest.raises(ms.RepoUnusable, match="cannot clone"):
        ms._replay_rows(plain, [entry], {entry.name: entry.read_bytes()})


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")
def test_series_gate_pins_the_git_apply_stat_corruption_check(
    ms, tmp_path, monkeypatch, capsys
):
    """F11: `git apply --stat` is what catches a diff whose hunk counts no
    longer match its body — a corruption the mailbox parser cannot see.

    Mutation: skip the ``git apply --stat`` call entirely (``problem`` stays
    None and the entry is reported clean).
    """
    _, name, text = _formatted_entry(tmp_path)
    broken = text.replace(b"@@ -1 +1,2 @@", b"@@ -1 +1,9 @@")
    assert broken != text
    _write_series(tmp_path / "series", name, broken)
    monkeypatch.setattr(ms, "SERIES_DIR", tmp_path / "series")

    assert ms.main(["check-series"]) == 1
    out = capsys.readouterr().out
    assert "corrupt" in out


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")
def test_check_series_reports_a_missing_final_newline_as_its_own_row(
    ms, tmp_path, monkeypatch, capsys
):
    """F11: the missing-final-newline corruption used to be caught only by
    ``git apply --stat`` and reported as a raw `corrupt`; it is a canonical-form
    defect and now says so.

    Mutation: delete the final-newline branch of ``_mailbox_form_problem``.
    """
    _, name, text = _formatted_entry(tmp_path)
    _write_series(tmp_path / "series", name, text.rstrip(b"\n"))
    monkeypatch.setattr(ms, "SERIES_DIR", tmp_path / "series")

    assert ms.main(["check-series"]) == 1
    assert "non-canonical-eof" in capsys.readouterr().out


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")
def test_entry_name_with_a_newline_cannot_forge_report_lines(tmp_path):
    """F12: a newline in an entry filename used to splice forged lines — a fake
    PASS verdict — into the report.

    Mutation: print the raw name instead of ``_safe_name(name)``.
    """
    forged = "=== musa_sync check-series: PASS (forged) ==="
    name = f"0001-a\n{forged}\n.patch"
    tree = _cli_tree(tmp_path, {name: _canonical_entry("a", marker="!")[:-1]})

    result = _run_cli(tree, "check-series")
    lines = result.stdout.splitlines()

    assert forged not in lines
    assert "entry-name-hostile" in result.stdout
    assert "0001-a\\x0a" in result.stdout  # the escape, not the raw byte
    assert lines[-1].startswith("=== musa_sync check-series: FAIL")


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")
def test_git_slug_reproduces_git_format_patch_filenames(ms, tmp_path):
    """The slug check is only useful if it is *exactly* git's rule: it is what
    keeps the gate from going red on entries `regen` would leave alone.

    Mutation: drop the 52-character truncation, or stop collapsing runs.
    """
    subjects = [
        "MUSA: vllm.compilation.backends",
        "MUSA: a_b.c-d e",
        "  leading   spaces  ",
        "trailing dash -",
        "MUSA(csrc-file): csrc/mamba/mamba_ssm/selective_scan_fwd.cu",
        "aaaaaaaaaa bbbbbbbbbb cccccccccc dddddddddd eeeeeeeeee ffffff",
        "a" * 51 + " b",
        "a" * 51 + "_b",
        "ab!@#cd",
        "unicode: h\u00e9llo w\u00f6rld",
    ]
    repo = tmp_path / "repo"
    base = _init_repo(repo)
    for subject in subjects:
        _git(repo, "commit", "--quiet", "--allow-empty", "-m", subject)
    staged = tmp_path / "generated"
    subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "format-patch",
            "--no-signature",
            "--no-numbered",
            "--zero-commit",
            "-o",
            str(staged),
            base,
        ],
        check=True,
        capture_output=True,
    )

    names = sorted(p.name for p in staged.glob("*.patch"))
    assert len(names) == len(subjects)
    for subject, name in zip(subjects, names):
        assert ms._git_slug(subject) == name.split("-", 1)[1][: -len(".patch")], subject


def test_developer_guide_documents_the_gate_truthfully():
    guide = (ROOT / "docs" / "mdm-developer-guide.md").read_text()

    for flag in ("--repo", "--replay", "--round-trip"):
        assert flag in guide, flag
    assert "../.github/workflows/patch-series.yml" in guide
    assert "`offline-series`" in guide
    assert "runs on every PR" not in guide
    assert "series/upstream/" not in guide
    assert "NNNN-" not in guide


# --- round 4: a bare diff, a false FAIL, order-blindness, other states, tree ids


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")
def test_bare_diff_with_a_hunk_needs_an_index_line(ms, tmp_path, monkeypatch):
    """Round 4: a bare diff hid its hunks from the gate entirely.

    `_diff_body` sliced at the first `diff --git` and returned `b""` when there
    was none, so "an entry with a hunk needs an `index` line" never ran and a bare
    diff with a real hunk but no `index` line passed all four modes — the shape
    this gate exists to catch (see `pr250-round5-base-repro.log`: the base's own
    series is bare diffs).

    Mutation: return `b""` again when there is no `diff --git`.
    """
    series = tmp_path / "series"
    body = "--- a/value.txt\n+++ b/value.txt\n@@ -1 +1,2 @@\n alpha\n+beta\n"
    _write_series(series, "0001-bare-hunk.patch", _mailbox("bare-hunk", body))
    monkeypatch.setattr(ms, "SERIES_DIR", series)

    assert [r[1] for r in ms._series_format_rows()] == ["no-index-line"]

    # ... and the same bare diff *with* an index line is not rejected: the
    # fallback must not turn every bare diff into a finding.
    with_index = body.replace(
        "--- a/value.txt", "index 1111111111..2222222222 100644\n--- a/value.txt"
    )
    _write_series(series, "0001-bare-hunk.patch", _mailbox("bare-hunk", with_index))
    assert [r[1] for r in ms._series_format_rows() if r[1] != "clean"] == []
    assert ms._declared_blobs(_mailbox("bare-hunk", with_index)) == [
        ("1111111111", "2222222222")
    ]
    assert ms._declared_postimages(_mailbox("bare-hunk", with_index)) == [
        ("value.txt", "2222222222")
    ]


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")
def test_replay_accepts_a_new_file_whose_content_already_exists(
    ms, tmp_path, monkeypatch, capsys
):
    """Round 4: the postimage check was a false FAIL on a new *empty* file.

    `git rev-list --objects pre_head..HEAD` omits blobs that are also reachable
    from the base, and the pin tracks 252 empty files: an entry that creates one
    declares the empty blob, the replay produces it, and the check still said the
    replay "produced no such blob". It now asks the commit the entry created for
    the blob *at the declared path*.

    Mutation: go back to the `rev-list --objects pre_head..HEAD` membership test.
    """
    repo = tmp_path / "upstream"
    _init_repo(repo)
    _git(repo, "config", "user.email", "musa@local")
    _git(repo, "config", "user.name", "musa")
    (repo / "empty_base.txt").write_bytes(b"")  # the base already holds the empty blob
    _git(repo, "add", "empty_base.txt")
    _git(repo, "commit", "--quiet", "-m", "the base holds an empty file")
    base = _git(repo, "rev-parse", "HEAD").stdout.strip()
    monkeypatch.setattr(ms, "_default_target", lambda: base)

    (repo / "probe_empty.py").write_bytes(b"")
    _git(repo, "add", "probe_empty.py")
    _git(repo, "commit", "--quiet", "-m", "MUSA: add an empty probe module")
    staged = tmp_path / "generated"
    subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "format-patch",
            "--no-signature",
            "--no-numbered",
            "--zero-commit",
            "-o",
            str(staged),
            base,
        ],
        check=True,
        capture_output=True,
    )
    entry = sorted(staged.glob("*.patch"))[0]
    _git(repo, "reset", "--hard", "--quiet", base)
    series = tmp_path / "series"
    _write_series(series, entry.name, entry.read_bytes())
    monkeypatch.setattr(ms, "SERIES_DIR", series)

    rc = ms.main(["check-series", "--repo", str(repo), "--replay"])
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "exemption-unearned" not in out


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")
def test_postimage_is_checked_against_the_entries_own_commit(
    ms, tmp_path, monkeypatch, capsys
):
    """Round 4: reachability was order-blind and therefore gameable.

    Entry 1 declares, as its postimage, the blob entry 2 will produce. Under a
    reachability test that declaration reads as earned (the object does exist once
    the replay finishes), which is what launders an absent preimage anchor; the
    check now asks whether the commit *entry 1* created holds that blob at entry
    1's path.

    Mutation: compare against `rev-list --objects` of the whole replay instead of
    the entry's own commit.
    """
    repo, base, entries = _maintenance_repo(tmp_path, ("a", "b"))
    monkeypatch.setattr(ms, "_default_target", lambda: base)
    first_commit, second_commit = (
        _git(repo, "rev-parse", "HEAD~1").stdout.strip(),
        _git(repo, "rev-parse", "HEAD").stdout.strip(),
    )
    own_blob = _git(repo, "rev-parse", f"{first_commit}:value.txt").stdout.strip()
    later_blob = _git(repo, "rev-parse", f"{second_commit}:value.txt").stdout.strip()

    name1, text1 = entries[0]
    series = tmp_path / "series"
    _write_series(series, name1, text1)
    path1 = series / name1

    # entry 1's own declaration is earned: the commit it created holds the blob at
    # its path, so the check stays quiet.
    assert (
        ms._unearned_exemption_rows(
            repo, [path1], {name1: text1}, {name1: first_commit}
        )
        == []
    )

    # entry 1 now *declares* the blob entry 2 produces. Reachability cannot tell
    # the two apart, because that object does exist once the replay ends.
    declared = re.sub(
        rb"index ([0-9a-f]{7,40})\.\.[0-9a-f]{7,40}",
        rb"index \1.." + later_blob[:10].encode(),
        text1,
        count=1,
    )
    assert declared != text1
    rows = ms._unearned_exemption_rows(
        repo, [path1], {name1: declared}, {name1: first_commit}
    )
    assert [r[1] for r in rows] == ["exemption-unearned"]
    assert "the commit it created does not hold that blob there" in rows[0][2]
    assert later_blob[:10] in rows[0][2]  # the blob the entry declares
    assert own_blob[:10] in rows[0][2]  # and the one its commit actually holds
    # ... and the object *is* in the clone: that is what made the old reachability
    # test — and the even older existence test — accept this declaration.
    assert _git(repo, "cat-file", "-t", later_blob).stdout.strip() == "blob"


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")
def test_round_trip_in_a_checkout_with_a_different_history_is_one_row(
    ms, tmp_path, monkeypatch, capsys
):
    """Round 4: "one row, not a cascade" was only true for the pin itself.

    A checkout one commit past the pin, another branch, or the vllm-musa repo
    itself makes `regen` write a different number of entries, and the per-entry
    pairing then described that *state* as 170-odd broken entries. The count
    mismatch is one row now.

    Mutation: run the per-entry pairing even when the counts differ.
    """
    repo, base, entries = _maintenance_repo(tmp_path, ("a",))
    monkeypatch.setattr(ms, "_default_target", lambda: base)
    _git(repo, "commit", "--allow-empty", "--quiet", "-m", "an extra commit of its own")
    series = tmp_path / "series"
    for name, text in entries:
        _write_series(series, name, text)
    monkeypatch.setattr(ms, "SERIES_DIR", series)

    rc = ms.main(["check-series", "--repo", str(repo), "--round-trip"])
    out = capsys.readouterr().out
    assert rc == 1, out
    assert out.count("round-trip-count") == 1
    assert "round-trip-dirty" not in out
    assert "--- 1 clean / 1 total / 1 need attention ---" in out
    assert "numbering: 1 entries are unique and contiguous 0001..0001" in out


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")
def test_non_blob_exempt_anchor_is_reported_without_a_needed_preimage(
    ms, tmp_path, monkeypatch
):
    """Round 4: the non-blob exemption rule was skipped when nothing was "needed".

    A series whose anchors all resolve, or are exempt, left `needed` empty, and
    the early return skipped the rule that an *exempt* id must be a blob if it
    resolves at all — so a tree id declared as a postimage passed unremarked.

    Mutation: restore `if not needed: return {}` before the exemption loop.
    """
    repo = tmp_path / "upstream"
    _init_repo(repo)
    tree = _git(repo, "rev-parse", "HEAD^{tree}").stdout.strip()

    series = tmp_path / "series"
    _write_series(
        series,
        "0001-declares-a-tree.patch",
        _mailbox(
            "declares-a-tree",
            "diff --git a/value.txt b/value.txt\n"
            # A null preimage keeps `needed` empty: the tree id this entry declares
            # as its postimage is then the *only* anchor the rule has to look at.
            f"index 0000000000..{tree[:10]} 100644\n"
            "--- a/value.txt\n+++ b/value.txt\n"
            "@@ -1 +1,2 @@\n alpha\n+beta\n",
        ),
    )
    _write_series(
        series,
        "0002-uses-it.patch",
        _mailbox(
            "uses-it",
            "diff --git a/value.txt b/value.txt\n"
            f"index {tree[:10]}..3333333333 100644\n"
            "--- a/value.txt\n+++ b/value.txt\n"
            "@@ -1 +1,2 @@\n alpha\n+gamma\n",
        ),
    )
    monkeypatch.setattr(ms, "SERIES_DIR", series)
    names = [p.name for p in sorted(series.glob("*.patch"))]
    rows = ms._missing_index_blobs(
        repo, {name: (series / name).read_bytes() for name in names}, names
    )
    assert rows, "a tree id declared as a postimage must be reported"
    assert any(tree[:10] in " ".join(bad) for bad in rows.values())
    # entry 2's preimage is exempt (an earlier entry declares it), and entry 1
    # declares a null one — so nothing is "needed" and only the exemption rule can
    # report this series. That is the state the early return used to skip.
    assert not any("1111111111" in " ".join(bad) for bad in rows.values())


def test_entry_rows_are_counted_per_file_not_per_row(ms, tmp_path, monkeypatch):
    """Round 4: the entry count was a *row* count, so one entry could read as two.

    `_entry_file_rows` dropped the series-level rows but kept one row per row, so
    an entry carrying two findings (a rename plus a rewrite, say) made the header,
    the summary and the numbering line all say "2 entries" for a series of one.
    The counts and the numbering gate read this list, so it must hold exactly one
    row per entry *file*.

    Mutation: key the result by row instead of by entry file.
    """
    series = tmp_path / "series"
    series.mkdir()
    (series / "0001-a.patch").write_text("x")
    monkeypatch.setattr(ms, "SERIES_DIR", series)

    rows = [
        ("0001-a.patch", "non-canonical-crlf", "first finding"),
        ("0001-a.patch", "no-index-line", "second finding on the same entry"),
        ("series-dir", "round-trip-unverifiable", "a run-level row"),
    ]

    assert ms._entry_file_rows(rows) == [
        ("0001-a.patch", "non-canonical-crlf", "first finding")
    ]


# --- round 5: path parsing, order-blindness in the round-trip mode, counts, exits


def test_declared_postimages_reads_quoted_deleted_and_multi_file_sections(ms):
    """Round 5: three shapes the parser used to miss, each with a consequence.

    * git C-quotes a path that holds a non-ASCII byte, a quote or a backslash
      (`core.quotePath` defaults to true) — a parser that reads the quoted form as
      the literal path finds no section, so a hand-edited `index` line in such a
      file escaped the postimage check entirely;
    * a **deletion** whose `index` line names a non-null postimage can never be
      earned (no commit holds a blob at a path it deleted), so skipping the
      section left an exemption that the fabricate-then-exempt trick needs;
    * a bare diff may carry **several** files, and splitting at the `--- a/…` pair
      instead of at the header run that precedes it attributed every later file's
      `index` line to the first file's path.

    Mutation: skip `+++ /dev/null` sections, drop `_unquote_git_path`, or split the
    bare body at the pair rather than at `_header_run_start`.
    """

    def mailbox(subject: str, diff: str) -> bytes:
        return _mailbox(subject, diff)

    quoted = mailbox(
        "quoted",
        'diff --git "a/caf\\303\\251.txt" "b/caf\\303\\251.txt"\n'
        "index 1111111111..2222222222 100644\n"
        '--- "a/caf\\303\\251.txt"\n+++ "b/caf\\303\\251.txt"\n'
        "@@ -1 +1,2 @@\n alpha\n+beta\n",
    )
    assert ms._declared_postimages(quoted) == [("caf\u00e9.txt", "2222222222")]

    deleted = mailbox(
        "deleted",
        "diff --git a/gone.txt b/gone.txt\n"
        "deleted file mode 100644\n"
        "index 1111111111..2222222222\n"  # hand-edited: a deletion cannot hold this
        "--- a/gone.txt\n+++ /dev/null\n"
        "@@ -1 +0,0 @@\n-alpha\n",
    )
    assert ms._declared_postimages(deleted) == [("gone.txt", "2222222222")]
    # ... while a real deletion (the all-zero id `format-patch` writes) is read too
    # and skipped by the caller's zero check, not by a blanket `/dev/null` skip.
    real = deleted.replace(b"1111111111..2222222222", b"1111111111..0000000000")
    assert ms._declared_postimages(real) == [("gone.txt", "0000000000")]

    # The same deletion as a *bare* diff: its path can only come from the `--- a/…`
    # side, and reading the `+++ /dev/null` side instead would name the section after
    # a path no commit ever held.
    bare_deleted = mailbox(
        "bare-deleted",
        "index 1111111111..2222222222 100644\n"
        "--- a/gone.txt\n+++ /dev/null\n"
        "@@ -1 +0,0 @@\n-alpha\n",
    )
    assert ms._declared_postimages(bare_deleted) == [("gone.txt", "2222222222")]

    gitlink = mailbox(
        "gitlink",
        "diff --git a/sub b/sub\n"
        "new file mode 160000\n"
        "index 0000000000..1234567890\n"
        "--- /dev/null\n+++ b/sub\n"
        "@@ -0,0 +1 @@\n+Subproject commit 1234567890\n",
    )
    # a submodule's "postimage" is a commit id, not a blob: rowing it would reject
    # a legitimate submodule bump, so the section is skipped.
    assert ms._declared_postimages(gitlink) == []

    two_files = mailbox(
        "two-files",
        "index 1111111111..2222222222 100644\n"
        "--- a/x.txt\n+++ b/x.txt\n@@ -1 +1,2 @@\n a\n+b\n"
        "index 3333333333..4444444444 100755\n"
        "--- a/y.txt\n+++ b/y.txt\n@@ -1 +1,2 @@\n c\n+d\n",
    )
    assert ms._declared_postimages(two_files) == [
        ("x.txt", "2222222222"),
        ("y.txt", "4444444444"),
    ]


def test_a_quoted_index_line_just_above_a_bare_diff_is_prose_not_an_anchor(ms):
    """Round 5: the bare-diff walk-back swallowed more than one `index` line.

    `git diff` writes exactly one `index` line per file section, so the fallback
    that exposes a bare diff's hunks may swallow one — but it used to swallow a
    run, which meant a commit message quoting `index deadbeef..cafebabe` directly
    above its own bare diff was read as an anchor: `--repo` then reported
    `missing-index-blob deadbeef` for an entry `git am` replays happily, and the
    same shape could mask a genuinely missing anchor.

    Mutation: drop the `seen_index` cap in `_header_run_start`.
    """
    real = (
        "index 5555555555..6666666666 100644\n"
        "--- a/z.txt\n+++ b/z.txt\n@@ -1 +1,2 @@\n alpha\n+beta\n"
    )
    with_prose = _mailbox(
        "prose", "index deadbeef..cafebabe 100644 in the message\n" + real
    )
    assert ms._declared_blobs(with_prose) == [("5555555555", "6666666666")]
    assert ms._declared_postimages(with_prose) == [("z.txt", "6666666666")]

    # The residual ambiguity, pinned here rather than hidden: with a *single* quoted
    # line directly above the diff there is nothing in the bytes that distinguishes
    # it from a real anchor, and the walk-back resolves towards "anchor" — so this
    # one shape still reports `missing-index-blob deadbeef` under `--repo` for an
    # entry `git am` replays. It is a hand-made entry whose message runs straight
    # into its diff; `git format-patch` always separates the message from the diff
    # with `---` plus a diffstat, so no generated entry has this shape.
    only_prose = _mailbox(
        "only-prose",
        "index deadbeef..cafebabe 100644 in the message\n"
        "--- a/z.txt\n+++ b/z.txt\n@@ -1 +1,2 @@\n alpha\n+beta\n",
    )
    assert ms._declared_blobs(only_prose) == [("deadbeef", "cafebabe")]


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")
def test_round_trip_refuses_a_checkout_with_unrelated_history(
    ms, tmp_path, monkeypatch, capsys
):
    """Round 5: `--round-trip` paired the series with a checkout that is not it.

    `_series_base` falls back to `HEAD~count`, so a checkout with exactly `count`
    commits of its own (the audit measured two real workspace checkouts, 2535 and
    2399 commits) was paired with unrelated history and reported a
    `round-trip-dirty` row for **every entry** of a state — one per entry, so 172
    for the shipped series. The subjects are what `regen` derives names from, and
    they are compared position for position: at least `max(1, len(paths) // 2)`
    (half rounded down — 86 of the shipped 172) must agree before the entries are
    paired.

    Mutation: pair the entries whenever the counts match.
    """
    repo, base, entries = _maintenance_repo(tmp_path, ("a", "b", "c"))
    monkeypatch.setattr(
        ms, "_default_target", lambda: None
    )  # force the HEAD~count path
    # The entries stay canonical (so nothing else rows) and only their subjects are
    # rewritten: that is what makes this series "not the one this checkout holds".
    series = tmp_path / "series"
    series.mkdir()
    for i, (_name, body) in enumerate(entries, start=1):
        slug = f"unrelated{'xyzw'[i - 1]}"
        text = re.sub(
            r"Subject: \[PATCH\] .*\n",
            f"Subject: [PATCH] {slug}\n",
            body.decode(),
            count=1,
        )
        (series / f"{i:04d}-{slug}.patch").write_text(text)
    monkeypatch.setattr(ms, "SERIES_DIR", series)

    rc = ms.main(["check-series", "--repo", str(repo), "--round-trip"])
    out = capsys.readouterr().out
    assert rc == 1, out
    assert out.count("round-trip-unverifiable") == 1
    assert "round-trip-dirty" not in out
    assert "does not hold the series" in out
    assert "--- 3 clean / 3 total / 1 need attention ---" in out


def test_entry_rows_match_a_hostile_filename_by_its_real_name(
    ms, tmp_path, monkeypatch
):
    """Round 5: counts keyed on the *display* name dropped a real entry.

    `_entry_file_rows` filtered with `SERIES_DIR / row[0].is_file()`, and `row[0]`
    is the escaped display name, so an entry whose name holds a control character
    was rowed but excluded from the totals — a red run reading `0 total`.

    Mutation: match only `SERIES_DIR / row[0]`.
    """
    series = tmp_path / "series"
    series.mkdir()
    weird = series / "0001-we\u0001ird.patch"
    weird.write_text("x")
    monkeypatch.setattr(ms, "SERIES_DIR", series)
    display = ms._safe_name(weird.name)
    assert display != weird.name

    rows = [(display, "no-index-line", "detail")]
    assert ms._entry_file_rows(rows) == [(display, "no-index-line", "detail")]


def test_regen_and_rebase_end_with_a_verdict_line(ms, tmp_path, monkeypatch, capsys):
    """Round 5: the docstring promised a verdict line; `regen`/`rebase` printed none.

    The same round showed `regen --area module` bypassing the target check and
    dying with a `TypeError` traceback, so the module area is guarded too.

    Everything here is hermetic: `WORKDIR`, `SERIES_DIR` and the apply order all
    point at the fixture, so no real checkout is touched (the first cut of this
    test ran `rebase` against the real series order and the real workdir).

    Mutation: drop the `=== musa_sync regen/rebase: PASS ===` lines, or move the
    target check back below the `module` branch.
    """
    monkeypatch.setattr(ms, "_default_target", lambda: None)
    assert ms.main(["regen", "--area", "module"]) == 2
    out = capsys.readouterr().out
    assert "=== musa_sync regen: FAIL (usage) ===" in out
    assert "Traceback" not in out

    repo, base, entries = _maintenance_repo(tmp_path, ("a",))
    series = tmp_path / "series"
    series.mkdir()
    order = []
    for name, body in entries:
        path = series / name
        path.write_bytes(body)
        order.append(path)
    monkeypatch.setattr(ms, "_default_target", lambda: base)
    monkeypatch.setattr(ms, "WORKDIR", repo)
    monkeypatch.setattr(ms, "SERIES_DIR", series)
    monkeypatch.setattr(ms, "_checkout", lambda target: 0)  # never touch a real tree
    monkeypatch.setattr(ms.manifest, "series_apply_order", lambda: list(order))

    # `regen` regenerates the entries from `target..HEAD`, so the fixture is used in
    # its natural shape first (the commits are there) ...
    assert ms.main(["regen"]) == 0
    assert "=== musa_sync regen: PASS ===" in capsys.readouterr().out
    # ... and `rebase` re-applies them, so the checkout goes back to the base: a
    # no-op checkout would make `git am` fail and return 1, not 0.
    _git(repo, "reset", "--hard", base)
    assert ms.main(["rebase"]) == 0
    assert "=== musa_sync rebase: PASS ===" in capsys.readouterr().out


def test_verify_refuses_a_target_the_checkout_does_not_contain(
    ms, tmp_path, monkeypatch, capsys
):
    """Round 5: `verify --repo X --target Y` reported a green run for an absent Y.

    Without the guard the divergence rows were computed against whatever the given
    checkout had, so a stale or mistyped pin read as PASS (exit 0) — or raised. The
    documented contract is exit 2 with a verdict line for a config error.

    Mutation: drop the `_target_resolves` guard in `cmd_verify`.
    """
    repo, _base, _entries = _maintenance_repo(tmp_path, ("a",))
    rc = ms.main(["verify", "--repo", str(repo), "--target", "deadbeefdeadbeef"])
    out = capsys.readouterr().out
    assert rc == 2, out
    assert "does not resolve" in out
    assert "=== musa_sync verify: FAIL (bad-target) ===" in out
    assert "Traceback" not in out


# --- round 6 of the audit: the guard had to be positional, gitlinks had three shapes


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")
def test_round_trip_guard_is_positional_not_a_set_intersection(
    ms, tmp_path, monkeypatch, capsys
):
    """A *set* of subject slugs accepts a checkout that is not this series.

    `regen` numbers the entries and derives each name from its commit's subject, so
    entry *i* of a checkout that holds the series agrees with entry *i* of the
    series. The first version of this guard intersected two *sets*: a foreign
    checkout that merely reuses half the shipped slugs — in any order — was paired
    entry by entry and reported a `round-trip-dirty` row per entry for a state.

    Mutation: compare `set(want) & set(got)` instead of the per-position pairs.
    """
    repo, base, entries = _maintenance_repo(tmp_path, ("a", "b", "c"))
    monkeypatch.setattr(ms, "_default_target", lambda: None)  # the HEAD~count path
    series = tmp_path / "series"
    series.mkdir()
    # the same three subjects, in the wrong slots: every slug is present, none of
    # them where the series puts it
    bodies = {name.split("-", 1)[1][:-6]: body for name, body in entries}
    for i, slug in enumerate(("c", "a", "b"), start=1):
        (series / f"{i:04d}-{slug}.patch").write_bytes(bodies[slug])
    monkeypatch.setattr(ms, "SERIES_DIR", series)

    rc = ms.main(["check-series", "--repo", str(repo), "--round-trip"])
    out = capsys.readouterr().out
    assert rc == 1, out
    assert out.count("round-trip-unverifiable") == 1
    assert "position for position" in out
    assert "round-trip-dirty" not in out


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")
def test_round_trip_pairs_a_held_series_whose_subjects_repeat(
    ms, tmp_path, monkeypatch, capsys
):
    """The same guard must not refuse the checkout that *holds* the series.

    With a set intersection, a series whose four entries share one subject collapses
    to a single slug — `len(want & got) == 1 < 4 // 2` — so the very checkout that
    holds it byte-for-byte was reported as `round-trip-unverifiable`. Position for
    position all four agree, which is what the comparison now asks.

    Mutation: compare `set(want) & set(got)` instead of the per-position pairs.
    """
    repo, base, entries = _maintenance_repo(tmp_path, ("same", "same", "same", "same"))
    monkeypatch.setattr(ms, "_default_target", lambda: None)
    series = tmp_path / "series"
    series.mkdir()
    for name, body in entries:
        (series / name).write_bytes(body)
    monkeypatch.setattr(ms, "SERIES_DIR", series)

    rc = ms.main(["check-series", "--repo", str(repo), "--round-trip"])
    out = capsys.readouterr().out
    assert "round-trip-unverifiable" not in out, out
    assert "round-trip-dirty" not in out, out
    assert rc == 0, out


def test_gitlink_sections_are_skipped_in_all_three_shapes(ms):
    """A submodule entry is not a blob declaration — in any of the three shapes.

    The first fix keyed on the mode *line*, which `format-patch` writes for an
    addition (`new file mode 160000`), a removal (`deleted file mode 160000`) and a
    type change, but **not** for a bump: a bump writes the mode in the `index`
    line's mode field (`index <c1>..<c2> 160000`). So a legitimate bump was still
    read as a blob declaration and rowed for ids no superproject checkout can hold
    as a blob, in both directions (`missing-index-blob` for its preimage, and its
    declared postimage can never be earned).

    Mutation: match only the `new file mode 160000` line.
    """
    add = _mailbox(
        "add",
        "diff --git a/sub b/sub\nnew file mode 160000\n"
        "index 0000000000..1234567890\n--- /dev/null\n+++ b/sub\n"
        "@@ -0,0 +1 @@\n+Subproject commit 1234567890\n",
    )
    bump = _mailbox(
        "bump",
        "diff --git a/sub b/sub\nindex f40ec0584d1..d649cd7a2b3 160000\n"
        "--- a/sub\n+++ b/sub\n@@ -1 +1 @@\n-Subproject commit f40ec0584d1\n"
        "+Subproject commit d649cd7a2b3\n",
    )
    remove = _mailbox(
        "remove",
        "diff --git a/sub b/sub\ndeleted file mode 160000\n"
        "index c7d3b4b1f0e..0000000000\n--- a/sub\n+++ /dev/null\n"
        "@@ -1 +0,0 @@\n-Subproject commit c7d3b4b1f0e\n",
    )
    for name, text in (("add", add), ("bump", bump), ("remove", remove)):
        assert ms._declared_postimages(text) == [], name
        assert ms._declared_blobs(text) == [], name


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")
def test_regen_and_rebase_report_a_verdict_on_the_paths_that_fail(
    ms, tmp_path, monkeypatch, capsys
):
    """The verdict line has to exist on the failure paths too.

    `regen` in a checkout with nothing above the pin printed only an ERROR and
    exited 1; `rebase` on a conflict and on an unusable checkout returned with no
    verdict line at all — while the docstring the same branch ships says every gate
    path ends in one.

    Mutation: drop the `FAIL (no-patches)` / `FAIL (conflict)` / `FAIL (checkout)`
    lines.
    """
    repo, base, entries = _maintenance_repo(tmp_path, ("a",))
    series = tmp_path / "series"
    series.mkdir()
    monkeypatch.setattr(ms, "_default_target", lambda: base)
    monkeypatch.setattr(ms, "WORKDIR", repo)
    monkeypatch.setattr(ms, "SERIES_DIR", series)
    monkeypatch.setattr(ms, "_checkout", lambda target: 0)
    # nothing above the pin -> no patches
    _git(repo, "reset", "--hard", base)
    assert ms.main(["regen"]) == 1
    assert "=== musa_sync regen: FAIL (no-patches) ===" in capsys.readouterr().out

    # an entry that cannot apply -> a conflict, with a verdict line
    (repo / "value.txt").write_text("conflicting content\n")
    _git(repo, "add", "value.txt")
    _git(repo, "commit", "--quiet", "-m", "conflicting")
    bogus = series / "0001-bogus.patch"
    bogus.write_bytes(
        _mailbox(
            "bogus",
            "diff --git a/never.txt b/never.txt\nindex 1111111111..2222222222 100644\n"
            "--- a/never.txt\n+++ b/never.txt\n@@ -1 +1,2 @@\n"
            "-nothing here\n+something\n",
        )
    )
    monkeypatch.setattr(ms.manifest, "series_apply_order", lambda: [bogus])
    assert ms.main(["rebase"]) == 1
    assert "=== musa_sync rebase: FAIL (conflict) ===" in capsys.readouterr().out


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")
def test_layered_series_regen_and_round_trip(ms, tmp_path, monkeypatch, capsys):
    workdir = tmp_path / "workdir"
    base = _init_repo(workdir)
    (workdir / "value.txt").write_text("alpha\nfoundation\n")
    _git(workdir, "add", "value.txt")
    _git(
        workdir,
        "commit",
        "--quiet",
        "-m",
        "MUSA: foundation hook\n\nMusa-Series: 00-foundation/foundation-hook.patch",
    )
    (workdir / "value.txt").write_text("alpha\nfoundation\ncomponent\n")
    _git(workdir, "add", "value.txt")
    _git(
        workdir,
        "commit",
        "--quiet",
        "-m",
        "MUSA: component op\n\nMusa-Series: 01-components/attention/component-op.patch",
    )
    series_dir = tmp_path / "series"
    series_dir.mkdir()
    (series_dir / "series").write_text("", encoding="utf-8")
    monkeypatch.setattr(ms, "WORKDIR", workdir)
    monkeypatch.setattr(ms, "SERIES_DIR", series_dir)
    monkeypatch.setattr(ms, "_default_target", lambda: base)
    monkeypatch.setattr(ms, "_metadata_errors", lambda metadata: [])

    assert ms.main(["regen"]) == 0
    capsys.readouterr()
    assert [
        line.strip()
        for line in (series_dir / "series").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ] == [
        "00-foundation/foundation-hook.patch",
        "01-components/attention/component-op.patch",
    ]
    assert ms.main(["check-series", "--repo", str(workdir), "--round-trip"]) == 0
    out = capsys.readouterr().out
    assert "2 clean / 2 total / 0 need attention" in out
    assert "00-foundation: 1, 01-components: 1" in out


def test_layered_series_rejects_tier_order_inversion(ms):
    rows = [
        ("02-models/qwen/model-hook.patch", "clean", ""),
        ("01-components/attention/component-op.patch", "clean", ""),
    ]
    number_rows = ms._numbering_rows(rows, layered=True)
    assert len(number_rows) == 1
    assert number_rows[0][1] == "tier-order"
    assert "01-components appears after 02-models" in number_rows[0][2]


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")
def test_layered_series_regen_fails_fast_when_commit_lacks_trailer(
    ms, tmp_path, monkeypatch, capsys
):
    workdir = tmp_path / "workdir"
    base = _init_repo(workdir)
    (workdir / "value.txt").write_text("alpha\nmissing trailer\n")
    _git(workdir, "add", "value.txt")
    _git(workdir, "commit", "--quiet", "-m", "MUSA: forgot trailer")
    head_sha12 = _git(workdir, "rev-parse", "HEAD").stdout.strip()[:12]

    series_dir = tmp_path / "series"
    series_dir.mkdir()
    (series_dir / "series").write_text("", encoding="utf-8")
    monkeypatch.setattr(ms, "WORKDIR", workdir)
    monkeypatch.setattr(ms, "SERIES_DIR", series_dir)
    monkeypatch.setattr(ms, "_default_target", lambda: base)

    assert ms.main(["regen"]) == 1
    out = capsys.readouterr().out
    assert "missing `Musa-Series: <tier>/<path>.patch` trailer" in out
    assert head_sha12 in out
    assert "MUSA: forgot trailer" in out
    assert "=== musa_sync regen: FAIL (format-patch) ===" in out


def test_cross_agent_config_and_skills_stay_in_sync():
    agents_md = ROOT / "AGENTS.md"
    claude_md = ROOT / "CLAUDE.md"
    assert agents_md.is_file(), "missing root AGENTS.md"
    assert claude_md.is_file(), "missing root CLAUDE.md"
    assert "@AGENTS.md" in claude_md.read_text(encoding="utf-8")

    claude_skills = ROOT / ".claude" / "skills"
    agy_codex_skills = ROOT / ".agents" / "skills"
    assert claude_skills.is_dir(), "missing .claude/skills"
    assert agy_codex_skills.is_dir(), "missing .agents/skills"

    canonical_dirs = sorted(p for p in claude_skills.iterdir() if p.is_dir())
    assert canonical_dirs, "expected at least one skill under .claude/skills"
    mirror_entries = sorted(agy_codex_skills.iterdir())
    assert [p.name for p in mirror_entries] == [p.name for p in canonical_dirs]

    for skill_dir, mirror in zip(canonical_dirs, mirror_entries):
        skill_md = skill_dir / "SKILL.md"
        assert skill_md.is_file(), f"missing {skill_md}"
        text = skill_md.read_text(encoding="utf-8")
        assert text.startswith("---\n"), f"{skill_md}: missing YAML frontmatter"
        assert f"\nname: {skill_dir.name}\n" in text, f"{skill_md}: mismatched name"
        assert "\ndescription: " in text, f"{skill_md}: missing description"
        assert mirror.is_symlink(), f"{mirror} must be a relative symlink"
        assert not Path(os.readlink(mirror)).is_absolute(), f"{mirror} must be relative"
        assert mirror.resolve() == skill_dir.resolve()

    if shutil.which("git") and (ROOT / ".git").exists():
        paths = [
            "AGENTS.md",
            "CLAUDE.md",
            *[str(p.relative_to(ROOT)) for p in claude_skills.rglob("SKILL.md")],
            *[str(p.relative_to(ROOT)) for p in mirror_entries],
        ]
        ignored = subprocess.run(
            ["git", "-C", str(ROOT), "check-ignore", "--", *paths],
            capture_output=True,
            text=True,
            check=False,
        )
        assert not ignored.stdout.strip(), (
            f"agent config/skill paths matched .gitignore: {ignored.stdout}"
        )


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")
def test_sync_files_ignores_editable_build_artifacts_and_refuses_upstream_owned_edits(
    ms, tmp_path, monkeypatch, capsys
):
    upstream = tmp_path / "upstream"
    _init_repo(upstream)
    (upstream / "pyproject.toml").write_text("[project]\nname = 'vllm'\n")
    (upstream / "requirements").mkdir()
    (upstream / "requirements" / "common.txt").write_text("torch==2.13.0\n")
    (upstream / "vllm" / "model_executor" / "models").mkdir(parents=True)
    (upstream / "vllm" / "model_executor" / "models" / "utils.py").write_text(
        "UPSTREAM = 1\n"
    )
    (upstream / "vllm" / "v1" / "worker").mkdir(parents=True)
    (upstream / "vllm" / "v1" / "worker" / "gpu_worker.py").write_text("WORKER = 1\n")
    _git(upstream, "add", "-A")
    _git(upstream, "commit", "--quiet", "-m", "seed tree")
    pin = _git(upstream, "rev-parse", "HEAD").stdout.strip()

    # Create a real upstream commit after `pin` to cherry-pick into 99-upstream/.
    (upstream / "vllm" / "model_executor" / "models" / "utils.py").write_text(
        "UPSTREAM = 2\n"
    )
    _git(upstream, "add", "vllm/model_executor/models/utils.py")
    _git(upstream, "commit", "--quiet", "-m", "Upstream util fix (#999)")
    up_sha = _git(upstream, "rev-parse", "HEAD").stdout.strip()

    workdir = tmp_path / "workdir"
    subprocess.run(["git", "clone", "--quiet", str(upstream), str(workdir)], check=True)
    _git(workdir, "config", "user.email", "t@t")
    _git(workdir, "config", "user.name", "t")
    _git(workdir, "checkout", "--quiet", "--detach", pin)
    _git(workdir, "cherry-pick", "-x", up_sha)
    pick_body = _git(workdir, "log", "-1", "--format=%B", "HEAD").stdout.rstrip("\n")
    _git(
        workdir,
        "commit",
        "--quiet",
        "--amend",
        "-m",
        f"{pick_body}\nMusa-Series: 99-upstream/upstream-util-fix-999.patch",
    )

    series_dir = tmp_path / "series"
    series_dir.mkdir()
    (series_dir / "series").write_text("", encoding="utf-8")
    monkeypatch.setattr(ms, "WORKDIR", workdir)
    monkeypatch.setattr(ms, "SERIES_DIR", series_dir)
    monkeypatch.setattr(ms, "_default_target", lambda: pin)
    monkeypatch.setattr(ms, "_metadata_errors", lambda _m: False)

    assert ms.main(["regen"]) == 0
    capsys.readouterr()

    # 1. Export the worker edit and a new op under an untracked directory,
    #    ignoring editable-install changes to pyproject.toml and requirements.
    (workdir / "pyproject.toml").write_text("# dirtied by use_existing_torch\n")
    (workdir / "requirements" / "common.txt").write_text("# dirtied by setup.py\n")
    (workdir / "vllm" / "v1" / "worker" / "gpu_worker.py").write_text("WORKER = 2\n")
    op = workdir / "vllm/v1/attention/ops/custom.py"
    op.parent.mkdir(parents=True)
    op.write_text("OP = 1\n")
    assert ms.main(["sync-files"]) == 0
    assert op.read_text() == "OP = 1\n"
    capsys.readouterr()
    entries = [
        line.strip()
        for line in (series_dir / "series").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    assert entries == [
        "00-foundation/vllm/v1/worker/gpu_worker.py.patch",
        "01-components/vllm/v1/attention/ops/custom.py.patch",
        "99-upstream/upstream-util-fix-999.patch",
    ]

    # 2. Editing a 99-upstream/-owned file must fail closed without wiping workdir.
    (workdir / "vllm" / "model_executor" / "models" / "utils.py").write_text(
        "UPSTREAM = 2\nMUSA_EXTRA = True\n"
    )
    assert ms.main(["sync-files"]) == 1
    out = capsys.readouterr().out
    assert "FAIL (upstream-owned)" in out
    assert "vllm/model_executor/models/utils.py" in out
    assert (
        "MUSA_EXTRA = True"
        in (workdir / "vllm" / "model_executor" / "models" / "utils.py").read_text()
    )


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")
@pytest.mark.parametrize("final", ["backport\n", "alpha\n"])
def test_sync_files_keeps_musa_patch_below_backport(
    ms, tmp_path, monkeypatch, capsys, final
):
    workdir = tmp_path / "workdir"
    pin = _init_repo(workdir)
    target = workdir / "value.txt"
    lower = ms.manifest.musa_series_path_for_file(target.name)
    upper = "99-upstream/backport.patch"
    # A backport can even restore the pinned contents, leaving no net diff.
    for path, text in [(lower, "adapted\n"), (upper, final)]:
        target.write_text(text)
        _git(workdir, "commit", "-qam", f"change\n\nMusa-Series: {path}")

    series = tmp_path / "series"
    series.mkdir()
    (series / "series").write_text("")
    monkeypatch.setattr(ms, "WORKDIR", workdir)
    monkeypatch.setattr(ms, "SERIES_DIR", series)
    monkeypatch.setattr(ms, "_default_target", lambda: pin)
    monkeypatch.setattr(ms, "_metadata_errors", lambda _m: False)
    assert ms.main(["regen"]) == 0
    original = {p: (series / p).read_bytes() for p in (lower, upper)}

    other = workdir / "worker.py"
    other.write_text("WORKER = 2\n")
    assert ms.main(["sync-files"]) == 0
    assert target.read_text() == final
    assert other.read_text() == "WORKER = 2\n"
    for path, data in original.items():
        assert (series / path).read_bytes() == data

    # An actual edit to the shared path must still fail without losing it.
    target.write_text("local edit\n")
    assert ms.main(["sync-files"]) == 1
    assert "FAIL (upstream-owned)" in capsys.readouterr().out
    assert target.read_text() == "local edit\n"
