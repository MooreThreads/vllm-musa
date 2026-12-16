# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Build-time patch-series applier.

Applies the vLLM-MUSA unified-diff series to the cloned ``third_party/vllm@<tag>``
at build time via ``git apply``, idempotently — so the installed vLLM is
pre-patched. This is the only vLLM source-patch mechanism; live-object
monkey-patches with no source-diff form run at import time via
``apply_object_patches``.

Idempotency:
- Full-series runs write a ``.git/.musa-series-applied`` stamp recording the
  repository HEAD, exact patch digest, and resulting working-tree digest so
  repeated builds skip cleanly in O(1) even when later patches touch lines
  introduced by earlier patches.
- Check overlapping edits as one stream when the stamp is absent or stale.
  A dry run also checks pending edits together so a later patch can depend
  on an earlier one without writing to the checkout.
- Individual patches that already ``git apply --reverse --check`` are skipped;
  otherwise they apply forward, failing loudly on conflict.

Stdlib only, no ``vllm_musa`` package import — ``setup.py`` loads this by file
path before ``vllm_musa`` is installed.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import subprocess
import sys
from pathlib import Path

# Upstream vLLM commits the pin predates; applied after MUSA entries.
UPSTREAM_SUBDIR = "upstream"
UPSTREAM_TIER = "99-upstream"
TIERS = ("00-foundation", "01-components", "02-models", UPSTREAM_TIER)
STAMP_FILENAME = ".musa-series-applied"


def _git(repo: Path, args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True
    )


def _git_dir(repo: Path) -> Path | None:
    dot_git = repo / ".git"
    if dot_git.is_dir():
        return dot_git
    r = _git(repo, ["rev-parse", "--git-dir"])
    if r.returncode != 0:
        return None
    git_dir = Path(r.stdout.strip())
    return git_dir if git_dir.is_absolute() else (repo / git_dir)


def _series_digest(patches: list[Path], series_dir: Path | None) -> str:
    h = hashlib.sha256()
    for patch in patches:
        name = entry_name(patch, series_dir)
        h.update(name.encode("utf-8", errors="surrogateescape"))
        h.update(b"\0")
        try:
            h.update(patch.read_bytes())
        except OSError:
            h.update(b"<unreadable>")
        h.update(b"\0")
    return h.hexdigest()


def _worktree_state(repo: Path) -> tuple[str, str] | None:
    head = _git(repo, ["rev-parse", "--verify", "--quiet", "HEAD"])
    if head.returncode != 0:
        return None
    diff = subprocess.run(
        ["git", "-C", str(repo), "diff", "--binary", "HEAD"],
        capture_output=True,
    )
    if diff.returncode != 0:
        return None
    untracked = _git(repo, ["ls-files", "--others", "--exclude-standard", "-z"])
    if untracked.returncode != 0:
        return None
    h = hashlib.sha256(diff.stdout)
    for rel in sorted(filter(None, untracked.stdout.split("\0"))):
        h.update(b"\0")
        h.update(rel.encode("utf-8", errors="surrogateescape"))
        h.update(b"\0")
        try:
            h.update((repo / rel).read_bytes())
        except OSError:
            h.update(b"<unreadable>")
    return head.stdout.strip(), h.hexdigest()


def stamp_describes_worktree(
    repo: Path, *, expected_series_sha256: str | None = None
) -> bool:
    """Return True iff the recorded build stamp still matches ``repo``'s tree."""
    git_dir = _git_dir(repo)
    if git_dir is None:
        return False
    stamp_path = git_dir / STAMP_FILENAME
    if not stamp_path.is_file():
        return False
    try:
        stamp = json.loads(stamp_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return False
    state = _worktree_state(repo)
    if state is None:
        return False
    head_sha, tree_digest = state
    if not (
        isinstance(stamp, dict)
        and stamp.get("head") == head_sha
        and stamp.get("worktree_sha256") == tree_digest
    ):
        return False
    if expected_series_sha256 is not None:
        return stamp.get("series_sha256") == expected_series_sha256
    return True


def _stamp_matches(repo: Path, patches: list[Path], series_dir: Path | None) -> bool:
    return stamp_describes_worktree(
        repo, expected_series_sha256=_series_digest(patches, series_dir)
    )


def refresh_stamp(repo: Path, series_dir: Path | None = None) -> None:
    """Re-record the worktree digest after build-time post-processing steps."""
    sdir = series_dir or (Path(__file__).resolve().parent / "series")
    patches = series_files(sdir) if sdir.is_dir() else []
    _write_stamp(repo, patches, sdir if sdir.is_dir() else None)


def unlink_stamp(repo: Path) -> None:
    """Remove any recorded build stamp on ``repo`` (including git worktrees)."""
    git_dir = _git_dir(repo)
    if git_dir is None:
        return
    with contextlib.suppress(OSError):
        (git_dir / STAMP_FILENAME).unlink(missing_ok=True)


def _write_stamp(repo: Path, patches: list[Path], series_dir: Path | None) -> None:
    git_dir = _git_dir(repo)
    if git_dir is None or not git_dir.is_dir():
        return
    state = _worktree_state(repo)
    if state is None:
        return
    head_sha, tree_digest = state
    payload = {
        "head": head_sha,
        "patch_count": len(patches),
        "series_sha256": _series_digest(patches, series_dir),
        "worktree_sha256": tree_digest,
    }
    with contextlib.suppress(OSError):
        (git_dir / STAMP_FILENAME).write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )


def apply_patch(
    repo: Path, patch: Path, strip: int = 1, check_only: bool = False
) -> str:
    """Idempotently apply one unified-diff ``patch`` to ``repo``.

    Returns ``"already-applied"`` (reverse-applies cleanly → skip),
    ``"applied"`` (forward-applied now), or ``"conflict"`` (does not apply →
    the caller should fail loud: the pinned vLLM source drifted).

    With ``check_only`` the patch is NOT applied: returns ``"already-applied"``,
    ``"would-apply"`` (forward-checks clean), or ``"conflict"``. This is the
    non-mutating dry run used by ``musa_sync verify``.
    """
    p = ["--recount", "-p", str(strip)]
    # Already applied? (the reverse patch applies cleanly to the current tree.)
    if _git(repo, ["apply", "--reverse", "--check", *p, str(patch)]).returncode == 0:
        return "already-applied"
    # Will it apply forward cleanly? (dry run — loud, located on failure.)
    if _git(repo, ["apply", "--check", *p, str(patch)]).returncode != 0:
        return "conflict"
    if check_only:
        return "would-apply"
    r = _git(repo, ["apply", "--whitespace=nowarn", *p, str(patch)])
    return "applied" if r.returncode == 0 else "conflict"


def is_upstream_patch(patch: Path, series_dir: Path | None = None) -> bool:
    """Return True when ``patch`` lives under ``upstream/`` or ``99-upstream/``."""
    name = entry_name(patch, series_dir)
    first = name.split("/", 1)[0] if "/" in name else ""
    return first in (UPSTREAM_SUBDIR, UPSTREAM_TIER)


def entry_name(patch: Path, series_dir: Path | None = None) -> str:
    """``patch`` relative to ``series_dir`` (e.g. ``00-foundation/foo.patch`` or
    ``upstream/0001-foo.patch``)."""
    if series_dir is not None:
        try:
            return patch.relative_to(series_dir).as_posix()
        except ValueError:
            pass
    parts = patch.parts
    for idx in range(len(parts) - 2, -1, -1):
        if parts[idx] == "series":
            return "/".join(parts[idx + 1 :])
    if patch.parent.name in (UPSTREAM_SUBDIR, *TIERS):
        return f"{patch.parent.name}/{patch.name}"
    return patch.name


def series_files(series_dir: Path) -> list[Path]:
    """Ordered series. A quilt-style ``series`` manifest wins (one relative
    patch path per line, ``#`` comments ignored); otherwise the flat MUSA
    entries followed by ``upstream/``, each in filename order."""
    manifest = series_dir / "series"
    if manifest.is_file():
        out = []
        for line in manifest.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                out.append(series_dir / line)
        return out
    upstream = sorted((series_dir / UPSTREAM_SUBDIR).glob("*.patch"))
    return sorted(series_dir.glob("*.patch")) + upstream


def _series_applies(repo: Path, patches: list[Path], *, reverse: bool) -> bool:
    """Check dependent patches together without writing the index or worktree."""
    diffs = []
    for patch in patches:
        try:
            # Include a diff at byte zero as well as one after a mail header.
            message = b"\n" + patch.read_bytes()
            diff = message[message.index(b"\ndiff --git ") + 1 :]
        except (OSError, ValueError):
            return False  # Let apply_patch diagnose missing or unrecognized inputs.
        if not diff.endswith(b"\n"):
            return False
        diffs.append(diff)
    # One input lets -R undo later edits before checking earlier context.
    # An extra blank separator would count as a context line under --recount.
    stream = b"".join(diffs)
    args = [
        "git",
        "-C",
        str(repo),
        "apply",
        "--check",
        "--recount",
        "--numstat",
        "-z",
        "-p1",
    ]
    if reverse:
        args.append("-R")
    result = subprocess.run(args, input=stream, capture_output=True)
    # Git may skip unrecognized input, so account for every file diff.
    expected = 1 + stream.count(b"\ndiff --git ")
    return result.returncode == 0 and result.stdout.count(b"\0") == expected


def apply_patch_series(
    repo: Path,
    series_dir: Path | None = None,
    strict: bool = True,
    check_only: bool = False,
    order: list[Path] | None = None,
    *,
    write_stamp: bool = True,
) -> list[tuple[str, str]]:
    """Apply (or, with ``check_only``, dry-run) the series to ``repo``.

    Returns ``[(patch_name, status)]``. Raises ``RuntimeError`` on the first
    ``conflict`` when ``strict`` (the default — a drifted required patch must
    fail the build, not silently skip).
    """
    results: list[tuple[str, str]] = []
    sdir = Path(series_dir) if series_dir is not None else None
    if order is not None:
        patches = [Path(p) for p in order]
    elif sdir is not None and sdir.is_dir():
        patches = series_files(sdir)
    else:
        return results
    if not patches:
        return results

    if (order is None and _stamp_matches(repo, patches, sdir)) or (
        len(patches) > 1 and _series_applies(repo, patches, reverse=True)
    ):
        return [(entry_name(p, sdir), "already-applied") for p in patches]

    has_conflict = False
    checked_suffix = False
    for i, patch in enumerate(patches):
        status = apply_patch(repo, patch, check_only=check_only)
        # In a dry run a later patch may need an earlier would-apply edit.
        # Check the pending suffix once, after skipping any applied prefix.
        if status == "would-apply" and not checked_suffix and i + 1 < len(patches):
            checked_suffix = True
            if _series_applies(repo, patches[i:], reverse=False):
                results.extend((entry_name(p, sdir), status) for p in patches[i:])
                return results
        name = entry_name(patch, sdir)
        results.append((name, status))
        if status == "conflict":
            has_conflict = True
            if strict:
                raise RuntimeError(
                    f"MUSA build patch {name!r} does not apply to {repo} — the "
                    "pinned vLLM version likely moved. Regenerate the series "
                    "against the new tag."
                )

    if write_stamp and not check_only and not has_conflict and order is None:
        _write_stamp(repo, patches, sdir)
    return results


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Apply the vLLM-MUSA build-time patch series."
    )
    ap.add_argument("repo", help="path to the cloned vLLM checkout (a git repo)")
    ap.add_argument(
        "series_dir", help="dir of .patch files (+ optional `series` manifest)"
    )
    ap.add_argument(
        "--no-strict", action="store_true", help="warn instead of failing on conflict"
    )
    ap.add_argument(
        "--check-only",
        action="store_true",
        help="dry-run: report status without applying",
    )
    a = ap.parse_args(argv)
    results = apply_patch_series(
        Path(a.repo),
        Path(a.series_dir),
        strict=not a.no_strict,
        check_only=a.check_only,
    )
    for name, status in results:
        print(f"{status:16} {name}")
    n_conflict = sum(1 for _, s in results if s == "conflict")
    n_applied = sum(1 for _, s in results if s in ("applied", "would-apply"))
    n_skip = sum(1 for _, s in results if s == "already-applied")
    verb = "would-apply" if a.check_only else "applied"
    print(
        f"--- {n_applied} {verb}, {n_skip} already-applied, {n_conflict} conflict ---"
    )
    return 1 if n_conflict else 0


if __name__ == "__main__":
    sys.exit(main())
