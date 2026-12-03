# SPDX-License-Identifier: Apache-2.0
"""Verify the vLLM-Omni image's Python installation."""

import argparse
import json
import shutil
from importlib import machinery, metadata, util
from pathlib import Path
from sysconfig import get_path

from packaging.utils import canonicalize_name
from packaging.version import Version

WORKSPACE = Path("/vllm-workspace")
FOUNDATION = Path("/opt/vllm-omni-foundation.txt")
OMNI_REVISION = Path("/opt/vllm-omni-commit.txt")
OMNI_VERSION = Path("/opt/vllm-omni-version.txt")


def installed_versions() -> dict[str, str]:
    versions = {}
    paths = sorted({get_path("purelib"), get_path("platlib")})
    for dist in metadata.distributions(path=paths):
        name = canonicalize_name(dist.metadata["Name"])
        if name in versions:
            raise ValueError(f"multiple installed distributions for {name}")
        versions[name] = dist.version
    return versions


def sync_shim(source_root: Path, purelib_dir: Path | None = None) -> tuple[Path, Path]:
    src_pkg = source_root / "vllm_musa" / "omni_compat"
    src_pth = source_root / "vllm_musa_omni_compat_pth.py"
    for path in (src_pkg, src_pth):
        if not path.exists():
            raise SystemExit(f"missing shim source: {path}")
    spec = machinery.PathFinder.find_spec("vllm_musa")
    locations = list(spec.submodule_search_locations or []) if spec else []
    if not locations:
        raise SystemExit("vllm_musa is not installed in this interpreter")
    dst_pkg = Path(locations[0]) / "omni_compat"
    if src_pkg.resolve() != dst_pkg.resolve():
        shutil.rmtree(dst_pkg, ignore_errors=True)
        shutil.copytree(src_pkg, dst_pkg, ignore=shutil.ignore_patterns("__pycache__"))
    purelib = purelib_dir if purelib_dir is not None else Path(get_path("purelib"))
    purelib.mkdir(parents=True, exist_ok=True)
    for cached in (purelib / "__pycache__").glob("vllm_musa_omni_compat_pth.*.pyc"):
        cached.unlink()
    dst_pth = purelib / src_pth.name
    if src_pth.resolve() != dst_pth.resolve():
        shutil.copy2(src_pth, dst_pth)
    return dst_pkg, dst_pth


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--snapshot", type=Path)
    modes.add_argument("--write-version", action="store_true")
    modes.add_argument("--sync-shim", type=Path)
    modes.add_argument("--mode", choices=("wheel", "editable"))
    args = parser.parse_args()

    if args.sync_shim:
        dst_pkg, dst_pth = sync_shim(args.sync_shim)
        print(f"synced {dst_pkg} and {dst_pth}")
        return

    if args.write_version:
        import vllm

        base = Version(vllm.__version__)
        revision = OMNI_REVISION.read_text().strip()
        OMNI_VERSION.write_text(f"{base.major}.{base.minor}.0+musa.g{revision[:9]}\n")
        return

    versions = installed_versions()
    if "vllm-musa" not in versions or "vllm" in versions:
        raise SystemExit("Omni expects a bundled vllm-musa base image")
    if "opencv-python-headless" not in versions or "opencv-python" in versions:
        raise SystemExit("Omni expects a single headless OpenCV distribution")

    if args.snapshot:
        if "vllm-omni" in versions:
            raise SystemExit("the base image already has vllm-omni installed")
        args.snapshot.write_text(
            "".join(
                f"{name}=={version}\n" for name, version in sorted(versions.items())
            )
        )
        return

    for line in FOUNDATION.read_text().splitlines():
        name, expected = line.split("==", 1)
        if versions.get(name) != expected:
            raise SystemExit(f"base dependency {line} changed to {versions.get(name)}")

    dist = metadata.distribution("vllm-omni")
    expected_version = OMNI_VERSION.read_text().strip()
    if dist.version != expected_version:
        raise SystemExit(f"expected vllm-omni {expected_version}, got {dist.version}")
    direct_url = json.loads(dist.read_text("direct_url.json") or "{}")
    spec = util.find_spec("vllm_omni")
    if spec is None or spec.origin is None:
        raise SystemExit("vllm_omni is not importable")
    origin = Path(spec.origin).resolve()
    checkout = WORKSPACE / "vllm-omni"
    if args.mode == "editable":
        if not direct_url.get("dir_info", {}).get(
            "editable"
        ) or not origin.is_relative_to(checkout):
            raise SystemExit(
                f"expected editable vllm_omni under {checkout}, found {origin}"
            )
    elif (
        direct_url.get("dir_info", {}).get("editable")
        or not origin.is_relative_to(Path(dist.locate_file("vllm_omni")).resolve())
        or checkout.exists()
        or Path("/src/vllm-omni").exists()
    ):
        raise SystemExit(
            f"expected an installed vllm_omni wheel without a checkout, found {origin}"
        )

    import cv2
    import numpy

    if numpy.__version__.split(".", 1)[0] != "1":
        raise SystemExit(f"expected NumPy 1.x, found {numpy.__version__}")
    if cv2.cvtColor(
        numpy.zeros((2, 2, 3), dtype=numpy.uint8), cv2.COLOR_BGR2RGB
    ).shape != (2, 2, 3):
        raise SystemExit("OpenCV conversion failed")
    print(
        f"PASS {args.mode} vllm-omni={dist.version} "
        f"import={origin} cv2={cv2.__version__}"
    )


if __name__ == "__main__":
    main()
