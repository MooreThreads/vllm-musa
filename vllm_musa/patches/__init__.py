# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Runtime object patches for vLLM compatibility with the MUSA platform.

vLLM source edits are applied at build time via ``vllm_musa/patches/series/``
and ``build_apply.py``. What remains here is runtime-only by nature:

- :func:`apply_object_patches` — explicit in-process object/monkey-patch phase
  (live-object edits with no source-diff form).
- :func:`patch_report` — read-only audit of object patches and their runtime
  execution state, surfaced by ``vllm_collect_env``.
"""

import importlib.util
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

try:
    from vllm.logger import init_logger

    logger = init_logger(__name__)
except ImportError:  # pragma: no cover - offline CI loads this module without vllm
    import logging

    logger = logging.getLogger(__name__)

_STRICT_PATCHES_ENV = "VLLM_MUSA_STRICT_PATCHES"
_object_patches_applied = False
_runtime_results: dict[str, dict] = {}


@dataclass(frozen=True)
class PatchSpec:
    """Declarative metadata for one vLLM-MUSA runtime patch."""

    id: str
    module: str
    file: str
    kind: str  # "source-transform" | "side-effect"
    phase: str = "plugin-load"
    process_scope: str = "disk-persistent"
    required: bool = True
    version_range: str | None = None
    removal_condition: str | None = None
    compat_note: str | None = None


def _strict_patches_enabled() -> bool:
    return os.environ.get(_STRICT_PATCHES_ENV, "0").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _load_patch_spec(
    module_name: str,
    patch_file: Path,
    patch_module: ModuleType | None = None,
) -> PatchSpec:
    """Build the :class:`PatchSpec` for a patch file."""
    pid = patch_file.name
    if pid.endswith(".patch.py"):
        pid = pid[: -len(".patch.py")]
    if patch_module is None:
        patch_module = _load_patch_module(patch_file)
    patches = getattr(patch_module, "PATCHES", []) if patch_module else []
    has_norm = (
        callable(getattr(patch_module, "normalize_source", None))
        if patch_module
        else False
    )
    kind = "source-transform" if (patches or has_norm) else "side-effect"
    scope = "process-local" if kind == "side-effect" else "disk-persistent"

    def _override(name: str, default):
        return getattr(patch_module, name, default) if patch_module else default

    return PatchSpec(
        id=_override("PATCH_ID", pid),
        module=module_name,
        file=patch_file.name,
        kind=kind,
        phase=_override("PATCH_PHASE", "plugin-load"),
        process_scope=scope,
        required=bool(_override("PATCH_REQUIRED", True)),
        version_range=_override("PATCH_VERSION_RANGE", None),
        removal_condition=_override("PATCH_REMOVAL_CONDITION", None),
        compat_note=_override("PATCH_COMPAT_NOTE", None),
    )


def _get_patch_files() -> list[tuple[str, Path]]:
    """Return all ``*.patch.py`` files in deterministic filename order."""
    patches_dir = Path(__file__).parent
    patch_files = []

    for patch_file in sorted(patches_dir.glob("*.patch.py")):
        module_name = patch_file.stem.rsplit(".patch", 1)[0]
        module_name = module_name.replace("__", ".")
        patch_files.append((module_name, patch_file))

    return patch_files


def _load_patch_module(patch_file: Path) -> ModuleType | None:
    """Load a patch module without triggering target-module side effects."""
    spec = importlib.util.spec_from_file_location("patch_config", patch_file)
    if spec is None or spec.loader is None:
        return None

    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
        return module
    except Exception as e:
        logger.warning("Failed to load patch config from %s: %s", patch_file, e)
        return None


def _resolve_module_origin(module_name: str) -> str | None:
    """Resolve a module source file without importing the target module."""
    parts = module_name.split(".")
    if parts and parts[0] == "vllm":
        roots: list[Path] = []
        try:
            root_spec = importlib.util.find_spec("vllm")
        except (ModuleNotFoundError, ImportError):
            root_spec = None
        if root_spec is not None:
            if root_spec.submodule_search_locations:
                roots.extend(Path(p) for p in root_spec.submodule_search_locations)
            elif root_spec.origin is not None:
                roots.append(Path(root_spec.origin).parent)
        for sys_path in sys.path:
            if not sys_path:
                sys_path = os.getcwd()
            candidate_root = Path(sys_path) / "vllm"
            if candidate_root.is_dir():
                roots.append(candidate_root)

        seen: set[Path] = set()
        for root in roots:
            root = root.resolve()
            if root in seen:
                continue
            seen.add(root)
            rel = Path(*parts[1:]) if len(parts) > 1 else Path()
            module_file = (root / rel).with_suffix(".py")
            if module_file.is_file():
                return str(module_file)
            package_file = root / rel / "__init__.py"
            if package_file.is_file():
                return str(package_file)

    try:
        spec = importlib.util.find_spec(module_name)
    except (ModuleNotFoundError, ImportError) as e:
        logger.debug("Module %s not found or has import issues: %s", module_name, e)
        return None
    if spec is None or spec.origin is None:
        logger.debug("Module %s not found, skipping patch", module_name)
        return None
    return spec.origin


def patch_report() -> list[dict]:
    """Read-only status of runtime object patches and their execution state."""
    report: list[dict] = []
    for module_name, patch_file in _get_patch_files():
        runtime = _runtime_results.get(patch_file.name)
        entry: dict = {
            "module": module_name,
            "file": patch_file.name,
            "id": patch_file.name,
            "kind": "unknown",
            "target_resolved": False,
            "status": "unknown",
            "runtime_status": runtime["status"] if runtime else "not-run",
            "phase": "plugin-load",
            "process_scope": "process-local",
            "required": True,
            "version_range": None,
            "removal_condition": None,
        }
        try:
            entry["target_resolved"] = _resolve_module_origin(module_name) is not None
            patch_module = _load_patch_module(patch_file)
            spec = _load_patch_spec(module_name, patch_file, patch_module)
            entry.update(
                id=spec.id,
                kind=spec.kind,
                phase=spec.phase,
                process_scope=spec.process_scope,
                required=spec.required,
                version_range=spec.version_range,
                removal_condition=spec.removal_condition,
            )
            if patch_module is None:
                entry.update(
                    kind="load-failed",
                    status="load-failed",
                    runtime_status="load-failed",
                )
            elif spec.kind == "side-effect":
                has_apply = callable(getattr(patch_module, "apply", None))
                entry["object_patch"] = has_apply
                if runtime is not None and runtime["status"] == "error":
                    entry["status"] = "error"
                    entry["error"] = runtime.get("error", "")
                elif runtime is not None:
                    entry["status"] = runtime["status"]
                else:
                    entry["status"] = "side-effect"
            else:
                entry["status"] = "misplaced-source-patch"
        except Exception as e:
            entry.update(status="error", runtime_status="error", error=str(e))
        entry["is_failure"] = bool(entry.get("required", True)) and entry["status"] in {
            "load-failed",
            "misplaced-source-patch",
            "error",
        }
        report.append(entry)
    return report


def apply_object_patches(force: bool = False) -> list[dict]:
    """Apply explicit in-process object/monkey patches and record execution state.

    When ``VLLM_MUSA_STRICT_PATCHES=1`` is set, raises ``RuntimeError`` if a
    required object patch fails to load or execute.
    """
    global _object_patches_applied
    if _object_patches_applied and not force:
        return []

    strict = _strict_patches_enabled()
    results: list[dict] = []
    for module_name, patch_file in _get_patch_files():
        patch_module = _load_patch_module(patch_file)
        if patch_module is None:
            err_entry = {
                "module": module_name,
                "file": patch_file.name,
                "status": "load-failed",
                "error": f"failed to load {patch_file.name}",
            }
            _runtime_results[patch_file.name] = err_entry
            results.append(err_entry)
            if strict:
                raise RuntimeError(
                    f"Required MUSA object patch failed to load: {patch_file.name}"
                )
            continue

        spec = _load_patch_spec(module_name, patch_file, patch_module)
        apply_fn = getattr(patch_module, "apply", None)
        if not callable(apply_fn):
            skip_entry = {
                "module": module_name,
                "file": patch_file.name,
                "status": "skipped",
            }
            _runtime_results[patch_file.name] = skip_entry
            continue

        entry: dict = {
            "module": module_name,
            "file": patch_file.name,
            "status": "applied",
        }
        try:
            outcome = apply_fn()
            if outcome is False:
                entry["status"] = "skipped"
            else:
                logger.info("Applied object-patch %s", module_name)
        except Exception as e:
            entry.update(status="error", error=str(e))
            if spec.required:
                logger.error(
                    "Failed to apply required object-patch %s: %s", module_name, e
                )
                if strict:
                    _runtime_results[patch_file.name] = entry
                    raise RuntimeError(
                        f"Required MUSA object-patch {module_name} failed: {e}"
                    ) from e
            else:
                logger.warning(
                    "Failed to apply optional object-patch %s: %s", module_name, e
                )
        _runtime_results[patch_file.name] = entry
        results.append(entry)

    _object_patches_applied = True
    return results
