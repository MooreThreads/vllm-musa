# SPDX-License-Identifier: Apache-2.0
"""The retained Omni drift framework and the vLLM 0.36 audit surface.

No MUSA hardware and no real vLLM: synthetic ``vllm`` packages are built on
disk, because the behaviour under test is import resolution and AST analysis.
The production table on this branch has only declared-unsupported rows; the
relocation, backport and adapter mechanisms are exercised with synthetic rows so
the framework stays covered.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import subprocess
import sys
import textwrap
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parent.parent

# Imported directly: these modules are stdlib-only by design, so they load
# without torch, torch_musa or vLLM present.
sys.path.insert(0, str(ROOT))
from vllm_musa.omni_compat import table as compat_table  # noqa: E402
from vllm_musa.omni_compat._finder import version_matches  # noqa: E402

PIN_VERSION = "0.36.0"
NEXT_VERSION = "0.37.0"


def _write(path: Path, body: str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(body))


def _make_site(root: Path, version: str = PIN_VERSION) -> Path:
    """A minimal vLLM package; tests add only the modules they exercise."""
    site = root / "site"
    _write(site / "vllm" / "__init__.py", f"__version__ = {version!r}\n")
    return site


def _script(
    body: str,
    *,
    entries: tuple[compat_table.ShimEntry, ...] | None = None,
    adapter_dir: Path | None = None,
    backport_dir: Path | None = None,
) -> str:
    prelude = ""
    if entries is not None:
        prelude += (
            "from vllm_musa.omni_compat.table import ShimEntry\n"
            "from vllm_musa.omni_compat import table as compat_table\n"
            f"compat_table.ENTRIES = {entries!r}\n"
        )
    if adapter_dir is not None:
        prelude += (
            "from vllm_musa.omni_compat import adapters as _adapters\n"
            f"_adapters.__path__.append({str(adapter_dir)!r})\n"
            "import importlib; importlib.invalidate_caches()\n"
        )
    if backport_dir is not None:
        prelude += (
            "from vllm_musa.omni_compat import backports as _backports\n"
            f"_backports.__path__.append({str(backport_dir)!r})\n"
            "import importlib; importlib.invalidate_caches()\n"
        )
    return (
        "import json, sys\n" + prelude + "import vllm_musa.omni_compat as compat\n"
        "compat.install()\n"
        "result = {'installed': compat.is_installed()}\n"
        + textwrap.dedent(body)
        + "\nprint('@@' + json.dumps(result))\n"
    )


def _run(
    site: Path,
    body: str,
    *,
    version: str = PIN_VERSION,
    entries: tuple[compat_table.ShimEntry, ...] | None = None,
    adapter_dir: Path | None = None,
    backport_dir: Path | None = None,
    env_extra: dict | None = None,
) -> dict:
    """Run ``body`` in a fresh interpreter with the hooks installed."""
    script = _script(
        body,
        entries=entries,
        adapter_dir=adapter_dir,
        backport_dir=backport_dir,
    )
    env = {
        "PYTHONPATH": f"{site}:{ROOT}",
        "PATH": "/usr/bin:/bin",
        "VLLM_VERSION": version,
    }
    env.update(env_extra or {})
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    marker = [line for line in proc.stdout.splitlines() if line.startswith("@@")]
    assert marker, f"no result line: {proc.stdout}\n{proc.stderr}"
    return json.loads(marker[-1][2:])


def _run_raw(
    site: Path,
    body: str,
    *,
    version: str = PIN_VERSION,
    entries: tuple[compat_table.ShimEntry, ...] | None = None,
    adapter_dir: Path | None = None,
    backport_dir: Path | None = None,
    env_extra: dict | None = None,
) -> subprocess.CompletedProcess:
    script = _script(
        body,
        entries=entries,
        adapter_dir=adapter_dir,
        backport_dir=backport_dir,
    )
    env = {
        "PYTHONPATH": f"{site}:{ROOT}",
        "PATH": "/usr/bin:/bin",
        "VLLM_VERSION": version,
    }
    env.update(env_extra or {})
    return subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )


def _bootstrap(
    site: Path, body: str, *, version: str = PIN_VERSION, env_extra: dict | None = None
) -> dict:
    """Run the real startup path: the bootstrap attaches the hooks, not this test."""
    script = (
        "import json, sys\n"
        "import vllm_musa_omni_compat_pth  # noqa: F401\n"
        "result = {}\n" + textwrap.dedent(body) + "\nprint('@@' + json.dumps(result))\n"
    )
    env = {
        "PYTHONPATH": f"{site}:{ROOT}",
        "PATH": "/usr/bin:/bin",
        "VLLM_VERSION": version,
    }
    env.update(env_extra or {})
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    marker = [line for line in proc.stdout.splitlines() if line.startswith("@@")]
    assert marker, f"no result line: {proc.stdout}\n{proc.stderr}"
    return json.loads(marker[-1][2:])


def _entry(**kwargs) -> compat_table.ShimEntry:
    defaults = {
        "module": "vllm.v1.test_moved",
        "names": ("Thing",),
        "kind": compat_table.RELOCATION,
        "applies_to": "<0.37",
        "reason": "test drift",
        "remove_when": "the pin provides the moved module",
        "source": "vllm.v1.test_origin",
    }
    defaults.update(kwargs)
    return compat_table.ShimEntry(**defaults)


# --------------------------------------------------------------------------- #
# Table integrity
# --------------------------------------------------------------------------- #
def test_table_contains_only_declared_unsupported_rows():
    """The current table contains only declared-unsupported rows."""
    assert compat_table.ENTRIES
    assert {entry.kind for entry in compat_table.ENTRIES} == {compat_table.UNSUPPORTED}
    assert all(
        version_matches(entry.applies_to, PIN_VERSION) for entry in compat_table.ENTRIES
    )
    assert compat_table.importable_entries() == ()
    assert compat_table.adapter_entries() == ()
    for entry in compat_table.ENTRIES:
        assert entry.names
        assert entry.unsupported


def test_unsupported_entries_are_never_served_as_imports():
    for entry in compat_table.ENTRIES:
        assert compat_table.entries_for_module(entry.module) is None
    assert compat_table.unsupported_entries() == compat_table.ENTRIES
    assert compat_table.capability_entries() == ()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"kind": "not-a-kind"},
        {"kind": compat_table.RELOCATION, "source": None},
        {"kind": compat_table.BACKPORT, "source": None, "backport": None},
        {"kind": compat_table.ADAPTER, "source": None, "adapter": None},
        {"kind": compat_table.CAPABILITY, "names": (), "target": None},
        {"kind": compat_table.CAPABILITY, "names": (), "unsupported": ()},
        {"kind": compat_table.UNSUPPORTED, "unsupported": ()},
    ],
)
def test_malformed_entries_are_rejected(kwargs):
    base = {
        "module": "vllm.bad",
        "names": ("Thing",),
        "kind": compat_table.RELOCATION,
        "applies_to": "<0.37",
        "reason": "r",
        "remove_when": "w",
        "source": "vllm.origin",
        "backport": "backport",
        "adapter": "adapter",
        "target": "Thing.attr",
        "unsupported": ("feature",),
    }
    base.update(kwargs)
    with pytest.raises(ValueError):
        compat_table.ShimEntry(**base)


@pytest.mark.parametrize(
    ("specifier", "version", "expected"),
    [
        ("<0.37", "0.36.0", True),
        ("<0.37", "0.36.1", True),
        ("<0.37", "0.37.0", False),
        ("<0.37", "0.36.0+musa", True),
        ("<0.37", "0.36.0rc1", True),
    ],
)
def test_version_matching(specifier, version, expected):
    assert version_matches(specifier, version) is expected


def test_unsupported_entry_may_declare_an_absent_module():
    entry = _entry(
        module="vllm.v1.test_missing",
        names=(),
        kind=compat_table.UNSUPPORTED,
        source=None,
        unsupported=("optional missing module",),
    )
    assert entry.names == ()


def test_unsupported_paths_are_reported_on_the_current_pin(tmp_path):
    site = _make_site(tmp_path)
    result = _run(
        site,
        """
        import vllm
        import vllm_musa.omni_compat as compat
        result["unsupported"] = list(compat.unsupported_paths())
        result["status_version"] = compat.status()["vllm_version"]
        """,
        version=PIN_VERSION,
    )
    assert result["status_version"] == PIN_VERSION
    assert any("MiniCPM-o 5.5" in path for path in result["unsupported"])


def test_unsupported_paths_are_empty_on_a_newer_pin(tmp_path):
    site = _make_site(tmp_path)
    result = _run(
        site,
        """
        import vllm
        import vllm_musa.omni_compat as compat
        result["unsupported"] = list(compat.unsupported_paths())
        """,
        version=NEXT_VERSION,
    )
    assert result["unsupported"] == []


# --------------------------------------------------------------------------- #
# The retained relocation / backport / adapter mechanisms
# --------------------------------------------------------------------------- #
def test_relocation_serves_the_missing_module(tmp_path):
    site = _make_site(tmp_path)
    _write(site / "vllm" / "v1" / "__init__.py")
    _write(
        site / "vllm" / "v1" / "test_origin.py",
        """
        class Thing:
            value = "moved"
        """,
    )
    result = _run(
        site,
        """
        from vllm.v1.test_moved import Thing
        result["value"] = Thing.value
        result["marker"] = sys.modules["vllm.v1.test_moved"].__vllm_musa_shim__
        """,
        entries=(_entry(),),
    )
    assert result["value"] == "moved"
    assert result["marker"]["kind"] == compat_table.RELOCATION


def test_real_module_always_wins_over_a_relocation_row(tmp_path):
    site = _make_site(tmp_path)
    _write(site / "vllm" / "v1" / "__init__.py")
    _write(
        site / "vllm" / "v1" / "test_origin.py",
        'class Thing:\n    value = "moved"\n',
    )
    _write(
        site / "vllm" / "v1" / "test_moved.py",
        'class Thing:\n    value = "native"\n',
    )
    result = _run(
        site,
        """
        import vllm.v1.test_moved as mod
        result["value"] = mod.Thing.value
        result["shimmed"] = hasattr(mod, "__vllm_musa_shim__")
        """,
        entries=(_entry(),),
    )
    assert result["value"] == "native"
    assert result["shimmed"] is False


def test_out_of_range_version_is_not_served(tmp_path):
    site = _make_site(tmp_path)
    _write(site / "vllm" / "v1" / "__init__.py")
    proc = _run_raw(
        site,
        "from vllm.v1.test_moved import Thing\n",
        version=NEXT_VERSION,
        entries=(_entry(),),
    )
    assert proc.returncode != 0
    assert "No module named 'vllm.v1.test_moved'" in proc.stderr


def test_disable_env_makes_the_framework_inert(tmp_path):
    site = _make_site(tmp_path)
    _write(site / "vllm" / "v1" / "__init__.py")
    proc = _run_raw(
        site,
        "from vllm.v1.test_moved import Thing\n",
        entries=(_entry(),),
        env_extra={"VLLM_MUSA_OMNI_COMPAT": "0"},
    )
    assert proc.returncode != 0
    assert "No module named 'vllm.v1.test_moved'" in proc.stderr


def test_backport_serves_a_missing_module(tmp_path):
    site = _make_site(tmp_path)
    _write(site / "vllm" / "v1" / "__init__.py")
    backports = tmp_path / "test-backports"
    _write(backports / "test_backport.py", "def answer():\n    return 42\n")
    entry = _entry(
        module="vllm.v1.test_backport",
        names=("answer",),
        kind=compat_table.BACKPORT,
        source=None,
        backport="test_backport",
    )
    result = _run(
        site,
        """
        from vllm.v1.test_backport import answer
        result["answer"] = answer()
        result["marker"] = sys.modules["vllm.v1.test_backport"].__vllm_musa_shim__
        """,
        entries=(entry,),
        backport_dir=backports,
    )
    assert result["answer"] == 42
    assert result["marker"]["kind"] == compat_table.BACKPORT


def test_adapter_patches_a_pinned_module(tmp_path):
    site = _make_site(tmp_path)
    _write(site / "vllm" / "v1" / "__init__.py")
    _write(
        site / "vllm" / "v1" / "test_adapter.py",
        "def f(a):\n    return {'adapted': False, 'a': a}\n",
    )
    adapters = tmp_path / "test-adapters"
    _write(
        adapters / "test_adapter.py",
        """
        def _f(*args, **kwargs):
            return {"adapted": True, "args": args, "kwargs": kwargs}

        def apply(module):
            module.f = _f
            return ["f"]

        def is_applied(module):
            return ["f"] if getattr(module, "f", None) is _f else []

        def is_satisfied(module):
            return False
        """,
    )
    entry = _entry(
        module="vllm.v1.test_adapter",
        names=("f",),
        kind=compat_table.ADAPTER,
        source=None,
        adapter="test_adapter",
    )
    result = _run(
        site,
        """
        import vllm.v1.test_adapter as mod
        result["value"] = mod.f(1, extra=2)
        result["marker"] = mod.__vllm_musa_adapted__
        """,
        entries=(entry,),
        adapter_dir=adapters,
    )
    assert result["value"]["adapted"] is True
    assert result["value"]["kwargs"] == {"extra": 2}
    assert result["marker"]["names"] == ["f"]
    assert result["marker"]["stale"] is False

    # The same call fails on the pin when the adapter is absent.
    failed = _run_raw(
        site,
        """
        import vllm.v1.test_adapter as mod
        mod.f(1, extra=2)
        """,
    )
    assert failed.returncode != 0
    assert "TypeError" in failed.stderr


def test_a_stale_relocation_fails_loudly(tmp_path):
    """A relocation row whose source lacks a declared symbol must fail import."""
    site = _make_site(tmp_path)
    _write(site / "vllm" / "v1" / "__init__.py")
    _write(site / "vllm" / "v1" / "test_origin.py", "class Other:\n    pass\n")
    entry = _entry(
        module="vllm.v1.test_moved",
        names=("ThisSymbolDoesNotExist",),
        source="vllm.v1.test_origin",
    )
    proc = _run_raw(
        site,
        "from vllm.v1.test_moved import ThisSymbolDoesNotExist\n",
        entries=(entry,),
    )
    assert proc.returncode != 0
    assert "table entry is stale" in proc.stderr


def test_an_adapter_that_patches_nothing_fails_the_import(tmp_path):
    """An adapter matching nothing must fail loudly, not silently no-op."""
    site = _make_site(tmp_path)
    _write(site / "vllm" / "v1" / "__init__.py")
    _write(site / "vllm" / "v1" / "test_adapter.py", "def f(a):\n    return a\n")
    adapters = tmp_path / "test-adapters"
    _write(
        adapters / "test_adapter.py",
        "def apply(module):\n    return []\n",
    )
    entry = _entry(
        module="vllm.v1.test_adapter",
        names=("f",),
        kind=compat_table.ADAPTER,
        source=None,
        adapter="test_adapter",
    )
    proc = _run_raw(
        site,
        "import vllm.v1.test_adapter\n",
        entries=(entry,),
        adapter_dir=adapters,
    )
    assert proc.returncode != 0
    assert "patched nothing" in proc.stderr


def test_a_satisfied_adapter_does_not_break_the_import(tmp_path):
    """A pin that already has the new shape is stale, but still importable."""
    site = _make_site(tmp_path)
    _write(site / "vllm" / "v1" / "__init__.py")
    _write(
        site / "vllm" / "v1" / "test_adapter.py",
        "def f(a, new=False):\n    return (a, new)\n",
    )
    adapters = tmp_path / "test-adapters"
    _write(
        adapters / "test_adapter.py",
        """
        def apply(module):
            return []

        def is_satisfied(module):
            return True
        """,
    )
    entry = _entry(
        module="vllm.v1.test_adapter",
        names=("f",),
        kind=compat_table.ADAPTER,
        source=None,
        adapter="test_adapter",
    )
    result = _run(
        site,
        """
        import vllm.v1.test_adapter as mod
        result["value"] = list(mod.f(1, new=True))
        result["marker"] = mod.__vllm_musa_adapted__
        """,
        entries=(entry,),
        adapter_dir=adapters,
    )
    assert result["value"] == [1, True]
    assert result["marker"]["names"] == []
    assert result["marker"]["stale"] is True


def test_adapter_warns_when_the_module_was_already_imported(tmp_path):
    """Installing too late cannot work, and must say so rather than look fine."""
    site = _make_site(tmp_path)
    _write(site / "vllm" / "v1" / "__init__.py")
    _write(site / "vllm" / "v1" / "test_adapter.py", "def f(a):\n    return a\n")
    adapters = tmp_path / "test-adapters"
    _write(
        adapters / "test_adapter.py",
        "def apply(module):\n    return []\n",
    )
    script = textwrap.dedent(
        """
        import logging
        logging.basicConfig(level=logging.WARNING)
        from vllm_musa.omni_compat import table
        table.ENTRIES = (
            table.ShimEntry(
                module="vllm.v1.test_adapter",
                names=("f",),
                kind=table.ADAPTER,
                source=None,
                adapter="test_adapter",
                applies_to="<0.37",
                reason="fixture",
                remove_when="fixture",
            ),
        )
        import vllm.v1.test_adapter  # before the shim: too late
        import vllm_musa.omni_compat as compat
        compat.install()
        """
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env={
            "PYTHONPATH": f"{site}:{ROOT}",
            "PATH": "/usr/bin:/bin",
            "VLLM_VERSION": PIN_VERSION,
        },
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    assert "already imported" in proc.stderr


# --------------------------------------------------------------------------- #
# Hook lifecycle and the startup path
# --------------------------------------------------------------------------- #
def test_install_is_idempotent_and_reversible(tmp_path):
    site = _make_site(tmp_path)
    result = _run(
        site,
        """
        import vllm_musa.omni_compat as compat
        compat.install()
        compat.install()
        result["serve_hooks"] = sum(
            1 for f in sys.meta_path if type(f).__name__ == "OmniCompatFinder"
        )
        result["adapt_hooks"] = sum(
            1 for f in sys.meta_path if type(f).__name__ == "OmniAdapterFinder"
        )
        result["adapt_first"] = type(sys.meta_path[0]).__name__ == "OmniAdapterFinder"
        result["serve_last"] = type(sys.meta_path[-1]).__name__ == "OmniCompatFinder"
        result["removed"] = compat.uninstall()
        result["after"] = compat.is_installed()
        """,
    )
    assert result["serve_hooks"] == 1
    assert result["adapt_hooks"] == 1
    assert result["adapt_first"] is True
    assert result["serve_last"] is True
    assert result["removed"] == 2
    assert result["after"] is False


def test_uninstall_also_removes_the_startup_hooks(tmp_path):
    site = _make_site(tmp_path)
    result = _bootstrap(
        site,
        """
        import vllm_musa.omni_compat as compat
        result["before"] = compat.is_installed()
        result["hooks_before"] = compat.active_hooks()
        result["removed"] = compat.uninstall()
        result["after"] = compat.is_installed()
        result["hooks_after"] = compat.active_hooks()
        """,
    )
    assert result["before"] is True
    assert result["hooks_before"] == {"serve": True, "adapt": True, "startup": True}
    assert result["removed"] == 2
    assert result["after"] is False
    assert result["hooks_after"] == {"serve": False, "adapt": False, "startup": False}


def test_hook_positions_are_the_contract(tmp_path):
    site = _make_site(tmp_path)
    result = _run(
        site,
        """
        result["is_last"] = type(sys.meta_path[-1]).__name__ == "OmniCompatFinder"
        result["adapter_is_first"] = (
            type(sys.meta_path[0]).__name__ == "OmniAdapterFinder"
        )
        """,
    )
    assert result["is_last"] is True
    assert result["adapter_is_first"] is True


def test_bootstrap_imports_nothing_heavy(tmp_path):
    """The .pth runs in every interpreter, so it must not import torch/vllm."""
    site = _make_site(tmp_path)
    script = textwrap.dedent(
        """
        import json, sys
        import vllm_musa_omni_compat_pth  # noqa: F401
        heavy = sorted(
            m for m in sys.modules
            if m.split(".")[0] in
            {"torch", "vllm", "numpy", "torch_musa", "torchada", "vllm_musa"}
        )
        print("@@" + json.dumps({
            "heavy": heavy,
            "installed": sum(
                1 for f in sys.meta_path
                if type(f).__name__ == "OmniCompatPathFinder"
            ),
            "is_last": type(sys.meta_path[-1]).__name__ == "OmniCompatPathFinder",
            "is_first": type(sys.meta_path[0]).__name__ == "OmniCompatPathFinder",
        }))
        """
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env={"PYTHONPATH": f"{site}:{ROOT}", "PATH": "/usr/bin:/bin"},
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    result = json.loads(
        [ln for ln in proc.stdout.splitlines() if ln.startswith("@@")][-1][2:]
    )
    assert result["heavy"] == []
    assert result["installed"] == 2
    assert result["is_last"] is True
    assert result["is_first"] is True


def test_bootstrap_reads_the_table_not_a_hardcoded_list():
    import vllm_musa_omni_compat_pth as boot

    package_dir = boot._package_dir()
    assert package_dir is not None
    table = boot._load_by_path("_table_fixture", f"{package_dir}/table.py")
    assert frozenset(e.module for e in table.importable_entries()) == frozenset(
        e.module for e in compat_table.importable_entries()
    )
    assert frozenset(e.module for e in table.adapter_entries()) == frozenset(
        e.module for e in compat_table.adapter_entries()
    )
    assert frozenset(e.module for e in table.unsupported_entries()) == frozenset(
        e.module for e in compat_table.unsupported_entries()
    )


def test_bootstrap_respects_the_disable_env(tmp_path):
    site = _make_site(tmp_path)
    result = _bootstrap(
        site,
        """
        import sys
        import vllm_musa_omni_compat_pth as boot
        result["hooks"] = sum(
            1 for f in sys.meta_path
            if type(f).__name__ == "OmniCompatPathFinder"
        )
        result["install"] = boot.install()
        """,
        env_extra={"VLLM_MUSA_OMNI_COMPAT": "0"},
    )
    assert result["hooks"] == 0
    assert result["install"] is False


def test_pth_roundtrip(tmp_path):
    purelib = tmp_path / "site-packages"
    purelib.mkdir()
    out = subprocess.run(
        [
            sys.executable,
            "-m",
            "vllm_musa.omni_compat",
            "install-pth",
            "--purelib",
            str(purelib),
        ],
        capture_output=True,
        text=True,
        env={"PYTHONPATH": str(ROOT), "PATH": "/usr/bin:/bin"},
        timeout=120,
    )
    assert out.returncode == 0, out.stderr
    written = list(purelib.glob("*.pth"))
    assert len(written) == 1
    assert written[0].read_text().startswith("import ")
    assert "omni_compat" in written[0].read_text()
    out = subprocess.run(
        [
            sys.executable,
            "-m",
            "vllm_musa.omni_compat",
            "remove-pth",
            "--purelib",
            str(purelib),
        ],
        capture_output=True,
        text=True,
        env={"PYTHONPATH": str(ROOT), "PATH": "/usr/bin:/bin"},
        timeout=120,
    )
    assert out.returncode == 0, out.stderr
    assert list(purelib.glob("*.pth")) == []


def test_pth_line_is_processed_and_installs_the_startup_hook(tmp_path):
    site = _make_site(tmp_path)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "vllm_musa.omni_compat",
            "install-pth",
            "--purelib",
            str(site),
        ],
        capture_output=True,
        text=True,
        env={"PYTHONPATH": str(ROOT), "PATH": "/usr/bin:/bin"},
        timeout=120,
        check=True,
    )
    probe = textwrap.dedent(f"""
        import json, site, sys
        site.addsitedir({str(site)!r})
        from vllm_musa.omni_compat import active_hooks
        print("@@" + json.dumps({{
            "hooks": active_hooks(),
            "bootstrap": "vllm_musa_omni_compat_pth" in sys.modules,
        }}))
        """)
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        env={
            "PYTHONPATH": f"{site}:{ROOT}",
            "PATH": "/usr/bin:/bin",
            "VLLM_VERSION": PIN_VERSION,
        },
        timeout=120,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    payload = json.loads(
        [ln for ln in proc.stdout.splitlines() if ln.startswith("@@")][-1][2:]
    )
    assert payload["bootstrap"] is True
    assert payload["hooks"]["startup"] is True
    assert payload["hooks"]["serve"] and payload["hooks"]["adapt"]


def test_install_pth_reports_a_target_that_does_not_activate(tmp_path):
    out = subprocess.run(
        [
            sys.executable,
            "-m",
            "vllm_musa.omni_compat",
            "install-pth",
            "--purelib",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        env={"PYTHONPATH": str(ROOT), "PATH": "/usr/bin:/bin"},
        timeout=300,
    )
    assert out.returncode == 0, out.stderr
    assert "warning:" in out.stderr and "did not activate" in out.stderr
    assert "verified:" not in out.stdout


@pytest.mark.parametrize(
    ("stdout", "stderr", "returncode", "expected", "in_detail"),
    [
        ('{"startup": true, "serve": true, "adapt": true}', "", 0, True, ""),
        ('{"startup": false, "serve": false, "adapt": false}', "", 0, False, "startup"),
        ("not json", "", 0, False, "unreadable"),
        ("", "Traceback: boom", 1, False, "boom"),
    ],
)
def test_startup_probe_reads_the_fresh_interpreter(
    monkeypatch, stdout, stderr, returncode, expected, in_detail
):
    import subprocess as sp

    from vllm_musa.omni_compat import __main__ as cli

    def fake_run(argv, **kwargs):
        return sp.CompletedProcess(argv, returncode, stdout=stdout, stderr=stderr)

    monkeypatch.setattr(cli.subprocess, "run", fake_run)
    ok, detail = cli._startup_hook_comes_up()
    assert ok is expected
    if expected:
        assert detail == ""
    else:
        assert in_detail in detail


# --------------------------------------------------------------------------- #
# The audit tool
# --------------------------------------------------------------------------- #
def _load_audit_tool():
    spec = importlib.util.spec_from_file_location(
        "_check_omni_compat", ROOT / "tools" / "check_omni_compat.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _load_verify_shim():
    spec = importlib.util.spec_from_file_location(
        "_verify_shim", ROOT / "docker" / "omni" / "verify_shim.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class _Table:
    """A table view over synthetic entries, for isolated audit tests."""

    RELOCATION = compat_table.RELOCATION
    ADAPTER = compat_table.ADAPTER
    BACKPORT = compat_table.BACKPORT
    CAPABILITY = compat_table.CAPABILITY
    UNSUPPORTED = compat_table.UNSUPPORTED

    def __init__(self, entries):
        self.ENTRIES = tuple(entries)

    def importable_entries(self):
        return tuple(
            e for e in self.ENTRIES if e.kind in (self.RELOCATION, self.BACKPORT)
        )

    def adapter_entries(self):
        return tuple(e for e in self.ENTRIES if e.kind == self.ADAPTER)

    def capability_entries(self):
        return tuple(e for e in self.ENTRIES if e.kind == self.CAPABILITY)

    def unsupported_entries(self):
        return tuple(e for e in self.ENTRIES if e.kind == self.UNSUPPORTED)


class _BlindTable:
    """A table with no answers, to prove the pass finds the drift on its own."""

    RELOCATION = compat_table.RELOCATION
    importable_entries = staticmethod(lambda: ())
    adapter_entries = staticmethod(lambda: ())
    capability_entries = staticmethod(lambda: ())
    unsupported_entries = staticmethod(lambda: ())


def _write_omni_import(root: Path, module: str, name: str) -> None:
    _write(root / "vllm_omni" / "__init__.py")
    _write(
        root / "vllm_omni" / "consumer.py",
        f"from {module} import {name}\n",
    )


def test_imports_pass_declares_unsupported_and_guards(tmp_path):
    tool = _load_audit_tool()
    index = tool.VllmIndex(
        root=tmp_path,
        version=PIN_VERSION,
        modules={"vllm.feature": set()},
    )
    entry = compat_table.ShimEntry(
        module="vllm.feature",
        names=("Missing",),
        kind=compat_table.UNSUPPORTED,
        applies_to="<0.37",
        reason="optional",
        remove_when="the pin provides it",
        unsupported=("optional feature",),
    )
    table = _Table((entry,))
    missing = tool.OmniImport("vllm.feature", "Missing", "omni.py", 1, False)
    guarded = tool.OmniImport(
        "vllm.feature", "Guarded", "omni.py", 2, False, import_error_guarded=True
    )
    result = tool.audit_imports([missing, guarded], index, table)
    assert result["status"] == "pass"
    assert result["blocking"] == 0
    assert [r["name"] for r in result["declared_unsupported"]] == ["Missing"]
    assert [r["name"] for r in result["unshimmed"]] == ["Guarded"]

    # The declaration is version-gated: a newer pin re-opens the question.
    newer = tool.VllmIndex(
        root=tmp_path, version=NEXT_VERSION, modules={"vllm.feature": set()}
    )
    assert tool.audit_imports([missing], newer, table)["status"] == "fail"


def test_collect_imports_marks_try_except_guards(tmp_path):
    tool = _load_audit_tool()
    root = tmp_path / "omni"
    _write(root / "vllm_omni" / "__init__.py")
    _write(
        root / "vllm_omni" / "optional.py",
        """
        try:
            from vllm.missing import guarded
        except ImportError:
            guarded = None
        from vllm.missing import unguarded
        """,
    )
    imports = {item.name: item for item in tool.collect_omni_imports(root)}
    assert imports["guarded"].import_error_guarded is True
    assert imports["unguarded"].import_error_guarded is False


def test_collect_attributes_ignores_stores_and_deletes(tmp_path):
    tool = _load_audit_tool()
    root = tmp_path / "omni"
    _write(root / "vllm_omni" / "__init__.py")
    _write(
        root / "vllm_omni" / "consumer.py",
        """
        import vllm.something as mod
        mod.written = 1
        value = mod.read
        del mod.deleted
        """,
    )
    uses = tool.collect_module_attribute_uses(root)
    assert [use["attr"] for use in uses] == ["read"]


def test_imports_pass_checks_the_relocation_source(tmp_path):
    tool = _load_audit_tool()
    entry = _entry(
        module="vllm.v1.test_moved",
        names=("in_table",),
        source="vllm.v1.test_origin",
    )
    table = _Table((entry,))
    source = "vllm.v1.test_origin"
    index = tool.VllmIndex(
        root=tmp_path,
        version=PIN_VERSION,
        modules={source: {"in_table"}},
    )
    item = tool.OmniImport("vllm.v1.test_moved", "in_table", "omni.py", 1, False)
    assert tool.audit_imports([item], index, table)["status"] == "pass"

    index.modules[source].add("not_in_the_table")
    item = tool.OmniImport(
        "vllm.v1.test_moved", "not_in_the_table", "omni.py", 1, False
    )
    assert tool.audit_imports([item], index, table)["status"] == "pass"

    item = tool.OmniImport("vllm.v1.test_moved", "missing", "omni.py", 1, False)
    result = tool.audit_imports([item], index, table)
    assert result["status"] == "fail"
    assert result["blocking"] == 1
    assert [r["name"] for r in result["unshimmed"]] == ["missing"]


def test_imports_pass_counts_an_adapter_as_coverage(tmp_path):
    tool = _load_audit_tool()
    entry = _entry(
        module="vllm.v1.test_adapter",
        names=("Added",),
        kind=compat_table.ADAPTER,
        source=None,
        adapter="test_adapter",
    )
    index = tool.VllmIndex(
        root=tmp_path,
        version=PIN_VERSION,
        modules={"vllm.v1.test_adapter": set()},
    )
    item = tool.OmniImport("vllm.v1.test_adapter", "Added", "omni.py", 1, False)
    result = tool.audit_imports([item], index, _Table((entry,)))
    assert result["status"] == "pass"
    assert result["shimmed"][0]["shim"]["adapter"] == "test_adapter"


def test_staleness_reports_a_pin_that_now_provides_the_unsupported_symbol(tmp_path):
    tool = _load_audit_tool()
    entry = compat_table.ShimEntry(
        module="vllm.feature",
        names=("Present", "StillMissing"),
        kind=compat_table.UNSUPPORTED,
        applies_to="<0.37",
        reason="optional",
        remove_when="the pin provides it",
        unsupported=("optional feature",),
    )
    table = _Table((entry,))
    partial = tool.VllmIndex(
        root=tmp_path,
        version=PIN_VERSION,
        modules={"vllm.feature": {"Present"}},
    )
    assert tool.audit_staleness(partial, table)["active"]
    complete = tool.VllmIndex(
        root=tmp_path,
        version=PIN_VERSION,
        modules={"vllm.feature": {"Present", "StillMissing"}},
    )
    result = tool.audit_staleness(complete, table)
    assert result["status"] == "fail"
    assert result["stale"][0]["kind"] == compat_table.UNSUPPORTED


@pytest.mark.parametrize(
    ("names", "name"),
    [
        ((), None),
        ((), "Dummy"),
        (("Dummy",), None),
        (("Dummy",), "Dummy"),
    ],
)
def test_imports_pass_declares_an_absent_module(tmp_path, names, name):
    tool = _load_audit_tool()
    entry = compat_table.ShimEntry(
        module="vllm.missing",
        names=names,
        kind=compat_table.UNSUPPORTED,
        applies_to="<0.37",
        reason="optional module",
        remove_when="the pin provides vllm.missing",
        unsupported=("optional missing module",),
    )
    table = _Table((entry,))
    index = tool.VllmIndex(root=tmp_path, version=PIN_VERSION, modules={"vllm": set()})
    item = tool.OmniImport("vllm.missing", name, "omni.py", 1, False)
    result = tool.audit_imports([item], index, table)
    assert result["status"] == "pass"
    assert result["declared_unsupported"][0]["name"] is name


def test_a_named_unsupported_row_does_not_cover_an_unlisted_symbol(tmp_path):
    tool = _load_audit_tool()
    entry = compat_table.ShimEntry(
        module="vllm.missing",
        names=("Dummy",),
        kind=compat_table.UNSUPPORTED,
        applies_to="<0.37",
        reason="optional symbol",
        remove_when="the pin provides vllm.missing.Dummy",
        unsupported=("optional missing symbol",),
    )
    table = _Table((entry,))
    index = tool.VllmIndex(root=tmp_path, version=PIN_VERSION, modules={"vllm": set()})
    item = tool.OmniImport("vllm.missing", "Other", "omni.py", 1, False)
    result = tool.audit_imports([item], index, table)
    assert result["status"] == "fail"
    assert result["unshimmed"][0]["name"] == "Other"


def test_staleness_reports_a_pin_that_now_provides_an_unsupported_module(tmp_path):
    tool = _load_audit_tool()
    entry = compat_table.ShimEntry(
        module="vllm.missing",
        names=(),
        kind=compat_table.UNSUPPORTED,
        applies_to="<0.37",
        reason="optional module",
        remove_when="the pin provides vllm.missing",
        unsupported=("optional missing module",),
    )
    table = _Table((entry,))
    missing = tool.VllmIndex(
        root=tmp_path, version=PIN_VERSION, modules={"vllm": set()}
    )
    assert tool.audit_staleness(missing, table)["status"] == "pass"
    present = tool.VllmIndex(
        root=tmp_path,
        version=PIN_VERSION,
        modules={"vllm": set(), "vllm.missing": set()},
    )
    result = tool.audit_staleness(present, table)
    assert result["status"] == "fail"
    assert result["stale"][0]["module"] == "vllm.missing"


def test_main_passes_declared_unsupported_gaps(tmp_path, capsys, monkeypatch):
    tool = _load_audit_tool()
    pin = tmp_path / "pin" / "vllm"
    _write(pin / "__init__.py", f"__version__ = {PIN_VERSION!r}\n")
    omni = tmp_path / "omni"
    _write_omni_import(omni, "vllm.feature", "Missing")
    entry = compat_table.ShimEntry(
        module="vllm.feature",
        names=("Missing",),
        kind=compat_table.UNSUPPORTED,
        applies_to="<0.37",
        reason="optional",
        remove_when="the pin provides it",
        unsupported=("optional feature",),
    )
    monkeypatch.setattr(tool, "load_shim_table", lambda: _Table((entry,)))
    report = tmp_path / "report.json"
    code = tool.main(
        [
            "--omni-root",
            str(omni),
            "--vllm-root",
            str(pin),
            "--vllm-version",
            PIN_VERSION,
            "--report",
            str(report),
        ]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "DECLARED vllm.feature.Missing" in out
    assert "[verdict]   PASS" in out
    payload = json.loads(report.read_text())
    assert payload["imports"]["status"] == "pass"
    assert len(payload["imports"]["declared_unsupported"]) == 1
    assert payload["unsupported"] == ["optional feature"]


def test_package_dir_resolves_from_either_spelling(tmp_path, capsys):
    tool = _load_audit_tool()
    package = tmp_path / "pkg" / "vllm"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    assert tool._resolve_package_dir(package, "--vllm-root") == package
    assert tool._resolve_package_dir(package.parent, "--vllm-root") == package
    assert "is a source root" in capsys.readouterr().out
    empty = tmp_path / "empty"
    empty.mkdir()
    assert tool._resolve_package_dir(empty, "--target-vllm") is None
    assert "--target-vllm" in capsys.readouterr().err


def test_audit_tool_refuses_a_root_that_holds_no_omni(tmp_path, capsys):
    tool = _load_audit_tool()
    assert tool.main(["--omni-root", str(tmp_path)]) == 2
    assert "does not contain vllm_omni/" in capsys.readouterr().err


def _call_fixture(tmp_path: Path, pin_body: str, omni_body: str) -> tuple:
    tool = _load_audit_tool()
    pin = tmp_path / "pin" / "vllm"
    _write(pin / "__init__.py", f"__version__ = {PIN_VERSION!r}\n")
    _write(pin / "v1" / "__init__.py")
    _write(pin / "v1" / "sample" / "__init__.py")
    _write(pin / "v1" / "sample" / "ops" / "__init__.py")
    _write(pin / "v1" / "sample" / "ops" / "topk_topp_sampler.py", pin_body)
    omni = tmp_path / "omni"
    _write(omni / "vllm_omni" / "__init__.py")
    _write(omni / "vllm_omni" / "talker.py", omni_body)
    tool.OMNI_ROOT = omni
    index = tool.VllmIndex.build(pin, PIN_VERSION)
    return tool, tool.collect_omni_imports(omni), index, omni


def test_call_pass_finds_a_keyword_the_pin_cannot_take(tmp_path):
    tool, omni_imports, index, omni = _call_fixture(
        tmp_path,
        "def apply_top_k_top_p(logits, k, p):\n    return logits\n",
        "from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p\n"
        "def sample(logits):\n"
        "    return apply_top_k_top_p(logits, None, None, has_topp_only_rows=True)\n",
    )
    blind = tool.audit_calls(omni_imports, index, _BlindTable, omni)
    assert blind["status"] == "fail"
    assert [o["symbol"] for o in blind["offences"]] == [
        "vllm.v1.sample.ops.topk_topp_sampler.apply_top_k_top_p"
    ]
    assert blind["offences"][0]["omni_calls"][0]["unknown_keywords"] == [
        "has_topp_only_rows"
    ]

    entry = _entry(
        module="vllm.v1.sample.ops.topk_topp_sampler",
        names=("apply_top_k_top_p",),
        kind=compat_table.ADAPTER,
        source=None,
        adapter="test_adapter",
    )
    assert tool.audit_calls(omni_imports, index, _Table((entry,)), omni)["status"] == (
        "pass"
    )


def test_call_pass_does_not_flag_a_typeerror_guarded_fallback(tmp_path):
    pin_body = "def apply_top_k_top_p(logits, k, p):\n    return logits\n"
    call = "apply_top_k_top_p(logits, None, None, has_topp_only_rows=True)"
    guarded = (
        "from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p\n"
        "def sample(logits):\n"
        "    try:\n"
        f"        return {call}\n"
        "    except TypeError:\n"
        "        return apply_top_k_top_p(logits, None, None)\n"
    )
    tool, omni_imports, index, omni = _call_fixture(tmp_path, pin_body, guarded)
    assert tool.audit_calls(omni_imports, index, _BlindTable, omni)["status"] == "pass"
    broad = guarded.replace("except TypeError:", "except Exception:")
    tool, omni_imports, index, omni = _call_fixture(tmp_path / "b", pin_body, broad)
    assert tool.audit_calls(omni_imports, index, _BlindTable, omni)["status"] == "fail"


def test_a_skipped_semantics_pass_says_so_in_the_verdict(tmp_path, capsys):
    tool, _, _, omni = _call_fixture(
        tmp_path,
        "def apply_top_k_top_p(logits, k, p):\n    return logits\n",
        "import vllm\n",
    )
    pin = tmp_path / "pin" / "vllm"
    report = tmp_path / "report.json"
    assert (
        tool.main(
            [
                "--omni-root",
                str(omni),
                "--vllm-root",
                str(pin),
                "--vllm-version",
                PIN_VERSION,
                "--report",
                str(report),
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "[verdict]   PASS (imports, attributes, calls, staleness;" in out
    assert "semantics not compared" in out
    payload = json.loads(report.read_text())
    assert payload["coverage"] == ["imports", "attributes", "calls", "staleness"]
    assert payload["semantics"]["status"] == "skipped"


def test_a_breaking_call_fails_the_verdict_and_the_exit_code(tmp_path, capsys):
    tool = _load_audit_tool()
    pin = tmp_path / "pin" / "vllm"
    _write(pin / "__init__.py", f"__version__ = {PIN_VERSION!r}\n")
    _write(pin / "ranges.py", "def build_ranges(a):\n    return a\n")
    omni = tmp_path / "omni"
    _write(omni / "vllm_omni" / "__init__.py")
    _write(
        omni / "vllm_omni" / "stage.py",
        """
        from vllm.ranges import build_ranges

        def run():
            return build_ranges(1, span_pad=2)
        """,
    )
    report = tmp_path / "report.json"
    code = tool.main(
        [
            "--omni-root",
            str(omni),
            "--vllm-root",
            str(pin),
            "--vllm-version",
            PIN_VERSION,
            "--report",
            str(report),
        ]
    )
    assert code == 1
    out = capsys.readouterr().out
    assert "BREAKS   vllm.ranges.build_ranges" in out
    assert "[verdict]   FAIL" in out
    payload = json.loads(report.read_text())
    assert payload["verdict"] == "fail"
    assert payload["calls"]["status"] == "fail"


# --------------------------------------------------------------------------- #
# The image-install helpers
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "message, device",
    [
        ("MUSA driver initialization failed", True),
        ("No MUSA runtime is available", True),
        ("you might not have a Mthreads GPU", True),
        ("No module named 'vllm.entrypoints.common.cli_args'", False),
        ("cannot import name 'get_global_kv_cache_groups'", False),
        ("MUSA", False),
    ],
)
def test_driverless_skips_a_device_failure_and_nothing_else(message, device):
    assert _load_verify_shim()._needs_a_device(RuntimeError(message)) is device


@pytest.mark.parametrize("mode", ["explicit", "import", "no-op"])
def test_verify_shim_checks_the_live_sampler_binding(monkeypatch, mode):
    def upstream_apply(logits, k, p):
        return "upstream"

    def musa_apply(logits, k, p):
        return "musa"

    sampler = ModuleType("vllm.v1.sample.ops.topk_topp_sampler")
    sampler.apply_top_k_top_p = upstream_apply
    musa_sampler = ModuleType("vllm_musa.v1.sample.topk_topp_sampler")
    musa_sampler._apply_top_k_top_p = musa_apply
    calls = []

    def install_hooks():
        calls.append(True)
        if mode != "no-op":
            sampler.apply_top_k_top_p = musa_apply

    musa_sampler.install_hooks = install_hooks
    monkeypatch.setitem(sys.modules, sampler.__name__, sampler)
    monkeypatch.setitem(sys.modules, musa_sampler.__name__, musa_sampler)
    if mode == "import":
        sampler.apply_top_k_top_p = musa_apply

    verify = _load_verify_shim()
    if mode == "no-op":
        with pytest.raises(RuntimeError, match="did not bind the MUSA"):
            verify._exercise_sampler_rebind(musa_sampler.__name__)
    else:
        verify._exercise_sampler_rebind(musa_sampler.__name__)
        assert sampler.apply_top_k_top_p is musa_apply
    assert len(calls) == (0 if mode == "import" else 1)


def test_sync_shim_replaces_stale_base_wheel_shim(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "_omni_verify_install", ROOT / "docker" / "omni" / "verify_install.py"
    )
    verify_install = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(verify_install)

    site_dir = tmp_path / "site"
    stale_pkg = site_dir / "vllm_musa" / "omni_compat"
    _write(site_dir / "vllm_musa" / "__init__.py", "raise RuntimeError('imported')\n")
    _write(stale_pkg / "table.py", "ENTRIES = ()\n")
    _write(stale_pkg / "obsolete.py", "DEAD = True\n")
    _write(stale_pkg / "__pycache__" / "table.cpython-312.pyc", "stale")
    _write(site_dir / "vllm_musa_omni_compat_pth.py", "# old bootstrap\n")
    _write(
        site_dir / "__pycache__" / "vllm_musa_omni_compat_pth.cpython-312.pyc",
        "stale",
    )
    monkeypatch.syspath_prepend(str(site_dir))
    importlib.invalidate_caches()
    dst_pkg, dst_pth = verify_install.sync_shim(ROOT, purelib_dir=site_dir)
    assert dst_pkg == stale_pkg
    assert dst_pth == site_dir / "vllm_musa_omni_compat_pth.py"
    assert not (stale_pkg / "obsolete.py").exists()
    assert not (stale_pkg / "__pycache__").exists()
    assert "cudagraph_dispatcher" in (stale_pkg / "table.py").read_text()
    assert dst_pth.read_text() == (ROOT / "vllm_musa_omni_compat_pth.py").read_text()
    assert not list((site_dir / "__pycache__").glob("vllm_musa_omni_compat_pth.*.pyc"))
