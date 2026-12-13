"""Source and module-drift tripwire contracts for per-window FA3 AOT schedules.

Behavioral coverage lives in `tests/test_flash_attn_scheduler_metadata_kinds.py`
and runs in `offline-series` alongside this source/drift tripwire.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "vllm_musa" / "v1" / "attention" / "backends" / "flash_attn.py"
DRIFT = (
    ROOT
    / "vllm_musa"
    / "patches"
    / "module-drift"
    / "v1.attention.backends.flash_attn.diff"
)


def test_the_model_wide_aot_kill_switch_is_gone() -> None:
    """``_get_sliding_window_configs`` is replaced by per-window layout scanning."""
    assert "_get_sliding_window_configs" not in BACKEND.read_text()


def test_module_drift_tripwire_follows_the_refactor() -> None:
    """The shadow is a tracked copy of upstream; its diff must show the change."""
    diff = DRIFT.read_text()
    assert "_get_attention_window_layouts" in diff
    assert "kind_scheduler_metadata" in diff
    assert all(
        line.startswith("-")
        for line in diff.splitlines()
        if "_get_sliding_window_configs" in line
    )
