# SPDX-License-Identifier: Apache-2.0
"""The declarative drift table: the one file you edit to support a new vLLM-Omni tree.

vLLM-Omni declares no ``vllm`` requirement, tracks vLLM main, and imports vLLM
internals directly, while vLLM-MUSA pins one immutable vLLM commit per release
branch. When Omni moves ahead of the pin its imports break. Each entry below
records one such break, which vLLM versions it applies to, how it is absorbed,
and the condition that makes the entry dead.

Five kinds, roughly in increasing order of risk:

``RELOCATION``
    The module moved but the symbols are unchanged. The shim serves the new
    module name from the old location. Zero behaviour risk.

``ADAPTER``
    The module and symbol exist, but Omni calls the symbol with an argument the
    pinned signature cannot take, so the call raises ``TypeError`` at runtime
    rather than failing to import. A module in
    :mod:`vllm_musa.omni_compat.adapters` patches the pinned function when its
    module is first imported. Behaviour risk is whatever the adapter's docstring
    argues; when it cannot argue the translation is safe, the row belongs under
    ``CAPABILITY`` instead.

``BACKPORT``
    The symbol does not exist in the pin at all. The backport module implements
    it against pinned APIs. Highest risk: read its docstring before trusting it.

``CAPABILITY``
    Nothing is missing at import time, but a pinned API behaves differently
    under the same name and arity, so an Omni code path that looks fine is
    wrong. The shim cannot fix these by aliasing; the entry names the
    unsupported path so the audit can report it and a smoke can avoid it.

``UNSUPPORTED``
    The pin does not provide the module or symbol, and it is not practical (or
    not useful on MUSA) to synthesize it. The finder never serves these names.
    The entry records the known gap so the fatal audit reports the feature as
    declared unsupported instead of treating it as an unexplained miss.

Entries are data: :mod:`vllm_musa.omni_compat` reads them, the audit in
``tools/check_omni_compat.py`` reports them, and ``tests/test_omni_compat.py``
fails when one is stale. Adding support for a new Omni commit is a new entry
plus a test, never a change to the installer.
"""

from __future__ import annotations

from dataclasses import dataclass, field

RELOCATION = "relocation"
ADAPTER = "adapter"
BACKPORT = "backport"
CAPABILITY = "capability"
UNSUPPORTED = "unsupported"

KINDS = (RELOCATION, ADAPTER, BACKPORT, CAPABILITY, UNSUPPORTED)


@dataclass(frozen=True)
class ShimEntry:
    """One drift item between a vLLM-Omni tree and a pinned vLLM.

    ``applies_to`` is a PEP 440 specifier set matched against the installed
    ``vllm.__version__``; the shim is inert outside it, so a pin bump that
    removes the drift disables the entry without a code change.
    """

    module: str
    """The module name the Omni tree imports."""

    names: tuple[str, ...]
    """Symbols Omni imports from ``module``. An empty tuple on ``UNSUPPORTED``
    declares the module itself absent rather than individual symbols."""

    kind: str
    """One of :data:`KINDS`."""

    applies_to: str
    """PEP 440 specifier set over the installed vLLM version, e.g. ``"<0.37"``."""

    reason: str
    """Why the drift exists, in one line."""

    remove_when: str
    """The condition under which this entry is dead and must be deleted."""

    source: str | None = None
    """``RELOCATION``: the module in the pinned vLLM that holds ``names``."""

    backport: str | None = None
    """``BACKPORT``: module under ``omni_compat.backports`` implementing the missing
    module."""

    adapter: str | None = None
    """``ADAPTER``: module under ``omni_compat.adapters`` patching the pinned module."""

    target: str | None = None
    """``CAPABILITY``: the pinned attribute whose meaning changed."""

    unsupported: tuple[str, ...] = field(default_factory=tuple)
    """``CAPABILITY``/``UNSUPPORTED``: the feature paths not usable on the pin."""

    omni_refs: tuple[str, ...] = field(default_factory=tuple)
    """Omni source files that depend on this entry, for the audit report."""

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(
                f"{self.module}: unknown kind {self.kind!r}, expected one of {KINDS}"
            )
        if self.kind == RELOCATION and not self.source:
            raise ValueError(f"{self.module}: {RELOCATION} needs source=")
        if self.kind == BACKPORT and not self.backport:
            raise ValueError(f"{self.module}: {BACKPORT} needs backport=")
        if self.kind == ADAPTER and not self.adapter:
            raise ValueError(f"{self.module}: {ADAPTER} needs adapter=")
        if self.kind == CAPABILITY:
            if not self.target:
                raise ValueError(f"{self.module}: {CAPABILITY} needs target=")
            if not self.unsupported:
                raise ValueError(f"{self.module}: {CAPABILITY} needs unsupported=")
        if self.kind == UNSUPPORTED and not self.unsupported:
            raise ValueError(f"{self.module}: {UNSUPPORTED} needs unsupported=")
        if self.kind not in (CAPABILITY, UNSUPPORTED) and not self.names:
            raise ValueError(
                f"{self.module}: names= must list the symbols Omni imports"
            )


# --------------------------------------------------------------------------- #
# vLLM-Omni main against the vLLM 0.36.0 pin.
#
# The rows below are the Omni references the pin cannot serve. They are optional
# models/features or non-MUSA platform paths; the audit reports them as declared
# unsupported and the finder never synthesizes them. See docs/omni_compat.md.
# --------------------------------------------------------------------------- #
ENTRIES: tuple[ShimEntry, ...] = (
    ShimEntry(
        module="vllm.v1.cudagraph_dispatcher",
        names=("CudagraphDispatcher",),
        kind=UNSUPPORTED,
        applies_to="<0.37",
        reason=(
            "Omni main's Mammoth MoE cudagraph routing dispatcher imports "
            "CudagraphDispatcher from a vLLM module added after the 0.36.0 pin."
        ),
        remove_when=(
            "the pin provides vllm.v1.cudagraph_dispatcher.CudagraphDispatcher."
        ),
        unsupported=(
            "Mammoth MoE cudagraph routing specialization (optional compilation "
            "path; vllm_omni/cudagraph/moe_routing_dispatcher.py)",
        ),
        omni_refs=("vllm_omni/cudagraph/moe_routing_dispatcher.py",),
    ),
    ShimEntry(
        module="vllm.model_executor.models.minicpmo5_5",
        names=(
            "MiniCPMO5_5",
            "MiniCPMO5_5MultiModalProcessor",
            "MiniCPMO5_5ProcessingInfo",
        ),
        kind=UNSUPPORTED,
        applies_to="<0.37",
        reason=(
            "Omni main registers MiniCPM-o 5.5, whose vLLM model implementation "
            "lives in a module added after the 0.36.0 pin."
        ),
        remove_when=(
            "the pin provides MiniCPMO5_5, MiniCPMO5_5MultiModalProcessor and "
            "MiniCPMO5_5ProcessingInfo in vllm.model_executor.models.minicpmo5_5."
        ),
        unsupported=(
            "MiniCPM-o 5.5 duplex model (optional model; "
            "vllm_omni/model_executor/models/minicpmo_5_5/thinker.py)",
        ),
        omni_refs=("vllm_omni/model_executor/models/minicpmo_5_5/thinker.py",),
    ),
    ShimEntry(
        module="vllm.v1.sample.ops.topk_topp_sampler",
        names=(
            "empty_exponential_noise_like",
            "sample_with_exponential_noise",
        ),
        kind=UNSUPPORTED,
        applies_to="<0.37",
        reason=(
            "vllm_omni/patch.py feature-detects two seeded-sampling helpers that "
            "were added to the sampler after the 0.36.0 pin; the guarded code "
            "falls back to the stock sampler when they are absent."
        ),
        remove_when=(
            "the pin provides both empty_exponential_noise_like and "
            "sample_with_exponential_noise in this module."
        ),
        unsupported=(
            "batched seeded sampling optimization in vllm_omni/patch.py; the "
            "feature gate keeps the stock sampler fallback",
        ),
        omni_refs=("vllm_omni/patch.py",),
    ),
    ShimEntry(
        module="vllm.compilation.monitor",
        names=("cudagraph_capturing_enabled",),
        kind=UNSUPPORTED,
        applies_to="<0.37",
        reason=(
            "The NPU static-shape decode patch reads cudagraph_capturing_enabled, "
            "a vllm.compilation.monitor flag added after the 0.36.0 pin."
        ),
        remove_when=(
            "the pin provides vllm.compilation.monitor.cudagraph_capturing_enabled."
        ),
        unsupported=(
            "NPU ACL-graph static-shape decode path "
            "(vllm_omni/platforms/npu/attention/static_shape_decode.py)",
        ),
        omni_refs=("vllm_omni/platforms/npu/attention/static_shape_decode.py",),
    ),
)


_SERVED_KINDS = (RELOCATION, BACKPORT)


def entries_for_module(module: str) -> ShimEntry | None:
    """The entry whose module the import hook may *provide*, if any.

    Only ``RELOCATION`` and ``BACKPORT``: those modules are absent from the pin.
    An ``ADAPTER`` module exists in the pin and is patched after it loads,
    ``CAPABILITY`` modules exist and are only reported, and an ``UNSUPPORTED``
    module is knowingly absent. Serving any of the last three would shadow
    working pinned code or invent an implementation the pin does not have.
    """
    for entry in ENTRIES:
        if entry.module == module and entry.kind in _SERVED_KINDS:
            return entry
    return None


def importable_entries() -> tuple[ShimEntry, ...]:
    """Entries the import hook can serve as whole modules."""
    return tuple(entry for entry in ENTRIES if entry.kind in _SERVED_KINDS)


def adapter_entries() -> tuple[ShimEntry, ...]:
    """Entries that patch a pinned module after it is imported."""
    return tuple(entry for entry in ENTRIES if entry.kind == ADAPTER)


def capability_entries() -> tuple[ShimEntry, ...]:
    """Entries that record a semantic incompatibility without patching it."""
    return tuple(entry for entry in ENTRIES if entry.kind == CAPABILITY)


def unsupported_entries() -> tuple[ShimEntry, ...]:
    """Entries that record a module or symbol the pin deliberately does not serve."""
    return tuple(entry for entry in ENTRIES if entry.kind == UNSUPPORTED)
