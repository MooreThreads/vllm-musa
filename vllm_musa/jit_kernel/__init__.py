"""MUSA TileLang JIT kernels."""

from __future__ import annotations

from typing import Any

__all__ = [
    "gemma_rmsnorm",
    "rmsnorm",
    "rotary_embedding",
    "topk_sigmoid",
    "topk_softmax",
]


def __getattr__(name: str) -> Any:
    if name in ("gemma_rmsnorm", "rmsnorm"):
        from vllm_musa.jit_kernel.csrc import norm

        return getattr(norm, name)
    if name == "rotary_embedding":
        from vllm_musa.jit_kernel.csrc.rope import rotary_embedding

        return rotary_embedding
    if name in ("topk_sigmoid", "topk_softmax"):
        from vllm_musa.jit_kernel.csrc import topk

        return getattr(topk, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
