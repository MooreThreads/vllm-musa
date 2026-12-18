"""MATE Mega dispatch limits shared by warmup and execution."""

from .types import OptimizationFeature

MEGA_MHC_ENABLED = False
MEGA_MHC = OptimizationFeature.DEEPSEEK_V41_MEGA_MHC
MEGA_MHC_MIN_TOKENS = 257
MEGA_MHC_STREAMS = 4
MEGA_MHC_HIDDEN_SIZES = (3072, 4096, 5120)
MEGA_MHC_WARMUP_TOKENS = (MEGA_MHC_MIN_TOKENS, 512, 4096)
MEGA_MAX_TOKENS = 1 << 20
MEGA_MOE_EXPANSION_EXPERT_CHUNK = 8


def mega_mhc_supports_tokens(tokens: int) -> bool:
    return MEGA_MHC_MIN_TOKENS <= tokens <= MEGA_MAX_TOKENS


def mega_gate_supports_shape(hidden: int, experts: int, top_k: int) -> bool:
    """Match the MATE 0.2.9 MP31 TileLang gate input limits."""
    return (
        0 < hidden < 2**31
        and hidden % 256 == 0
        and 0 < experts <= 512
        and experts % 4 == 0
        and 0 < top_k <= min(experts, 32)
    )
