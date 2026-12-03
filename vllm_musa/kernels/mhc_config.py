# SPDX-License-Identifier: Apache-2.0
DSV41_MHC_BROADCAST_HIDDEN_SIZE = 5120
# One block per token covers 51 DSpark-4 decode requests at 256 tokens.
# Above that, the unfused path with split-K 32 is faster.
MHC_PRE_DECODE_NORM_FUSE_MAX_TOKENS = 256
_MHC_DELAYED_PREFILL_MIXES_ONLY_MIN_TOKENS = 257

# hc_hidden_size -> ((max_tokens, (split_k, block_k, num_warps)), ...), measured
# on S5000. Past the last bucket the tensor-core GEMM is as fast.
_MEASURED_CONFIGS: dict[int, tuple[tuple[int, tuple[int, int, int]], ...]] = {
    16384: ((8, (32, 128, 8)), (12, (32, 64, 4))),
    20480: ((2, (40, 128, 8)), (5, (40, 64, 8)), (8, (40, 64, 4)), (12, (40, 128, 4))),
}
_MAX_OUTPUTS = 32


def mhc_decode_norm_fuse_supports_tokens(num_tokens: int) -> bool:
    return 0 < num_tokens <= MHC_PRE_DECODE_NORM_FUSE_MAX_TOKENS


def mhc_delayed_prefill_mixes_only(num_tokens: int) -> bool:
    return num_tokens >= _MHC_DELAYED_PREFILL_MIXES_ONLY_MIN_TOKENS


def mhc_prenorm_fma_config(
    num_tokens: int,
    hc_hidden_size: int,
    num_outputs: int,
    *,
    broadcast_input: bool = False,
) -> tuple[int, int, int] | None:
    """Measured (split_k, block_k, num_warps), or None when the GEMM should run."""
    if num_tokens <= 0 or num_outputs > _MAX_OUTPUTS:
        return None
    if broadcast_input:
        if (
            hc_hidden_size == DSV41_MHC_BROADCAST_HIDDEN_SIZE
            and num_outputs == 24
            and num_tokens <= 12
        ):
            # Benchmarked on S5000 at T=1, 5, 8, 12.
            # K / block_k = 5120 / 128 = 40 splits, one K tile per program.
            return (40, 128, 4)
        return None
    for max_tokens, config in _MEASURED_CONFIGS.get(hc_hidden_size, ()):
        if num_tokens <= max_tokens:
            return config
    return None
