# MUSA sparse-MLA prefill attention via TileLang.

import functools

import tilelang
import tilelang.language as T
import torch

tilelang.set_log_level("WARNING")


_SPARSE_MLA_PASS_CONFIGS = {
    tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
    tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
    tilelang.PassConfigKey.TL_ENABLE_REDUCE_BURST: False,
}
for _pass_key, _pass_val in (
    ("TL_ENABLE_MUSA_BURST", True),
    ("TL_DISABLE_SAFE_MEMORY_ACCESS", True),
    ("TL_DISABLE_INDEX_TYPE_PROMOTION", True),
):
    if hasattr(tilelang.PassConfigKey, _pass_key):
        _SPARSE_MLA_PASS_CONFIGS[getattr(tilelang.PassConfigKey, _pass_key)] = _pass_val


@functools.lru_cache(maxsize=16)
@tilelang.jit(
    out_idx=[-1],
    target="musa",
    pass_configs=_SPARSE_MLA_PASS_CONFIGS,
    compile_flags=[
        "-Od3",
        "-fmusa-flush-denormals-to-zero",
        "-fno-signed-zeros",
        "-fno-strict-aliasing",
        "-mllvm",
        "-misched=mtgpu-max-ilp",
        "-mllvm",
        "-mtgpu-if-convert=1",
        "-mllvm",
        "-mtgpu-tiny-offset-hint=1",
        "-mllvm",
        "-mtgpu-enable-postra-sched=0",
        "-mllvm",
        "-misched-recompute-slotindex=1",
        "-mllvm",
        "-mtgpu-combine-fop-instr=1",
    ],
)
def musa_sparse_attention_fwd_kernel_v1(
    num_heads,
    dim,
    tail_dim,
    topk,
    *,
    kv_group=1,
    sm_scale=None,
    is_causal=True,
    block_I=64,
    num_stages=0,
    threads=512,
    has_topk_length=False,
):
    assert dim == tilelang.math.next_power_of_2(dim), f"dim={dim}"
    assert tail_dim == tilelang.math.next_power_of_2(tail_dim), f"tail_dim={tail_dim}"
    assert is_causal is True, "non-casual is not supported"
    assert topk % block_I == 0, "otherwise loads index=0 -> wrong kv"
    if sm_scale is None:
        sm_scale = (1.0 / (dim + tail_dim)) ** 0.5 * 1.44269504
    else:
        sm_scale = sm_scale * 1.44269504

    batch = T.symbolic("batch")
    seq_len = T.symbolic("seq_len")
    seq_len_kv = T.symbolic("seq_len_kv")
    head_kv = num_heads // kv_group
    q_shape = [batch, seq_len, num_heads, dim + tail_dim]
    kv_shape = [batch, seq_len_kv, kv_group, dim + tail_dim]
    o_shape = [batch, seq_len, num_heads, dim]
    indices_shape = [batch, seq_len, kv_group, topk]
    topk_len_shape = [batch, seq_len, kv_group] if has_topk_length else [1, 1, kv_group]
    dtype = "bfloat16"
    accum_dtype = "float"

    H = head_kv
    assert H >= 64 and H % 64 == 0, f"kernel requires head_kv % 64 == 0, got {H}"
    BI = block_I
    NI = tilelang.cdiv(topk, block_I)
    D = dim
    D_tail = tail_dim
    REPLICATE_H = H // 64
    H_per_block = 64

    @T.prim_func
    def main(
        Q: T.Tensor(q_shape, dtype),
        KV: T.Tensor(kv_shape, dtype),
        Indices: T.Tensor(indices_shape, "int32"),
        TopkLength: T.Tensor(topk_len_shape, "int32"),
        Output: T.Tensor(o_shape, dtype),
    ):
        with T.Kernel(seq_len * REPLICATE_H, batch, kv_group, threads=threads) as (
            bx,
            by,
            bz,
        ):
            Q_shared = T.alloc_shared([H_per_block, D], dtype)
            Q_tail_shared = T.alloc_shared([H_per_block, D_tail], dtype)
            KV_shared = T.alloc_shared([BI, D], dtype)
            K_tail_shared = T.alloc_shared([BI, D_tail], dtype)
            mask = T.alloc_fragment([BI], "bool")
            kv_indices = T.alloc_shared([BI], "int32")
            acc_o = T.alloc_fragment([H_per_block, D], accum_dtype)
            acc_s = T.alloc_fragment([H_per_block, BI], accum_dtype)
            S_shared = T.alloc_shared([H_per_block, BI], dtype)
            sumexp = T.alloc_fragment([H_per_block], accum_dtype)
            sumexp_i = T.alloc_fragment([H_per_block], accum_dtype)
            alpha = T.alloc_fragment([H_per_block], accum_dtype)
            m_i = T.alloc_fragment([H_per_block], accum_dtype)
            m_i_prev = T.alloc_fragment([H_per_block], accum_dtype)

            T.fill(acc_o, 0)
            T.fill(sumexp, 0)
            T.fill(m_i, -(2**30))

            b_i, g_i = by, bz
            s_i = bx if REPLICATE_H == 1 else (bx // REPLICATE_H)
            H0 = g_i * H + (0 if REPLICATE_H == 1 else (bx % REPLICATE_H) * 64)
            H1 = H0 + H_per_block
            row_limit = TopkLength[b_i, s_i, g_i] if has_topk_length else topk

            T.copy(Q[b_i, s_i, H0:H1, :D], Q_shared, force_async_copy=True)
            T.copy(Q[b_i, s_i, H0:H1, D:], Q_tail_shared, force_async_copy=True)

            for i_i in T.Pipelined(NI, num_stages=num_stages):
                for bi_i in T.Parallel(BI):
                    col = i_i * BI + bi_i
                    index = Indices[b_i, s_i, g_i, col]
                    base_valid = (index >= 0) & (index < seq_len_kv)
                    valid = (
                        base_valid & (col < row_limit)
                        if has_topk_length
                        else base_valid
                    )
                    mask[bi_i] = valid
                    kv_indices[bi_i] = T.if_then_else(valid, index, 0)

                T.annotate_layout(
                    {
                        KV_shared: tilelang.layout.make_sqmma_swizzled_layout(
                            KV_shared, k_major=True
                        )
                    },
                    allow_reannotation=True,
                )
                for bi_i, d_i in T.Parallel(BI, D):
                    KV_shared[bi_i, d_i] = KV[b_i, kv_indices[bi_i], g_i, d_i]
                for bi_i, d_i in T.Parallel(BI, D_tail):
                    K_tail_shared[bi_i, d_i] = KV[b_i, kv_indices[bi_i], g_i, D + d_i]

                for h_i, bi_i in T.Parallel(H_per_block, BI):
                    acc_s[h_i, bi_i] = T.if_then_else(
                        mask[bi_i], 0, -T.infinity(acc_s.dtype)
                    )
                T.gemm(
                    Q_shared,
                    KV_shared,
                    acc_s,
                    transpose_B=True,
                    policy=T.GemmWarpPolicy.FullRow,
                )
                T.gemm(
                    Q_tail_shared,
                    K_tail_shared,
                    acc_s,
                    transpose_B=True,
                    policy=T.GemmWarpPolicy.FullRow,
                )
                T.copy(m_i, m_i_prev)
                T.reduce_max(acc_s, m_i, dim=1, clear=False)
                for h_i in T.Parallel(H_per_block):
                    alpha[h_i] = T.exp2((m_i_prev[h_i] - m_i[h_i]) * sm_scale)
                for h_i, bi_i in T.Parallel(H_per_block, BI):
                    acc_s[h_i, bi_i] = T.exp2(
                        acc_s[h_i, bi_i] * sm_scale - m_i[h_i] * sm_scale
                    )
                T.reduce_sum(acc_s, sumexp_i, dim=1)
                for h_i in T.Parallel(H_per_block):
                    sumexp[h_i] = sumexp[h_i] * alpha[h_i] + sumexp_i[h_i]
                for h_i, d_i in T.Parallel(H_per_block, D):
                    acc_o[h_i, d_i] = acc_o[h_i, d_i] * alpha[h_i]

                T.copy(acc_s, S_shared)
                T.annotate_layout(
                    {
                        KV_shared: tilelang.layout.make_sqmma_swizzled_layout(
                            KV_shared, continuity=64, k_major=False
                        )
                    },
                    allow_reannotation=True,
                )
                for bi_i, d_i in T.Parallel(BI, D):
                    KV_shared[bi_i, d_i] = KV[b_i, kv_indices[bi_i], g_i, d_i]
                T.gemm(S_shared, KV_shared, acc_o, policy=T.GemmWarpPolicy.FullRow)

            for h_i in T.Parallel(H_per_block):
                alpha[h_i] = T.if_then_else(sumexp[h_i] > 0, 1.0 / sumexp[h_i], 0.0)
            for h_i, d_i in T.Parallel(H_per_block, D):
                acc_o[h_i, d_i] = acc_o[h_i, d_i] * alpha[h_i]
            T.copy(acc_o, Output[b_i, s_i, H0:H1, :])

    return main


@functools.lru_cache(maxsize=16)
def _dummy_topk_length(device: torch.device, kv_group: int) -> torch.Tensor:
    return torch.zeros((1, 1, kv_group), dtype=torch.int32, device=device)


def sparse_mla_fwd_bf16(q, kv, indices, sm_scale, d_v=512, topk_length=None):
    num_tokens, num_heads, dim = q.shape
    if num_tokens == 0:
        return q.new_empty((0, num_heads, d_v))
    if num_heads <= 0:
        raise ValueError(f"num_heads must be positive, got {num_heads}")
    tail_dim = dim - d_v
    kv_group, topk = indices.shape[1], indices.shape[-1]
    assert topk == 2048, f"kernel requires topk==2048, got {topk}"

    has_topk_length = topk_length is not None
    if has_topk_length:
        topk_len_in = topk_length.reshape(1, num_tokens, kv_group).contiguous()
    else:
        topk_len_in = _dummy_topk_length(indices.device, kv_group)

    padded_heads = ((num_heads + 63) // 64) * 64
    if padded_heads != num_heads:
        q_in = q.new_empty((num_tokens, padded_heads, dim))
        q_in[:, :num_heads, :] = q
        q_in[:, num_heads:, :].zero_()
    else:
        q_in = q

    kernel = musa_sparse_attention_fwd_kernel_v1(
        padded_heads,
        d_v,
        tail_dim,
        topk,
        kv_group=kv_group,
        sm_scale=sm_scale,
        num_stages=0,
        has_topk_length=has_topk_length,
    )
    out = kernel(
        q_in.unsqueeze(0), kv.unsqueeze(0), indices.unsqueeze(0), topk_len_in
    ).squeeze(0)
    if padded_heads != num_heads:
        return out[:, :num_heads, :].contiguous()
    return out


_PREWARMED = set()


def prewarm(num_heads=64, d_v=512, tail_dim=64, topk=2048, device="musa", sm_scale=1.0):
    key = (num_heads, d_v, tail_dim, topk)
    if key in _PREWARMED:
        return
    q = torch.zeros(1, num_heads, d_v + tail_dim, dtype=torch.bfloat16, device=device)
    kv = torch.zeros(1, 1, d_v + tail_dim, dtype=torch.bfloat16, device=device)
    idx = torch.full((1, 1, topk), -1, dtype=torch.int32, device=device)
    sparse_mla_fwd_bf16(q, kv, idx, sm_scale, d_v=d_v)
    _PREWARMED.add(key)
