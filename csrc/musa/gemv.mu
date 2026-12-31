#include <musa_runtime.h>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <musa_bf16.h>
#include <musa_fp16.h>
#include<musa_fp8.h>

#include "common.muh"
#include "dtype.muh"
#include "torch_musa/csrc/core/MUSAGuard.h"
#include "torch_musa/csrc/core/MUSAStream.h"
#include "torch_musa/csrc/aten/musa/MUSAContext.h"

using namespace musa::dnn;

#if defined(__MUSA_ARCH__) && __MUSA_ARCH__ == 310
#define ThreadNumPerWarp 32
#else
#define ThreadNumPerWarp 128
#endif

#define SYNC_IF_NEEDED() \
    if constexpr (BLOCK_N * BLOCK_K > ThreadNumPerWarp) { \
        __SYNCTHREADS_LM; \
    }

#define CAL_MOE_GEMV_FP8(_ADTYPE, _BDTYPE, _CDTYPE, _TOPK_WEIGHT_DTYPE, _SCALE_DTYPE, _IS_MUL_ROUTED_WEIGHT, _IS_SWGELU, _IS_FP8) \
    if (scale_k_group_tile == 128) { \
        musa_gemv_kernel<_ADTYPE, _BDTYPE, _CDTYPE, _TOPK_WEIGHT_DTYPE, _SCALE_DTYPE, block_n, block_k, iobit, _IS_MUL_ROUTED_WEIGHT, _IS_SWGELU, false, false, _IS_FP8, 128> \
            <<<grid_size, block_size, shmem_size, stream>>>( \
                static_cast<_CDTYPE*>(C.data_ptr()), \
                static_cast<_ADTYPE*>(A.data_ptr()), \
                static_cast<_BDTYPE*>(B.data_ptr()), \
                static_cast<int*>(topk_ids_ptr), \
                static_cast<_TOPK_WEIGHT_DTYPE*>(topk_weights_ptr), \
                static_cast<_SCALE_DTYPE*>(a_scale_ptr), \
                static_cast<_SCALE_DTYPE*>(b_scale_ptr), \
                topk, expert_offset_stride, nr_n, hidden_size, num_experts, half_n_idx, scale_k_len, \
                swiglu_limit); \
    } else { \
        musa_gemv_kernel<_ADTYPE, _BDTYPE, _CDTYPE, _TOPK_WEIGHT_DTYPE, _SCALE_DTYPE, block_n, block_k, iobit, _IS_MUL_ROUTED_WEIGHT, _IS_SWGELU, false, false, _IS_FP8, 64> \
            <<<grid_size, block_size, shmem_size, stream>>>( \
                static_cast<_CDTYPE*>(C.data_ptr()), \
                static_cast<_ADTYPE*>(A.data_ptr()), \
                static_cast<_BDTYPE*>(B.data_ptr()), \
                static_cast<int*>(topk_ids_ptr), \
                static_cast<_TOPK_WEIGHT_DTYPE*>(topk_weights_ptr), \
                static_cast<_SCALE_DTYPE*>(a_scale_ptr), \
                static_cast<_SCALE_DTYPE*>(b_scale_ptr), \
                topk, expert_offset_stride, nr_n, hidden_size, num_experts, half_n_idx, scale_k_len, \
                swiglu_limit); \
    } \
    return;

#define RUN_SCALE_ROUTE_FP8(_ADTYPE, _BDTYPE, _CDTYPE, _TOPK_WEIGHT_DTYPE, _SCALE_DTYPE, _IS_FP8) \
    if (mul_routed_weight) { \
        if (use_swigelu) { \
            CAL_MOE_GEMV_FP8(_ADTYPE, _BDTYPE, _CDTYPE, _TOPK_WEIGHT_DTYPE, _SCALE_DTYPE, true, true, _IS_FP8) \
        } else { \
            CAL_MOE_GEMV_FP8(_ADTYPE, _BDTYPE, _CDTYPE, _TOPK_WEIGHT_DTYPE, _SCALE_DTYPE, true, false, _IS_FP8) \
        } \
    } else { \
        if (use_swigelu) { \
            CAL_MOE_GEMV_FP8(_ADTYPE, _BDTYPE, _CDTYPE, _TOPK_WEIGHT_DTYPE, _SCALE_DTYPE, false, true, _IS_FP8) \
        } else { \
            CAL_MOE_GEMV_FP8(_ADTYPE, _BDTYPE, _CDTYPE, _TOPK_WEIGHT_DTYPE, _SCALE_DTYPE, false, false, _IS_FP8) \
        } \
    }

#define CAL_MOE_GEMV_W4A16(_ADTYPE, _BDTYPE, _TOPK_WEIGHT_DTYPE, _SCALE_DTYPE, _IS_MUL_ROUTED_WEIGHT, _IS_SWGELU) \
    if (is_pergroup_scale) { \
        if (scale_k_group_tile == 128) { \
            musa_gemv_kernel<_ADTYPE, _BDTYPE, _ADTYPE, _TOPK_WEIGHT_DTYPE, _SCALE_DTYPE, block_n, block_k, iobit, _IS_MUL_ROUTED_WEIGHT, _IS_SWGELU, true, true, false, 128> \
                <<<grid_size, block_size, shmem_size, stream>>>( \
                    static_cast<_ADTYPE*>(C.data_ptr()), \
                    static_cast<_ADTYPE*>(A.data_ptr()), \
                    static_cast<_BDTYPE*>(B.data_ptr()), \
                    static_cast<int*>(topk_ids_ptr), \
                    static_cast<_TOPK_WEIGHT_DTYPE*>(topk_weights_ptr), \
                    static_cast<_SCALE_DTYPE*>(a_scale_ptr), \
                    static_cast<_SCALE_DTYPE*>(b_scale_ptr), \
                    topk, expert_offset_stride, nr_n, hidden_size, num_experts, half_n_idx, scale_k_len, \
                    swiglu_limit); \
            return; \
        } else { \
            musa_gemv_kernel<_ADTYPE, _BDTYPE, _ADTYPE, _TOPK_WEIGHT_DTYPE, _SCALE_DTYPE, block_n, block_k, iobit, _IS_MUL_ROUTED_WEIGHT, _IS_SWGELU, true, true, false, 64> \
                <<<grid_size, block_size, shmem_size, stream>>>( \
                    static_cast<_ADTYPE*>(C.data_ptr()), \
                    static_cast<_ADTYPE*>(A.data_ptr()), \
                    static_cast<_BDTYPE*>(B.data_ptr()), \
                    static_cast<int*>(topk_ids_ptr), \
                    static_cast<_TOPK_WEIGHT_DTYPE*>(topk_weights_ptr), \
                    static_cast<_SCALE_DTYPE*>(a_scale_ptr), \
                    static_cast<_SCALE_DTYPE*>(b_scale_ptr), \
                    topk, expert_offset_stride, nr_n, hidden_size, num_experts, half_n_idx, scale_k_len, \
                    swiglu_limit); \
            return; \
        } \
    } else { \
        musa_gemv_kernel<_ADTYPE, _BDTYPE, _ADTYPE, _TOPK_WEIGHT_DTYPE, _SCALE_DTYPE, block_n, block_k, iobit, _IS_MUL_ROUTED_WEIGHT, _IS_SWGELU, true, false, false, 1> \
            <<<grid_size, block_size, shmem_size, stream>>>( \
                static_cast<_ADTYPE*>(C.data_ptr()), \
                static_cast<_ADTYPE*>(A.data_ptr()), \
                static_cast<_BDTYPE*>(B.data_ptr()), \
                static_cast<int*>(topk_ids_ptr), \
                static_cast<_TOPK_WEIGHT_DTYPE*>(topk_weights_ptr), \
                static_cast<_SCALE_DTYPE*>(a_scale_ptr), \
                static_cast<_SCALE_DTYPE*>(b_scale_ptr), \
                topk, expert_offset_stride, nr_n, hidden_size, num_experts, half_n_idx, scale_k_len, \
                swiglu_limit); \
        return; \
    }

#define CAL_MOE_GEMV(_ADTYPE, _BDTYPE, _TOPK_WEIGHT_DTYPE, _SCALE_DTYPE, _IS_MUL_ROUTED_WEIGHT, _IS_SWGELU) \
    musa_gemv_kernel<_ADTYPE, _BDTYPE, _ADTYPE, _TOPK_WEIGHT_DTYPE, _SCALE_DTYPE, block_n, block_k, iobit, _IS_MUL_ROUTED_WEIGHT, _IS_SWGELU, false, false, false, 1> \
        <<<grid_size, block_size, shmem_size, stream>>>( \
            static_cast<_ADTYPE*>(C.data_ptr()), \
            static_cast<_ADTYPE*>(A.data_ptr()), \
            static_cast<_BDTYPE*>(B.data_ptr()), \
            static_cast<int*>(topk_ids_ptr), \
            static_cast<_TOPK_WEIGHT_DTYPE*>(topk_weights_ptr), \
            nullptr, \
            nullptr, \
            topk, expert_offset_stride, nr_n, hidden_size, num_experts, half_n_idx, scale_k_len, \
            swiglu_limit); \
    return;

#define RUN_SCALE_ROUTE(_ADTYPE, _BDTYPE, _TOPK_WEIGHT_DTYPE, _SCALE_DTYPE, _CAL_FUNC) \
    if (mul_routed_weight) { \
        if (use_swigelu) { \
            _CAL_FUNC(_ADTYPE, _BDTYPE, _TOPK_WEIGHT_DTYPE, _SCALE_DTYPE, true, true) \
        } else { \
            _CAL_FUNC(_ADTYPE, _BDTYPE, _TOPK_WEIGHT_DTYPE, _SCALE_DTYPE, true, false) \
        } \
    } else { \
        if (use_swigelu) { \
            _CAL_FUNC(_ADTYPE, _BDTYPE, _TOPK_WEIGHT_DTYPE, _SCALE_DTYPE, false, true) \
        } else { \
            _CAL_FUNC(_ADTYPE, _BDTYPE, _TOPK_WEIGHT_DTYPE, _SCALE_DTYPE, false, false) \
        } \
    }

#define RUN_ROUNTE_WEIGHT(_ADTYPE, _BDTYPE, _TOPK_WEIGHT_DTYPE, _CAL_FUNC) \
    if (!B_scale.has_value() || B_scale->scalar_type() == at::ScalarType::Float) { \
        RUN_SCALE_ROUTE(_ADTYPE, _BDTYPE, _TOPK_WEIGHT_DTYPE, float, _CAL_FUNC) \
    } else if (B_scale.has_value() && B_scale->scalar_type() == at::ScalarType::BFloat16) { \
        RUN_SCALE_ROUTE(_ADTYPE, _BDTYPE, _TOPK_WEIGHT_DTYPE, bfloat16_t, _CAL_FUNC) \
    } else if (B_scale.has_value() && B_scale->scalar_type() == at::ScalarType::Half) { \
        RUN_SCALE_ROUTE(_ADTYPE, _BDTYPE, _TOPK_WEIGHT_DTYPE, float16_t, _CAL_FUNC) \
    }

#define GEN_LAUNCH_KERN_GEMV(_BLK_N, _BLK_K) \
    { \
        launch_kernel = [&]() { \
            constexpr int block_n = _BLK_N; \
            constexpr int block_k = _BLK_K; \
            TORCH_CHECK(nr_n % block_n == 0, "gemv n need align"); \
            TORCH_CHECK(hidden_size % block_k == 0, "gemv k need align"); \
            dim3 block_size{block_n * block_k, 1, 1}; \
            dim3 grid_size{(uint32_t)ceil_div(reduce_size, block_n), (uint32_t)topk, (uint32_t)bseqlen}; \
            int shmem_size = block_n * sizeof(float) * block_k; \
            if (use_int4_w4a16) { \
                if (A.scalar_type() == at::ScalarType::BFloat16) { \
                    RUN_ROUNTE_WEIGHT(bfloat16_t, int8_t, float, CAL_MOE_GEMV_W4A16) \
                } else if (A.scalar_type() == at::ScalarType::Half) { \
                    RUN_ROUNTE_WEIGHT(float16_t, int8_t, float, CAL_MOE_GEMV_W4A16) \
                } \
            } else if (is_fp8) { \
                if (A.dtype() == at::ScalarType::BFloat16) { \
                    RUN_SCALE_ROUTE_FP8(bfloat16_t, __mt_fp8_e4m3, bfloat16_t, float, float, true) \
                } else { \
                    RUN_SCALE_ROUTE_FP8(__mt_fp8_e4m3, __mt_fp8_e4m3, bfloat16_t, float, float, true) \
                } \
            } else { \
                if (A.scalar_type() == at::ScalarType::BFloat16) { \
                    RUN_ROUNTE_WEIGHT(bfloat16_t, bfloat16_t, float, CAL_MOE_GEMV) \
                } else if (A.scalar_type() == at::ScalarType::Half) { \
                    RUN_ROUNTE_WEIGHT(float16_t, float16_t, float, CAL_MOE_GEMV) \
                } \
            } \
            printf("no support on moe gemv\n"); \
            assert(false); \
        }; \
    }

#define GEN_LAUNCH_KERN(_BLK_N, _BLK_K) \
    { \
        launch_kernel = [&]() { \
            constexpr int block_n = _BLK_N; \
            constexpr int block_k = _BLK_K; \
            TORCH_CHECK(nr_n % block_n == 0, "gemv n need align"); \
            TORCH_CHECK(hidden_size % block_k == 0, "gemv k need align"); \
            dim3 block_size{block_n * block_k, 1, 1}; \
            dim3 grid_size{(uint32_t)ceil_div(reduce_size, block_n), (uint32_t)topk, (uint32_t)bseqlen}; \
            int shmem_size = block_n * sizeof(float) * block_k; \
            if (use_int4_w4a16) { \
                if (A.scalar_type() == at::ScalarType::BFloat16) { \
                    if (topk_weights.scalar_type() == at::ScalarType::Float) { \
                        RUN_ROUNTE_WEIGHT(bfloat16_t, int8_t, float, CAL_MOE_GEMV_W4A16) \
                    } else if (topk_weights.scalar_type() == at::ScalarType::BFloat16) { \
                        RUN_ROUNTE_WEIGHT(bfloat16_t, int8_t, bfloat16_t, CAL_MOE_GEMV_W4A16) \
                    } \
                } else if (A.scalar_type() == at::ScalarType::Half) { \
                    if (topk_weights.scalar_type() == at::ScalarType::Float) { \
                        RUN_ROUNTE_WEIGHT(float16_t, int8_t, float, CAL_MOE_GEMV_W4A16) \
                    } else if (topk_weights.scalar_type() == at::ScalarType::Half) { \
                        RUN_ROUNTE_WEIGHT(float16_t, int8_t, float16_t, CAL_MOE_GEMV_W4A16) \
                    } \
                } \
            } else if (is_fp8) { \
                if (A.dtype() == at::ScalarType::BFloat16) { \
                    RUN_SCALE_ROUTE_FP8(bfloat16_t, __mt_fp8_e4m3, bfloat16_t, float, float, true) \
                } else { \
                    RUN_SCALE_ROUTE_FP8(__mt_fp8_e4m3, __mt_fp8_e4m3, bfloat16_t, float, float, true) \
                } \
            } else { \
                if (A.scalar_type() == at::ScalarType::BFloat16) { \
                    if (topk_weights.scalar_type() == at::ScalarType::Float) { \
                        RUN_ROUNTE_WEIGHT(bfloat16_t, bfloat16_t, float, CAL_MOE_GEMV) \
                    } else if (topk_weights.scalar_type() == at::ScalarType::BFloat16) { \
                        RUN_ROUNTE_WEIGHT(bfloat16_t, bfloat16_t, bfloat16_t, CAL_MOE_GEMV) \
                    } \
                } else if (A.scalar_type() == at::ScalarType::Half) { \
                    if (topk_weights.scalar_type() == at::ScalarType::Float) { \
                        RUN_ROUNTE_WEIGHT(float16_t, float16_t, float, CAL_MOE_GEMV) \
                    } else if (topk_weights.scalar_type() == at::ScalarType::Half) { \
                        RUN_ROUNTE_WEIGHT(float16_t, float16_t, float16_t, CAL_MOE_GEMV) \
                    } \
                } \
            } \
            printf("no support on moe gemv\n"); \
            assert(false); \
        }; \
    }

template <typename AType, typename BType, typename CType, typename ScoreType, typename ScaleType,
          int BLOCK_N, int BLOCK_K, int iobit, bool mul_routed_weight, bool is_swigelu,
          bool is_w4a16, bool is_per_group_scale, bool is_fp8, int scale_block>
__global__ void musa_gemv_kernel(
    CType *c_ptr,
    const AType *a_ptr,
    const BType *b_ptr,
    int *expert_idx_table,
    ScoreType *score_ptr,
    ScaleType *scale_a,
    ScaleType *scale_b,
    int topk,
    int expert_offset_stride,
    int n, int k,
    int nr_expert,
    int half_n_idx,
    int scale_k_len,
    float swiglu_limit) {

    constexpr int bits_of_byte = 8;
    constexpr int half_blockn = BLOCK_N / 2;
    constexpr int b_vec_bits = 128;
    constexpr int Vlen = is_w4a16 ? b_vec_bits / 4 : b_vec_bits / (sizeof(BType) * bits_of_byte);
    constexpr int w4a16_shift = is_w4a16 ? 2 : 1;
    constexpr int scale_k_load_cntdown_init = ceil_div(scale_block, (BLOCK_K * Vlen));
    constexpr bool fuse_castfp8 = (is_fp8 && !std::is_same_v<AType, __mt_fp8_e4m3>);

    using AVecSType = std::conditional_t<std::is_same_v<AType, __mt_fp8_e4m3>, uint8_t, AType>;
    using BVecSType = std::conditional_t<is_fp8, uint8_t, BType>;
    using v16f32_t = float __attribute__((vector_size(64)));
    using v8f32_t = float __attribute__((vector_size(32)));
    using AVec = typename std::conditional_t<
        is_w4a16,
        v16f32_t,
        typename std::conditional_t<
            fuse_castfp8,
            v8f32_t,
            typename VecType<AVecSType, 128>::Ttype
        >
    >;
    using BVec = typename VecType<BVecSType, b_vec_bits>::Ttype;
    using fp8x4_vec = unsigned char __attribute__((vector_size(4)));

    int token_idx = blockIdx.z;
    int expert_idx = blockIdx.y;
    int real_expert_idx = 0;
    int t_n_idx = threadIdx.x / BLOCK_K;
    int t_k_idx = threadIdx.x % BLOCK_K;
    int n_idx = blockIdx.x * BLOCK_N + t_n_idx;

    if (expert_idx_table != nullptr) {
        real_expert_idx = expert_idx_table[token_idx * topk + expert_idx];
        if (real_expert_idx < 0 || real_expert_idx >= nr_expert) {
              if constexpr (is_swigelu) {
                if (n_idx < half_n_idx) {
                  int offsets = (token_idx * topk + expert_idx) * half_n_idx + n_idx;
                  c_ptr[offsets] = 0;
                }
              } else {
                int offsets = (token_idx * topk + expert_idx) * half_n_idx * 2 + n_idx;
                c_ptr[offsets] = 0;
              }
            return;
        }
    }

    constexpr int thread_sum_len = is_fp8 ? Vlen / 4 : Vlen;
    float cur_thread_sum[thread_sum_len];
    int scale_k_load_cntdown = scale_k_load_cntdown_init;

    extern __shared__ float shared_array[];

    if constexpr (is_swigelu) {
        if (t_n_idx < half_blockn) {
            n_idx = blockIdx.x * half_blockn + t_n_idx;
        } else {
            n_idx = blockIdx.x * half_blockn + t_n_idx - half_blockn + half_n_idx;
        }
    }


    #pragma unroll
    for (int i = 0; i < thread_sum_len; i++) {
        cur_thread_sum[i] = 0.0f;
    }

    float scale_a_val = 1.0f;
    float scale_b_val = 1.0f;
    int scale_a_offset = 0;
    int scale_b_offset = 0;

    if constexpr (is_w4a16) {
        scale_b_offset = (real_expert_idx * n + n_idx) * scale_k_len + t_k_idx * Vlen / scale_block;
        if constexpr (is_swigelu) {
            scale_b_offset = (real_expert_idx * 2 * n + n_idx) * scale_k_len + t_k_idx * Vlen / scale_block;
        }
        scale_b_val = scale_b[scale_b_offset];
        scale_k_load_cntdown -= 1;
    } else if (is_fp8) {
        scale_a_offset = token_idx * scale_k_len + t_k_idx * Vlen / scale_block;
        scale_b_offset = (real_expert_idx * n + n_idx) / scale_block * scale_k_len + t_k_idx * Vlen / scale_block;
        if constexpr (is_swigelu) {
            scale_b_offset = (real_expert_idx * 2 * n + n_idx) / scale_block * scale_k_len + t_k_idx * Vlen / scale_block;
        }
        if constexpr (!fuse_castfp8) {
            scale_a_val = scale_a[scale_a_offset];
        }
        scale_b_val = scale_b[scale_b_offset];
        scale_k_load_cntdown -= 1;
    }

    const BType *b_base_ptr = b_ptr + ((size_t)real_expert_idx * expert_offset_stride + n_idx * k + t_k_idx * Vlen) / w4a16_shift;

    for (int k_idx = 0; k_idx < k; k_idx += Vlen * BLOCK_K) {
        AType a_reg[Vlen];
        BType b_reg[Vlen / w4a16_shift];
        *(AVec *)(a_reg) = *(AVec *)(a_ptr + token_idx * k + t_k_idx * Vlen + k_idx);
        *(BVec *)(b_reg) = *(BVec *)(b_base_ptr + k_idx / w4a16_shift);

        if constexpr (is_w4a16 && !is_fp8) {
            float b_reg_float[Vlen];
            #pragma unroll
            for (int i = 0; i < Vlen / 2; i++) {
                if constexpr (is_per_group_scale) {
                    uint8_t read_u8 = b_reg[i];
                    b_reg_float[i * 2 + 0] = scale_b_val * ((float)(read_u8 & 0xF) - 8.f);
                    b_reg_float[i * 2 + 1] = scale_b_val * ((float)(read_u8 >> 4) - 8.f);
                } else {
                    int8_t read_s8 = b_reg[i];
                    b_reg_float[i * 2 + 0] = scale_b_val * (float)((int8_t)(read_s8 << 4));
                    b_reg_float[i * 2 + 1] = scale_b_val * (float)((int8_t)(read_s8 & 0xF0));
                }
            }
            if constexpr (is_per_group_scale) {
                if (scale_k_load_cntdown == 0 && (k_idx + Vlen * BLOCK_K) < k) {
                    scale_b_offset += ceil_div(BLOCK_K * Vlen, scale_block);
                    scale_b_val = scale_b[scale_b_offset];
                    scale_k_load_cntdown = scale_k_load_cntdown_init;
                }
                scale_k_load_cntdown -= 1;
            }
            #pragma unroll
            for (int i = 0; i < thread_sum_len; i++) {
                cur_thread_sum[i] += b_reg_float[i] * (float)a_reg[i];
            }
        } else if constexpr (is_fp8) {
            float scale_val = scale_a_val * scale_b_val;
            if (scale_k_load_cntdown == 0 && (k_idx + Vlen * BLOCK_K) < k) {
                scale_a_offset += ceil_div(BLOCK_K * Vlen, scale_block);
                scale_b_offset += ceil_div(BLOCK_K * Vlen, scale_block);
                if constexpr (!fuse_castfp8) {
                    scale_a_val = scale_a[scale_a_offset];
                }
                scale_b_val = scale_b[scale_b_offset];
                scale_k_load_cntdown = scale_k_load_cntdown_init;
            }
            scale_k_load_cntdown -= 1;
            for (int i = 0; i < thread_sum_len; i++) {
                typedef _Float16 _half_v4 __attribute__((ext_vector_type(4)));
                typedef _Float32 _float_v4 __attribute__((ext_vector_type(4)));
                _half_v4 a_halfv4;
                _half_v4 b_halfv4;
                _float_v4 a_float4;
                _float_v4 b_float4;
                if constexpr (fuse_castfp8) {
                    b_halfv4 = __musa_e4m32f16_rn_bst4(reinterpret_cast<const fp8x4_vec*>(b_reg)[i]);
                    #pragma unroll
                    for (int j = 0; j < 4; j++) {
                        cur_thread_sum[i] += scale_val * float(a_reg[i * 4 + j]) * (b_halfv4[j]);
                    }
                } else {
                    a_halfv4 = __musa_e4m32f16_rn_bst4(reinterpret_cast<const fp8x4_vec*>(a_reg)[i]);
                    b_halfv4 = __musa_e4m32f16_rn_bst4(reinterpret_cast<const fp8x4_vec*>(b_reg)[i]);
                    #pragma unroll
                    for (int j = 0; j < 4; j++) {
                        cur_thread_sum[i] += scale_val * (a_halfv4[j]) * (b_halfv4[j]);
                    }
                }
            }
        } else {
            #pragma unroll
            for (int i = 0; i < thread_sum_len; i++) {
                cur_thread_sum[i] += (float)b_reg[i] * (float)a_reg[i];
            }
        }
    }

    float rst = 0;
    #pragma unroll
    for (int i = 0; i < thread_sum_len; i++) {
        rst += cur_thread_sum[i];
    }

    if constexpr (is_w4a16 && !is_per_group_scale) {
        rst = rst / 16.f;
    }

    if constexpr (BLOCK_K > 1) {
        shared_array[threadIdx.x] = rst;
        SYNC_IF_NEEDED()
        if (threadIdx.x < BLOCK_N) {
            rst = 0;
            #pragma unroll
            for (int i = 0; i < BLOCK_K; i++) {
                rst += shared_array[threadIdx.x * BLOCK_K + i];
            }
        }
        if constexpr (is_swigelu) {
            SYNC_IF_NEEDED()
        }
    }

    if (BLOCK_N > ThreadNumPerWarp) {
        assert(false);
    }

    if (threadIdx.x < BLOCK_N) {
        int dst_n_idx = blockIdx.x * BLOCK_N + threadIdx.x;
        if constexpr (is_swigelu) {
            dst_n_idx = blockIdx.x * half_blockn + threadIdx.x;
        }

        if constexpr (mul_routed_weight) {
            float score = (float)score_ptr[token_idx * topk + expert_idx];
            rst = rst * score;
        }

        if constexpr (is_swigelu) {
            shared_array[threadIdx.x] = rst;
            if (threadIdx.x < half_blockn) {
                float b = shared_array[threadIdx.x + half_blockn];
                if (swiglu_limit > 0.f) {
                    rst = fminf(rst, swiglu_limit);
                    b = fminf(fmaxf(b, -swiglu_limit), swiglu_limit);
                }
                rst = rst * sigmoid(rst) * b;
                c_ptr[token_idx * topk * n + expert_idx * n + dst_n_idx] = rst;
            }
        } else {
            c_ptr[token_idx * topk * n + expert_idx * n + dst_n_idx] = rst;
        }
    }
}

struct BlockConfig {
    int block_n;
    int block_k;
    float score;
    bool valid;
};

constexpr const char* kGemvMoeBlockEnv = "VLLM_MUSA_GEMV_MOE_BLOCK";

bool ParseForcedBlockConfig(BlockConfig* config) {
    const char* value = std::getenv(kGemvMoeBlockEnv);
    if (value == nullptr || value[0] == '\0') {
        return false;
    }

    int block_n = 0;
    int block_k = 0;
    if (std::sscanf(value, "%dx%d", &block_n, &block_k) != 2) {
        TORCH_CHECK(false, kGemvMoeBlockEnv, " must use '<block_n>x<block_k>', got ", value);
    }
    TORCH_CHECK(block_n > 0 && block_k > 0, kGemvMoeBlockEnv, " must use positive block sizes, got ", value);
    TORCH_CHECK(block_n * block_k <= 512, kGemvMoeBlockEnv, " block_n * block_k must be <= 512, got ", value);

    *config = BlockConfig{block_n, block_k, 0.f, true};
    return true;
}

bool IsForcedBlockConfigValid(const BlockConfig& config, int nr_n, int hidden_size, int vlen) {
    return (nr_n % config.block_n == 0) &&
           (hidden_size % (config.block_k * vlen) == 0);
}

bool ShouldUseQwenFp8Moe32x4(
    int current_arch,
    bool is_fp8,
    bool use_swigelu,
    int nr_n,
    int hidden_size,
    int scale_k_group_tile,
    int vlen) {
    if (current_arch < 300 || !is_fp8 || scale_k_group_tile != 128) {
        return false;
    }

    const bool qwen_intermediate_size =
        nr_n == 768 || nr_n == 512 || nr_n == 384 || nr_n == 256 || nr_n == 128;
    const bool qwen_w1_swiglu =
        use_swigelu && hidden_size == 2048 && qwen_intermediate_size;
    const bool qwen_w2_project =
        !use_swigelu && nr_n == 2048 &&
        (hidden_size == 768 || hidden_size == 512 || hidden_size == 384 ||
         hidden_size == 256 || hidden_size == 128);
    const BlockConfig config{32, 4, 0.f, true};
    return (qwen_w1_swiglu || qwen_w2_project) &&
           IsForcedBlockConfigValid(config, nr_n, hidden_size, vlen);
}

bool ShouldUseDeepSeekFp8W1Moe32x4(
    bool is_fp8,
    bool use_swigelu,
    bool use_int4_w4a16,
    int64_t topk,
    int hidden_size,
    int reduce_size,
    int num_experts,
    int scale_k_group_tile,
    int nr_n,
    int vlen) {
    const BlockConfig config{32, 4, 0.f, true};
    return is_fp8 &&
           use_swigelu &&
           !use_int4_w4a16 &&
           topk == 6 &&
           hidden_size == 2048 &&
           reduce_size == 2816 &&
           num_experts == 64 &&
           scale_k_group_tile == 128 &&
           IsForcedBlockConfigValid(config, nr_n, hidden_size, vlen);
}

bool ShouldUseDeepSeekV4Fp8MoeSplitTile(
    bool is_fp8,
    bool use_swigelu,
    bool use_int4_w4a16,
    int64_t topk,
    int hidden_size,
    int reduce_size,
    int num_experts,
    int scale_k_group_tile,
    int nr_n,
    int vlen,
    int num_mp,
    int bseqlen) {
    if (!is_fp8 || use_int4_w4a16 || num_experts != 256 ||
        scale_k_group_tile != 128) {
        return false;
    }

    const bool w1 = use_swigelu && topk == 6 && hidden_size == 4096 &&
                    reduce_size == 512 && nr_n == 256;
    const bool w2 = !use_swigelu && topk == 1 && hidden_size == 256 &&
                    reduce_size == 4096 && nr_n == 4096;
    if (!w1 && !w2) {
        return false;
    }

    BlockConfig config{0, 0, 0.f, false};
    const bool small_m_bin =
        num_mp == 48 || num_mp == 56 || num_mp == 60;
    const bool small_m_w1_range =
        small_m_bin && w1 && bseqlen >= 2 && bseqlen <= 12;
    const bool small_m_w2_range = small_m_bin && w2 && bseqlen >= 6 &&
                                  bseqlen <= 72 && bseqlen % 6 == 0;
    if (bseqlen == 1) {
        config = w1 ? BlockConfig{4, 32, 0.f, true}
                    : BlockConfig{32, 4, 0.f, true};
    } else if (small_m_w1_range || small_m_w2_range) {
        // S5000 MP48/56/60: native/upstream crossover is target M=12.
        // W1 sees M rows; routed W2 sees M*topk rows, so the same
        // interval is [2,12] and [6,72].
        config = BlockConfig{32, 4, 0.f, true};
    } else {
        return false;
    }
    return IsForcedBlockConfigValid(config, nr_n, hidden_size, vlen);
}

bool SelectDeepSeekV4Fp8OProjTile(
    int current_arch,
    bool is_fp8,
    bool use_swigelu,
    bool use_rms_norm,
    bool use_int4_w4a16,
    int reduce_size,
    int hidden_size,
    int nr_n,
    int scale_k_group_tile,
    int vlen,
    int bseqlen,
    BlockConfig* config) {
    if (current_arch < 300 || !is_fp8 || use_swigelu || use_rms_norm ||
        use_int4_w4a16 || reduce_size != 1024 || hidden_size != 4096 ||
        nr_n != 1024 || scale_k_group_tile != 128) {
        return false;
    }

    // DeepSeek-V4 TP8 O-proj is [M,4096] x [1024,4096]^T.  The platform's
    // VLLM_MUSA_GEMV_MOE_BLOCK=16x8 default belongs to routed MoE, but the
    // non-MoE GEMV historically consumed it too.  MP56/MP60 calibration shows
    // that the DSpark-4 graph ladder needs the 8x16 reduction for M=20/40/80.
    // Match only the exact O-proj contract; unsupported/eager sizes retain the
    // generic path.
    switch (bseqlen) {
        case 1:
        case 2:
        case 8:
            *config = BlockConfig{4, 32, 0.f, true};
            break;
        case 20:
        case 40:
        case 80:
            *config = BlockConfig{8, 16, 0.f, true};
            break;
        case 4:
        case 32:
        case 64:
            *config = BlockConfig{8, 16, 0.f, true};
            break;
        case 16:
            *config = BlockConfig{32, 4, 0.f, true};
            break;
        default:
            return false;
    }
    return IsForcedBlockConfigValid(*config, nr_n, hidden_size, vlen);
}

bool SelectDeepSeekV4Fp8SharedGateUpTile(
    int current_arch,
    bool is_fp8,
    bool use_swigelu,
    bool use_rms_norm,
    bool use_int4_w4a16,
    int reduce_size,
    int hidden_size,
    int nr_n,
    int scale_k_group_tile,
    int vlen,
    int bseqlen,
    BlockConfig* config) {
    if (current_arch < 300 || !is_fp8 || use_swigelu || use_rms_norm ||
        use_int4_w4a16 || reduce_size != 512 || hidden_size != 4096 ||
        nr_n != 512 || scale_k_group_tile != 128 ||
        (bseqlen != 1 && bseqlen != 20 && bseqlen != 40 && bseqlen != 80)) {
        return false;
    }

    // Python dispatch already limits this exact contract to the DeepSeek-V4
    // TP8 shared-expert gate-up layer.  Select the cold-L2 winner here before
    // the routed-MoE 16x8 environment default can leak into the dense GEMV.
    *config = bseqlen == 80
        ? BlockConfig{16, 8, 0.f, true}
        : (bseqlen == 1 ? BlockConfig{4, 32, 0.f, true}
                        : BlockConfig{8, 16, 0.f, true});
    return IsForcedBlockConfigValid(*config, nr_n, hidden_size, vlen);
}

namespace {

int get_cached_musa_mp_count() {
    int device = 0;
    TORCH_CHECK(musaGetDevice(&device) == musaSuccess, "musaGetDevice failed");
    constexpr int kMaxCachedDevices = 32;
    if (device >= 0 && device < kMaxCachedDevices) {
        static int cached_mp_counts[kMaxCachedDevices] = {};
        int mp = __atomic_load_n(&cached_mp_counts[device], __ATOMIC_ACQUIRE);
        if (mp <= 0) {
            musaDeviceProp prop{};
            TORCH_CHECK(
                musaGetDeviceProperties(&prop, device) == musaSuccess,
                "musaGetDeviceProperties failed");
            mp = prop.multiProcessorCount;
            __atomic_store_n(&cached_mp_counts[device], mp, __ATOMIC_RELEASE);
        }
        return mp;
    }
    musaDeviceProp prop{};
    TORCH_CHECK(
        musaGetDeviceProperties(&prop, device) == musaSuccess,
        "musaGetDeviceProperties failed");
    return prop.multiProcessorCount;
}

}  // namespace

void musa_bf16_gemv(
    torch::Tensor &A,
    torch::Tensor &B,
    torch::Tensor &C,
    int64_t rows_per_block,
    int64_t threads);

void musa_fused_gemv(
    torch::Tensor &A,
    torch::Tensor &B,
    torch::Tensor &C,
    const c10::optional<torch::Tensor> &A_scale,
    const c10::optional<torch::Tensor> &B_scale,
    bool use_int4_w4a16,
    bool use_swigelu,
    bool use_rms_norm,
    const c10::optional<torch::Tensor> &gamma,
    double eps,
    int64_t rows_per_block,
    int64_t threads) {

    const float swiglu_limit = 0.f;
    TORCH_CHECK(A.dim() == 2, "A must be dim 2.")
    TORCH_CHECK(B.dim() == 2, "B must be dim 2.")
    TORCH_CHECK(
        !use_rms_norm,
        "musa_fused_gemv does not support fused use_rms_norm=true; apply RMSNorm separately.");

    bool mul_routed_weight = false;
    int topk = 1;
    int32_t bseqlen = A.size(0);
    int32_t hidden_size = A.size(1);
    int32_t num_experts = 1;
    int32_t reduce_size = B.size(0);
    bool is_fp8 = false;

    if (B.dtype() == torch::kFloat8_e4m3fn) {
        is_fp8 = true;
    }

    int current_arch = at::musa::getMUSAArch();
    if (current_arch < 300) {
        if (is_fp8) {
            TORCH_CHECK(false, "gemv moe not support Float8_e4m3fn on MUSA arch ", current_arch);
        }
    }

    const at::musa::OptionalMUSAGuard device_guard(device_of(A));
    musaStream_t stream = at::musa::getCurrentMUSAStream();

    // Fast path: dense BF16 M=1 GEMV, selected by the caller with a nonzero
    // (rows_per_block, threads). The tuned shape table lives in
    // bf16_gemv.py; direct callers that pass the defaults (0, 0) keep the
    // general block-config path below. Everything else falls through.
    if (rows_per_block > 0 && threads > 0 &&
        !use_int4_w4a16 && !use_swigelu && !use_rms_norm && !is_fp8 &&
        !A_scale.has_value() && !B_scale.has_value() &&
        A.size(0) == 1 && B.dim() == 2 && C.is_contiguous() &&
        A.scalar_type() == at::kBFloat16 && B.scalar_type() == at::kBFloat16 &&
        A.is_contiguous() && B.is_contiguous() && current_arch < 300) {
        musa_bf16_gemv(A, B, C, rows_per_block, threads);
        return;
    }

    void *topk_ids_ptr = nullptr;
    void *topk_weights_ptr = nullptr;
    void *a_scale_ptr = nullptr;
    void *b_scale_ptr = nullptr;

    if (A_scale.has_value()) {
        a_scale_ptr = A_scale.value().data_ptr();
    }
    if (B_scale.has_value()) {
        b_scale_ptr = B_scale.value().data_ptr();
    }

    int num_mp = get_cached_musa_mp_count();
    int expert_offset_stride = reduce_size * hidden_size;
    int half_n_idx = reduce_size / 2;
    int scale_k_len = 1;
    int scale_k_group_tile = 128;

    if (use_int4_w4a16 || is_fp8) {
        scale_k_len = B_scale->size(1);
        if (scale_k_len != 1) {
            scale_k_group_tile = ceil_div(hidden_size, scale_k_len);
            TORCH_CHECK(scale_k_group_tile == 128 || scale_k_group_tile == 64, "scale_k_group_tile only support 128 or 64");
        }
    }

    bool is_pergroup_scale = scale_k_len != 1;
    int nr_n = use_swigelu ? reduce_size / 2 : reduce_size;

    std::function<void()> launch_kernel;

    BlockConfig configs[] = {
        {8, 16, 0.f, false},
        {16, 8, 0.f, false},
        {32, 4, 0.f, false},
        {4, 32, 0.f, false},
    };

    constexpr int iobit = 128;
    const int bits_of_byte = 8;
    const int vlen = use_int4_w4a16 ?
                      (iobit / 4):
                      (iobit / (torch::elementSize(B.scalar_type()) * bits_of_byte));

    float target_ratio = static_cast<float>(reduce_size) / hidden_size;

    for (auto& config : configs) {
        int load_size = config.block_k * vlen;
        config.valid = (reduce_size % config.block_n == 0) && (hidden_size % load_size == 0) && (load_size % scale_k_group_tile == 0);

        if (config.valid) {
            float block_ratio = static_cast<float>(config.block_n) / config.block_k;
            config.score = 1.0f / (1.0f + fabsf(block_ratio - target_ratio));
        }
    }

    BlockConfig fallback_config{32, 1, -1.0f, false};
    if (current_arch < 300) {
        fallback_config = BlockConfig{128, 1, -1.0f, false};
    }
    BlockConfig forced_config{0, 0, 0.f, false};
    BlockConfig deepseek_v4_linear_config{0, 0, 0.f, false};
    BlockConfig* best_config = &fallback_config;
    if (SelectDeepSeekV4Fp8OProjTile(
            current_arch,
            is_fp8,
            use_swigelu,
            use_rms_norm,
            use_int4_w4a16,
            reduce_size,
            hidden_size,
            nr_n,
            scale_k_group_tile,
            vlen,
            bseqlen,
            &deepseek_v4_linear_config) ||
        SelectDeepSeekV4Fp8SharedGateUpTile(
            current_arch,
            is_fp8,
            use_swigelu,
            use_rms_norm,
            use_int4_w4a16,
            reduce_size,
            hidden_size,
            nr_n,
            scale_k_group_tile,
            vlen,
            bseqlen,
            &deepseek_v4_linear_config)) {
        best_config = &deepseek_v4_linear_config;
    } else {
        if (ParseForcedBlockConfig(&forced_config)) {
            TORCH_CHECK(
                IsForcedBlockConfigValid(forced_config, nr_n, hidden_size, vlen),
                kGemvMoeBlockEnv, "=", forced_config.block_n, "x",
                forced_config.block_k, " is invalid for nr_n=", nr_n,
                ", hidden_size=", hidden_size, ", vlen=", vlen);
            best_config = &forced_config;
        } else {
            for (auto& config : configs) {
                if (config.valid && config.score > best_config->score) {
                    best_config = &config;
                }
            }
        }
    }

    switch (best_config->block_n) {
        case 4:
            switch (best_config->block_k) {
                case 32: GEN_LAUNCH_KERN_GEMV(4, 32); break;
                default: TORCH_CHECK(false, "Unsupported block_k for block_n=4");
            }
            break;
        case 8:
            switch (best_config->block_k) {
                case 16: GEN_LAUNCH_KERN_GEMV(8, 16); break;
                case 32: GEN_LAUNCH_KERN_GEMV(8, 32); break;
                default: TORCH_CHECK(false, "Unsupported block_k for block_n=8");
            }
            break;
        case 16:
            switch (best_config->block_k) {
                case 8: GEN_LAUNCH_KERN_GEMV(16, 8); break;
                case 16: GEN_LAUNCH_KERN_GEMV(16, 16); break;
                default: TORCH_CHECK(false, "Unsupported block_k for block_n=16");
            }
            break;
        case 32:
            switch (best_config->block_k) {
                case 4: GEN_LAUNCH_KERN_GEMV(32, 4); break;
                case 8: GEN_LAUNCH_KERN_GEMV(32, 8); break;
                case 1: GEN_LAUNCH_KERN_GEMV(32, 1); break;
                default: TORCH_CHECK(false, "Unsupported block_k for block_n=32");
            }
            break;
        case 128:
            switch (best_config->block_k) {
                case 1: GEN_LAUNCH_KERN_GEMV(128, 1);
                    break;
                default: TORCH_CHECK(false, "Unsupported block_k for block_n=128");
            }
            break;
        default:
            TORCH_CHECK(false, "Unsupported block configuration");
    }

    launch_kernel();
}

void musa_fused_gemv_moe(
    torch::Tensor &A,
    torch::Tensor &B,
    torch::Tensor &C,
    const c10::optional<torch::Tensor> &A_scale,
    const c10::optional<torch::Tensor> &B_scale,
    torch::Tensor &topk_weights,
    torch::Tensor &topk_ids,
    bool mul_routed_weight,
    int64_t topk,
    bool use_int4_w4a16,
    bool use_swigelu,
    int64_t requested_block_n,
    int64_t requested_block_k,
    double swiglu_limit) {

    TORCH_CHECK(A.dim() == 2, "A must be dim 2.")
    TORCH_CHECK(B.dim() == 3, "B must be dim 3.")

    // Clamp in the activation dtype, as the clamped SwiGLU quantizer does.
    if (A.scalar_type() == at::ScalarType::BFloat16) {
        swiglu_limit = static_cast<float>(c10::BFloat16(static_cast<float>(swiglu_limit)));
    } else if (A.scalar_type() == at::ScalarType::Half) {
        swiglu_limit = static_cast<float>(c10::Half(static_cast<float>(swiglu_limit)));
    }

    int32_t bseqlen = A.size(0);
    bool is_fp8 = false;
    if (B.dtype() == torch::kFloat8_e4m3fn) {
        is_fp8 = true;
    }

    int current_arch = at::musa::getMUSAArch();
    if (current_arch < 300) {
        if (is_fp8) {
            TORCH_CHECK(false, "gemv moe not support Float8_e4m3fn on MUSA arch ", current_arch);
        }
    }

    int32_t hidden_size = A.size(1);
    int32_t num_experts = B.size(0);
    int32_t reduce_size = B.size(1);

    const at::musa::OptionalMUSAGuard device_guard(device_of(A));
    musaStream_t stream = at::musa::getCurrentMUSAStream();

    void *topk_ids_ptr = topk_ids.data_ptr();
    void *topk_weights_ptr = topk_weights.data_ptr();
    void *a_scale_ptr = nullptr;
    void *b_scale_ptr = nullptr;

    if (A_scale.has_value()) {
        a_scale_ptr = A_scale.value().data_ptr();
    }
    if (B_scale.has_value()) {
        b_scale_ptr = B_scale.value().data_ptr();
    }

    int num_mp = get_cached_musa_mp_count();
    int expert_offset_stride = reduce_size * hidden_size;
    int half_n_idx = reduce_size / 2;
    int scale_k_len = 1;
    int scale_k_group_tile = 128;

    bool is_pergroup_scale = false;
    if (use_int4_w4a16 || is_fp8) {
        scale_k_len = B_scale->size(2);
        if (scale_k_len != 1) {
            is_pergroup_scale = true;
            scale_k_group_tile = ceil_div(hidden_size, scale_k_len);
            TORCH_CHECK(scale_k_group_tile == 128 || scale_k_group_tile == 64, "scale_k_group_tile only support 128 or 64");
        }
    }

    int nr_n = use_swigelu ? reduce_size / 2 : reduce_size;

    std::function<void()> launch_kernel;

    BlockConfig configs[] = {
        {8, 16, 0.f, false},
        {16, 8, 0.f, false},
        {32, 4, 0.f, false},
        {4, 32, 0.f, false},
    };

    constexpr int iobit = 128;
    const int bits_of_byte = 8;
    const int vlen = use_int4_w4a16 ?
                      (iobit / 4):
                      (iobit / (torch::elementSize(B.scalar_type()) * bits_of_byte));

    float target_ratio = static_cast<float>(reduce_size) / hidden_size;

    for (auto& config : configs) {
        int load_size = config.block_k * vlen;
        config.valid = (reduce_size % config.block_n == 0) && (hidden_size % load_size == 0) && (load_size % scale_k_group_tile == 0);

        if (config.valid) {
            float block_ratio = static_cast<float>(config.block_n) / config.block_k;
            config.score = 1.0f / (1.0f + fabsf(block_ratio - target_ratio));
        }
    }

    BlockConfig fallback_config{32, 1, -1.0f, false};
    if (current_arch < 300) {
        fallback_config = BlockConfig{128, 1, -1.0f, false};
    }
    BlockConfig forced_config{0, 0, 0.f, false};
    BlockConfig requested_config{0, 0, 0.f, false};
    TORCH_CHECK(
        (requested_block_n == 0) == (requested_block_k == 0),
        "requested GEMV block must provide both block_n and block_k, got ",
        requested_block_n, "x", requested_block_k);
    if (requested_block_n != 0) {
        TORCH_CHECK(
            requested_block_n > 0 && requested_block_k > 0 &&
                requested_block_n * requested_block_k <= 512,
            "requested GEMV block must use positive sizes with block_n * "
            "block_k <= 512, got ",
            requested_block_n, "x", requested_block_k);
        requested_config = BlockConfig{
            static_cast<int>(requested_block_n),
            static_cast<int>(requested_block_k),
            0.f,
            true};
        TORCH_CHECK(
            IsForcedBlockConfigValid(requested_config, nr_n, hidden_size, vlen),
            "requested GEMV block=", requested_block_n, "x",
            requested_block_k, " is invalid for nr_n=", nr_n,
            ", hidden_size=", hidden_size, ", vlen=", vlen);
    }
    BlockConfig qwen_fp8_moe_config{32, 4, 0.f, true};
    BlockConfig deepseek_fp8_w1_config{32, 4, 0.f, true};
    BlockConfig deepseek_v4_fp8_moe_config =
        use_swigelu && bseqlen == 1
            ? BlockConfig{4, 32, 0.f, true}
            : BlockConfig{32, 4, 0.f, true};
    BlockConfig* best_config = &fallback_config;
    if (ShouldUseDeepSeekV4Fp8MoeSplitTile(
            is_fp8,
            use_swigelu,
            use_int4_w4a16,
            topk,
            hidden_size,
            reduce_size,
            num_experts,
            scale_k_group_tile,
            nr_n,
            vlen,
            num_mp,
            bseqlen)) {
        best_config = &deepseek_v4_fp8_moe_config;
    } else if (ParseForcedBlockConfig(&forced_config)) {
        TORCH_CHECK(
            IsForcedBlockConfigValid(forced_config, nr_n, hidden_size, vlen),
            kGemvMoeBlockEnv, "=", forced_config.block_n, "x",
            forced_config.block_k, " is invalid for nr_n=", nr_n,
            ", hidden_size=", hidden_size, ", vlen=", vlen);
        best_config = &forced_config;
    } else if (requested_config.valid) {
        // The model-contract path passes this as a graph-static scalar. Keep
        // the explicit environment override above for A/B diagnostics and
        // preserve the DSV4 one-token split-tile rule ahead of both choices.
        best_config = &requested_config;
    } else if (ShouldUseQwenFp8Moe32x4(
                   current_arch,
                   is_fp8,
                   use_swigelu,
                   nr_n,
                   hidden_size,
                   scale_k_group_tile,
                   vlen)) {
        best_config = &qwen_fp8_moe_config;
    } else if (ShouldUseDeepSeekFp8W1Moe32x4(
                   is_fp8,
                   use_swigelu,
                   use_int4_w4a16,
                   topk,
                   hidden_size,
                   reduce_size,
                   num_experts,
                   scale_k_group_tile,
                   nr_n,
                   vlen)) {
        best_config = &deepseek_fp8_w1_config;
    } else {
        for (auto& config : configs) {
            if (config.valid && config.score > best_config->score) {
                best_config = &config;
            }
        }
    }

    switch (best_config->block_n) {
        case 4:
            switch (best_config->block_k) {
                case 32: GEN_LAUNCH_KERN(4, 32); break;
                default: TORCH_CHECK(false, "Unsupported block_k for block_n=4");
            }
            break;
        case 8:
            switch (best_config->block_k) {
                case 16: GEN_LAUNCH_KERN(8, 16); break;
                case 32: GEN_LAUNCH_KERN(8, 32); break;
                default: TORCH_CHECK(false, "Unsupported block_k for block_n=8");
            }
            break;
        case 16:
            switch (best_config->block_k) {
                case 8: GEN_LAUNCH_KERN(16, 8); break;
                case 16: GEN_LAUNCH_KERN(16, 16); break;
                default: TORCH_CHECK(false, "Unsupported block_k for block_n=16");
            }
            break;
        case 32:
            switch (best_config->block_k) {
                case 4: GEN_LAUNCH_KERN(32, 4); break;
                case 8: GEN_LAUNCH_KERN(32, 8); break;
                case 1: GEN_LAUNCH_KERN(32, 1); break;
                default: TORCH_CHECK(false, "Unsupported block_k for block_n=32");
            }
            break;
        case 128:
            switch (best_config->block_k) {
                case 1: GEN_LAUNCH_KERN(128, 1); break;
                default: TORCH_CHECK(false, "Unsupported block_k for block_n=128");
            }
            break;
        default:
            TORCH_CHECK(false, "Unsupported block configuration");
    }

    launch_kernel();
}

namespace {

__device__ __forceinline__ float gemv_bf16_bits_to_float(uint32_t bits) {
    return __uint_as_float(bits << 16);
}

__device__ __forceinline__ uint16_t gemv_float_to_bf16_bits(float v) {
    uint32_t u = __float_as_uint(v);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

__device__ __forceinline__ float gemv_dot8_bf16(uint4 a, uint4 b) {
    float acc = 0.f;
    uint32_t aw[4] = {a.x, a.y, a.z, a.w};
    uint32_t bw[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        acc += gemv_bf16_bits_to_float(aw[j] & 0xFFFFu) *
               gemv_bf16_bits_to_float(bw[j] & 0xFFFFu);
        acc += gemv_bf16_bits_to_float(aw[j] >> 16) *
               gemv_bf16_bits_to_float(bw[j] >> 16);
    }
    return acc;
}

template <int ROWS_PER_BLOCK, int THREADS>
__global__ void musa_dense_bf16_gemv_kernel(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w,
    uint16_t* __restrict__ y,
    int N, int K) {
    constexpr int NUM_WARPS = THREADS / 32;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = blockIdx.x * ROWS_PER_BLOCK;
    const int K4 = K >> 3;
    float acc[ROWS_PER_BLOCK];
#pragma unroll
    for (int r = 0; r < ROWS_PER_BLOCK; ++r) acc[r] = 0.f;
    const uint4* x4 = reinterpret_cast<const uint4*>(x);
    for (int i = tid; i < K4; i += THREADS) {
        uint4 xv = x4[i];
#pragma unroll
        for (int r = 0; r < ROWS_PER_BLOCK; ++r) {
            int row = row0 + r;
            if (row < N) {
                const uint4* w4 =
                    reinterpret_cast<const uint4*>(w + (long long)row * K);
                acc[r] += gemv_dot8_bf16(w4[i], xv);
            }
        }
    }
    __shared__ float red[NUM_WARPS * ROWS_PER_BLOCK];
#pragma unroll
    for (int r = 0; r < ROWS_PER_BLOCK; ++r) {
        float v = acc[r];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0) red[warp * ROWS_PER_BLOCK + r] = v;
    }
    __syncthreads();
    if (tid < ROWS_PER_BLOCK) {
        float sum = 0.f;
#pragma unroll
        for (int wi = 0; wi < NUM_WARPS; ++wi)
            sum += red[wi * ROWS_PER_BLOCK + tid];
        int row = row0 + tid;
        if (row < N) y[row] = gemv_float_to_bf16_bits(sum);
    }
}

}  // namespace

void musa_bf16_gemv(
    torch::Tensor &A,
    torch::Tensor &B,
    torch::Tensor &C,
    int64_t rows_per_block,
    int64_t threads) {
    TORCH_CHECK(A.dim() == 2, "A must be dim 2.");
    TORCH_CHECK(B.dim() == 2, "B must be dim 2.");
    TORCH_CHECK(C.dim() == 2, "C must be dim 2.");
    TORCH_CHECK(A.size(0) == 1, "musa_bf16_gemv requires A.size(0) == 1.");
    const int K = static_cast<int>(A.size(1));
    const int N = static_cast<int>(B.size(0));
    TORCH_CHECK(B.size(1) == K, "B.size(1) must match A.size(1).");
    TORCH_CHECK(C.size(0) == 1 && C.size(1) == N, "C must have shape [1, N].");
    TORCH_CHECK(
        A.scalar_type() == at::kBFloat16 &&
        B.scalar_type() == at::kBFloat16 &&
        C.scalar_type() == at::kBFloat16,
        "musa_bf16_gemv requires bfloat16 tensors.");
    TORCH_CHECK(
        A.is_contiguous() && B.is_contiguous() && C.is_contiguous(),
        "musa_bf16_gemv requires contiguous tensors.");
    TORCH_CHECK(K % 8 == 0, "musa_bf16_gemv requires K % 8 == 0.");

    const at::musa::OptionalMUSAGuard device_guard(device_of(A));
    musaStream_t stream = at::musa::getCurrentMUSAStream();
    const uint16_t* xp = reinterpret_cast<const uint16_t*>(A.data_ptr());
    const uint16_t* wp = reinterpret_cast<const uint16_t*>(B.data_ptr());
    uint16_t* yp = reinterpret_cast<uint16_t*>(C.data_ptr());

    if (threads == 512 && rows_per_block == 2) {
        musa_dense_bf16_gemv_kernel<2, 512>
            <<<(N + 1) / 2, 512, 0, stream>>>(xp, wp, yp, N, K);
    } else if (threads == 256 && rows_per_block == 4) {
        musa_dense_bf16_gemv_kernel<4, 256>
            <<<(N + 3) / 4, 256, 0, stream>>>(xp, wp, yp, N, K);
    } else {
        TORCH_CHECK(
            false,
            "musa_bf16_gemv supports (rows_per_block=2, threads=512) or "
            "(rows_per_block=4, threads=256), got rows_per_block=",
            rows_per_block,
            ", threads=",
            threads);
    }
}
