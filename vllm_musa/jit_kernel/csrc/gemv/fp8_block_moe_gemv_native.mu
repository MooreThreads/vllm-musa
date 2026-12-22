// Native small-M MoE GEMVs for FP8 weights with square block scales and BF16
// activations (W8A16). Supported block sizes are 16, 32, 64, and 128.
//
// Two launches replace the routed-row Triton GEMVs for a decode step:
//   1. fp8_block_moe_w13_swiglu: [M, K] bf16 x [E, 2N, K] fp8 ->
//      [M, topk, N] bf16 with fused SwiGLU (and an optional clamp).
//   2. fp8_block_moe_down_reduce: [M, topk, N] bf16 x [E, K, N] fp8 ->
//      [M, K] bf16 with the top-k weighted route reduction inside the kernel.
//
// Each warp owns one W13 output channel and computes both its gate and up rows,
// reusing the activation vector across the two FP8 weight loads. The down kernel
// assigns kChannelsPerSubwarp output channels to each (route, k-lane) subwarp so
// the intermediate activation is reused across the output channels too.
#include <cstdint>

#include <musa_bf16.h>
#include <musa_fp16.h>
#include <musa_fp8.h>
#include <musa_runtime.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/dtype.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/extra/musa/device_guard.h>
#include <tvm/ffi/function.h>

#include "../common.h"

namespace ffi = tvm::ffi;

namespace {

constexpr int kWarpSize = 32;
constexpr int kVec = 16;
constexpr int kMaxTopK = 16;

using half4_t = _Float16 __attribute__((ext_vector_type(4)));
using fp8x4_t = unsigned char __attribute__((vector_size(4)));

__device__ __forceinline__ void load_bf16x16(const __mt_bfloat16* ptr,
                                             float (&dst)[kVec]) {
  const uint4 r0 = *reinterpret_cast<const uint4*>(ptr);
  const uint4 r1 = *reinterpret_cast<const uint4*>(ptr + 8);
  const uint32_t w[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    dst[i * 2] = __uint_as_float(w[i] << 16);
    dst[i * 2 + 1] = __uint_as_float(w[i] & 0xffff0000u);
  }
}

__device__ __forceinline__ void load_fp8x16(const __mt_fp8_e4m3* ptr,
                                            float (&dst)[kVec]) {
  const uint4 raw = *reinterpret_cast<const uint4*>(ptr);
  const fp8x4_t* q = reinterpret_cast<const fp8x4_t*>(&raw);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const half4_t h = __musa_e4m32f16_rn_bst4(q[i]);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      dst[i * 4 + j] = static_cast<float>(h[j]);
    }
  }
}

inline void check_launch(const char* name) {
  const musaError_t err = musaGetLastError();
  TVM_FFI_ICHECK_EQ(err, musaSuccess)
      << "MUSA " << name << " kernel failed: " << musaGetErrorString(err);
}

template <int kWarpsPerCta, int kScaleBlock, bool kClamp>
__global__ void __launch_bounds__(kWarpsPerCta * kWarpSize)
fp8_block_moe_w13_swiglu_kernel(__mt_bfloat16* __restrict__ out,
                                const __mt_bfloat16* __restrict__ x,
                                const __mt_fp8_e4m3* __restrict__ w1,
                                const float* __restrict__ w1_scale,
                                const int32_t* __restrict__ topk_ids,
                                int top_k, int num_experts, int N, int K,
                                int scale_n_len, int scale_k_len,
                                float clamp_limit) {
  static_assert(kScaleBlock % kVec == 0);
  constexpr int kScaleLanes = kScaleBlock / kVec;
  const int warp = threadIdx.x / kWarpSize;
  const int lane = threadIdx.x % kWarpSize;
  const int n = static_cast<int>(blockIdx.x) * kWarpsPerCta + warp;
  const int m = static_cast<int>(blockIdx.y);
  const int r = static_cast<int>(blockIdx.z);
  if (n >= N) return;

  const int64_t route_offset = static_cast<int64_t>(m) * top_k + r;
  const int64_t out_offset =
      (static_cast<int64_t>(m) * top_k + r) * N + n;
  const int e = topk_ids[route_offset];
  if (e < 0 || e >= num_experts) {
    if (lane == 0) out[out_offset] = __float2bfloat16_rn(0.0f);
    return;
  }

  const __mt_bfloat16* a_row = x + static_cast<int64_t>(m) * K;
  const __mt_fp8_e4m3* gate_row =
      w1 + (static_cast<int64_t>(e) * (2 * N) + n) * K;
  const __mt_fp8_e4m3* up_row = gate_row + static_cast<int64_t>(N) * K;
  const float* gate_scale_row =
      w1_scale +
      (static_cast<int64_t>(e) * scale_n_len + n / kScaleBlock) *
          scale_k_len;
  const float* up_scale_row =
      w1_scale +
      (static_cast<int64_t>(e) * scale_n_len + (n + N) / kScaleBlock) *
          scale_k_len;

  float gate_acc = 0.0f;
  float up_acc = 0.0f;
  constexpr int kStep = kWarpSize * kVec;
  for (int k_base = 0; k_base < K; k_base += kStep) {
    const int k = k_base + lane * kVec;
    if (k >= K) continue;
    const int scale_idx =
        (k_base / kScaleBlock) + (lane / kScaleLanes);
    const float gate_scale = gate_scale_row[scale_idx];
    const float up_scale = up_scale_row[scale_idx];

    float a[kVec];
    load_bf16x16(a_row + k, a);
    const uint4 gate_raw = *reinterpret_cast<const uint4*>(gate_row + k);
    const uint4 up_raw = *reinterpret_cast<const uint4*>(up_row + k);
    const fp8x4_t* gate_q = reinterpret_cast<const fp8x4_t*>(&gate_raw);
    const fp8x4_t* up_q = reinterpret_cast<const fp8x4_t*>(&up_raw);

    float gp0 = 0.0f;
    float gp1 = 0.0f;
    float up0 = 0.0f;
    float up1 = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const half4_t gh = __musa_e4m32f16_rn_bst4(gate_q[i]);
      const half4_t uh = __musa_e4m32f16_rn_bst4(up_q[i]);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float av = a[i * 4 + j];
        const float gv = static_cast<float>(gh[j]);
        const float uv = static_cast<float>(uh[j]);
        if (j & 1) {
          gp1 = fmaf(gv, av, gp1);
          up1 = fmaf(uv, av, up1);
        } else {
          gp0 = fmaf(gv, av, gp0);
          up0 = fmaf(uv, av, up0);
        }
      }
    }
    gate_acc = fmaf(gp0 + gp1, gate_scale, gate_acc);
    up_acc = fmaf(up0 + up1, up_scale, up_acc);
  }

  float gate = gate_acc;
  float up = up_acc;
#pragma unroll
  for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
    gate += __shfl_down_sync(0xffffffffu, gate, offset);
    up += __shfl_down_sync(0xffffffffu, up, offset);
  }
  if (lane == 0) {
    if constexpr (kClamp) {
      gate = fminf(gate, clamp_limit);
      up = fminf(fmaxf(up, -clamp_limit), clamp_limit);
    }
    const float silu = gate / (1.0f + __expf(-gate));
    out[out_offset] = __float2bfloat16_rn(silu * up);
  }
}

template <int kScaleBlock, int kBlockN, int kChannelsPerSubwarp,
          int kLanesPerChannel, int kTopK>
__global__ void __launch_bounds__(
    (kBlockN / kChannelsPerSubwarp) * kLanesPerChannel *
    (kTopK > 0 ? kTopK : kMaxTopK))
fp8_block_moe_down_reduce_kernel(__mt_bfloat16* __restrict__ out,
                                 const __mt_bfloat16* __restrict__ a,
                                 const __mt_fp8_e4m3* __restrict__ w2,
                                 const float* __restrict__ w2_scale,
                                 const float* __restrict__ topk_weights,
                                 const int32_t* __restrict__ topk_ids,
                                 int num_experts, int N, int K,
                                 int scale_n_len, int scale_k_len,
                                 int runtime_top_k) {
  static_assert(kBlockN % kChannelsPerSubwarp == 0);
  static_assert(kChannelsPerSubwarp > 0 && kChannelsPerSubwarp <= 4);
  static_assert(kLanesPerChannel == 4 || kLanesPerChannel == 8 ||
                kLanesPerChannel == 16 || kLanesPerChannel == 32);
  constexpr int kChannelGroups = kBlockN / kChannelsPerSubwarp;
  const int top_k = (kTopK > 0) ? kTopK : runtime_top_k;
  __shared__ float route_partial[kBlockN * kMaxTopK];

  const int subwarp = threadIdx.x / kLanesPerChannel;
  const int t_k = threadIdx.x % kLanesPerChannel;
  const int route = subwarp % top_k;
  const int group = subwarp / top_k;
  const int m = static_cast<int>(blockIdx.y);
  const int n_base =
      static_cast<int>(blockIdx.x) * kBlockN +
      group * kChannelsPerSubwarp;
  const int64_t route_offset = static_cast<int64_t>(m) * top_k + route;
  const int e = topk_ids[route_offset];
  const float route_weight = topk_weights[route_offset];
  const bool valid_expert = e >= 0 && e < num_experts;

  float acc[kChannelsPerSubwarp];
#pragma unroll
  for (int c = 0; c < kChannelsPerSubwarp; ++c) acc[c] = 0.0f;

  if (valid_expert) {
    const __mt_bfloat16* a_row =
        a + (static_cast<int64_t>(m) * top_k + route) * N;
    const __mt_fp8_e4m3* b_rows[kChannelsPerSubwarp];
    const float* scale_rows[kChannelsPerSubwarp];
    bool valid_n[kChannelsPerSubwarp];
#pragma unroll
    for (int c = 0; c < kChannelsPerSubwarp; ++c) {
      const int n = n_base + c;
      valid_n[c] = n < K;
      b_rows[c] =
          w2 + (static_cast<int64_t>(e) * K + n) * N;
      scale_rows[c] =
          w2_scale +
          (static_cast<int64_t>(e) * scale_n_len + n / kScaleBlock) *
              scale_k_len;
    }
    constexpr int kStep = kLanesPerChannel * kVec;
    for (int k_base = 0; k_base < N; k_base += kStep) {
      const int k = k_base + t_k * kVec;
      if (k >= N) continue;
      float av[kVec];
      load_bf16x16(a_row + k, av);
#pragma unroll
      for (int c = 0; c < kChannelsPerSubwarp; ++c) {
        if (!valid_n[c]) continue;
        float bv[kVec];
        load_fp8x16(b_rows[c] + k, bv);
        const float scale = scale_rows[c][k / kScaleBlock];
        float p0 = 0.0f;
        float p1 = 0.0f;
#pragma unroll
        for (int j = 0; j < kVec; j += 2) {
          p0 = fmaf(av[j], bv[j], p0);
          p1 = fmaf(av[j + 1], bv[j + 1], p1);
        }
        acc[c] = fmaf(p0 + p1, scale, acc[c]);
      }
    }
  }

#pragma unroll
  for (int offset = kLanesPerChannel / 2; offset > 0; offset >>= 1) {
#pragma unroll
    for (int c = 0; c < kChannelsPerSubwarp; ++c) {
      acc[c] += __shfl_down_sync(0xffffffffu, acc[c], offset,
                                 kLanesPerChannel);
    }
  }
  if (t_k == 0) {
#pragma unroll
    for (int c = 0; c < kChannelsPerSubwarp; ++c) {
      const int n = n_base + c;
      const int channel_slot = group * kChannelsPerSubwarp + c;
      route_partial[channel_slot * top_k + route] =
          (valid_expert && n < K) ? acc[c] * route_weight : 0.0f;
    }
  }
  __syncthreads();

  if (threadIdx.x < kBlockN) {
    const int out_n =
        static_cast<int>(blockIdx.x) * kBlockN + threadIdx.x;
    if (out_n < K) {
      float total = 0.0f;
      const int slot = threadIdx.x * top_k;
      if constexpr (kTopK > 0) {
#pragma unroll
        for (int r_i = 0; r_i < kTopK; ++r_i) {
          total += route_partial[slot + r_i];
        }
      } else {
        for (int r_i = 0; r_i < top_k; ++r_i) {
          total += route_partial[slot + r_i];
        }
      }
      out[static_cast<int64_t>(m) * K + out_n] =
          __float2bfloat16_rn(total);
    }
  }
}

inline bool is_supported_scale_block(int block) {
  return block == 16 || block == 32 || block == 64 || block == 128;
}

template <int kScaleBlock>
void launch_w13_swiglu(musaStream_t stream, __mt_bfloat16* out,
                       const __mt_bfloat16* x, const __mt_fp8_e4m3* w1,
                       const float* w1_scale, const int32_t* topk_ids,
                       int top_k, int num_experts, int N, int K,
                       int scale_n_len, int scale_k_len, int num_tokens,
                       float limit) {
  constexpr int kWarpsPerCta = 4;
  const dim3 grid((N + kWarpsPerCta - 1) / kWarpsPerCta, num_tokens, top_k);
  const dim3 block(kWarpsPerCta * kWarpSize);
  if (limit > 0.0f) {
    fp8_block_moe_w13_swiglu_kernel<kWarpsPerCta, kScaleBlock, true>
        <<<grid, block, 0, stream>>>(out, x, w1, w1_scale, topk_ids, top_k,
                                     num_experts, N, K, scale_n_len,
                                     scale_k_len, limit);
  } else {
    fp8_block_moe_w13_swiglu_kernel<kWarpsPerCta, kScaleBlock, false>
        <<<grid, block, 0, stream>>>(out, x, w1, w1_scale, topk_ids, top_k,
                                     num_experts, N, K, scale_n_len,
                                     scale_k_len, limit);
  }
}

template <int kScaleBlock>
void launch_down_reduce(musaStream_t stream, __mt_bfloat16* out,
                        const __mt_bfloat16* a, const __mt_fp8_e4m3* w2,
                        const float* w2_scale, const float* topk_weights,
                        const int32_t* topk_ids, int num_experts, int N,
                        int K, int scale_n_len, int scale_k_len,
                        int num_tokens, int top_k) {
  constexpr int kBlockN = 8;
  constexpr int kChannelsPerSubwarp = 2;
  constexpr int kLanesPerChannel = 4;
  constexpr int kChannelGroups = kBlockN / kChannelsPerSubwarp;
  const dim3 grid((K + kBlockN - 1) / kBlockN, num_tokens);
  const dim3 block(kChannelGroups * kLanesPerChannel * top_k);
  if (top_k == 10) {
    fp8_block_moe_down_reduce_kernel<kScaleBlock, kBlockN,
                                     kChannelsPerSubwarp, kLanesPerChannel, 10>
        <<<grid, block, 0, stream>>>(out, a, w2, w2_scale, topk_weights,
                                     topk_ids, num_experts, N, K, scale_n_len,
                                     scale_k_len, top_k);
  } else {
    fp8_block_moe_down_reduce_kernel<kScaleBlock, kBlockN,
                                     kChannelsPerSubwarp, kLanesPerChannel, 0>
        <<<grid, block, 0, stream>>>(out, a, w2, w2_scale, topk_weights,
                                     topk_ids, num_experts, N, K, scale_n_len,
                                     scale_k_len, top_k);
  }
}

void fp8_block_moe_w13_swiglu(ffi::TensorView x, ffi::TensorView w1,
                              ffi::TensorView w1_scale,
                              ffi::TensorView topk_ids, ffi::TensorView out,
                              double clamp_limit) {
  CHECK_MUSA(x);
  TVM_FFI_ICHECK_EQ(x.device().device_id, w1.device().device_id);
  TVM_FFI_ICHECK_EQ(x.device().device_id, w1_scale.device().device_id);
  TVM_FFI_ICHECK_EQ(x.device().device_id, topk_ids.device().device_id);
  TVM_FFI_ICHECK_EQ(x.device().device_id, out.device().device_id);
  TVM_FFI_ICHECK_EQ(x.ndim(), 2);
  TVM_FFI_ICHECK_EQ(w1.ndim(), 3);
  TVM_FFI_ICHECK_EQ(w1_scale.ndim(), 3);
  TVM_FFI_ICHECK_EQ(topk_ids.ndim(), 2);
  TVM_FFI_ICHECK_EQ(out.ndim(), 3);
  TVM_FFI_ICHECK(dtype_equal(x.dtype(), dl_bfloat16));
  TVM_FFI_ICHECK(dtype_equal(w1.dtype(), dl_float8_e4m3fn));
  TVM_FFI_ICHECK(dtype_equal(w1_scale.dtype(), dl_float32));
  TVM_FFI_ICHECK(dtype_equal(topk_ids.dtype(), dl_int32));
  TVM_FFI_ICHECK(dtype_equal(out.dtype(), dl_bfloat16));
  TVM_FFI_ICHECK(x.IsContiguous());
  TVM_FFI_ICHECK(w1.IsContiguous());
  TVM_FFI_ICHECK(w1_scale.IsContiguous());
  TVM_FFI_ICHECK(topk_ids.IsContiguous());
  TVM_FFI_ICHECK(out.IsContiguous());

  const int num_tokens = static_cast<int>(x.size(0));
  const int K = static_cast<int>(x.size(1));
  const int num_experts = static_cast<int>(w1.size(0));
  const int N = static_cast<int>(out.size(2));
  const int top_k = static_cast<int>(topk_ids.size(1));
  TVM_FFI_ICHECK_EQ(out.size(0), num_tokens);
  TVM_FFI_ICHECK_EQ(out.size(1), top_k);
  TVM_FFI_ICHECK_EQ(topk_ids.size(0), num_tokens);
  TVM_FFI_ICHECK_EQ(w1.size(1), 2 * N);
  TVM_FFI_ICHECK_EQ(w1.size(2), K);
  TVM_FFI_ICHECK_EQ(w1_scale.size(0), num_experts);
  TVM_FFI_ICHECK_GT(w1_scale.size(2), 0);
  const int scale_k_len = static_cast<int>(w1_scale.size(2));
  TVM_FFI_ICHECK_EQ(K % scale_k_len, 0);
  const int scale_block = K / scale_k_len;
  TVM_FFI_ICHECK(is_supported_scale_block(scale_block));
  const int scale_n_len = static_cast<int>(w1_scale.size(1));
  TVM_FFI_ICHECK_EQ(scale_n_len * scale_block,
                    static_cast<int>(w1.size(1)));
  TVM_FFI_ICHECK_EQ(K % scale_block, 0);
  TVM_FFI_ICHECK_EQ(N % scale_block, 0);
  TVM_FFI_ICHECK_LE(top_k, kMaxTopK);
  TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16, 0);
  TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(w1.data_ptr()) % 16, 0);

  ffi::MUSADeviceGuard device_guard(x.device().device_id);
  musaStream_t stream = get_stream(x.device());
  const float limit = static_cast<float>(clamp_limit);
  auto* out_ptr = static_cast<__mt_bfloat16*>(out.data_ptr());
  const auto* x_ptr = static_cast<const __mt_bfloat16*>(x.data_ptr());
  const auto* w1_ptr = static_cast<const __mt_fp8_e4m3*>(w1.data_ptr());
  const auto* w1_scale_ptr = static_cast<const float*>(w1_scale.data_ptr());
  const auto* topk_ids_ptr = static_cast<const int32_t*>(topk_ids.data_ptr());
  switch (scale_block) {
    case 16:
      launch_w13_swiglu<16>(stream, out_ptr, x_ptr, w1_ptr, w1_scale_ptr,
                            topk_ids_ptr, top_k, num_experts, N, K,
                            scale_n_len, scale_k_len, num_tokens, limit);
      break;
    case 32:
      launch_w13_swiglu<32>(stream, out_ptr, x_ptr, w1_ptr, w1_scale_ptr,
                            topk_ids_ptr, top_k, num_experts, N, K,
                            scale_n_len, scale_k_len, num_tokens, limit);
      break;
    case 64:
      launch_w13_swiglu<64>(stream, out_ptr, x_ptr, w1_ptr, w1_scale_ptr,
                            topk_ids_ptr, top_k, num_experts, N, K,
                            scale_n_len, scale_k_len, num_tokens, limit);
      break;
    default:
      launch_w13_swiglu<128>(stream, out_ptr, x_ptr, w1_ptr, w1_scale_ptr,
                             topk_ids_ptr, top_k, num_experts, N, K,
                             scale_n_len, scale_k_len, num_tokens, limit);
      break;
  }
  check_launch("fp8_block_moe_w13_swiglu");
}

void fp8_block_moe_down_reduce(ffi::TensorView a, ffi::TensorView w2,
                               ffi::TensorView w2_scale,
                               ffi::TensorView topk_weights,
                               ffi::TensorView topk_ids,
                               ffi::TensorView out) {
  CHECK_MUSA(a);
  TVM_FFI_ICHECK_EQ(a.device().device_id, w2.device().device_id);
  TVM_FFI_ICHECK_EQ(a.device().device_id, w2_scale.device().device_id);
  TVM_FFI_ICHECK_EQ(a.device().device_id, topk_weights.device().device_id);
  TVM_FFI_ICHECK_EQ(a.device().device_id, topk_ids.device().device_id);
  TVM_FFI_ICHECK_EQ(a.device().device_id, out.device().device_id);
  TVM_FFI_ICHECK_EQ(a.ndim(), 3);
  TVM_FFI_ICHECK_EQ(w2.ndim(), 3);
  TVM_FFI_ICHECK_EQ(w2_scale.ndim(), 3);
  TVM_FFI_ICHECK_EQ(topk_weights.ndim(), 2);
  TVM_FFI_ICHECK_EQ(topk_ids.ndim(), 2);
  TVM_FFI_ICHECK_EQ(out.ndim(), 2);
  TVM_FFI_ICHECK(dtype_equal(a.dtype(), dl_bfloat16));
  TVM_FFI_ICHECK(dtype_equal(w2.dtype(), dl_float8_e4m3fn));
  TVM_FFI_ICHECK(dtype_equal(w2_scale.dtype(), dl_float32));
  TVM_FFI_ICHECK(dtype_equal(topk_weights.dtype(), dl_float32));
  TVM_FFI_ICHECK(dtype_equal(topk_ids.dtype(), dl_int32));
  TVM_FFI_ICHECK(dtype_equal(out.dtype(), dl_bfloat16));
  TVM_FFI_ICHECK(a.IsContiguous());
  TVM_FFI_ICHECK(w2.IsContiguous());
  TVM_FFI_ICHECK(w2_scale.IsContiguous());
  TVM_FFI_ICHECK(topk_weights.IsContiguous());
  TVM_FFI_ICHECK(topk_ids.IsContiguous());
  TVM_FFI_ICHECK(out.IsContiguous());

  const int num_tokens = static_cast<int>(a.size(0));
  const int top_k = static_cast<int>(a.size(1));
  const int N = static_cast<int>(a.size(2));
  const int num_experts = static_cast<int>(w2.size(0));
  const int K = static_cast<int>(w2.size(1));
  TVM_FFI_ICHECK_EQ(w2.size(2), N);
  TVM_FFI_ICHECK_EQ(topk_ids.size(0), num_tokens);
  TVM_FFI_ICHECK_EQ(topk_ids.size(1), top_k);
  TVM_FFI_ICHECK_EQ(topk_weights.size(0), num_tokens);
  TVM_FFI_ICHECK_EQ(topk_weights.size(1), top_k);
  TVM_FFI_ICHECK_EQ(out.size(0), num_tokens);
  TVM_FFI_ICHECK_EQ(out.size(1), K);
  TVM_FFI_ICHECK_EQ(w2_scale.size(0), num_experts);
  TVM_FFI_ICHECK_GT(w2_scale.size(2), 0);
  const int scale_k_len = static_cast<int>(w2_scale.size(2));
  TVM_FFI_ICHECK_EQ(N % scale_k_len, 0);
  const int scale_block = N / scale_k_len;
  TVM_FFI_ICHECK(is_supported_scale_block(scale_block));
  const int scale_n_len = static_cast<int>(w2_scale.size(1));
  TVM_FFI_ICHECK_EQ(scale_n_len * scale_block, K);
  TVM_FFI_ICHECK_EQ(K % scale_block, 0);
  TVM_FFI_ICHECK_EQ(N % scale_block, 0);
  TVM_FFI_ICHECK_LE(top_k, kMaxTopK);
  TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(a.data_ptr()) % 16, 0);
  TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(w2.data_ptr()) % 16, 0);

  ffi::MUSADeviceGuard device_guard(a.device().device_id);
  musaStream_t stream = get_stream(a.device());
  auto* out_ptr = static_cast<__mt_bfloat16*>(out.data_ptr());
  const auto* a_ptr = static_cast<const __mt_bfloat16*>(a.data_ptr());
  const auto* w2_ptr = static_cast<const __mt_fp8_e4m3*>(w2.data_ptr());
  const auto* w2_scale_ptr = static_cast<const float*>(w2_scale.data_ptr());
  const auto* topk_weights_ptr =
      static_cast<const float*>(topk_weights.data_ptr());
  const auto* topk_ids_ptr = static_cast<const int32_t*>(topk_ids.data_ptr());
  switch (scale_block) {
    case 16:
      launch_down_reduce<16>(stream, out_ptr, a_ptr, w2_ptr, w2_scale_ptr,
                             topk_weights_ptr, topk_ids_ptr, num_experts, N,
                             K, scale_n_len, scale_k_len, num_tokens, top_k);
      break;
    case 32:
      launch_down_reduce<32>(stream, out_ptr, a_ptr, w2_ptr, w2_scale_ptr,
                             topk_weights_ptr, topk_ids_ptr, num_experts, N,
                             K, scale_n_len, scale_k_len, num_tokens, top_k);
      break;
    case 64:
      launch_down_reduce<64>(stream, out_ptr, a_ptr, w2_ptr, w2_scale_ptr,
                             topk_weights_ptr, topk_ids_ptr, num_experts, N,
                             K, scale_n_len, scale_k_len, num_tokens, top_k);
      break;
    default:
      launch_down_reduce<128>(stream, out_ptr, a_ptr, w2_ptr, w2_scale_ptr,
                              topk_weights_ptr, topk_ids_ptr, num_experts, N,
                              K, scale_n_len, scale_k_len, num_tokens, top_k);
      break;
  }
  check_launch("fp8_block_moe_down_reduce");
}

}  // namespace

TVM_FFI_DLL_EXPORT_TYPED_FUNC(fp8_block_moe_w13_swiglu,
                              fp8_block_moe_w13_swiglu);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(fp8_block_moe_down_reduce,
                              fp8_block_moe_down_reduce);
