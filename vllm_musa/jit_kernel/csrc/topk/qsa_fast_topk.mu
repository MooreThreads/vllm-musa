// QSA fast top-k (MUSA / MTT S5000), matching the CUDA fast_topk contract.
//
// Three changes over the first port, all measured in topk_bench/RESULTS.md:
//   * the per-round histogram scan runs in warp 0 only, which removes two block
//     barriers per refinement round (the scan, not the candidate count,
//     dominates the refinement cost);
//   * the refinement pool is stored as uint16 when the row is narrow enough for
//     it, halving the shared memory for the same 4096-candidate depth and so
//     raising occupancy from 5 to 10 blocks/SM;
//   * the block size is a per-launch tier (1024/512/256/128 threads) picked from
//     the row count and width: wide blocks shorten the per-row critical path for
//     the low-parallelism decode shapes, narrow blocks win on narrow many-row
//     throughput shapes. The histogram clear loops so it covers all 256 bins at
//     any block width.
#include <cstdint>
#include <cstdlib>
#include <musa_fp16.h>
#include <musa_runtime.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/dtype.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/extra/musa/device_guard.h>
#include <tvm/ffi/function.h>
#include "../common.h"

namespace {

constexpr int kRadix = 256;
constexpr int kSmemInputSize = 4096;
constexpr int kVec = 1;
constexpr int kMaxRounds = 4;
// Block-size tiers from topk_bench/exp_v19.py: with few rows a wide block
// shortens the per-row critical path, with many rows the narrow block wins
// on throughput. Width is a second signal - short rows cannot feed 1024
// threads enough elements per thread to pay for the extra barriers.
constexpr int kRowsThread1024 = 96;
constexpr int kRowsThread512 = 192;
// Rows at or below this stay on the 256-thread tier even for narrow rows,
// where the block is too short to amortise a longer per-row critical path.
constexpr int kRowsThread256 = 320;
constexpr int kMinWidthThread1024 = 8192;
constexpr int kMaxWidthThread128 = 16384;
constexpr int kRowsWideThread1024 = 512;
constexpr int kRowsWideThread512 = 1024;
constexpr int kMinWidthWideThread1024 = 131072;
constexpr int kMinWidthWideThread512 = 65536;

__device__ __forceinline__ uint8_t key8(float x) {
  const __half h = __float2half_rn(x);
  const uint16_t bits = __half_as_ushort(h);
  const uint16_t key = (bits & 0x8000) ? static_cast<uint16_t>(~bits)
                                       : static_cast<uint16_t>(bits | 0x8000);
  return static_cast<uint8_t>(key >> 8);
}

__device__ __forceinline__ uint32_t key32(float x) {
  const uint32_t bits = __float_as_uint(x);
  return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

__device__ __forceinline__ uint32_t pack4(float4 v) {
  return static_cast<uint32_t>(key8(v.x)) |
         (static_cast<uint32_t>(key8(v.y)) << 8) |
         (static_cast<uint32_t>(key8(v.z)) << 16) |
         (static_cast<uint32_t>(key8(v.w)) << 24);
}

template <int kTopK, int kThreads>
__device__ void naive_topk(int32_t* indice, int32_t length) {
  for (int i = static_cast<int>(threadIdx.x); i < kTopK; i += kThreads)
    indice[i] = (i < length) ? i : -1;
}

// Warp 0 only.  Reads the 256-bin histogram (8 bins per lane), zeroes it for
// the next phase, and publishes the bin that the k-th largest falls into plus
// how many elements are still needed from it.
//
//   suf[j] = sum_{i >= j} hist[i],  target = total - topk
//   bin t satisfies suf[t] > topk >= suf[t+1]  <=>  P(t-1) < target <= P(t)
//
// so a forward prefix is enough and each lane can test its own 8 bins locally.
// Same selection, but every warp takes part: one bin per thread, so the
// shuffle prefix is intra-warp and the cross-warp part is one 8-entry array.
// Two barriers, and each thread tests its own bin with `pre - hist`.
__device__ __forceinline__ void warp_scan_select(
    int* __restrict__ s_hist, int topk, int* __restrict__ s_threshold_bin_id,
    int* __restrict__ s_topk, int* __restrict__ s_last_remain,
    int* __restrict__ s_num_next, int* __restrict__ s_counter_reset) {
  if ((static_cast<int>(threadIdx.x) >> 5) != 0) return;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  int h[8];
  int sum = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int idx = lane * 8 + j;
    h[j] = s_hist[idx];
    s_hist[idx] = 0;
    sum += h[j];
  }
  int pre = sum;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const int n = __shfl_up_sync(0xffffffffu, pre, off);
    if (lane >= off) pre += n;
  }
  const int total = __shfl_sync(0xffffffffu, pre, 31);
  const int base = pre - sum;
  const int target = total - topk;
  if (lane == 0) {
    *s_num_next = 0;
    if (s_counter_reset != nullptr) *s_counter_reset = 0;
  }
  if (target > base && target <= pre) {
    int acc = base;
    int thr = -1;
    int pthr = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      acc += h[j];
      if (thr < 0 && acc >= target) {
        thr = lane * 8 + j;
        pthr = acc;
      }
    }
    if (thr >= 0) {
      *s_threshold_bin_id = thr;
      *s_topk = pthr - target;
      *s_last_remain = pthr - target;
    }
  }
}

template <int kTopK, typename IdxT, int kThreads>
__device__ void radix_select_topk(const float* __restrict__ input,
                                  int32_t* __restrict__ index, int row_start,
                                  int length) {
  __shared__ int s_hist[kRadix];
  __shared__ int s_counter;
  __shared__ int s_threshold_bin_id;
  __shared__ int s_num_input[2];
  __shared__ int s_last_remain;
  __shared__ int s_topk;
  __shared__ IdxT s_input_idx[2][kSmemInputSize];

  const int tx = static_cast<int>(threadIdx.x);
  const float* row = input + row_start;
  const int64_t row_off =
      reinterpret_cast<int64_t>(row) - reinterpret_cast<int64_t>(input);
  const bool vec = (kVec != 0) && (row_off % 16 == 0) && (length % 4 == 0);
  const int n4 = vec ? (length >> 2) : 0;
  const float4* __restrict__ row4 = reinterpret_cast<const float4*>(row);

  for (int i = tx; i < kRadix; i += kThreads) s_hist[i] = 0;
  if (tx == 0) {
    s_counter = 0;
    s_num_input[0] = 0;
    s_num_input[1] = 0;
    s_threshold_bin_id = 0;
    s_last_remain = 0;
    s_topk = kTopK;
  }
  __syncthreads();

  // ---- coarse sweep ---------------------------------------------------
  if (vec) {
    for (int i = tx; i < n4; i += kThreads) {
      const uint32_t k = pack4(row4[i]);
      atomicAdd(&s_hist[k & 0xff], 1);
      atomicAdd(&s_hist[(k >> 8) & 0xff], 1);
      atomicAdd(&s_hist[(k >> 16) & 0xff], 1);
      atomicAdd(&s_hist[(k >> 24) & 0xff], 1);
    }
    for (int i = (n4 << 2) + tx; i < length; i += kThreads)
      atomicAdd(&s_hist[key8(row[i])], 1);
  } else {
    for (int i = tx; i < length; i += kThreads)
      atomicAdd(&s_hist[key8(row[i])], 1);
  }
  __syncthreads();

  if ((tx >> 5) == 0)
    warp_scan_select(s_hist, kTopK, &s_threshold_bin_id, &s_topk,
                     &s_last_remain, &s_num_input[0], &s_counter);
  __syncthreads();

  const int threshold_bin = s_threshold_bin_id;
  const bool gather = (s_topk > 0);
  if (kMaxRounds == 0) return;

  // ---- collection sweep (histogram is already zeroed by the scan) -----
  if (vec) {
    for (int i = tx; i < n4; i += kThreads) {
      const uint32_t k = pack4(row4[i]);
      const int base = i << 2;
      const int b0 = static_cast<int>(k & 0xff);
      const int b1 = static_cast<int>((k >> 8) & 0xff);
      const int b2 = static_cast<int>((k >> 16) & 0xff);
      const int b3 = static_cast<int>((k >> 24) & 0xff);
      if (b0 > threshold_bin) { const int p = atomicAdd(&s_counter, 1); if (p < kTopK) index[p] = base + 0; }
      if (b1 > threshold_bin) { const int p = atomicAdd(&s_counter, 1); if (p < kTopK) index[p] = base + 1; }
      if (b2 > threshold_bin) { const int p = atomicAdd(&s_counter, 1); if (p < kTopK) index[p] = base + 2; }
      if (b3 > threshold_bin) { const int p = atomicAdd(&s_counter, 1); if (p < kTopK) index[p] = base + 3; }
      if (gather) {
        if (b0 == threshold_bin) { const int p = atomicAdd(&s_num_input[0], 1); if (p < kSmemInputSize) { s_input_idx[0][p] = static_cast<IdxT>(base + 0); atomicAdd(&s_hist[(key32(row[base + 0]) >> 24) & 0xff], 1); } }
        if (b1 == threshold_bin) { const int p = atomicAdd(&s_num_input[0], 1); if (p < kSmemInputSize) { s_input_idx[0][p] = static_cast<IdxT>(base + 1); atomicAdd(&s_hist[(key32(row[base + 1]) >> 24) & 0xff], 1); } }
        if (b2 == threshold_bin) { const int p = atomicAdd(&s_num_input[0], 1); if (p < kSmemInputSize) { s_input_idx[0][p] = static_cast<IdxT>(base + 2); atomicAdd(&s_hist[(key32(row[base + 2]) >> 24) & 0xff], 1); } }
        if (b3 == threshold_bin) { const int p = atomicAdd(&s_num_input[0], 1); if (p < kSmemInputSize) { s_input_idx[0][p] = static_cast<IdxT>(base + 3); atomicAdd(&s_hist[(key32(row[base + 3]) >> 24) & 0xff], 1); } }
      }
    }
  } else {
    for (int i = tx; i < length; i += kThreads) {
      const float x = row[i];
      const int bin = static_cast<int>(key8(x));
      if (bin > threshold_bin) { const int p = atomicAdd(&s_counter, 1); if (p < kTopK) index[p] = i; }
      if (gather && bin == threshold_bin) {
        const int p = atomicAdd(&s_num_input[0], 1);
        if (p < kSmemInputSize) {
          s_input_idx[0][p] = static_cast<IdxT>(i);
          atomicAdd(&s_hist[(key32(x) >> 24) & 0xff], 1);
        }
      }
    }
  }
  __syncthreads();
  if (!gather) return;

  int topk = s_topk;
  // ---- fp32 refinement rounds ----------------------------------------
#pragma unroll
  for (int round = 0; round < kMaxRounds; ++round) {
    const int r_idx = round & 1;
    const int num_input = min(s_num_input[r_idx], kSmemInputSize);
    const int offset = 24 - round * 8;
    if ((tx >> 5) == 0)
      warp_scan_select(s_hist, topk, &s_threshold_bin_id, &s_topk,
                       &s_last_remain, &s_num_input[r_idx ^ 1], nullptr);
    __syncthreads();

    const int threshold = s_threshold_bin_id;
    topk = s_topk;
    if (topk == 0) {
      for (int i = tx; i < num_input; i += kThreads) {
        const int idx = static_cast<int>(s_input_idx[r_idx][i]);
        const int bin = static_cast<int>((key32(row[idx]) >> offset) & 0xff);
        if (bin > threshold) {
          const int p = atomicAdd(&s_counter, 1);
          if (p < kTopK) index[p] = idx;
        }
      }
      break;
    }

    for (int i = tx; i < num_input; i += kThreads) {
      const int idx = static_cast<int>(s_input_idx[r_idx][i]);
      const uint32_t bits = key32(row[idx]);
      const int bin = static_cast<int>((bits >> offset) & 0xff);
      if (bin > threshold) {
        const int p = atomicAdd(&s_counter, 1);
        if (p < kTopK) index[p] = idx;
      } else if (bin == threshold) {
        if (round == kMaxRounds - 1) {
          const int p = atomicAdd(&s_last_remain, -1);
          if (p > 0) index[kTopK - p] = idx;
        } else {
          const int p = atomicAdd(&s_num_input[r_idx ^ 1], 1);
          if (p < kSmemInputSize) {
            s_input_idx[r_idx ^ 1][p] = static_cast<IdxT>(idx);
            atomicAdd(&s_hist[(bits >> (offset - 8)) & 0xff], 1);
          }
        }
      }
    }
    if (round + 1 < kMaxRounds) __syncthreads();
  }
}

template <int kTopK, typename IdxT, int kThreads>
__global__ __launch_bounds__(kThreads, kThreads >= 1024 ? 1 : (kThreads >= 512 ? 2 : (kThreads >= 256 ? 8 : 12)))
void fast_topk_kernel(
    const float* __restrict__ input, const int32_t* __restrict__ row_starts,
    int32_t* __restrict__ indices, const int32_t* __restrict__ lengths,
    int64_t input_stride) {
  const int bid = static_cast<int>(blockIdx.x);
  const int32_t row_start = row_starts == nullptr ? 0 : row_starts[bid];
  const int32_t length = lengths[bid];
  int32_t* indice = indices + static_cast<int64_t>(bid) * kTopK;
  const float* score = input + static_cast<int64_t>(bid) * input_stride;
  if (length <= kTopK) naive_topk<kTopK, kThreads>(indice, length);
  else radix_select_topk<kTopK, IdxT, kThreads>(score, indice, row_start, length);
}

void check_fast_topk_inputs(
    ffi::TensorView score,
    ffi::TensorView row_starts,
    ffi::TensorView indices,
    ffi::TensorView lengths,
    int64_t topk) {
  CHECK_MUSA_CONTIGUOUS(score);
  CHECK_MUSA_CONTIGUOUS(row_starts);
  CHECK_MUSA_CONTIGUOUS(indices);
  CHECK_MUSA_CONTIGUOUS(lengths);
  TVM_FFI_ICHECK_EQ(score.ndim(), 2);
  TVM_FFI_ICHECK_EQ(score.stride(1), 1);
  TVM_FFI_ICHECK_EQ(row_starts.ndim(), 1);
  TVM_FFI_ICHECK_EQ(lengths.ndim(), 1);
  TVM_FFI_ICHECK_EQ(indices.ndim(), 2);
  TVM_FFI_ICHECK(row_starts.size(0) == 0 || row_starts.size(0) == score.size(0));
  TVM_FFI_ICHECK_EQ(score.size(0), lengths.size(0));
  TVM_FFI_ICHECK_EQ(score.size(0), indices.size(0));
  TVM_FFI_ICHECK_EQ(indices.size(1), topk);
  TVM_FFI_ICHECK(dtype_equal(score.dtype(), dl_float32));
  TVM_FFI_ICHECK(dtype_equal(row_starts.dtype(), dl_int32));
  TVM_FFI_ICHECK(dtype_equal(lengths.dtype(), dl_int32));
  TVM_FFI_ICHECK(dtype_equal(indices.dtype(), dl_int32));
  TVM_FFI_ICHECK_EQ(score.device().device_id, row_starts.device().device_id);
  TVM_FFI_ICHECK_EQ(score.device().device_id, lengths.device().device_id);
  TVM_FFI_ICHECK_EQ(score.device().device_id, indices.device().device_id);
}

template <int kTopK, typename IdxT>
void launch_fast_topk(int rows, int tier, const float* in, const int32_t* rs,
                      int32_t* idx, const int32_t* len, int64_t stride,
                      musaStream_t stream) {
  if (tier == 0)
    fast_topk_kernel<kTopK, IdxT, 1024><<<rows, 1024, 0, stream>>>(in, rs, idx, len, stride);
  else if (tier == 1)
    fast_topk_kernel<kTopK, IdxT, 512><<<rows, 512, 0, stream>>>(in, rs, idx, len, stride);
  else if (tier == 2)
    fast_topk_kernel<kTopK, IdxT, 256><<<rows, 256, 0, stream>>>(in, rs, idx, len, stride);
  else
    fast_topk_kernel<kTopK, IdxT, 128><<<rows, 128, 0, stream>>>(in, rs, idx, len, stride);
}

void vllm_musa_qsa_fast_topk(ffi::TensorView score, ffi::TensorView row_starts,
                        ffi::TensorView indices, ffi::TensorView lengths,
                        int64_t topk) {
  check_fast_topk_inputs(score, row_starts, indices, lengths, topk);
  const int rows = static_cast<int>(score.size(0));
  if (rows == 0) return;
  const int64_t stride = score.stride(0);
  musaStream_t stream = get_stream(score.device());
  const int32_t* rs = row_starts.size(0) == 0
                          ? nullptr
                          : static_cast<const int32_t*>(row_starts.data_ptr());
  auto* in = static_cast<const float*>(score.data_ptr());
  auto* idx = static_cast<int32_t*>(indices.data_ptr());
  auto* len = static_cast<const int32_t*>(lengths.data_ptr());
  ffi::MUSADeviceGuard guard(score.device().device_id);
  const int64_t width = score.size(1);
  const bool narrow = width <= 65536;
  int tier = 2;
  if (rows <= kRowsThread1024 && width >= kMinWidthThread1024)
    tier = 0;
  else if (rows <= kRowsThread512)
    tier = 1;
  else if (rows <= kRowsWideThread1024 &&
           width >= kMinWidthWideThread1024)
    tier = 0;
  else if (rows <= kRowsWideThread512 && width >= kMinWidthWideThread512)
    tier = 1;
  else if (width <= kMaxWidthThread128 && rows > kRowsThread256)
    tier = 3;
  if (topk == 512) {
    if (narrow)
      launch_fast_topk<512, uint16_t>(rows, tier, in, rs, idx, len, stride, stream);
    else
      launch_fast_topk<512, uint32_t>(rows, tier, in, rs, idx, len, stride, stream);
  } else if (topk == 2048) {
    if (narrow)
      launch_fast_topk<2048, uint16_t>(rows, tier, in, rs, idx, len, stride, stream);
    else
      launch_fast_topk<2048, uint32_t>(rows, tier, in, rs, idx, len, stride, stream);
  } else {
    TVM_FFI_THROW(ValueError)
        << "vllm_musa_qsa_fast_topk only supports topk=512 or 2048";
  }
  const musaError_t err = musaGetLastError();
  TVM_FFI_ICHECK_EQ(err, musaSuccess) << "MUSA fast_topk kernel failed: " << musaGetErrorString(err);
}
}  // namespace

TVM_FFI_DLL_EXPORT_TYPED_FUNC(vllm_musa_qsa_fast_topk, vllm_musa_qsa_fast_topk);
