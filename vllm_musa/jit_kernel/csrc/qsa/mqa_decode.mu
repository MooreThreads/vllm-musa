// Native MUSA paged-MQA score kernel for the Qwen QSA decode indexer.
//
// Adapts the MP31 kernel from SGLang qzg/qwen4-opt to vLLM's packed QSA cache:
//   * one CTA handles one query row and walks its visible compressed pages;
//   * block/token strides come from the actual cache view; and
//   * decode_query_len maps speculative query rows back to their request table.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <type_traits>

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

namespace {

using bf16 = __mt_bfloat16;

constexpr int kHeads = 4;
constexpr int kHeadDim = 128;
constexpr int kTile = 64;

template <typename T>
struct QKTraits;

template <>
struct QKTraits<bf16> {
  using Pair = __mt_bfloat162;
  static constexpr int kPerVec = 8;

  __device__ static void widen(const Pair& pair, float& lo, float& hi) {
    const float2 value = __bfloat1622float2(pair);
    lo = value.x;
    hi = value.y;
  }
};

template <>
struct QKTraits<__mt_fp8_e4m3> {
  using Pair = __mt_fp8x2_storage_t;
  static constexpr int kPerVec = 16;

  __device__ static void widen(const Pair& pair, float& lo, float& hi) {
    const __half2_raw raw =
        __musa_cvt_fp8x2_to_halfraw2(pair, __MT_E4M3);
    const __half2 value = *reinterpret_cast<const __half2*>(&raw);
    const float2 widened = __half22float2(value);
    lo = widened.x;
    hi = widened.y;
  }
};

// lane = position_lane * 8 + head * 2 + half. Each warp pass therefore
// consumes four positions and all four query heads with contiguous 16 B loads.
template <typename QT, int THREADS, int PAGE_SIZE>
__global__ void __launch_bounds__(THREADS, 2) qsa_mqa_decode_kernel(
    const QT* __restrict__ q,
    const QT* __restrict__ k_cache,
    const int* __restrict__ page_table,
    const int* __restrict__ visible_blocks,
    float* __restrict__ logits,
    float inv_scale,
    int max_pages,
    int out_width,
    int num_pages,
    int decode_query_len,
    int64_t cache_block_stride,
    int64_t cache_token_stride) {
  constexpr int kWarps = THREADS / 32;
  constexpr int kPositionsPerWarpPass = 4;
  constexpr int kPassesPerTile =
      kTile / (kWarps * kPositionsPerWarpPass);
  constexpr int kHalfDim = kHeadDim / 2;
  using Traits = QKTraits<QT>;
  constexpr int kQueryVecs = kHalfDim / Traits::kPerVec;
  constexpr int kKeyVecs = kHalfDim / Traits::kPerVec;

  const int row = blockIdx.x;
  const int request = row / decode_query_len;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int position_lane = lane >> 3;
  const int head = (lane >> 1) & (kHeads - 1);
  const int half = lane & 1;

  // Keep one half-head of the query resident in registers for the entire CTA.
  float query[kHalfDim];
  {
    const QT* source =
        q + ((size_t)row * kHeads + head) * kHeadDim + half * kHalfDim;
    const uint4* vectors = reinterpret_cast<const uint4*>(source);
#pragma unroll
    for (int i = 0; i < kQueryVecs; ++i) {
      const uint4 raw = vectors[i];
      const typename Traits::Pair* pairs =
          reinterpret_cast<const typename Traits::Pair*>(&raw);
#pragma unroll
      for (int j = 0; j < Traits::kPerVec / 2; ++j) {
        float& lo = query[i * Traits::kPerVec + 2 * j];
        float& hi = query[i * Traits::kPerVec + 2 * j + 1];
        Traits::widen(pairs[j], lo, hi);
      }
    }
  }

  const int length = visible_blocks[row];
  float* logits_row = logits + (size_t)row * out_width;
  if (length <= 0) return;

  const int num_tiles = (length + kTile - 1) / kTile;
  const int* request_pages = page_table + (size_t)request * max_pages;

  for (int tile = blockIdx.y; tile < num_tiles; tile += gridDim.y) {
#pragma unroll
    for (int pass = 0; pass < kPassesPerTile; ++pass) {
      const int position_in_tile =
          warp * (kPassesPerTile * kPositionsPerWarpPass) +
          pass * kPositionsPerWarpPass + position_lane;
      const int position = tile * kTile + position_in_tile;

      // Page-table padding is stale by contract, but clamp speculative loads so
      // the kernel can never leave the cache allocation.
      const int logical_page = position / PAGE_SIZE;
      int physical_page =
          logical_page < max_pages ? request_pages[logical_page] : 0;
      physical_page =
          min(max(physical_page, 0), max(num_pages - 1, 0));
      const int page_offset = position - logical_page * PAGE_SIZE;
      const QT* key = k_cache + (size_t)physical_page * cache_block_stride +
                      (size_t)page_offset * cache_token_stride +
                      half * kHalfDim;
      const uint4* vectors = reinterpret_cast<const uint4*>(key);
      uint4 raw[kKeyVecs];
#pragma unroll
      for (int i = 0; i < kKeyVecs; ++i) raw[i] = vectors[i];

      float accum = 0.f;
#pragma unroll
      for (int i = 0; i < kKeyVecs; ++i) {
        const typename Traits::Pair* pairs =
            reinterpret_cast<const typename Traits::Pair*>(&raw[i]);
#pragma unroll
        for (int j = 0; j < Traits::kPerVec / 2; ++j) {
          float lo;
          float hi;
          Traits::widen(pairs[j], lo, hi);
          accum = fmaf(lo, query[i * Traits::kPerVec + 2 * j], accum);
          accum =
              fmaf(hi, query[i * Traits::kPerVec + 2 * j + 1], accum);
        }
      }

      accum += __shfl_xor_sync(0xffffffffu, accum, 1);
      // torch clamp_min and the Triton reference preserve NaN. fmaxf(NaN, 0)
      // would silently turn it into a valid zero score.
      accum = accum == accum ? fmaxf(accum, 0.f) : accum;
      accum += __shfl_xor_sync(0xffffffffu, accum, 2);
      accum += __shfl_xor_sync(0xffffffffu, accum, 4);
      if ((lane & 7) == 0 && position < out_width) {
        // Mask the unused tail of the final processed tile. Consumers still
        // mask top-k by visible_blocks; writing this padding makes the partial
        // tile contract deterministic without clearing the full 4-32 MiB
        // logits row.
        if (position < length) {
          logits_row[position] = accum * inv_scale;
        } else if (position < (tile + 1) * kTile) {
          logits_row[position] = -INFINITY;
        }
      }
    }
  }
}

template <typename QT, int THREADS>
void launch(
    const QT* q,
    const QT* k_cache,
    const int* page_table,
    const int* visible_blocks,
    float* logits,
    float inv_scale,
    int max_pages,
    int out_width,
    int num_pages,
    int page_size,
    int rows,
    int decode_query_len,
    int ctas_per_row,
    int64_t cache_block_stride,
    int64_t cache_token_stride,
    musaStream_t stream) {
  const dim3 grid(rows, ctas_per_row);
  switch (page_size) {
    case 4:
      qsa_mqa_decode_kernel<QT, THREADS, 4><<<grid, THREADS, 0, stream>>>(
          q, k_cache, page_table, visible_blocks, logits, inv_scale, max_pages,
          out_width, num_pages, decode_query_len, cache_block_stride,
          cache_token_stride);
      break;
    case 8:
      qsa_mqa_decode_kernel<QT, THREADS, 8><<<grid, THREADS, 0, stream>>>(
          q, k_cache, page_table, visible_blocks, logits, inv_scale, max_pages,
          out_width, num_pages, decode_query_len, cache_block_stride,
          cache_token_stride);
      break;
    case 16:
      qsa_mqa_decode_kernel<QT, THREADS, 16><<<grid, THREADS, 0, stream>>>(
          q, k_cache, page_table, visible_blocks, logits, inv_scale, max_pages,
          out_width, num_pages, decode_query_len, cache_block_stride,
          cache_token_stride);
      break;
    case 32:
      qsa_mqa_decode_kernel<QT, THREADS, 32><<<grid, THREADS, 0, stream>>>(
          q, k_cache, page_table, visible_blocks, logits, inv_scale, max_pages,
          out_width, num_pages, decode_query_len, cache_block_stride,
          cache_token_stride);
      break;
    case 64:
      qsa_mqa_decode_kernel<QT, THREADS, 64><<<grid, THREADS, 0, stream>>>(
          q, k_cache, page_table, visible_blocks, logits, inv_scale, max_pages,
          out_width, num_pages, decode_query_len, cache_block_stride,
          cache_token_stride);
      break;
    case 264:
      qsa_mqa_decode_kernel<QT, THREADS, 264><<<grid, THREADS, 0, stream>>>(
          q, k_cache, page_table, visible_blocks, logits, inv_scale, max_pages,
          out_width, num_pages, decode_query_len, cache_block_stride,
          cache_token_stride);
      break;
    case 320:
      qsa_mqa_decode_kernel<QT, THREADS, 320><<<grid, THREADS, 0, stream>>>(
          q, k_cache, page_table, visible_blocks, logits, inv_scale, max_pages,
          out_width, num_pages, decode_query_len, cache_block_stride,
          cache_token_stride);
      break;
    default:
      TVM_FFI_THROW(ValueError)
          << "qsa_mqa_decode: unsupported compressed page size " << page_size;
  }
}

}  // namespace

void vllm_musa_qsa_mqa_decode(
    ffi::TensorView q,
    ffi::TensorView k_cache,
    ffi::TensorView page_table,
    ffi::TensorView visible_blocks,
    ffi::TensorView logits,
    double scale,
    int64_t target_ctas,
    int64_t threads,
    int64_t decode_query_len,
    int64_t cache_block_stride,
    int64_t cache_token_stride) {
  CHECK_MUSA(q);
  CHECK_MUSA(k_cache);
  CHECK_MUSA(page_table);
  CHECK_MUSA(visible_blocks);
  CHECK_MUSA(logits);
  CHECK_INPUT(q);
  CHECK_INPUT(page_table);
  CHECK_INPUT(visible_blocks);
  CHECK_INPUT(logits);

  const bool bf16 = dtype_equal(q.dtype(), dl_bfloat16);
  const bool fp8 = dtype_equal(q.dtype(), dl_float8_e4m3fn);
  TVM_FFI_ICHECK(bf16 || fp8)
      << "qsa_mqa_decode supports bf16 or float8_e4m3fn queries, got "
      << q.dtype();
  TVM_FFI_ICHECK(dtype_equal(k_cache.dtype(), q.dtype()))
      << "q and k_cache dtypes must match";
  TVM_FFI_ICHECK(dtype_equal(page_table.dtype(), dl_int32));
  TVM_FFI_ICHECK(dtype_equal(visible_blocks.dtype(), dl_int32));
  TVM_FFI_ICHECK(dtype_equal(logits.dtype(), dl_float32));
  TVM_FFI_ICHECK_EQ(q.ndim(), 3);
  TVM_FFI_ICHECK_EQ(k_cache.ndim(), 4);
  TVM_FFI_ICHECK_EQ(page_table.ndim(), 2);
  TVM_FFI_ICHECK_EQ(visible_blocks.ndim(), 1);
  TVM_FFI_ICHECK_EQ(logits.ndim(), 2);
  TVM_FFI_ICHECK_EQ(q.size(1), kHeads);
  TVM_FFI_ICHECK_EQ(q.size(2), kHeadDim);
  TVM_FFI_ICHECK_EQ(k_cache.size(2), 1);
  TVM_FFI_ICHECK_EQ(k_cache.size(3), kHeadDim);
  TVM_FFI_ICHECK_EQ(k_cache.stride(3), 1);
  TVM_FFI_ICHECK_EQ(page_table.stride(1), 1);
  TVM_FFI_ICHECK_GT(decode_query_len, 0);

  const int rows = static_cast<int>(q.size(0));
  if (rows == 0) return;
  TVM_FFI_ICHECK_EQ(rows % decode_query_len, 0);
  TVM_FFI_ICHECK_EQ(page_table.size(0), rows / decode_query_len);
  TVM_FFI_ICHECK_EQ(visible_blocks.size(0), rows);
  TVM_FFI_ICHECK_EQ(logits.size(0), rows);

  const int ps = static_cast<int>(k_cache.size(1));
  const int max_pages = static_cast<int>(page_table.size(1));
  const int out_width = static_cast<int>(logits.size(1));
  const int num_pages = static_cast<int>(k_cache.size(0));
  const int target = target_ctas > 0 ? static_cast<int>(target_ctas) : 960;
  const int ctas_per_row = std::max(1, (target + rows - 1) / rows);
  const float inv_scale = static_cast<float>(1.0 / scale);

  ffi::MUSADeviceGuard guard(q.device().device_id);
  musaStream_t stream = get_stream(q.device());
  const musaError_t err_match = musaGetLastError();
  TVM_FFI_ICHECK_EQ(err_match, musaSuccess)
      << "MUSA error before qsa_mqa_decode: "
      << musaGetErrorString(err_match);

  if (bf16) {
    launch<::bf16, 128>(
        static_cast<const ::bf16*>(q.data_ptr()),
        static_cast<const ::bf16*>(k_cache.data_ptr()),
        static_cast<const int*>(page_table.data_ptr()),
        static_cast<const int*>(visible_blocks.data_ptr()),
        static_cast<float*>(logits.data_ptr()), inv_scale, max_pages, out_width,
        num_pages, ps, rows, static_cast<int>(decode_query_len),
        ctas_per_row, cache_block_stride, cache_token_stride, stream);
  } else {
    launch<__mt_fp8_e4m3, 128>(
        static_cast<const __mt_fp8_e4m3*>(q.data_ptr()),
        static_cast<const __mt_fp8_e4m3*>(k_cache.data_ptr()),
        static_cast<const int*>(page_table.data_ptr()),
        static_cast<const int*>(visible_blocks.data_ptr()),
        static_cast<float*>(logits.data_ptr()), inv_scale, max_pages, out_width,
        num_pages, ps, rows, static_cast<int>(decode_query_len),
        ctas_per_row, cache_block_stride, cache_token_stride, stream);
  }

  const musaError_t err = musaGetLastError();
  TVM_FFI_ICHECK_EQ(err, musaSuccess)
      << "MUSA qsa_mqa_decode failed: " << musaGetErrorString(err);
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(
    vllm_musa_qsa_mqa_decode, vllm_musa_qsa_mqa_decode);
