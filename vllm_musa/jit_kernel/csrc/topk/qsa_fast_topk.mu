// Radix-select fast top-k, adapted from sgl-kernel's AOT topk.cu (itself
// adapted from tilelang's topk_selector). Ported to the JIT layer so that
// kTopK = 512 support ships with the sglang python package instead of
// requiring an sgl-kernel wheel release.
//
// Semantics match the AOT fast_topk_v2 op: for each row b, select the
// kTopK largest scores in [row_starts[b], row_starts[b] + lengths[b]) and
// write their indices relative to row_starts[b]. Output order within a row
// is unspecified (atomic collection order), matching the AOT kernel.
#include <tvm/ffi/container/tensor.h>
#include <musa_fp16.h>
#include "../common.h"


namespace fast_topk_detail {

constexpr int kRadix = 256;
// Two ping-pong candidate buffers of 4096 entries each. kTopK is at most
// 2048, so a threshold bin needs at most ~kTopK entries in normal inputs.
constexpr int kSmemInputSize = 4096;
constexpr int64_t kMaxUint16Stride = 65536;

struct FastTopKParams {
  const float* __restrict__ input;         // [B, input_stride]
  const int32_t* __restrict__ row_starts;  // [B]
  int32_t* __restrict__ indices;           // [B, kTopK]
  const int32_t* __restrict__ lengths;     // [B]
  int64_t input_stride;
};

struct SharedState {
  int32_t counter;
  int32_t threshold_bin_id;
  int32_t num_input[2];
  int32_t last_remain;
  int32_t scan_carry;
  int32_t warp_offsets[kRadix / 32];
};

__device__ __forceinline__ auto convert_to_uint8(float x) -> uint8_t {
  const __half h = __float2half_rn(x);
  const uint16_t bits = __half_as_ushort(h);
  const uint16_t key = (bits & 0x8000) ? static_cast<uint16_t>(~bits)
                                       : static_cast<uint16_t>(bits | 0x8000);
  return static_cast<uint8_t>(key >> 8);
}

__device__ __forceinline__ auto convert_to_uint32(float x) -> uint32_t {
  const uint32_t bits = __float_as_uint(x);
  return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

__device__ __forceinline__ int warp_inclusive_scan(int value) {
  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int offset = 1; offset < 32; offset <<= 1) {
    const int other = __shfl_up_sync(0xffffffffu, value, offset);
    if (lane >= offset) {
      value += other;
    }
  }
  return value;
}

// When length <= kTopK, write the indices directly.
template <int kTopK, int kThreadsPerBlock>
__device__ __forceinline__ void naive_topk(
    const float* __restrict__ score, int32_t* __restrict__ indice, int32_t length) {
  const auto tid = threadIdx.x;
  for (int i = tid; i < kTopK; i += kThreadsPerBlock) {
    indice[i] = (i < length) ? i : -1;
  }
}

// Radix-select top-k. Assumes length > kTopK (checked by the caller).
template <int kTopK, typename IndexT, int kThreadsPerBlock>
__device__ __forceinline__ void radix_select_topk(
    const float* __restrict__ input, int* __restrict__ index, int row_start, int length) {
  int topk = kTopK;
  constexpr auto BLOCK_SIZE = kThreadsPerBlock;
  constexpr auto RADIX = kRadix;
  constexpr auto SMEM_INPUT_SIZE = kSmemInputSize;

  // One histogram buffer plus warp-scan scratch keeps static shared memory
  // near 1 KiB while reducing the scan to 3 or 6 block barriers.
  __shared__ int s_histogram[RADIX + 1];
  __shared__ SharedState s_state;

  // Two 4096-entry ping-pong buffers. uint16_t halves this from 32 KiB to
  // 16 KiB when the row stride fits in 16 bits. Declare the dynamic shared
  // array as bytes so different IndexT instantiations reuse the same symbol.
  extern __shared__ uint8_t s_shared_bytes[];
  auto* s_input_idx = reinterpret_cast<IndexT*>(s_shared_bytes);

  const int tx = threadIdx.x;

  const auto clear_histogram = [&] {
    for (int bin = tx; bin < RADIX + 1; bin += BLOCK_SIZE) {
      s_histogram[bin] = 0;
    }
  };

  const auto run_cumsum = [&] {
    constexpr int kWarps = RADIX / 32;
    if constexpr (BLOCK_SIZE >= RADIX) {
      static_assert(BLOCK_SIZE >= RADIX);
      int value = 0;
      if (tx < RADIX) {
        value = warp_inclusive_scan(s_histogram[RADIX - 1 - tx]);
        if ((tx & 31) == 31) {
          s_state.warp_offsets[tx >> 5] = value;
        }
      }
      __syncthreads();
      if (tx < 32) {
        const int warp_value = tx < kWarps ? s_state.warp_offsets[tx] : 0;
        const int prefix = warp_inclusive_scan(warp_value);
        if (tx < kWarps) {
          s_state.warp_offsets[tx] = prefix - warp_value;
        }
      }
      __syncthreads();
      if (tx < RADIX) {
        s_histogram[RADIX - 1 - tx] =
            value + s_state.warp_offsets[tx >> 5];
      }
      __syncthreads();
    } else {
      static_assert(BLOCK_SIZE == 128);
      constexpr int kChunkWarps = BLOCK_SIZE / 32;

      // Reversed indices 0..127 (original bins 255..128).
      const int value0 = warp_inclusive_scan(s_histogram[RADIX - 1 - tx]);
      if ((tx & 31) == 31) {
        s_state.warp_offsets[tx >> 5] = value0;
      }
      __syncthreads();
      if (tx < 32) {
        const int warp_value = tx < kChunkWarps ? s_state.warp_offsets[tx] : 0;
        const int prefix = warp_inclusive_scan(warp_value);
        if (tx < kChunkWarps) {
          s_state.warp_offsets[tx] = prefix - warp_value;
        }
        if (tx == kChunkWarps - 1) {
          s_state.scan_carry = prefix;
        }
      }
      __syncthreads();
      s_histogram[RADIX - 1 - tx] =
          value0 + s_state.warp_offsets[tx >> 5];
      __syncthreads();

      // Reversed indices 128..255 (original bins 127..0).
      const int rev_idx = BLOCK_SIZE + tx;
      const int value1 =
          warp_inclusive_scan(s_histogram[RADIX - 1 - rev_idx]);
      if ((tx & 31) == 31) {
        s_state.warp_offsets[tx >> 5] = value1;
      }
      __syncthreads();
      if (tx < 32) {
        const int warp_value = tx < kChunkWarps ? s_state.warp_offsets[tx] : 0;
        const int prefix = warp_inclusive_scan(warp_value);
        if (tx < kChunkWarps) {
          s_state.warp_offsets[tx] =
              prefix - warp_value + s_state.scan_carry;
        }
      }
      __syncthreads();
      s_histogram[RADIX - 1 - rev_idx] =
          value1 + s_state.warp_offsets[tx >> 5];
      __syncthreads();
    }
  };

  // stage 1: 8bit coarse histogram
  clear_histogram();
  __syncthreads();

  for (int idx = tx; idx < length; idx += BLOCK_SIZE) {
    const auto bin = convert_to_uint8(input[idx + row_start]);
    ::atomicAdd(&s_histogram[bin], 1);
  }
  __syncthreads();

  run_cumsum();
  for (int bin = tx; bin < RADIX; bin += BLOCK_SIZE) {
    if (s_histogram[bin] > topk && s_histogram[bin + 1] <= topk) {
      s_state.threshold_bin_id = bin;
      s_state.num_input[0] = 0;
      s_state.counter = 0;
    }
  }
  __syncthreads();

  const auto threshold_bin = s_state.threshold_bin_id;
  topk -= s_histogram[threshold_bin + 1];

  if (topk == 0) {
    for (int idx = tx; idx < length; idx += BLOCK_SIZE) {
      const auto bin = static_cast<int>(convert_to_uint8(input[idx + row_start]));
      if (bin > threshold_bin) {
        const auto pos = ::atomicAdd(&s_state.counter, 1);
        index[pos] = idx;
      }
    }
    __syncthreads();
    return;
  }

  clear_histogram();
  __syncthreads();

  for (int idx = tx; idx < length; idx += BLOCK_SIZE) {
    const auto raw_input = input[idx + row_start];
    const auto bin = static_cast<int>(convert_to_uint8(raw_input));
    if (bin > threshold_bin) {
      const auto pos = ::atomicAdd(&s_state.counter, 1);
      index[pos] = idx;
    } else if (bin == threshold_bin) {
      const auto pos = ::atomicAdd(&s_state.num_input[0], 1);
      // Fuse the first full-precision histogram into candidate collection.
      if (pos < SMEM_INPUT_SIZE) {
        s_input_idx[pos] = static_cast<IndexT>(idx);
        const auto bin32 = convert_to_uint32(raw_input);
        const auto sub_bin = (bin32 >> 24) & 0xFF;
        ::atomicAdd(&s_histogram[sub_bin], 1);
      }
    }
  }
  __syncthreads();

  // stage 2: refine with 8bit radix passes
#pragma unroll 4
  for (int round = 0; round < 4; ++round) {
    const auto r_idx = round & 1;

    // clip here to prevent overflow
    const auto raw_num_input = s_state.num_input[r_idx];
    const auto num_input = (raw_num_input < SMEM_INPUT_SIZE)
                               ? raw_num_input
                               : SMEM_INPUT_SIZE;

    run_cumsum();
    for (int bin = tx; bin < RADIX; bin += BLOCK_SIZE) {
      if (s_histogram[bin] > topk && s_histogram[bin + 1] <= topk) {
        s_state.threshold_bin_id = bin;
        s_state.num_input[r_idx ^ 1] = 0;
        s_state.last_remain = topk - s_histogram[bin + 1];
      }
    }
    __syncthreads();

    const auto threshold_bin = s_state.threshold_bin_id;
    topk -= s_histogram[threshold_bin + 1];

    if (topk == 0) {
      for (int i = tx; i < num_input; i += BLOCK_SIZE) {
        const auto idx =
            static_cast<int>(s_input_idx[r_idx * SMEM_INPUT_SIZE + i]);
        const auto offset = 24 - round * 8;
        const auto bin =
            (convert_to_uint32(input[idx + row_start]) >> offset) & 0xFF;
        if (bin > threshold_bin) {
          const auto pos = ::atomicAdd(&s_state.counter, 1);
          index[pos] = idx;
        }
      }
      __syncthreads();
      break;
    }

    clear_histogram();
    __syncthreads();
    for (int i = tx; i < num_input; i += BLOCK_SIZE) {
      const auto idx =
          static_cast<int>(s_input_idx[r_idx * SMEM_INPUT_SIZE + i]);
      const auto raw_input = input[idx + row_start];
      const auto offset = 24 - round * 8;
      const auto bin = (convert_to_uint32(raw_input) >> offset) & 0xFF;
      if (bin > threshold_bin) {
        const auto pos = ::atomicAdd(&s_state.counter, 1);
        index[pos] = idx;
      } else if (bin == threshold_bin) {
        if (round == 3) {
          const auto pos = ::atomicAdd(&s_state.last_remain, -1);
          if (pos > 0) {
            index[kTopK - pos] = idx;
          }
        } else {
          const auto pos = ::atomicAdd(&s_state.num_input[r_idx ^ 1], 1);
          if (pos < SMEM_INPUT_SIZE) {
            // Fuse the next histograms into candidate collection.
            s_input_idx[(r_idx ^ 1) * SMEM_INPUT_SIZE + pos] =
                static_cast<IndexT>(idx);
            const auto bin32 = convert_to_uint32(raw_input);
            const auto sub_bin = (bin32 >> (offset - 8)) & 0xFF;
            ::atomicAdd(&s_histogram[sub_bin], 1);
          }
        }
      }
    }
    __syncthreads();
  }
}

template <int kTopK, typename IndexT, int kThreadsPerBlock>
__global__ __launch_bounds__(kThreadsPerBlock) void fast_topk_kernel(
    const fast_topk_detail::FastTopKParams params) {
  using namespace fast_topk_detail;

  const auto bid = static_cast<uint64_t>(blockIdx.x);
  const auto row_start = params.row_starts == nullptr ? 0 : params.row_starts[bid];
  const auto length = params.lengths[bid];
  const auto indice = params.indices + bid * kTopK;
  const auto score = params.input + bid * params.input_stride;
  if (length <= kTopK) {
    naive_topk<kTopK, kThreadsPerBlock>(score, indice, length);
  } else {
    radix_select_topk<kTopK, IndexT, kThreadsPerBlock>(
        score, indice, row_start, length);
  }
}

template <int kTopK, typename IndexT, int kThreadsPerBlock>
void launch_typed(const fast_topk_detail::FastTopKParams& params,
                  int64_t rows,
                  musaStream_t stream) {
  constexpr size_t smem_bytes =
      2 * fast_topk_detail::kSmemInputSize * sizeof(IndexT);
  fast_topk_detail::fast_topk_kernel<kTopK, IndexT, kThreadsPerBlock>
      <<<static_cast<unsigned>(rows), kThreadsPerBlock, smem_bytes, stream>>>(params);
}

}  // namespace fast_topk_detail


template <int kTopK>
void launch_qsa_fast_topk(ffi::TensorView score, ffi::TensorView row_starts,
                          ffi::TensorView indices, ffi::TensorView lengths) {
  CHECK_MUSA_CONTIGUOUS(score);
  CHECK_MUSA_CONTIGUOUS(row_starts);
  CHECK_MUSA_CONTIGUOUS(indices);
  CHECK_MUSA_CONTIGUOUS(lengths);
  TVM_FFI_ICHECK_EQ(score.ndim(), 2);
  TVM_FFI_ICHECK_EQ(row_starts.ndim(), 1);
  TVM_FFI_ICHECK_EQ(indices.ndim(), 2);
  TVM_FFI_ICHECK_EQ(lengths.ndim(), 1);
  TVM_FFI_ICHECK_EQ(score.size(0), row_starts.size(0));
  TVM_FFI_ICHECK_EQ(score.size(0), indices.size(0));
  TVM_FFI_ICHECK_EQ(score.size(0), lengths.size(0));
  TVM_FFI_ICHECK_EQ(indices.size(1), kTopK);
  TVM_FFI_ICHECK(dtype_equal(score.dtype(), dl_float32));
  TVM_FFI_ICHECK(dtype_equal(row_starts.dtype(), dl_int32));
  TVM_FFI_ICHECK(dtype_equal(indices.dtype(), dl_int32));
  TVM_FFI_ICHECK(dtype_equal(lengths.dtype(), dl_int32));
  const int64_t rows = score.size(0);
  if (rows == 0) return;
  const int64_t columns = score.size(1);
  fast_topk_detail::FastTopKParams params{
      static_cast<const float*>(score.data_ptr()),
      static_cast<const int32_t*>(row_starts.data_ptr()),
      static_cast<int32_t*>(indices.data_ptr()),
      static_cast<const int32_t*>(lengths.data_ptr()), score.stride(0)};
  TVM_FFI_ICHECK_EQ(musaSetDevice(score.device().device_id), musaSuccess);
  const auto stream = get_stream(score.device());

  // SGLang's trace uses 128 threads/CTA for the high-row prefill grid and 1024
  // for the small decode grid. Without an explicit phase flag, rows > columns
  // separates prefill token grids from request-major decode grids, including
  // MTP decode where rows can exceed max_num_seqs.
  const bool use_prefill_block = rows > columns;
  if (params.input_stride <= fast_topk_detail::kMaxUint16Stride) {
    if (use_prefill_block) {
      fast_topk_detail::launch_typed<kTopK, uint16_t, 128>(params, rows, stream);
    } else {
      fast_topk_detail::launch_typed<kTopK, uint16_t, 1024>(params, rows, stream);
    }
  } else {
    if (use_prefill_block) {
      fast_topk_detail::launch_typed<kTopK, int32_t, 128>(params, rows, stream);
    } else {
      fast_topk_detail::launch_typed<kTopK, int32_t, 1024>(params, rows, stream);
    }
  }
  TVM_FFI_ICHECK_EQ(musaGetLastError(), musaSuccess)
      << "MUSA QSA fast top-k launch failed";
}

void vllm_musa_qsa_fast_topk(ffi::TensorView score,
                             ffi::TensorView row_starts,
                             ffi::TensorView indices,
                             ffi::TensorView lengths,
                             int topk) {
  if (topk == 512) {
    launch_qsa_fast_topk<512>(score, row_starts, indices, lengths);
  } else if (topk == 2048) {
    launch_qsa_fast_topk<2048>(score, row_starts, indices, lengths);
  } else {
    TVM_FFI_THROW(ValueError) << "unsupported QSA top-k: " << topk;
  }
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(vllm_musa_qsa_fast_topk, vllm_musa_qsa_fast_topk);
