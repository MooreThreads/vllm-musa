#include <cstdint>
#include <type_traits>

#include <musa_bf16.h>
#include <musa_fp16.h>
#include <musa_runtime.h>
#include <torch/all.h>

#include "torch_musa/csrc/aten/musa/MUSAContext.h"
#include "torch_musa/csrc/core/MUSAGuard.h"
#include "torch_musa/csrc/core/MUSAStream.h"

#include "../musa_ops.h"

namespace {

constexpr int64_t kMaxTopK = 2048;
// Block width of the shared sparse_indexer_topk_kernel; the radix select emits
// its per-thread output order.
constexpr int kThreads = 256;
constexpr int kIndexInt32 = 1;
constexpr int kIndexInt64 = 2;

__device__ __forceinline__ int64_t load_index(const void *ptr, int kind,
                                              int64_t idx) {
  if (kind == kIndexInt32) {
    return static_cast<int64_t>(static_cast<const int32_t *>(ptr)[idx]);
  }
  return static_cast<int64_t>(static_cast<const int64_t *>(ptr)[idx]);
}

int index_kind(const torch::Tensor &tensor, const char *name) {
  if (tensor.scalar_type() == torch::kInt32) {
    return kIndexInt32;
  }
  if (tensor.scalar_type() == torch::kInt64) {
    return kIndexInt64;
  }
  TORCH_CHECK(false, name, " must be int32 or int64");
}

void check_musa_tensor(const torch::Tensor &tensor, const char *name) {
  TORCH_CHECK(tensor.device().is_privateuseone(), name,
              " must be a MUSA tensor");
}

void check_same_device(const torch::Tensor &a, const torch::Tensor &b,
                       const char *b_name) {
  TORCH_CHECK(a.device() == b.device(), b_name, " must be on the same device");
}

template <typename OutT>
__device__ __forceinline__ void fill_all_indices(
    OutT *__restrict__ topk_indices, int64_t topk_stride0,
    int64_t topk_stride1, int64_t row, int64_t row_len, int64_t topk) {
  for (int64_t rank = threadIdx.x; rank < topk; rank += blockDim.x) {
    topk_indices[row * topk_stride0 + rank * topk_stride1] =
        static_cast<OutT>(rank < row_len ? rank : -1);
  }
}

// Decode top-k: a coarse histogram on the fp16 top byte finds the threshold
// bin, whose candidates are staged in shared memory for an exact 32-bit radix
// select.  Rows whose threshold bin overflows the stage stream from global
// memory instead.  The output (set and order) matches the shared
// sparse_indexer_topk_decode: NaN ranks lowest, signed zeros are equal, and
// exact ties resolve to the lowest positions.
constexpr int kRadixThreads = 512;
constexpr int kRadixWarps = kRadixThreads / 32;
constexpr int kRadixBins = 256;
constexpr int kRadixHistGroups = 4;
constexpr int kRadixCandidates = 4096;
constexpr int kRadixTies = 512;
static_assert(kRadixThreads == 2 * kThreads,
              "two radix threads per sparse_indexer_topk_kernel output owner");

// Integer normalization stays exact under -ffast-math/-fno-signed-zeros.
__device__ __forceinline__ uint32_t score_bits(float value) {
  const uint32_t bits = __float_as_uint(value);
  const uint32_t magnitude = bits & 0x7FFFFFFFU;
  if (magnitude > 0x7F800000U) {
    return 0xFF800000U;
  }
  return magnitude == 0U ? 0U : bits;
}

__device__ __forceinline__ uint32_t score_key(uint32_t bits) {
  return (bits & 0x80000000U) ? ~bits : (bits | 0x80000000U);
}

// Rounding to fp16 is monotonic, so a higher coarse bin is a strictly larger
// score.
__device__ __forceinline__ uint32_t coarse_score_bin(uint32_t bits) {
  const uint16_t half_bits = __half_as_ushort(__float2half_rn(__uint_as_float(bits)));
  const uint16_t key = (half_bits & 0x8000U)
                           ? static_cast<uint16_t>(~half_bits)
                           : static_cast<uint16_t>(half_bits | 0x8000U);
  return static_cast<uint32_t>(key >> 8);
}

__device__ __forceinline__ uint32_t warp_inclusive_sum(uint32_t lane,
                                                       uint32_t value) {
#pragma unroll
  for (uint32_t offset = 1; offset < 32; offset <<= 1) {
    const uint32_t other = __shfl_up_sync(0xFFFFFFFFU, value, offset);
    if (lane >= offset) {
      value += other;
    }
  }
  return value;
}

struct RadixSelection {
  uint32_t bin;
  uint32_t above;
  uint32_t in_bin;
};

// Merge the group histograms, clear them for the next round, and publish the
// unique bin b with #(bin > b) < need <= #(bin >= b).
__device__ __forceinline__ void radix_find_bin(
    uint32_t (*__restrict__ hist)[kRadixBins], uint32_t need,
    uint32_t *__restrict__ warp_sums, RadixSelection *__restrict__ selection) {
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31U;
  uint32_t count = 0;
  uint32_t inclusive = 0;
  if (tid < kRadixBins) {
#pragma unroll
    for (int group = 0; group < kRadixHistGroups; ++group) {
      count += hist[group][tid];
      hist[group][tid] = 0;
    }
    inclusive = warp_inclusive_sum(lane, count);
    if (lane == 31U) {
      warp_sums[tid >> 5] = inclusive;
    }
  }
  __syncthreads();
  if (tid < kRadixBins) {
    uint32_t total = 0;
    uint32_t before = 0;
#pragma unroll
    for (uint32_t warp = 0; warp < kRadixBins / 32; ++warp) {
      const uint32_t part = warp_sums[warp];
      total += part;
      before += warp < (tid >> 5) ? part : 0U;
    }
    const uint32_t at_or_above = total - (before + inclusive) + count;
    const uint32_t above = at_or_above - count;
    if (at_or_above >= need && above < need) {
      selection->bin = tid;
      selection->above = above;
      selection->in_bin = count;
    }
  }
  __syncthreads();
}

template <typename LogitT, typename OutT>
__global__ void sparse_indexer_topk_radix_kernel(
    const LogitT *__restrict__ logits, int64_t logits_stride0,
    int64_t logits_stride1, int64_t columns, const void *__restrict__ row_ends,
    int row_ends_kind, int64_t row_ends_stride, OutT *__restrict__ topk_indices,
    int64_t topk_stride0, int64_t topk_stride1, int64_t rows, int64_t topk) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  if (row >= rows) {
    return;
  }

  __shared__ uint32_t hist[kRadixHistGroups][kRadixBins];
  __shared__ uint32_t warp_sums[kRadixWarps];
  __shared__ uint32_t cand_keys[kRadixCandidates];
  __shared__ int32_t cand_pos[kRadixCandidates];
  __shared__ int32_t tie_pos[kRadixTies];
  __shared__ uint32_t thread_counts[kRadixThreads];
  __shared__ uint32_t owner_counts[kThreads];
  __shared__ RadixSelection selection;
  __shared__ uint32_t s_num_cand;
  __shared__ uint32_t s_num_ties;
  __shared__ int64_t s_cutoff;

  const int tid = threadIdx.x;
  int64_t row_len = load_index(row_ends, row_ends_kind, row * row_ends_stride);
  row_len = row_len < 0 ? 0 : (row_len > columns ? columns : row_len);
  if (row_len <= topk) {
    fill_all_indices(topk_indices, topk_stride0, topk_stride1, row, row_len,
                     topk);
    return;
  }

  const LogitT *row_logits = logits + row * logits_stride0;
  const int group = tid / (kRadixThreads / kRadixHistGroups);
  for (int i = tid; i < kRadixHistGroups * kRadixBins; i += kRadixThreads) {
    hist[i / kRadixBins][i % kRadixBins] = 0;
  }
  if (tid == 0) {
    s_num_cand = 0;
    s_num_ties = 0;
    s_cutoff = INT64_MAX;
  }
  __syncthreads();

  for (int64_t pos = tid; pos < row_len; pos += kRadixThreads) {
    const uint32_t bits = score_bits(row_logits[pos * logits_stride1]);
    atomicAdd(&hist[group][coarse_score_bin(bits)], 1U);
  }
  __syncthreads();
  uint32_t need = static_cast<uint32_t>(topk);
  radix_find_bin(hist, need, warp_sums, &selection);
  const uint32_t coarse_bin = selection.bin;
  need -= selection.above;

  // Stage the threshold-bin candidates; count this thread's sure selections.
  uint32_t selected = 0;
  for (int64_t pos = tid; pos < row_len; pos += kRadixThreads) {
    const uint32_t bits = score_bits(row_logits[pos * logits_stride1]);
    const uint32_t bin = coarse_score_bin(bits);
    if (bin > coarse_bin) {
      ++selected;
    } else if (bin == coarse_bin) {
      const uint32_t slot = atomicAdd(&s_num_cand, 1U);
      if (slot < kRadixCandidates) {
        cand_keys[slot] = score_key(bits);
        cand_pos[slot] = static_cast<int32_t>(pos);
      }
    }
  }
  thread_counts[tid] = selected;
  __syncthreads();
  const uint32_t num_cand = s_num_cand;
  const bool staged = num_cand <= static_cast<uint32_t>(kRadixCandidates);

  uint32_t prefix = 0U;
  uint32_t prefix_mask = 0U;
  uint32_t num_ties = 0U;
  constexpr bool kBf16Logits = std::is_same_v<LogitT, __mt_bfloat16>;
  constexpr int kLastRadixShift = kBf16Logits ? 16 : 0;
#pragma unroll 1
  for (int shift = 24; shift >= kLastRadixShift; shift -= 8) {
    if (staged) {
      for (uint32_t i = tid; i < num_cand; i += kRadixThreads) {
        const uint32_t key = cand_keys[i];
        if ((key & prefix_mask) == prefix) {
          atomicAdd(&hist[group][(key >> shift) & 0xFFU], 1U);
        }
      }
    } else {
      for (int64_t pos = tid; pos < row_len; pos += kRadixThreads) {
        const uint32_t bits = score_bits(row_logits[pos * logits_stride1]);
        const uint32_t key = score_key(bits);
        if (coarse_score_bin(bits) == coarse_bin &&
            (key & prefix_mask) == prefix) {
          atomicAdd(&hist[group][(key >> shift) & 0xFFU], 1U);
        }
      }
    }
    __syncthreads();
    radix_find_bin(hist, need, warp_sums, &selection);
    prefix |= selection.bin << shift;
    prefix_mask |= 0xFFU << shift;
    need -= selection.above;
    num_ties = selection.in_bin;
  }
  uint32_t threshold = prefix;
  if constexpr (kBf16Logits) {
    threshold |= (prefix & 0x80000000U) ? 0U : 0xFFFFU;
  }
  const uint32_t ties_needed = need;

  if (ties_needed < num_ties) {
    if (staged && num_ties <= static_cast<uint32_t>(kRadixTies)) {
      for (uint32_t i = tid; i < num_cand; i += kRadixThreads) {
        if (cand_keys[i] == threshold) {
          tie_pos[atomicAdd(&s_num_ties, 1U)] = cand_pos[i];
        }
      }
      __syncthreads();
      for (uint32_t i = tid; i < num_ties; i += kRadixThreads) {
        const int32_t pos = tie_pos[i];
        uint32_t rank = 0;
        for (uint32_t j = 0; j < num_ties; ++j) {
          rank += tie_pos[j] < pos ? 1U : 0U;
        }
        if (rank + 1 == ties_needed) {
          s_cutoff = pos;
        }
      }
    } else {
      const uint32_t lane = static_cast<uint32_t>(tid) & 31U;
      const int warp = tid >> 5;
      const int64_t begin = row_len * warp / kRadixWarps;
      const int64_t end = row_len * (warp + 1) / kRadixWarps;
      uint32_t count = 0;
      for (int64_t pos = begin + lane; pos < end; pos += 32) {
        count += score_key(score_bits(row_logits[pos * logits_stride1])) ==
                 threshold;
      }
      const uint32_t inclusive = warp_inclusive_sum(lane, count);
      if (lane == 31U) {
        warp_sums[warp] = inclusive;
      }
      __syncthreads();
      uint32_t before = 0;
      for (int preceding = 0; preceding < warp; ++preceding) {
        before += warp_sums[preceding];
      }
      if (before < ties_needed && ties_needed <= before + warp_sums[warp]) {
        uint32_t remaining = ties_needed - before;
        for (int64_t base = begin; base < end; base += 32) {
          const int64_t pos = base + lane;
          const bool tied =
              pos < end &&
              score_key(score_bits(row_logits[pos * logits_stride1])) ==
                  threshold;
          const uint32_t mask = __ballot_sync(0xFFFFFFFFU, tied);
          const uint32_t in_tile = __popc(mask);
          if (remaining <= in_tile) {
            const uint32_t earlier = mask & ((1U << lane) - 1U);
            if (tied && __popc(earlier) + 1U == remaining) {
              s_cutoff = pos;
            }
            break;
          }
          remaining -= in_tile;
        }
      }
    }
    __syncthreads();
  }
  const int64_t cutoff = s_cutoff;

  // Emit sparse_indexer_topk_kernel's order: kThreads owners, owner =
  // pos % kThreads, each writing its selected positions in ascending order.
  if (!staged) {
    for (int64_t pos = tid; pos < row_len; pos += kRadixThreads) {
      const uint32_t bits = score_bits(row_logits[pos * logits_stride1]);
      const uint32_t key = score_key(bits);
      if (coarse_score_bin(bits) == coarse_bin &&
          (key > threshold || (key == threshold && pos <= cutoff))) {
        ++selected;
      }
    }
    thread_counts[tid] = selected;
  }
  __syncthreads();
  if (tid < kThreads) {
    owner_counts[tid] = thread_counts[tid] + thread_counts[tid + kThreads];
  }
  __syncthreads();
  if (staged) {
    for (uint32_t i = tid; i < num_cand; i += kRadixThreads) {
      const uint32_t key = cand_keys[i];
      const int64_t pos = cand_pos[i];
      if (key > threshold || (key == threshold && pos <= cutoff)) {
        atomicAdd(&owner_counts[pos % kThreads], 1U);
      }
    }
    __syncthreads();
  }

  const uint32_t lane = static_cast<uint32_t>(tid) & 31U;
  uint32_t owned = 0;
  uint32_t inclusive = 0;
  if (tid < kThreads) {
    owned = owner_counts[tid];
    inclusive = warp_inclusive_sum(lane, owned);
    if (lane == 31U) {
      warp_sums[tid >> 5] = inclusive;
    }
  }
  __syncthreads();
  if (tid >= kThreads) {
    return;
  }
  uint32_t before = 0;
  for (int warp = 0; warp < (tid >> 5); ++warp) {
    before += warp_sums[warp];
  }
  int64_t slot = static_cast<int64_t>(before + inclusive - owned);
  for (int64_t pos = tid; pos < row_len; pos += kThreads) {
    const uint32_t key = score_key(score_bits(row_logits[pos * logits_stride1]));
    if (key > threshold || (key == threshold && pos <= cutoff)) {
      if (slot < topk) {
        topk_indices[row * topk_stride0 + slot * topk_stride1] =
            static_cast<OutT>(pos);
      }
      ++slot;
    }
  }
}

// The radix select relies on 32-lane warp shuffles and lane masks.
bool radix_topk_supported(int device) {
  static thread_local int cached_device = -1;
  static thread_local bool supported = false;
  if (device != cached_device) {
    musaDeviceProp prop;
    if (musaGetDeviceProperties(&prop, device) != musaSuccess) {
      return false;
    }
    supported = prop.warpSize == 32;
    cached_device = device;
  }
  return supported;
}

template <typename LogitT, typename OutT>
void launch_sparse_indexer_topk_radix(const torch::Tensor &logits,
                                      const torch::Tensor &seq_lens,
                                      torch::Tensor &topk_indices,
                                      int64_t topk, musaStream_t stream) {
  const dim3 grid(static_cast<unsigned int>(logits.size(0)));
  const dim3 block(kRadixThreads);
  sparse_indexer_topk_radix_kernel<LogitT, OutT><<<grid, block, 0, stream>>>(
      static_cast<const LogitT *>(logits.data_ptr()), logits.stride(0),
      logits.stride(1), logits.size(1), seq_lens.data_ptr(),
      index_kind(seq_lens, "seq_lens"), seq_lens.stride(0),
      static_cast<OutT *>(topk_indices.data_ptr()), topk_indices.stride(0),
      topk_indices.stride(1), logits.size(0), topk);
}

__device__ __forceinline__ int64_t map_candidate_pos(
    const void *candidate_blocks, int cand_kind, int64_t cand_row_offset,
    int64_t cand_stride1, int64_t cand_cols, int64_t cand_block_size,
    int64_t pos) {
  if (candidate_blocks == nullptr) {
    return pos;
  }
  int64_t slot;
  int64_t rem;
  if (cand_block_size == 8) {
    slot = pos >> 3;
    rem = pos & 7;
  } else if (cand_block_size == 16) {
    slot = pos >> 4;
    rem = pos & 15;
  } else {
    slot = pos / cand_block_size;
    rem = pos % cand_block_size;
  }
  if (slot < 0 || slot >= cand_cols) {
    return -1;
  }
  const int64_t block =
      load_index(candidate_blocks, cand_kind, cand_row_offset + slot * cand_stride1);
  return block >= 0 ? (block * cand_block_size + rem) : -1;
}

template <typename OutT>
__device__ __forceinline__ void compact_and_write_remapped_topk(
    const float *__restrict__ row_logits, int64_t logits_stride1,
    const int32_t *__restrict__ selected_cols, int64_t num_cols,
    const void *__restrict__ candidate_blocks, int cand_kind,
    int64_t cand_row_offset, int64_t cand_stride1, int64_t cand_cols,
    int64_t cand_block_size, uint32_t *__restrict__ warp_sums,
    OutT *__restrict__ row_out, int64_t topk_stride1, int64_t topk) {
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31U;
  const uint32_t warp_id = tid >> 5;
  // topk <= kMaxTopK (2048), kRadixThreads == 512 -> at most 4 items/thread.
  int64_t mapped[4];
  uint32_t valid_mask = 0U;
  uint32_t local_count = 0U;
#pragma unroll
  for (int item = 0; item < 4; ++item) {
    const int64_t idx = static_cast<int64_t>(tid) * 4 + item;
    int64_t tok = -1;
    if (idx < num_cols) {
      const int32_t col = selected_cols[idx];
      if (col >= 0 &&
          __float_as_uint(row_logits[static_cast<int64_t>(col) * logits_stride1]) !=
              0xFF800000U) {
        tok = map_candidate_pos(candidate_blocks, cand_kind, cand_row_offset,
                                cand_stride1, cand_cols, cand_block_size, col);
      }
    }
    mapped[item] = tok;
    if (tok >= 0) {
      valid_mask |= (1U << item);
      ++local_count;
    }
  }

  const uint32_t warp_inc = warp_inclusive_sum(lane, local_count);
  if (lane == 31U) {
    warp_sums[warp_id] = warp_inc;
  }
  __syncthreads();

  uint32_t warp_base = 0U;
#pragma unroll
  for (uint32_t w = 0; w < kRadixWarps; ++w) {
    if (w < warp_id) {
      warp_base += warp_sums[w];
    }
  }
  uint32_t all_valid = 0U;
#pragma unroll
  for (uint32_t w = 0; w < kRadixWarps; ++w) {
    all_valid += warp_sums[w];
  }

  int64_t dst = static_cast<int64_t>(warp_base + warp_inc - local_count);
#pragma unroll
  for (int item = 0; item < 4; ++item) {
    if ((valid_mask & (1U << item)) != 0U) {
      if (dst < topk) {
        row_out[dst * topk_stride1] = static_cast<OutT>(mapped[item]);
      }
      ++dst;
    }
  }
  for (int64_t pad = static_cast<int64_t>(all_valid) + tid; pad < topk;
       pad += kRadixThreads) {
    row_out[pad * topk_stride1] = static_cast<OutT>(-1);
  }
}

template <typename OutT>
__global__ void sparse_indexer_topk_radix_remap_kernel(
    const float *__restrict__ logits, int64_t logits_stride0,
    int64_t logits_stride1, int64_t columns, const void *__restrict__ row_ends,
    int row_ends_kind, int64_t row_ends_stride,
    const void *__restrict__ candidate_blocks, int cand_kind,
    int64_t cand_stride0, int64_t cand_stride1, int64_t cand_cols,
    int64_t cand_block_size, OutT *__restrict__ topk_indices,
    int64_t topk_stride0, int64_t topk_stride1, int64_t rows, int64_t topk) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  if (row >= rows) {
    return;
  }

  __shared__ uint32_t hist[kRadixHistGroups][kRadixBins];
  __shared__ uint32_t warp_sums[kRadixWarps];
  __shared__ uint32_t cand_keys[kRadixCandidates];
  __shared__ int32_t cand_pos[kRadixCandidates];
  __shared__ int32_t tie_pos[kRadixTies];
  __shared__ int32_t selected_cols[kMaxTopK];
  __shared__ uint32_t thread_counts[kRadixThreads];
  __shared__ uint32_t owner_counts[kThreads];
  __shared__ RadixSelection selection;
  __shared__ uint32_t s_num_cand;
  __shared__ uint32_t s_num_ties;
  __shared__ int64_t s_cutoff;

  const int tid = threadIdx.x;
  const float *row_logits = logits + row * logits_stride0;
  const int64_t cand_row_offset = row * cand_stride0;
  OutT *row_out = topk_indices + row * topk_stride0;

  int64_t row_len = load_index(row_ends, row_ends_kind, row * row_ends_stride);
  row_len = row_len < 0 ? 0 : (row_len > columns ? columns : row_len);
  if (row_len <= topk) {
    for (int64_t i = tid; i < row_len; i += kRadixThreads) {
      selected_cols[i] = static_cast<int32_t>(i);
    }
    __syncthreads();
    compact_and_write_remapped_topk<OutT>(
        row_logits, logits_stride1, selected_cols, row_len, candidate_blocks,
        cand_kind, cand_row_offset, cand_stride1, cand_cols, cand_block_size,
        warp_sums, row_out, topk_stride1, topk);
    return;
  }

  const int group = tid / (kRadixThreads / kRadixHistGroups);
  for (int i = tid; i < kRadixHistGroups * kRadixBins; i += kRadixThreads) {
    hist[i / kRadixBins][i % kRadixBins] = 0;
  }
  if (tid == 0) {
    s_num_cand = 0;
    s_num_ties = 0;
    s_cutoff = INT64_MAX;
  }
  __syncthreads();

  for (int64_t pos = tid; pos < row_len; pos += kRadixThreads) {
    const uint32_t bits = score_bits(row_logits[pos * logits_stride1]);
    atomicAdd(&hist[group][coarse_score_bin(bits)], 1U);
  }
  __syncthreads();
  uint32_t need = static_cast<uint32_t>(topk);
  radix_find_bin(hist, need, warp_sums, &selection);
  const uint32_t coarse_bin = selection.bin;
  need -= selection.above;

  uint32_t selected = 0;
  for (int64_t pos = tid; pos < row_len; pos += kRadixThreads) {
    const uint32_t bits = score_bits(row_logits[pos * logits_stride1]);
    const uint32_t bin = coarse_score_bin(bits);
    if (bin > coarse_bin) {
      ++selected;
    } else if (bin == coarse_bin) {
      const uint32_t slot = atomicAdd(&s_num_cand, 1U);
      if (slot < kRadixCandidates) {
        cand_keys[slot] = score_key(bits);
        cand_pos[slot] = static_cast<int32_t>(pos);
      }
    }
  }
  thread_counts[tid] = selected;
  __syncthreads();
  const uint32_t num_cand = s_num_cand;
  const bool staged = num_cand <= static_cast<uint32_t>(kRadixCandidates);

  uint32_t prefix = 0U;
  uint32_t prefix_mask = 0U;
  uint32_t num_ties = 0U;
#pragma unroll 1
  for (int shift = 24; shift >= 0; shift -= 8) {
    if (staged) {
      for (uint32_t i = tid; i < num_cand; i += kRadixThreads) {
        const uint32_t key = cand_keys[i];
        if ((key & prefix_mask) == prefix) {
          atomicAdd(&hist[group][(key >> shift) & 0xFFU], 1U);
        }
      }
    } else {
      for (int64_t pos = tid; pos < row_len; pos += kRadixThreads) {
        const uint32_t bits = score_bits(row_logits[pos * logits_stride1]);
        const uint32_t key = score_key(bits);
        if (coarse_score_bin(bits) == coarse_bin &&
            (key & prefix_mask) == prefix) {
          atomicAdd(&hist[group][(key >> shift) & 0xFFU], 1U);
        }
      }
    }
    __syncthreads();
    radix_find_bin(hist, need, warp_sums, &selection);
    prefix |= selection.bin << shift;
    prefix_mask |= 0xFFU << shift;
    need -= selection.above;
    num_ties = selection.in_bin;
  }
  const uint32_t threshold = prefix;
  const uint32_t ties_needed = need;

  if (ties_needed < num_ties) {
    if (staged && num_ties <= static_cast<uint32_t>(kRadixTies)) {
      for (uint32_t i = tid; i < num_cand; i += kRadixThreads) {
        if (cand_keys[i] == threshold) {
          tie_pos[atomicAdd(&s_num_ties, 1U)] = cand_pos[i];
        }
      }
      __syncthreads();
      for (uint32_t i = tid; i < num_ties; i += kRadixThreads) {
        const int32_t pos = tie_pos[i];
        uint32_t rank = 0;
        for (uint32_t j = 0; j < num_ties; ++j) {
          rank += tie_pos[j] < pos ? 1U : 0U;
        }
        if (rank + 1 == ties_needed) {
          s_cutoff = pos;
        }
      }
    } else if (tid == 0) {
      uint32_t remaining = ties_needed;
      int64_t cutoff = -1;
      for (int64_t pos = 0; pos < row_len && remaining > 0; ++pos) {
        if (score_key(score_bits(row_logits[pos * logits_stride1])) ==
            threshold) {
          cutoff = pos;
          --remaining;
        }
      }
      s_cutoff = cutoff;
    }
    __syncthreads();
  }
  const int64_t cutoff = s_cutoff;

  if (!staged) {
    for (int64_t pos = tid; pos < row_len; pos += kRadixThreads) {
      const uint32_t bits = score_bits(row_logits[pos * logits_stride1]);
      const uint32_t key = score_key(bits);
      if (coarse_score_bin(bits) == coarse_bin &&
          (key > threshold || (key == threshold && pos <= cutoff))) {
        ++selected;
      }
    }
    thread_counts[tid] = selected;
  }
  __syncthreads();
  if (tid < kThreads) {
    owner_counts[tid] = thread_counts[tid] + thread_counts[tid + kThreads];
  }
  __syncthreads();
  if (staged) {
    for (uint32_t i = tid; i < num_cand; i += kRadixThreads) {
      const uint32_t key = cand_keys[i];
      const int64_t pos = cand_pos[i];
      if (key > threshold || (key == threshold && pos <= cutoff)) {
        atomicAdd(&owner_counts[pos % kThreads], 1U);
      }
    }
    __syncthreads();
  }

  const uint32_t lane = static_cast<uint32_t>(tid) & 31U;
  uint32_t owned = 0;
  uint32_t inclusive = 0;
  if (tid < kThreads) {
    owned = owner_counts[tid];
    inclusive = warp_inclusive_sum(lane, owned);
    if (lane == 31U) {
      warp_sums[tid >> 5] = inclusive;
    }
  }
  __syncthreads();
  if (tid < kThreads) {
    uint32_t before = 0;
    for (int warp = 0; warp < (tid >> 5); ++warp) {
      before += warp_sums[warp];
    }
    int64_t slot = static_cast<int64_t>(before + inclusive - owned);
    for (int64_t pos = tid; pos < row_len; pos += kThreads) {
      const uint32_t key =
          score_key(score_bits(row_logits[pos * logits_stride1]));
      if (key > threshold || (key == threshold && pos <= cutoff)) {
        if (slot < topk) {
          selected_cols[slot] = static_cast<int32_t>(pos);
        }
        ++slot;
      }
    }
  }
  __syncthreads();
  compact_and_write_remapped_topk<OutT>(
      row_logits, logits_stride1, selected_cols, topk, candidate_blocks,
      cand_kind, cand_row_offset, cand_stride1, cand_cols, cand_block_size,
      warp_sums, row_out, topk_stride1, topk);
}

template <typename OutT>
void launch_sparse_indexer_topk_radix_remap(
    const torch::Tensor &logits, const torch::Tensor &seq_lens,
    const c10::optional<torch::Tensor> &candidate_blocks,
    int64_t candidate_block_size, torch::Tensor &topk_indices, int64_t topk,
    musaStream_t stream) {
  const dim3 grid(static_cast<unsigned int>(logits.size(0)));
  const dim3 block(kRadixThreads);
  const void *cand_ptr = nullptr;
  int cand_kind = kIndexInt32;
  int64_t cand_stride0 = 0;
  int64_t cand_stride1 = 0;
  int64_t cand_cols = 0;
  if (candidate_blocks.has_value() && candidate_blocks->defined()) {
    cand_ptr = candidate_blocks->data_ptr();
    cand_kind = index_kind(*candidate_blocks, "candidate_blocks");
    cand_stride0 = candidate_blocks->stride(0);
    cand_stride1 = candidate_blocks->stride(1);
    cand_cols = candidate_blocks->size(1);
  }
  sparse_indexer_topk_radix_remap_kernel<OutT><<<grid, block, 0, stream>>>(
      static_cast<const float *>(logits.data_ptr()), logits.stride(0),
      logits.stride(1), logits.size(1), seq_lens.data_ptr(),
      index_kind(seq_lens, "seq_lens"), seq_lens.stride(0), cand_ptr, cand_kind,
      cand_stride0, cand_stride1, cand_cols, candidate_block_size,
      static_cast<OutT *>(topk_indices.data_ptr()), topk_indices.stride(0),
      topk_indices.stride(1), logits.size(0), topk);
}

} // namespace

void deepseek_v4_sparse_indexer_topk_decode(const torch::Tensor &logits,
                                            const torch::Tensor &seq_lens,
                                            torch::Tensor &topk_indices,
                                            int64_t topk) {
  check_musa_tensor(logits, "logits");
  check_same_device(logits, seq_lens, "seq_lens");
  check_same_device(logits, topk_indices, "topk_indices");
  TORCH_CHECK(logits.scalar_type() == torch::kFloat32 ||
                  logits.scalar_type() == torch::kBFloat16,
              "logits must be float32 or bfloat16");
  TORCH_CHECK(logits.dim() == 2, "logits must be 2-D");
  TORCH_CHECK(seq_lens.dim() == 1 && seq_lens.numel() >= logits.size(0),
              "seq_lens must have at least one entry per logit row");
  TORCH_CHECK(topk_indices.dim() == 2 &&
                  topk_indices.size(0) >= logits.size(0),
              "topk_indices must have at least one output row per logit row");
  TORCH_CHECK(topk >= 0 && topk <= topk_indices.size(1),
              "topk must fit topk_indices width");
  TORCH_CHECK(topk <= kMaxTopK, "topk > 2048 is not supported");
  TORCH_CHECK(logits.stride(1) == 1,
              "logits last dimension must be contiguous");
  TORCH_CHECK(topk_indices.stride(1) == 1,
              "topk_indices last dimension must be contiguous");
  index_kind(seq_lens, "seq_lens");
  if (!radix_topk_supported(logits.get_device())) {
    sparse_indexer_topk_decode(logits, seq_lens, topk_indices, topk);
    return;
  }
  if (logits.size(0) == 0 || topk == 0) {
    return;
  }

  const at::musa::OptionalMUSAGuard device_guard(device_of(logits));
  musaStream_t stream = at::musa::getCurrentMUSAStream();
  if (topk_indices.scalar_type() == torch::kInt32) {
    if (logits.scalar_type() == torch::kBFloat16) {
      launch_sparse_indexer_topk_radix<__mt_bfloat16, int32_t>(
          logits, seq_lens, topk_indices, topk, stream);
    } else {
      launch_sparse_indexer_topk_radix<float, int32_t>(
          logits, seq_lens, topk_indices, topk, stream);
    }
  } else if (topk_indices.scalar_type() == torch::kInt64) {
    if (logits.scalar_type() == torch::kBFloat16) {
      launch_sparse_indexer_topk_radix<__mt_bfloat16, int64_t>(
          logits, seq_lens, topk_indices, topk, stream);
    } else {
      launch_sparse_indexer_topk_radix<float, int64_t>(
          logits, seq_lens, topk_indices, topk, stream);
    }
  } else {
    TORCH_CHECK(false, "topk_indices must be int32 or int64");
  }
  const auto err = musaGetLastError();
  TORCH_CHECK(err == musaSuccess,
              "deepseek_v4_sparse_indexer_topk_decode launch failed: ",
              musaGetErrorString(err));
}

bool deepseek_v4_sparse_indexer_topk_remap_decode(
    const torch::Tensor &logits, const torch::Tensor &seq_lens,
    const c10::optional<torch::Tensor> &candidate_blocks,
    int64_t candidate_block_size, torch::Tensor &topk_indices, int64_t topk) {
  check_musa_tensor(logits, "logits");
  check_same_device(logits, seq_lens, "seq_lens");
  check_same_device(logits, topk_indices, "topk_indices");
  TORCH_CHECK(logits.scalar_type() == torch::kFloat32,
              "logits must be float32");
  TORCH_CHECK(logits.dim() == 2, "logits must be 2-D");
  TORCH_CHECK(seq_lens.dim() == 1 && seq_lens.numel() >= logits.size(0),
              "seq_lens must have at least one entry per logit row");
  TORCH_CHECK(topk_indices.dim() == 2 &&
                  topk_indices.size(0) >= logits.size(0),
              "topk_indices must have at least one output row per logit row");
  TORCH_CHECK(topk >= 0 && topk <= topk_indices.size(1),
              "topk must fit topk_indices width");
  TORCH_CHECK(topk <= kMaxTopK, "topk > 2048 is not supported");
  TORCH_CHECK(logits.stride(1) == 1,
              "logits last dimension must be contiguous");
  TORCH_CHECK(topk_indices.stride(1) == 1,
              "topk_indices last dimension must be contiguous");
  index_kind(seq_lens, "seq_lens");
  if (candidate_blocks.has_value() && candidate_blocks->defined()) {
    check_same_device(logits, *candidate_blocks, "candidate_blocks");
    TORCH_CHECK(candidate_blocks->dim() == 2 &&
                    candidate_blocks->size(0) >= logits.size(0),
                "candidate_blocks must be 2-D with at least one row per logit row");
    TORCH_CHECK(candidate_block_size > 0,
                "candidate_block_size must be positive when candidate_blocks is set");
    index_kind(*candidate_blocks, "candidate_blocks");
  }
  if (!radix_topk_supported(logits.get_device())) {
    return false;
  }
  if (logits.size(0) == 0 || topk == 0) {
    return true;
  }

  const at::musa::OptionalMUSAGuard device_guard(device_of(logits));
  musaStream_t stream = at::musa::getCurrentMUSAStream();
  if (topk_indices.scalar_type() == torch::kInt32) {
    launch_sparse_indexer_topk_radix_remap<int32_t>(
        logits, seq_lens, candidate_blocks, candidate_block_size, topk_indices,
        topk, stream);
  } else if (topk_indices.scalar_type() == torch::kInt64) {
    launch_sparse_indexer_topk_radix_remap<int64_t>(
        logits, seq_lens, candidate_blocks, candidate_block_size, topk_indices,
        topk, stream);
  } else {
    TORCH_CHECK(false, "topk_indices must be int32 or int64");
  }
  const auto err = musaGetLastError();
  TORCH_CHECK(err == musaSuccess,
              "deepseek_v4_sparse_indexer_topk_remap_decode launch failed: ",
              musaGetErrorString(err));
  return true;
}
