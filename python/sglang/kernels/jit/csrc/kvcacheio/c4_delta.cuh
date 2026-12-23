// SPDX-License-Identifier: Apache-2.0
// Included after hisparse.cuh by the DSV4-only JIT module.
#pragma once

#include "c4_delta_order.h"

namespace sglang::c4_delta {

template <int K, int Hot, int Depth, bool Prepare>
struct Plan {
  static_assert(0 < K && K <= Hot && Hot <= INT16_MAX && Depth > 0);
  static constexpr bool prepare = Prepare;
  static constexpr bool commit = !Prepare;
  static constexpr int stride = kHeader + K + Hot;

  int32_t* rows;
  const int32_t* history;
  void* staged;
  const int32_t* count;
  int start;
  int capacity;
  int32_t* stats;  // optional mapped [local row, 4], sampled graphs only
  const int64_t* step_ctrl;

  SGL_DEVICE int32_t* meta(int r) const {
    return rows + r * stride;
  }
  SGL_DEVICE void invalidate(int r) const {
    meta(r)[0] = -1;
  }
  SGL_DEVICE void newest(int r, int col) const {
    meta(r)[kHeader + col] = kNewest;
  }
  SGL_DEVICE void hit(int r, int col, int idx, int before) const {
    meta(r)[kHeader + col] = hit_code(idx, before);
  }
  SGL_DEVICE void miss(int r, int col, int ordinal) const {
    meta(r)[kHeader + col] = ~ordinal;
  }

  // Only scratch is written here. A late/missing plan can be discarded
  // without rolling back token tags, KV bytes or LRU state.
  SGL_DEVICE void stage(
      int r,
      int rid,
      int length,
      const int16_t* partition,
      int e,
      const int32_t* tokens,
      int misses,
      const int64_t* host_locs,
      const void* host) const {
    int32_t* p = meta(r);
    if (threadIdx.x == 0) {
      p[0] = rid;
      p[1] = length;
      p[2] = e;
      p[3] = misses;
      if (stats && step_ctrl[1]) stats[4 * r + 1] = min(misses, Depth);
    }
    for (int i = threadIdx.x; i < Hot; i += blockDim.x) {
      p[kHeader + K + i] = i < e ? partition[Hot - 1 - i] : partition[i - e];
    }
    for (int m = threadIdx.x / 32; m < min(misses, Depth); m += blockDim.x / 32) {
      device::hisparse::transfer_item(staged, const_cast<void*>(host), r * Depth + m, host_locs[tokens[m]]);
    }
  }

  SGL_DEVICE bool try_commit(
      int bid,
      int rid,
      int length,
      const int32_t* ids,
      int32_t* tags,
      const int32_t* locs,
      const int64_t* host_locs,
      int16_t* lru,
      int32_t* out,
      const void* host,
      void* device_cache,
      int32_t* miss_ids) const {
    const int r = bid - start;
    if (r < 0 || r >= capacity || r >= *count) return false;
    const int32_t* p = meta(r);
    if (p[0] != rid || p[1] != length) return false;
    const int32_t* cols = p + kHeader;
    // Check *every* final ID before touching live state. Disallow arbitrary
    // interior changes, and allow at most one replacement by the newest slot.
    __shared__ int changed;
    if (threadIdx.x == 0) changed = -1;
    __syncthreads();
    bool invalid = false;
    for (int j = threadIdx.x; j < K; j += blockDim.x) {
      if (ids[j] != history[r * K + j]) {
        if (ids[j] != length - 1 || atomicCAS(&changed, -1, j) != -1) invalid = true;
      }
    }
    if (__syncthreads_or(invalid)) return false;

    const Order order{cols + K, p[2], p[3], changed < 0 ? kNewest : cols[changed]};
    for (int j = threadIdx.x; j < K; j += blockDim.x) {
      const int code = cols[j];
      int slot;
      if (j == changed || code == kNewest) {
        slot = Hot;
      } else if (code < 0) {
        const int m = order.final_miss(~code);
        slot = order.victim(m);
        tags[slot] = ids[j];
        miss_ids[m] = ids[j];
      } else {
        slot = order.hit_slot(code);
      }
      out[j] = locs[slot];
    }
    for (int i = threadIdx.x; i < Hot; i += blockDim.x)
      lru[i] = order.lru(i);
    __syncthreads();
    for (int m = threadIdx.x / 32; m < order.misses(); m += blockDim.x / 32) {
      const int orig = order.original_miss(m);
      const int dst = locs[order.victim(m)];
      if (orig < Depth) {
        device::hisparse::transfer_item(device_cache, staged, dst, r * Depth + orig);
      } else {
        device::hisparse::transfer_item(device_cache, const_cast<void*>(host), dst, host_locs[miss_ids[m]]);
      }
    }
    if (stats && threadIdx.x == 0 && step_ctrl[1]) {
      const int issued = min(Depth, order.old_misses);
      const int used = issued - (order.removed < 0 && ~order.removed < issued);
      stats[4 * r] = changed < 0 ? 1 : 2;
      stats[4 * r + 2] = used;
      stats[4 * r + 3] = order.misses() - used;
    }
    return true;
  }
};

// The legacy path keeps its original Python/FFI ABI and compile-time flags.
// Only this specialization supplies the rank-local scratch to the same swap kernel.
template <int Block, int K, int Hot, int Depth, typename Seq, typename Req, bool Prepare>
void run(
    tvm::ffi::TensorView ids,
    tvm::ffi::TensorView tags,
    tvm::ffi::TensorView host_locs,
    tvm::ffi::TensorView locs,
    tvm::ffi::TensorView host_cache,
    tvm::ffi::TensorView cache,
    tvm::ffi::TensorView output,
    tvm::ffi::TensorView requests,
    tvm::ffi::TensorView lengths,
    tvm::ffi::TensorView lru,
    tvm::ffi::TensorView num_real,
    tvm::ffi::TensorView rows,
    tvm::ffi::TensorView history,
    tvm::ffi::TensorView staged,
    tvm::ffi::TensorView count,
    int32_t start,
    tvm::ffi::TensorView stats,
    tvm::ffi::TensorView step_ctrl) {
  using namespace host;
  using State = Plan<K, Hot, Depth, Prepare>;
  static_assert(Block % 32 == 0 && Block >= 32 && Block <= 1024);
  const int bs = ids.size(0);
  const int n = history.size(0);
  CHECK_HOST(ids.size(1) == K && output.size(0) == bs && output.size(1) == K);
  CHECK_HOST(requests.numel() == bs && lengths.numel() == bs && num_real.numel() == 1 && count.numel() == 1);
  CHECK_HOST(ids.stride(1) == 1 && output.stride(1) == 1 && lengths.stride(0) == 1 && requests.stride(0) == 1);
  CHECK_HOST(tags.stride(0) == locs.stride(0) && tags.size(1) > Hot && locs.size(1) > Hot && lru.size(1) >= Hot);
  CHECK_HOST(tags.stride(1) == 1 && locs.stride(1) == 1 && host_locs.stride(1) == 1 && lru.stride(1) == 1);
  CHECK_HOST(n > 0 && history.size(1) == K && rows.size(0) >= n && rows.size(1) == State::stride);
  CHECK_HOST(start >= 0 && (Prepare ? n == bs : start + n <= bs));
  CHECK_HOST(staged.numel() >= host::div_ceil(n * Depth, 64) * device::hisparse::kPageBytes);
  CHECK_HOST(stats.numel() == 0 || (stats.numel() >= 4 * n && step_ctrl.numel() >= 2));
  State state{
      static_cast<int32_t*>(rows.data_ptr()),
      static_cast<const int32_t*>(history.data_ptr()),
      staged.data_ptr(),
      static_cast<const int32_t*>(count.data_ptr()),
      start,
      n,
      stats.numel() ? static_cast<int32_t*>(stats.data_ptr()) : nullptr,
      static_cast<const int64_t*>(step_ctrl.data_ptr())};
  constexpr auto fn = load_cache_to_device_buffer_kernel<
      Block,
      K,
      Hot,
      true,
      true,
      1,
      false,
      false,
      false,
      false,
      false,
      Seq,
      Req,
      State>;
  constexpr size_t smem = SmemLayout<K, Hot>::BYTES;
  const auto dev = ids.device();
  if constexpr (smem > 48u * 1024u) {
    runtime::init_per_device(dev, [=] { runtime::set_max_dynamic_smem(fn, smem); });
  }
  LaunchKernel(bs, Block, LaunchKernel::resolve_device(dev), smem)(
      fn,
      static_cast<const int32_t*>(ids.data_ptr()),
      static_cast<int32_t*>(tags.data_ptr()),
      static_cast<const int64_t*>(host_locs.data_ptr()),
      static_cast<const int32_t*>(locs.data_ptr()),
      static_cast<const int32_t*>(nullptr),
      int64_t{0},
      static_cast<const int64_t*>(nullptr),
      runtime::get_device_accessible_ptr(host_cache),
      static_cast<const void*>(nullptr),
      cache.data_ptr(),
      static_cast<void*>(nullptr),
      static_cast<int32_t*>(output.data_ptr()),
      static_cast<const Req*>(requests.data_ptr()),
      static_cast<const Seq*>(lengths.data_ptr()),
      static_cast<int16_t*>(lru.data_ptr()),
      static_cast<const int32_t*>(num_real.data_ptr()),
      tags.stride(0),
      host_locs.stride(0),
      lru.stride(0),
      ids.stride(0),
      output.stride(0),
      int64_t{1},
      int64_t{device::hisparse::kItemBytes},
      static_cast<int64_t*>(nullptr),
      static_cast<int32_t*>(nullptr),
      static_cast<int32_t*>(nullptr),
      int64_t{0},
      state);
}

}  // namespace sglang::c4_delta
