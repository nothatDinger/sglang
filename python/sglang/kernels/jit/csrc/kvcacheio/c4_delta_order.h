// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>

// The swap kernel partitions the old LRU into evictables and hits, both in
// original LRU order. A single newest-token insertion either removes one miss
// (column order), or moves one hit back into the evictables (LRU order).
// Keep the index arithmetic usable by the CPU differential test.
#ifdef __CUDACC__
#define C4_INLINE __host__ __device__ __forceinline__
#else
#define C4_INLINE inline
#endif
namespace sglang::c4_delta {

constexpr int kNewest = INT32_MAX;
constexpr int kHeader = 4;  // request, length, number of eviction candidates, number of misses

C4_INLINE int hit_code(int hit_index, int preceding_evictables) {
  return (hit_index << 16) | preceding_evictables;
}

struct Order {
  const int32_t* slots;  // [evictables..., hits...]
  int old_evictable;
  int old_misses;
  // kNewest means no replacement. A negative code means miss ordinal ~code.
  int removed;

  C4_INLINE bool lost_hit() const {
    return removed >= 0 && removed != kNewest;
  }
  C4_INLINE int evictable() const {
    return old_evictable + lost_hit();
  }
  C4_INLINE int misses() const {
    return old_misses - (removed < 0);
  }
  C4_INLINE int final_miss(int original) const {
    return original - (removed < 0 && original > ~removed);
  }
  C4_INLINE int original_miss(int final_idx) const {
    return final_idx + (removed < 0 && final_idx >= ~removed);
  }
  C4_INLINE int hit_slot(int code) const {
    return slots[old_evictable + (code >> 16)];
  }
  C4_INLINE int victim(int i) const {
    if (!lost_hit()) return slots[i];
    const int insert = removed & 0xffff;
    return i == insert ? hit_slot(removed) : slots[i - (i > insert)];
  }
  C4_INLINE int lru(int i) const {
    // Exactly the normal swap's [remaining evictables, newly loaded, hits].
    const int e = evictable();
    if (i >= e) {
      const int h = i - e;
      return slots[old_evictable + h + (lost_hit() && h >= (removed >> 16))];
    }
    const int j = i + misses();
    return victim(j < e ? j : j - e);
  }
};

}  // namespace sglang::c4_delta
#undef C4_INLINE
