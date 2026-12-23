// SPDX-License-Identifier: Apache-2.0
// Standalone CPU differential check of the actual CUDA plan's slot arithmetic.
#include "../../python/sglang/kernels/jit/csrc/kvcacheio/c4_delta_order.h"
#include <algorithm>
#include <cassert>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

using namespace sglang::c4_delta;
using Vec = std::vector<int>;

// Tokens [0,hot) are hits with identical slot numbers. The other tokens
// identify misses, except for the reserved newest token.
void check(const Vec& lru, const Vec& history, int change) {
  const int hot = lru.size(), k = history.size();
  Vec cols(k), column(hot, -1), hits, slots, misses;
  for (int j = 0; j < k; ++j) {
    if (history[j] == kNewest) {
      cols[j] = kNewest;
    } else if (history[j] < hot) {
      column[history[j]] = j;
    } else {
      cols[j] = ~static_cast<int>(misses.size());
      misses.push_back(history[j]);
    }
  }
  for (int slot : lru) {
    if (column[slot] < 0) {
      slots.push_back(slot);
    } else {
      cols[column[slot]] = hit_code(hits.size(), slots.size());
      hits.push_back(slot);
    }
  }
  const int e = slots.size();
  slots.insert(slots.end(), hits.begin(), hits.end());
  Order plan{slots.data(), e, static_cast<int>(misses.size()), change < 0 ? kNewest : cols[change]};

  // Full swap from the original LRU, with the final IDs, independent of plan.
  Vec final = history;
  if (change >= 0) final[change] = kNewest;
  Vec ref = lru, selected(hot);
  for (int id : final) {
    if (id < hot) selected[id] = 1;
  }
  auto split = std::stable_partition(ref.begin(), ref.end(), [&](int slot) { return !selected[slot]; });
  assert(split - ref.begin() == plan.evictable());
  int m = 0;
  for (int j = 0; j < k; ++j) {
    if (final[j] == kNewest) continue;
    if (final[j] < hot) {
      assert(plan.hit_slot(cols[j]) == final[j]);
    } else {
      assert(plan.final_miss(~cols[j]) == m);
      assert(misses[plan.original_miss(m)] == final[j]);
      assert(plan.victim(m) == ref[m]);
      ++m;
    }
  }
  assert(plan.misses() == m);
  std::rotate(ref.begin(), ref.begin() + m, split);
  for (int i = 0; i < hot; ++i)
    assert(plan.lru(i) == ref[i]);
}

int main() {
  int cases = 0;
  std::mt19937 rng(11000);
  for (int hot : {2, 4, 16, 64, 1024}) {
    Vec lru(hot), tokens(2 * hot);
    std::iota(lru.begin(), lru.end(), 0);
    std::iota(tokens.begin(), tokens.end(), 0);
    for (int n = 0; n < 1000; ++n) {
      std::shuffle(lru.begin(), lru.end(), rng);
      std::shuffle(tokens.begin(), tokens.end(), rng);
      int k = hot == 1024 ? 512 : 1 + rng() % hot;
      Vec history(tokens.begin(), tokens.begin() + k);
      if (n % 10 == 0) std::iota(history.begin(), history.end(), 0);    // all hits
      if (n % 10 == 1) std::iota(history.begin(), history.end(), hot);  // all misses
      for (int j = -1; j < k; ++j) {
        check(lru, history, j);
        ++cases;
      }
      history[rng() % k] = kNewest;
      check(lru, history, -1);
      ++cases;
    }
  }
  std::cout << cases << " C4 slot, miss and LRU comparisons passed\n";
}
