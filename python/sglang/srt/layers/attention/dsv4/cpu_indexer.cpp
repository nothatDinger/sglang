// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <torch/csrc/utils/pybind.h>

#include <algorithm>
#include <cstring>
#include <optional>
#include <type_traits>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define SGLANG_INDEXER_AVX512 1
#endif

namespace {
constexpr int kHeadDim = 128;
constexpr int kTile = 16;

float weighted_score(const float *query, const float *key, const float *weights,
                     int64_t heads) {
  float score = 0;
  for (int64_t h = 0; h < heads; ++h) {
    float dot = 0;
    for (int i = 0; i < kHeadDim; ++i)
      dot += query[h * kHeadDim + i] * key[i];
    score += weights[h] * std::max(dot, 0.0f);
  }
  return score;
}

#ifdef SGLANG_INDEXER_AVX512
__attribute__((target("avx512f"))) float
weighted_score_avx512(const float *query, const float *key,
                      const float *weights, int64_t heads) {
  float score = 0;
  for (int64_t h = 0; h < heads; ++h) {
    const float *q = query + h * kHeadDim;
    __m512 even = _mm512_setzero_ps();
    __m512 odd = _mm512_setzero_ps();
    for (int i = 0; i < kHeadDim; i += 32) {
      even = _mm512_fmadd_ps(_mm512_loadu_ps(q + i), _mm512_load_ps(key + i),
                             even);
      odd = _mm512_fmadd_ps(_mm512_loadu_ps(q + i + 16),
                            _mm512_load_ps(key + i + 16), odd);
    }
    float dot = _mm512_reduce_add_ps(_mm512_add_ps(even, odd));
    score += weights[h] * std::max(dot, 0.0f);
  }
  return score;
}
#endif

template <bool FP4>
at::Tensor paged_scores(const at::Tensor &query, const at::Tensor &weights,
                        const at::Tensor &keys, const at::Tensor &scales,
                        const at::Tensor &pages, int64_t length,
                        const at::Tensor &values, int num_threads,
                        const std::optional<at::Tensor> &out) {
  using Scale = std::conditional_t<FP4, uint8_t, float>;
  constexpr int groups = FP4 ? 4 : 8;
  for (const auto *t : {&query, &weights, &keys, &scales, &pages, &values})
    TORCH_CHECK(t->device().is_cpu(), "C4 CPU indexer requires CPU inputs");
  TORCH_CHECK(query.dim() == 2 && query.size(1) == kHeadDim &&
                  query.is_contiguous(),
              "invalid C4 query");
  TORCH_CHECK(weights.dim() == 1 && weights.numel() == query.size(0) &&
                  weights.is_contiguous(),
              "invalid weights");
  TORCH_CHECK(keys.dim() == 5 && keys.size(2) == kTile &&
                  keys.size(3) == groups && keys.size(4) == kTile &&
                  keys.stride(4) == 1,
              "invalid packed C4 keys");
  TORCH_CHECK(scales.dim() == 4 &&
                  scales.sizes().slice(0, 3) == keys.sizes().slice(0, 3) &&
                  scales.size(3) == (FP4 ? 4 : 1),
              "invalid C4 scales");
  TORCH_CHECK(values.numel() == (FP4 ? 16 : 256) && values.is_contiguous(),
              "invalid dequantization table");
  const int64_t page_size = keys.size(1) * kTile;
  TORCH_CHECK(page_size > 0 && pages.dim() == 1 && length >= 0 &&
                  length <= page_size * pages.numel(),
              "C4 length exceeds its page table");
  TORCH_CHECK(num_threads >= 1, "C4 CPU indexer needs at least one thread");
  const auto table = pages.accessor<int32_t, 1>();
  for (int64_t p = 0; p < (length + page_size - 1) / page_size; ++p)
    TORCH_CHECK(table[p] >= 0 && table[p] < keys.size(0),
                "C4 page out of bounds");

  const auto k = keys.accessor<uint8_t, 5>();
  const auto s = scales.accessor<Scale, 4>();
  const auto *lut = values.const_data_ptr<float>();
  const auto *q = query.const_data_ptr<float>();
  const auto *w = weights.const_data_ptr<float>();
  const auto heads = query.size(0);
  if (out.has_value())
    TORCH_CHECK(out->device().is_cpu() && out->scalar_type() == at::kFloat &&
                    out->dim() == 1 && out->numel() == length &&
                    out->is_contiguous(),
                "C4 logits output must be a contiguous CPU float32 vector of "
                "the scoring length");
  auto logits = out.has_value() ? *out : at::empty({length}, query.options());
  auto *scores = logits.data_ptr<float>();
  auto score = weighted_score;
#ifdef SGLANG_INDEXER_AVX512
  if (__builtin_cpu_supports("avx512f"))
    score = weighted_score_avx512;
#endif
  // GPU model workers set ATen intra-op parallelism to one. Give only this
  // kernel its own team and leave the process-wide thread setting in place.
  const int workers = std::min<int64_t>(
      num_threads, std::max<int64_t>(1, (length + 255) / 256));
#pragma omp parallel for schedule(static) num_threads(workers) if (workers > 1)
  for (int64_t i = 0; i < length; ++i) {
    alignas(64) float key[kHeadDim];
    const int page = table[i / page_size];
    const int slot = i % page_size;
    const auto row = k[page][slot / kTile][slot % kTile];
    const auto sf = s[page][slot / kTile][slot % kTile];
    for (int g = 0; g < groups; ++g) {
      const auto *bytes = row[g].data();
      if constexpr (FP4) {
        const uint32_t bits = uint32_t(sf[g]) << 23;
        float scale;
        std::memcpy(&scale, &bits, sizeof(scale));
        for (int j = 0; j < kTile; ++j) {
          key[32 * g + 2 * j] = lut[bytes[j] & 15] * scale;
          key[32 * g + 2 * j + 1] = lut[bytes[j] >> 4] * scale;
        }
      } else {
        for (int j = 0; j < kTile; ++j)
          key[kTile * g + j] = lut[bytes[j]];
      }
    }
    scores[i] = score(q, key, w, heads);
    if constexpr (!FP4)
      scores[i] *= sf[0];
  }
  return logits;
}
} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  using namespace pybind11::literals;
  auto bind = [&](const char *name, auto fn) {
    m.def(name, fn, "query"_a, "weights"_a, "keys"_a, "scales"_a, "pages"_a,
          "length"_a, "values"_a, "num_threads"_a = 1,
          "out"_a = pybind11::none(),
          pybind11::call_guard<pybind11::gil_scoped_release>());
  };
  bind("fp8_scores", &paged_scores<false>);
  bind("fp4_scores", &paged_scores<true>);
}
