#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

namespace sglang {

// ranges holds sorted, disjoint [first_page, end_page) pairs on the CPU.
inline void copy_index_page_ranges(tvm::ffi::TensorView src, tvm::ffi::TensorView dst, tvm::ffi::TensorView ranges) {
  using namespace host;
  auto pages = SymbolicSize{"pages"}, bytes = SymbolicSize{"bytes"};
  TensorMatcher({pages, bytes}).with_dtype<uint8_t>().with_device<kDLCPU, kDLGPUHost>().verify(src);
  TensorMatcher({pages, bytes}).with_dtype<uint8_t>().with_device<kDLGPU>().verify(dst);
  TensorMatcher({-1, 2}).with_dtype<int64_t>().with_device<kDLCPU>().verify(ranges);
  auto stream = LaunchKernel::resolve_device(dst.device());
  const auto* source = static_cast<const uint8_t*>(src.data_ptr());
  auto* target = static_cast<uint8_t*>(dst.data_ptr());
  const auto* bounds = static_cast<const int64_t*>(ranges.data_ptr());
  const auto page_bytes = src.size(1);
  // Check the complete plan before submitting any DMA from this layer.
  for (int64_t i = 0; i < ranges.size(0); ++i) {
    const auto first = bounds[2 * i], end = bounds[2 * i + 1];
    RuntimeCheck(0 <= first && first < end && end <= src.size(0), "index DMA page range out of bounds");
  }
  for (int64_t i = 0; i < ranges.size(0); ++i) {
    const auto first = bounds[2 * i], end = bounds[2 * i + 1];
    const auto offset = first * page_bytes;
    RuntimeDeviceCheck(
        cudaMemcpyAsync(target + offset, source + offset, (end - first) * page_bytes, cudaMemcpyHostToDevice, stream));
  }
}

}  // namespace sglang
