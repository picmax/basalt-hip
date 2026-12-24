// src/prefill/hip_prefill_mxfp8_stub.cu - HIP (gfx1201) stubs for the MXFP8 prompt experts (prefill::mxfp8).
#include "basalt/prefill/moe_mxfp8.hpp"

#include <stdexcept>

namespace basalt::prefill::mxfp8 {
namespace {
[[noreturn]] void na() { throw std::runtime_error("basalt HIP: prefill::mxfp8 (MXFP8 prompt experts) is not implemented on gfx1201"); }
}  // namespace

size_t act_bytes(int64_t rows, int64_t cols) { return (size_t) rows * (size_t) (cols + cols / 32 + 16); }
void plan_blocks(const int32_t*, int, int32_t*, void*) { na(); }
void plan_blocks_w4(const int32_t*, int, int32_t*, void*) { na(); }
void quantize_tokens(const float*, int64_t, int64_t, int64_t, void*, void*) { na(); }
void quantize_f16(const uint16_t*, int64_t, int64_t, int64_t, void*, void*) { na(); }
void quantize_rows(const float*, const int32_t*, int64_t, int64_t, int64_t, void*, void*) { na(); }
void swiglu_clamped_quantize(const float*, const float*, int64_t, int64_t, float, void*, void*) { na(); }
void quantize_range(const float*, int64_t, int64_t, void*, int64_t, const int32_t*, const int32_t*, int64_t, void*) { na(); }
void write_table(const BlobTable&, unsigned long long*, void*) { na(); }
void run(const Product&, void*) { na(); }
}  // namespace basalt::prefill::mxfp8
