// src/prefill/hip_prefill_mxfp8_stub.cu - HIP (gfx1201) stubs for the MXFP8 prompt expert entry points not yet
// implemented by moe_mxfp8_hip.cu (the plain product, planning and per-token quantizers are native there).
#include "basalt/prefill/moe_mxfp8.hpp"

#include <stdexcept>

namespace basalt::prefill::mxfp8 {
namespace {
[[noreturn]] void na() { throw std::runtime_error("basalt HIP: prefill::mxfp8 (MXFP8 prompt experts) is not implemented on gfx1201"); }
}  // namespace

void plan_blocks_w4(const int32_t*, int, int32_t*, void*) { na(); }
void quantize_f16(const uint16_t*, int64_t, int64_t, int64_t, void*, void*) { na(); }
void quantize_rows(const float*, const int32_t*, int64_t, int64_t, int64_t, void*, void*) { na(); }
void swiglu_clamped_quantize(const float*, const float*, int64_t, int64_t, float, void*, void*) { na(); }
void quantize_range(const float*, int64_t, int64_t, void*, int64_t, const int32_t*, const int32_t*, int64_t, void*) { na(); }
void write_table(const BlobTable&, unsigned long long*, void*) { na(); }
}  // namespace basalt::prefill::mxfp8
