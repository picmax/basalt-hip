// src/prefill/hip_prefill_fp4_stub.cu - HIP (gfx1201) stubs for the NVFP4 prompt experts (prefill::fp4).
// The STQ / MXFP8 pack paths do not call these; each throws so a pack that needs them says so.
#include "basalt/prefill/fp4_dense.hpp"
#include "basalt/prefill/moe_fp4.hpp"

#include <stdexcept>

namespace basalt::prefill::fp4 {
namespace {
[[noreturn]] void na() { throw std::runtime_error("basalt HIP: prefill::fp4 (NVFP4 prompt experts) is not implemented on gfx1201"); }
}  // namespace

size_t a4_bytes(int64_t rows, int64_t cols, int experts) {
    const int64_t rp = ((rows + 63) / 64) * 64 + (int64_t) experts * kTileTokens;
    return (size_t) rp * (size_t) (cols / 2 + cols / 16);
}
size_t scale_count(int64_t rows, int experts) { return (size_t) (((rows + 63) / 64) * 64 + (int64_t) experts * kTileTokens); }
void plan(const int32_t*, int, int32_t*, void*) { na(); }
void rebase(const int32_t*, int, int32_t*, void*) { na(); }
void quantize(const float*, const int32_t*, const int32_t*, const int32_t*, int, void*, float*, int64_t, int64_t,
              int64_t, void*, bool) { na(); }
void quantize_f16(const uint16_t*, const int32_t*, const int32_t*, int, void*, float*, int64_t, int64_t, int64_t,
                  void*) { na(); }
void plan_blocks(const int32_t*, int, int32_t*, int32_t*, void*, int32_t*) { na(); }
size_t token_bytes(int64_t tokens, int64_t cols) { return (size_t) tokens * (size_t) (cols / 2 + cols / 16); }
void quantize_tokens(const float*, int64_t, int64_t, int64_t, void*, float*, void*, bool) { na(); }
void quantize_tokens_f16(const uint16_t*, int64_t, int64_t, int64_t, void*, float*, void*) { na(); }
void run(const Product&, void*) { na(); }
void gather_tails(const Product&, size_t, float*, void*) { na(); }
void run_experts(const Group&, int, int, void*) { na(); }
int run_length(const Group&, int, int64_t) { na(); }
int run_group(const Group&, int64_t, void*) { na(); }
bool tma_fits(int, int) { return false; }
void run_batch(const Batch&, void*) { na(); }
void run_batches_tp(const Batch*, int, const TpAmax&, void*) { na(); }
void warm() {}
}  // namespace basalt::prefill::fp4

namespace basalt::prefill::fp4_dense {
size_t act_bytes(int64_t rows, int64_t cols) {
    const int64_t prow = (rows + 255) / 256 * 256;
    return (size_t) rows * (size_t) (cols / 2) + (size_t) prow * (size_t) (cols / 16);
}
void quantize(const float*, int64_t, int64_t, int64_t, void*, float*, void*) { throw std::runtime_error("basalt HIP: prefill::fp4_dense is NVFP4-prompt (CUDA-only)"); }
void quantize_static(const float*, int64_t, int64_t, int64_t, const float*, void*, float*, void*) { throw std::runtime_error("basalt HIP: prefill::fp4_dense is NVFP4-prompt (CUDA-only)"); }
void rms_norm_quantize_static(const float*, const float*, float, int64_t, int64_t, const float*, void*, float*, void*) { throw std::runtime_error("basalt HIP: prefill::fp4_dense is NVFP4-prompt (CUDA-only)"); }
void quantize_amax(const uint16_t*, const float*, int64_t, int64_t, int64_t, void*, float*, void*) { throw std::runtime_error("basalt HIP: prefill::fp4_dense is NVFP4-prompt (CUDA-only)"); }
void rms_norm_quantize(const float*, const float*, float, int64_t, int64_t, void*, float*, float*, void*) { throw std::runtime_error("basalt HIP: prefill::fp4_dense is NVFP4-prompt (CUDA-only)"); }
void rms_norm_quantize(const uint16_t*, const float*, float, int64_t, int64_t, void*, float*, uint16_t*, void*) { throw std::runtime_error("basalt HIP: prefill::fp4_dense is NVFP4-prompt (CUDA-only)"); }
void product(const void*, const float*, int64_t, int64_t, const void*, const float*, int64_t, float*, int64_t, bool, void*) { throw std::runtime_error("basalt HIP: prefill::fp4_dense is NVFP4-prompt (CUDA-only)"); }
void product_bf16(const void*, const float*, int64_t, int64_t, const void*, const float*, int64_t, uint16_t*, int64_t, void*) { throw std::runtime_error("basalt HIP: prefill::fp4_dense is NVFP4-prompt (CUDA-only)"); }
void product_add_bf16(const void*, const float*, int64_t, int64_t, const void*, const float*, int64_t, uint16_t*, int64_t, void*) { throw std::runtime_error("basalt HIP: prefill::fp4_dense is NVFP4-prompt (CUDA-only)"); }
void swiglu(const void*, const void*, const float*, const float*, int64_t, int64_t, const void*, const float*, int64_t, uint16_t*, int64_t, void*, float*) { throw std::runtime_error("basalt HIP: prefill::fp4_dense is NVFP4-prompt (CUDA-only)"); }
void swiglu_f32(const void*, const void*, const float*, const float*, int64_t, int64_t, const void*, const float*, int64_t, float*, int64_t, void*) { throw std::runtime_error("basalt HIP: prefill::fp4_dense is NVFP4-prompt (CUDA-only)"); }
void swiglu_quantize_static(const void*, const void*, const float*, const float*, int64_t, int64_t, const void*, const float*, int64_t, const float*, void*, float*, void*) { throw std::runtime_error("basalt HIP: prefill::fp4_dense is NVFP4-prompt (CUDA-only)"); }
}  // namespace basalt::prefill::fp4_dense
