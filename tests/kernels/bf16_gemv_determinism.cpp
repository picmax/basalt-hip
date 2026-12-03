// tests/kernels/bf16_gemv_determinism.cpp - is bf16_gemv_fp32_mmvf_multi a function of its inputs?
//
// Only a pack with a BF16 trunk (converter --trunk bf16 from a checkpoint) reaches this kernel, so no other pack
// can expose it.  If it is deterministic, the same weights and activations must give bitwise-identical output on
// every call; a mismatch means a race (or an uninitialised read) inside the kernel, which would explain answers
// that differ between otherwise identical requests.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include <hip/hip_runtime.h>

#include "basalt/kernels/bf16_gemv.hpp"

#define CK(x)                                                                       \
    do {                                                                            \
        hipError_t e_ = (x);                                                        \
        if (e_ != hipSuccess) {                                                     \
            std::fprintf(stderr, "FAILED %s: %s\n", #x, hipGetErrorString(e_));     \
            std::exit(1);                                                           \
        }                                                                           \
    } while (0)

int main(int argc, char** argv) {
    const int64_t n_in = 2304, n_out = 512;
    const int iters = argc > 1 ? std::atoi(argv[1]) : 200;
    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> u(-1.f, 1.f);

    // bf16 weights: take fp32 and truncate to bf16 (the kernel only reads 2-byte values)
    std::vector<uint16_t> hw((size_t) n_in * n_out);
    for (auto& w : hw) {
        const float f = u(rng);
        uint32_t bits;
        std::memcpy(&bits, &f, 4);
        w = (uint16_t) (bits >> 16);
    }
    std::vector<float> hx((size_t) 8 * n_in);
    for (auto& x : hx) x = u(rng);

    uint16_t* dw = nullptr;
    float *dx = nullptr, *dy = nullptr;
    CK(hipMalloc(&dw, hw.size() * 2));
    CK(hipMalloc(&dx, hx.size() * 4));
    CK(hipMalloc(&dy, (size_t) 8 * n_out * 4));
    CK(hipMemcpy(dw, hw.data(), hw.size() * 2, hipMemcpyHostToDevice));
    CK(hipMemcpy(dx, hx.data(), hx.size() * 4, hipMemcpyHostToDevice));
    CK(hipMemset(dy, 0, (size_t) 8 * n_out * 4));

    int failures = 0;
    for (int n_tok = 1; n_tok <= 8; ++n_tok) {
        std::vector<float> ref((size_t) n_tok * n_out), got((size_t) n_tok * n_out);
        basalt::kernels::bf16_gemv_fp32_mmvf_multi(dx, n_in, dw, dy, n_out, n_in, n_out, n_tok, nullptr);
        CK(hipDeviceSynchronize());
        CK(hipMemcpy(ref.data(), dy, ref.size() * 4, hipMemcpyDeviceToHost));
        int bad = 0;
        for (int it = 0; it < iters; ++it) {
            CK(hipMemsetAsync(dy, 0, (size_t) n_tok * n_out * 4, nullptr));   // poison: a skipped row shows up
            basalt::kernels::bf16_gemv_fp32_mmvf_multi(dx, n_in, dw, dy, n_out, n_in, n_out, n_tok, nullptr);
            CK(hipDeviceSynchronize());
            CK(hipMemcpy(got.data(), dy, got.size() * 4, hipMemcpyDeviceToHost));
            for (size_t i = 0; i < ref.size(); ++i) {
                if (std::memcmp(&ref[i], &got[i], 4) != 0) {
                    if (bad < 3)
                        std::fprintf(stderr, "  n_tok %d iter %d idx %zu: %.9g vs %.9g\n", n_tok, it, i, ref[i],
                                     got[i]);
                    ++bad;
                }
            }
        }
        std::printf("n_tok %d: %d mismatching values over %d repeats\n", n_tok, bad, iters);
        failures += bad;
    }
    std::printf("%s (%d failures)\n", failures ? "FAILED" : "PASSED: bitwise stable", failures);
    return failures ? 1 : 0;
}
