// tests/kernels/bf16_paths_determinism.cpp - are the remaining BF16-only kernels functions of their inputs?
//
// A pack converted with a BF16 trunk reaches bf16_rows_dot, router_bf16 (a BF16 router gate) and the BF16
// embedding gather; a quantised pack reaches none of them.  Same method as bf16_gemv_determinism: fixed inputs,
// many repeats, bitwise compare, with the output poisoned in between so a skipped write cannot hide.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include <hip/hip_runtime.h>

#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/router.hpp"

#define CK(x)                                                                   \
    do {                                                                        \
        hipError_t e_ = (x);                                                    \
        if (e_ != hipSuccess) {                                                 \
            std::fprintf(stderr, "FAILED %s: %s\n", #x, hipGetErrorString(e_)); \
            std::exit(1);                                                       \
        }                                                                       \
    } while (0)

namespace {
std::mt19937 g_rng(2024);
uint16_t bf16_of(float f) {
    uint32_t b;
    std::memcpy(&b, &f, 4);
    return (uint16_t) (b >> 16);
}

template <typename T>
int compare(const char* what, const std::vector<T>& a, const std::vector<T>& b) {
    int bad = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::memcmp(&a[i], &b[i], sizeof(T)) != 0) {
            if (bad < 3 && sizeof(T) == 4) {
                if constexpr (sizeof(T) == 4) std::fprintf(stderr, "  %s idx %zu differs\n", what, i);
            }
            ++bad;
        }
    }
    return bad;
}
}  // namespace

int main(int argc, char** argv) {
    const int iters = argc > 1 ? std::atoi(argv[1]) : 50;
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    int failures = 0;

    // ---- 1. bf16_rows_dot: the prompt path's trunk GEMM (rows > 8) --------------
    {
        const int64_t T = 16, N = 512, K = 2304;
        std::vector<float> hx((size_t) T * K);
        for (auto& v : hx) v = u(g_rng);
        std::vector<uint16_t> hw((size_t) N * K);
        for (auto& v : hw) v = bf16_of(u(g_rng));
        float* dx; uint16_t* dw; float* dy;
        CK(hipMalloc(&dx, hx.size() * 4));
        CK(hipMalloc(&dw, hw.size() * 2));
        CK(hipMalloc(&dy, (size_t) T * N * 4));
        CK(hipMemcpy(dx, hx.data(), hx.size() * 4, hipMemcpyHostToDevice));
        CK(hipMemcpy(dw, hw.data(), hw.size() * 2, hipMemcpyHostToDevice));
        for (bool tiles : {true, false}) {
            std::vector<float> ref((size_t) T * N), got((size_t) T * N);
            basalt::kernels::bf16_rows_dot(dx, dw, dy, T, N, K, nullptr, tiles);
            CK(hipDeviceSynchronize());
            CK(hipMemcpy(ref.data(), dy, ref.size() * 4, hipMemcpyDeviceToHost));
            int bad = 0;
            for (int it = 0; it < iters; ++it) {
                CK(hipMemsetAsync(dy, 0, ref.size() * 4, nullptr));
                basalt::kernels::bf16_rows_dot(dx, dw, dy, T, N, K, nullptr, tiles);
                CK(hipDeviceSynchronize());
                CK(hipMemcpy(got.data(), dy, got.size() * 4, hipMemcpyDeviceToHost));
                bad += compare("rows_dot", ref, got);
            }
            std::printf("bf16_rows_dot (tiles=%d): %d mismatching values over %d repeats\n", (int) tiles, bad, iters);
            failures += bad;
        }
        CK(hipFree(dx)); CK(hipFree(dw)); CK(hipFree(dy));
    }

    // ---- 2. router_bf16: the path that decides which experts run ----------------
    {
        const int T = 8, E = 2304, NE = 128, K = 8;
        std::vector<float> hx((size_t) T * E);
        for (auto& v : hx) v = u(g_rng);
        std::vector<uint16_t> hg((size_t) NE * E);
        for (auto& v : hg) v = bf16_of(u(g_rng));
        std::vector<float> hb(NE);
        for (auto& v : hb) v = u(g_rng) * 0.1f;
        float *dx, *db, *dlog, *dwts;
        uint16_t* dg;
        int32_t* dids;
        CK(hipMalloc(&dx, hx.size() * 4));
        CK(hipMalloc(&dg, hg.size() * 2));
        CK(hipMalloc(&db, NE * 4));
        CK(hipMalloc(&dlog, (size_t) T * NE * 4));
        CK(hipMalloc(&dids, (size_t) T * K * 4));
        CK(hipMalloc(&dwts, (size_t) T * K * 4));
        CK(hipMemcpy(dx, hx.data(), hx.size() * 4, hipMemcpyHostToDevice));
        CK(hipMemcpy(dg, hg.data(), hg.size() * 2, hipMemcpyHostToDevice));
        CK(hipMemcpy(db, hb.data(), NE * 4, hipMemcpyHostToDevice));

        basalt::kernels::RouterArgs a;
        a.n_expert = NE; a.n_embd = E; a.k = K; a.weight_scale = 2.5f;
        a.gate = basalt::kernels::RouterGate::Sigmoid;
        std::vector<float> rl((size_t) T * NE), gl((size_t) T * NE);
        std::vector<int32_t> ri((size_t) T * K), gi((size_t) T * K);
        std::vector<float> rw((size_t) T * K), gw((size_t) T * K);
        basalt::kernels::router_bf16(dx, dg, db, T, a, dlog, dids, dwts, nullptr);
        CK(hipDeviceSynchronize());
        CK(hipMemcpy(rl.data(), dlog, rl.size() * 4, hipMemcpyDeviceToHost));
        CK(hipMemcpy(ri.data(), dids, ri.size() * 4, hipMemcpyDeviceToHost));
        CK(hipMemcpy(rw.data(), dwts, rw.size() * 4, hipMemcpyDeviceToHost));
        int bad = 0;
        for (int it = 0; it < iters; ++it) {
            CK(hipMemsetAsync(dids, 0xff, ri.size() * 4, nullptr));
            basalt::kernels::router_bf16(dx, dg, db, T, a, dlog, dids, dwts, nullptr);
            CK(hipDeviceSynchronize());
            CK(hipMemcpy(gl.data(), dlog, gl.size() * 4, hipMemcpyDeviceToHost));
            CK(hipMemcpy(gi.data(), dids, gi.size() * 4, hipMemcpyDeviceToHost));
            CK(hipMemcpy(gw.data(), dwts, gw.size() * 4, hipMemcpyDeviceToHost));
            bad += compare("router_logits", rl, gl);
            bad += compare("router_ids", ri, gi);
            bad += compare("router_weights", rw, gw);
        }
        std::printf("router_bf16: %d mismatching values over %d repeats (logits, ids, weights)\n", bad, iters);
        failures += bad;
        CK(hipFree(dx)); CK(hipFree(dg)); CK(hipFree(db)); CK(hipFree(dlog)); CK(hipFree(dids)); CK(hipFree(dwts));
    }

    // ---- 3. the BF16 embedding gather ------------------------------------------
    {
        const int64_t V = 64, E = 2304, NTOK = 16;
        std::vector<uint16_t> htab((size_t) V * E);
        for (auto& v : htab) v = bf16_of(u(g_rng));
        std::vector<int32_t> htok(NTOK);
        for (auto& t : htok) t = (int32_t) (g_rng() % V);
        uint16_t* dt; int32_t* dto; float* dout;
        CK(hipMalloc(&dt, htab.size() * 2));
        CK(hipMalloc(&dto, NTOK * 4));
        CK(hipMalloc(&dout, (size_t) NTOK * E * 4));
        CK(hipMemcpy(dt, htab.data(), htab.size() * 2, hipMemcpyHostToDevice));
        CK(hipMemcpy(dto, htok.data(), NTOK * 4, hipMemcpyHostToDevice));
        std::vector<float> ref((size_t) NTOK * E), got((size_t) NTOK * E);
        basalt::kernels::iq_embed_rows(30, dt, (size_t) E * 2, dto, NTOK, E, dout, nullptr);
        CK(hipDeviceSynchronize());
        CK(hipMemcpy(ref.data(), dout, ref.size() * 4, hipMemcpyDeviceToHost));
        int bad = 0;
        for (int it = 0; it < iters; ++it) {
            CK(hipMemsetAsync(dout, 0, ref.size() * 4, nullptr));
            basalt::kernels::iq_embed_rows(30, dt, (size_t) E * 2, dto, NTOK, E, dout, nullptr);
            CK(hipDeviceSynchronize());
            CK(hipMemcpy(got.data(), dout, got.size() * 4, hipMemcpyDeviceToHost));
            bad += compare("embed_rows", ref, got);
        }
        std::printf("iq_embed_rows (type 30): %d mismatching values over %d repeats\n", bad, iters);
        failures += bad;
        CK(hipFree(dt)); CK(hipFree(dto)); CK(hipFree(dout));
    }

    std::printf("%s (%d failures)\n", failures ? "FAILED" : "PASSED: all bitwise stable", failures);
    return failures ? 1 : 0;
}
