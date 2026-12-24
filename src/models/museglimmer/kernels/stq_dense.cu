// src/models/museglimmer/kernels/stq_dense.cu - dense STQ-Trellis (PAIR1) decode kernels for Muse Glimmer:
// scratch carving, input/output/SwiGLU stages, unified T = 1..8 band-pair kernel, and public API.
// Weight-stationary T = 9..64 kernels live in stq_dense_ws.cu so every TU stays compact and compiles quickly.
// All T in 1..64 execute the exact same per-warp K-block partition (NWARP = 4), the exact same mma.m16n8k16
// accumulation order, and the exact same warp reduction order, guaranteeing bit-identical rows across T and position.
#include "basalt/models/museglimmer/stq_dense.hpp"
#include "stq_dense_internal.cuh"
#include "stq_prompt_internal.cuh"

#include "basalt/kernels/pdl.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace basalt::models::museglimmer {
namespace {

namespace bk = basalt::kernels;
using namespace stq_detail;

void check_cuda(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer ") + what + ": " + cudaGetErrorString(e));
}

struct Carve {
    uintptr_t base = 0;
    size_t at = 0;
    template<class T>
    T* take(size_t n) {
        at = (at + 255) & ~(size_t) 255;
        T* p = base ? reinterpret_cast<T*>(base + at) : nullptr;
        at += n * sizeof(T);
        return p;
    }
};

void carve_decode(Carve& c, StqDecodeScratch& s, int rows, int64_t max_k, int64_t max_out) {
    s.max_rows = rows;
    s.max_k = max_k;
    s.max_out = max_out;
    s.act_hi = c.take<uint16_t>((size_t) rows * (size_t) max_k);
    s.act_inv = c.take<float>((size_t) rows * (size_t) (max_k / kHad));
    s.inner_u = c.take<float>(2u * (size_t) rows * (size_t) max_out);
}

void carve_prompt(Carve& c, StqPromptScratch& s, int rows, int64_t max_e, int64_t max_f) {
    s.max_rows = rows;
    s.max_e = max_e;
    s.max_f = max_f;
    const auto al256 = [](size_t n) { return (n + 255u) & ~(size_t) 255u; };
    const size_t hi_in_bytes = 2u * (size_t) rows * (size_t) max_e * sizeof(uint16_t);
    const size_t hi_down_off = al256(hi_in_bytes);
    const size_t hi_down_bytes = (size_t) rows * (size_t) max_f * sizeof(uint16_t);
    const size_t fp16_pool = hi_down_off + hi_down_bytes;
    // Ensure standalone scratch (unit tests with small rows) also fits MXFP8 activations + >= 128-row weight strip.
    const size_t min_mx_attn = al256((size_t) rows * (size_t) max_e) + al256((size_t) rows * (size_t) (max_e >> 5)) +
                               al256(128u * (size_t) max_e) + al256(128u * (size_t) (max_e >> 5)) + 1024u;
    const size_t min_strip_k = std::max(2u * (size_t) max_e, (size_t) max_f);
    const size_t min_mx_mlp = al256(2u * (size_t) rows * (size_t) max_e) + al256(2u * (size_t) rows * (size_t) (max_e >> 5)) +
                              al256((size_t) rows * (size_t) max_f) + al256((size_t) rows * (size_t) (max_f >> 5)) +
                              al256(128u * min_strip_k) + al256(128u * (min_strip_k >> 5)) + 1024u;
    const size_t pool_bytes = std::max({fp16_pool, min_mx_attn, min_mx_mlp});
    uint8_t* pool = c.take<uint8_t>(pool_bytes);
    s.hi_in = pool ? reinterpret_cast<uint16_t*>(pool) : nullptr;
    s.hi_down = pool ? reinterpret_cast<uint16_t*>(pool + hi_down_off) : nullptr;
    s.attn_pool_bytes = pool_bytes;
    s.mlp_pool_bytes = pool_bytes;
    s.inv_in = c.take<float>(2u * (size_t) rows * (size_t) (max_e / kHad));
    s.inv_down = c.take<float>((size_t) rows * (size_t) (max_f / kHad));
    s.u_gu = c.take<float>(2u * (size_t) rows * (size_t) StqPromptScratch::kStripRows);
}

// Compile-time vs runtime PAIR1 decoder policies so one stage body serves static (hot rates) and dynamic rates; the
// dynamic policy resolves the rate and decode parameters per matrix (m = 0: w0, m = 1: w1) of a dual launch.
template<int N>
struct StaticDecodePolicy {
    using LW = StaticPairWin<N>;
    static constexpr bool kStatic = true;
    static constexpr int kN = N;
    static __device__ __forceinline__ LW make(int lane, int) { return LW(lane); }
    static __device__ __forceinline__ int rate_n(const DenseRowsArgs&, int) { return N; }
    static __device__ __forceinline__ void frag(const LW& lw, const uint32_t (&w)[LW::NW], const PairParams&,
                                                uint32_t (&af)[4]) {
        lw.frag(w, af);
    }
};

template<int KIND>
struct DynDecodePolicy {
    using LW = DynPairWin<KIND>;
    static constexpr bool kStatic = false;
    static constexpr int kN = 0;
    static __device__ __forceinline__ LW make(int lane, int n) { return LW(lane, n); }
    static __device__ __forceinline__ int rate_n(const DenseRowsArgs& a, int m) { return m == 0 ? a.n : a.n1; }
    static __device__ __forceinline__ void frag(const LW& lw, const uint32_t (&w)[LW::NW], const PairParams& pp,
                                                uint32_t (&af)[4]) {
        lw.frag(w, pp.mult, pp.mask0, pp.mask1, af);
    }
};

// ---- Stage 1: input Hadamard-128 + per-128-block FP16 scaling (single matrix or dual gate+up) ------------------------
// Warp-per-128-block formulation: each lane holds the four elements at lane + 32*r, so the five low Hadamard stages are
// warp shuffles and the two high stages (len 32/64) are register butterflies; no shared memory or block barriers.
__device__ __forceinline__ void fwht128_warp(float v[4], int lane) {
#pragma unroll
    for (int len = 1; len < 32; len <<= 1) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float o = __shfl_xor_sync(0xffffffffu, v[r], len);
            v[r] = (lane & len) ? o - v[r] : v[r] + o;
        }
    }
    {
        const float a = v[0], b = v[1];
        v[0] = a + b;
        v[1] = a - b;
        const float c = v[2], d = v[3];
        v[2] = c + d;
        v[3] = c - d;
    }
    {
        const float a = v[0], c = v[2];
        v[0] = a + c;
        v[2] = a - c;
        const float b = v[1], d = v[3];
        v[1] = b + d;
        v[3] = b - d;
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) v[r] *= 0.08838834764831845f;
}

__device__ __forceinline__ void split128_hi_warp(const float v[4], __half* hi, float* inv,
                                                 int m, int t, int T, int K, int blk, int lane) {
    float mx = fabsf(v[0]);
#pragma unroll
    for (int r = 1; r < 4; ++r) mx = fmaxf(mx, fabsf(v[r]));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    const float amax = mx;
    const bool live = amax >= 0x1p-100f;
    const int ex = live ? (int) ((__float_as_uint(amax) >> 23) & 0xff) - 126 : 0;
    const float s = live ? __uint_as_float((uint32_t) (127 + 6 - ex) << 23) : 0.f;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int i = lane + 32 * r;
        const size_t kt = (size_t) blk * 8u + (size_t) (i >> 4);
        const size_t p = (((size_t) m * (size_t) (K >> 4) + kt) * (size_t) T + (size_t) t) * 16u +
                         (size_t) frag_pos(i & 15);
        hi[p] = __float2half_rn(v[r] * s);
    }
    if (lane == 0)
        inv[((size_t) m * (size_t) (K / kHad) + (size_t) blk) * (size_t) T + (size_t) t] =
            live ? __uint_as_float((uint32_t) (127 + ex - 6) << 23) : 0.f;
}

__global__ void __launch_bounds__(256) stq_dense_in_kernel(const void* x, bool x_bf16, const uint16_t* suh0,
                                                           const uint16_t* suh1, __half* hi, float* inv, int K, int T,
                                                           int nmat) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const int warp = ((int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x) >> 5;
    const int lane = (int) threadIdx.x & 31;
    const int nb = K / kHad;
    if (warp >= nmat * nb * T) return;
    const int b = warp % nb;
    const int q = warp / nb;
    const int m = q % nmat;
    const int t = q / nmat;
    const uint16_t* suh = m == 0 ? suh0 : suh1;
    float v[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int i = b * kHad + lane + 32 * r;
        v[r] = load_act(x, x_bf16, (size_t) t * (size_t) K + (size_t) i) *
               __half2float(__ushort_as_half(suh[i]));
    }
    fwht128_warp(v, lane);
    split128_hi_warp(v, hi, inv, m, t, T, K, b, lane);
}

// ---- Stage 2a: unified T = 1..8 band-pair (32 outputs/block, 2-stage cp.async.cg, 1 mma/band/tile, all-reg accum) ----

template<class Policy>
__device__ __forceinline__ void t8_stage(const DenseRowsArgs& a, unsigned bx, int warp, int lane,
                                         float (*part)[kDecodeWarps][8][16], uint32_t (*wsmem)[2][256]) {
    using LW = typename Policy::LW;
    const int pbands = a.rows / 32, m = (int) bx / pbands, pb = (int) bx % pbands;
    const int n = Policy::rate_n(a, m);
    const int W = n >> 1;
    const LW lw = Policy::make(lane, n);
    const PairParams pp{(m == 0) ? a.mult : a.mult1, (m == 0) ? a.mask0 : a.mask0_1, (m == 0) ? a.mask1 : a.mask1_1};
    const int kt_n = a.K / 16, nb = a.K / kHad;
    const int b0 = warp * nb / kDecodeWarps, b1 = (warp + 1) * nb / kDecodeWarps;
    const uint32_t* pair_tiles = (m == 0 ? a.w0 : a.w1) + (size_t) pb * (size_t) kt_n * (size_t) n;

#if defined(BASALT_HIP) || defined(__HIP_PLATFORM_AMD__)
    // RDNA4 has no cp.async / global_load_lds: prefetch the next half's trellis words into registers, store the
    // current half to shared, compute, so the next global loads overlap the WMMA work.
    struct WReg { uint4 a, b; };
    auto fetch_half = [&](int hidx, WReg& r) {
        const uint4* src4 = (const uint4*) (pair_tiles + (size_t) (4 * hidx) * (size_t) n);
        if (lane < n) r.a = src4[lane];
        if constexpr (!Policy::kStatic || Policy::kN > 32) {
            if (lane + 32 < n) r.b = src4[lane + 32];
        }
    };
    auto store_half = [&](const WReg& r) {
        uint4* dst4 = (uint4*) wsmem[warp][0];
        if (lane < n) dst4[lane] = r.a;
        if constexpr (!Policy::kStatic || Policy::kN > 32) {
            if (lane + 32 < n) dst4[lane + 32] = r.b;
        }
    };
    WReg cur;
    if (b0 < b1) fetch_half(2 * b0, cur);
    bk::pdl_wait();

    const int gid = lane >> 2, tig = lane & 3;
    const int eb = gid, ec0 = 2 * tig, ec1 = ec0 + 1;
    const int t_act = min(eb, a.T - 1), c0 = min(ec0, a.T - 1), c1 = min(ec1, a.T - 1);
    const int kt_stride = a.T * 4;
    const uint2* __restrict__ xh =
        (const uint2*) a.hi + ((size_t) m * (size_t) kt_n * (size_t) a.T + (size_t) t_act) * 4u + tig;
    const float* __restrict__ inv_m = a.inv + (size_t) m * (size_t) nb * (size_t) a.T;

    float rh0[4] = {0.f, 0.f, 0.f, 0.f};
    float rh1[4] = {0.f, 0.f, 0.f, 0.f};

    if (b0 < b1) {
#pragma unroll 1
        for (int b = b0; b < b1; ++b) {
            uint32_t dh0[2] = {0u, 0u};
            uint32_t dh1[2] = {0u, 0u};
#pragma unroll 1
            for (int half = 0; half < 2; ++half) {
                const bool has_next = (half == 0) || (b + 1 < b1);
                store_half(cur);
                WReg nxt;
                if (has_next) fetch_half(2 * b + half + 1, nxt);
                const uint2* xh_h = xh + (size_t) (8 * b + 4 * half) * (size_t) kt_stride;
                uint2 h[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) h[i] = __ldg(xh_h + i * kt_stride);
                __syncwarp();
                const uint32_t* wcur = wsmem[warp][0];
                auto body = [&](int i, uint2 hv) {
                    const uint32_t* t0 = wcur + i * n;
                    const uint32_t* t1 = t0 + W;
                    uint32_t w0[LW::NW], af[4];
#pragma unroll
                    for (int j = 0; j < LW::NW; ++j) w0[j] = t0[lw.idx[j]];
                    Policy::frag(lw, w0, pp, af);
                    mma16816_f16(dh0, af, hv.x, hv.y);
#pragma unroll
                    for (int j = 0; j < LW::NW; ++j) w0[j] = t1[lw.idx[j]];
                    Policy::frag(lw, w0, pp, af);
                    mma16816_f16(dh1, af, hv.x, hv.y);
                };
#pragma unroll
                for (int i = 0; i < 4; ++i) body(i, h[i]);
                __syncwarp();
                if (has_next) cur = nxt;
            }
            const float* inv_b = inv_m + (size_t) b * (size_t) a.T;
            fold_f16_block(rh0, rh1, dh0, dh1, __ldg(inv_b + c0), __ldg(inv_b + c1));
        }
    }
#else
    auto issue_half = [&](int stage, int hidx) {
        const uint4* src4 = (const uint4*) (pair_tiles + (size_t) (4 * hidx) * (size_t) n);
        uint4* dst4 = (uint4*) wsmem[warp][stage];
        if (lane < n) cp_async_cg_16(dst4 + lane, src4 + lane);
        if constexpr (!Policy::kStatic || Policy::kN > 32) {
            if (lane + 32 < n) cp_async_cg_16(dst4 + lane + 32, src4 + lane + 32);
        }
        cp_async_commit();
    };
    if (b0 < b1) issue_half(0, 2 * b0);
    bk::pdl_wait();

    const int gid = lane >> 2, tig = lane & 3;
    const int eb = gid, ec0 = 2 * tig, ec1 = ec0 + 1;
    const int t_act = min(eb, a.T - 1), c0 = min(ec0, a.T - 1), c1 = min(ec1, a.T - 1);
    const int kt_stride = a.T * 4;
    const uint2* __restrict__ xh =
        (const uint2*) a.hi + ((size_t) m * (size_t) kt_n * (size_t) a.T + (size_t) t_act) * 4u + tig;
    const float* __restrict__ inv_m = a.inv + (size_t) m * (size_t) nb * (size_t) a.T;

    float rh0[4] = {0.f, 0.f, 0.f, 0.f};
    float rh1[4] = {0.f, 0.f, 0.f, 0.f};

    if (b0 < b1) {
        int stage = 0;
#pragma unroll 1
        for (int b = b0; b < b1; ++b) {
            uint32_t dh0[2] = {0u, 0u};
            uint32_t dh1[2] = {0u, 0u};
#pragma unroll 1
            for (int half = 0; half < 2; ++half) {
                const bool has_next = (half == 0) || (b + 1 < b1);
                if (has_next) issue_half(stage ^ 1, 2 * b + half + 1);
                const uint2* xh_h = xh + (size_t) (8 * b + 4 * half) * (size_t) kt_stride;
                uint2 h[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) h[i] = __ldg(xh_h + i * kt_stride);
                if (has_next) cp_async_wait<1>();
                else cp_async_wait<0>();
                __syncwarp();
                const uint32_t* cur = wsmem[warp][stage];
                auto body = [&](int i, uint2 hv) {
                    const uint32_t* t0 = cur + i * n;
                    const uint32_t* t1 = t0 + W;
                    uint32_t w0[LW::NW], af[4];
#pragma unroll
                    for (int j = 0; j < LW::NW; ++j) w0[j] = t0[lw.idx[j]];
                    Policy::frag(lw, w0, pp, af);
                    mma16816_f16(dh0, af, hv.x, hv.y);
#pragma unroll
                    for (int j = 0; j < LW::NW; ++j) w0[j] = t1[lw.idx[j]];
                    Policy::frag(lw, w0, pp, af);
                    mma16816_f16(dh1, af, hv.x, hv.y);
                };
#pragma unroll
                for (int i = 0; i < 4; ++i) body(i, h[i]);
                __syncwarp();
                stage ^= 1;
            }
            const float* inv_b = inv_m + (size_t) b * (size_t) a.T;
            fold_f16_block(rh0, rh1, dh0, dh1, __ldg(inv_b + c0), __ldg(inv_b + c1));
        }
    }
#endif
    // Signal dependents only after the K-loop: launching them earlier parks their blocks on SM slots while they wait.
    bk::pdl_launch_dependents();
    if (ec0 < a.T) {
        part[0][warp][ec0][gid] = rh0[0];
        part[0][warp][ec0][gid + 8] = rh0[2];
        part[1][warp][ec0][gid] = rh1[0];
        part[1][warp][ec0][gid + 8] = rh1[2];
    }
    if (ec1 < a.T) {
        part[0][warp][ec1][gid] = rh0[1];
        part[0][warp][ec1][gid + 8] = rh0[3];
        part[1][warp][ec1][gid] = rh1[1];
        part[1][warp][ec1][gid + 8] = rh1[3];
    }
    __syncthreads();
    float* om = a.out + (size_t) m * (size_t) a.T * (size_t) a.rows;
    for (int idx = (int) threadIdx.x; idx < 32 * a.T; idx += 32 * kDecodeWarps) {
        const int c = idx >> 5, o = idx & 31, s2 = o >> 4, o16 = o & 15;
        float v = part[s2][0][c][o16];
#pragma unroll
        for (int w = 1; w < kDecodeWarps; ++w) v += part[s2][w][c][o16];
        om[(size_t) c * (size_t) a.rows + 32 * pb + o] = v;
    }
}

template<class Policy>
__global__ void __launch_bounds__(32 * kDecodeWarps, 6) stq_dense_t8_kernel(DenseRowsArgs a) {
    __shared__ float part[2][kDecodeWarps][8][16];        // 4 KiB
    alignas(16) __shared__ uint32_t wsmem[kDecodeWarps][2][256];   // 8 KiB
    t8_stage<Policy>(a, blockIdx.x, threadIdx.x >> 5, threadIdx.x & 31, part, wsmem);
}

#if defined(BASALT_HIP) || defined(__HIP_PLATFORM_AMD__)
// SIMT decode GEMM for T <= 8: no tensor cores (T is tiny, so WMMA would pad to 16 tokens and waste 16x), no
// shared weight staging (trellis words are read once per lane window, L2/L1 broadcast). Same block/warp/part
// layout and K-block partition as t8_stage so the output matches bit-for-bit-ish and the later stages are unchanged.
template<class Policy, int NT>
__device__ __forceinline__ void simt_stage(const DenseRowsArgs& a, unsigned bx, int warp, int lane,
                                           float (*part)[kDecodeWarps][NT][16]) {
    using LW = typename Policy::LW;
    const int pbands = a.rows / 32, m = (int) bx / pbands, pb = (int) bx % pbands;
    const int n = Policy::rate_n(a, m);
    const int W = n >> 1;
    const LW lw = Policy::make(lane, n);
    const PairParams pp{(m == 0) ? a.mult : a.mult1, (m == 0) ? a.mask0 : a.mask0_1,
                        (m == 0) ? a.mask1 : a.mask1_1};
    const int kt_n = a.K / 16, nb = a.K / kHad;
    const int b0 = warp * nb / kDecodeWarps, b1 = (warp + 1) * nb / kDecodeWarps;
    const uint32_t* pair_tiles = (m == 0 ? a.w0 : a.w1) + (size_t) pb * (size_t) kt_n * (size_t) n;
    const float* inv_m = a.inv + (size_t) m * (size_t) nb * (size_t) a.T;
    const int g = lane >> 2, t = lane & 3;   // fragment lane mapping
    const uint32_t* hi_words = reinterpret_cast<const uint32_t*>(a.hi);
    const int T = a.T;
    const int toff = (int) blockIdx.y * NT;
    const int Tg = min(NT, T - toff);
    if (Tg <= 0) return;

    bk::pdl_wait();
    float rh[2][2][NT];
#pragma unroll
    for (int bnd = 0; bnd < 2; ++bnd)
#pragma unroll
        for (int rs = 0; rs < 2; ++rs)
#pragma unroll
            for (int c = 0; c < NT; ++c) rh[bnd][rs][c] = 0.f;

#pragma unroll 1
    for (int b = b0; b < b1; ++b) {
        float dh[2][2][NT];
#pragma unroll
        for (int bnd = 0; bnd < 2; ++bnd)
#pragma unroll
            for (int rs = 0; rs < 2; ++rs)
#pragma unroll
                for (int c = 0; c < NT; ++c) dh[bnd][rs][c] = 0.f;
#pragma unroll 1
        for (int kk = 0; kk < 8; ++kk) {
            const int kt = b * 8 + kk;
            float2 act0[NT], act1[NT];
            for (int c = 0; c < Tg; ++c) {
                const size_t base = (((size_t) m * (size_t) kt_n + (size_t) kt) * (size_t) T + (size_t) (toff + c)) * 8u;
                const __half2 h0 = *reinterpret_cast<const __half2*>(hi_words + base + 2 * t);
                const __half2 h1 = *reinterpret_cast<const __half2*>(hi_words + base + 2 * t + 1);
                act0[c] = __half22float2(h0);
                act1[c] = __half22float2(h1);
            }
#pragma unroll
            for (int bnd = 0; bnd < 2; ++bnd) {
                const uint32_t* bp = pair_tiles + (size_t) kt * (size_t) n + (size_t) bnd * (size_t) W;
                uint32_t wv[LW::NW], af[4];
#pragma unroll
                for (int j = 0; j < LW::NW; ++j) wv[j] = bp[lw.idx[j]];
                Policy::frag(lw, wv, pp, af);
                const float2 w0 = __half22float2(*reinterpret_cast<const __half2*>(&af[0]));
                const float2 w1 = __half22float2(*reinterpret_cast<const __half2*>(&af[1]));
                const float2 w2 = __half22float2(*reinterpret_cast<const __half2*>(&af[2]));
                const float2 w3 = __half22float2(*reinterpret_cast<const __half2*>(&af[3]));
                for (int c = 0; c < Tg; ++c) {
                    const float2 a0 = act0[c], a1 = act1[c];
                    dh[bnd][0][c] += w0.x * a0.x + w0.y * a0.y + w2.x * a1.x + w2.y * a1.y;
                    dh[bnd][1][c] += w1.x * a0.x + w1.y * a0.y + w3.x * a1.x + w3.y * a1.y;
                }
            }
        }
        for (int c = 0; c < Tg; ++c) {
            const float iv = __ldg(inv_m + (size_t) b * (size_t) T + (size_t) (toff + c));
#pragma unroll
            for (int bnd = 0; bnd < 2; ++bnd)
#pragma unroll
                for (int rs = 0; rs < 2; ++rs) rh[bnd][rs][c] = fmaf(dh[bnd][rs][c], iv, rh[bnd][rs][c]);
        }
    }
    bk::pdl_launch_dependents();
    // reduce over the 4 t-lanes (lane bits 0..1); lane bits 2..4 are g
    for (int c = 0; c < Tg; ++c) {
#pragma unroll
        for (int bnd = 0; bnd < 2; ++bnd) {
#pragma unroll
            for (int rs = 0; rs < 2; ++rs) {
                float v = rh[bnd][rs][c];
                v += __shfl_xor_sync(0xffffffffu, v, 1);
                v += __shfl_xor_sync(0xffffffffu, v, 2);
                if (t == 0) part[bnd][warp][c][g + 8 * rs] = v;
            }
        }
    }
    __syncthreads();
    float* om = a.out + (size_t) m * (size_t) a.T * (size_t) a.rows;
    for (int idx = (int) threadIdx.x; idx < 32 * Tg; idx += 32 * kDecodeWarps) {
        const int c = idx >> 5, o = idx & 31, s2 = o >> 4, o16 = o & 15;
        float v = part[s2][0][c][o16];
#pragma unroll
        for (int w = 1; w < kDecodeWarps; ++w) v += part[s2][w][c][o16];
        om[(size_t) (toff + c) * (size_t) a.rows + (size_t) 32 * (size_t) pb + (size_t) o] = v;
    }
}

template<class Policy, int NT>
__global__ void __launch_bounds__(32 * kDecodeWarps, NT == 1 ? 16 : 6) stq_dense_simt_kernel(DenseRowsArgs a) {
    __shared__ float part[2][kDecodeWarps][NT][16];
    simt_stage<Policy, NT>(a, blockIdx.x, threadIdx.x >> 5, threadIdx.x & 31, part);
}
#endif

// ---- Stage 3: output Hadamard-128 * svh (Store, SwiGLU, or fused SwiGLU + down input Hadamard/scale) -----------------
// Warp-per-128-block variants: four values per lane, no shared memory or block barriers.
__global__ void __launch_bounds__(256) stq_dense_out_kernel(const float* u, const uint16_t* svh, float* y, int rows,
                                                            int64_t ld_y, int T) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const int warp = ((int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x) >> 5;
    const int lane = (int) threadIdx.x & 31;
    const int nb = rows / kHad;
    if (warp >= nb * T) return;
    const int b = warp % nb, t = warp / nb;
    float v[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int i = b * kHad + lane + 32 * r;
        v[r] = u[(size_t) t * (size_t) rows + (size_t) i];
    }
    fwht128_warp(v, lane);
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int i = b * kHad + lane + 32 * r;
        y[(size_t) t * (size_t) ld_y + (size_t) i] = v[r] * __half2float(__ushort_as_half(svh[i]));
    }
}

__global__ void __launch_bounds__(256) stq_dense_swiglu_kernel(const float* ug, const float* uu,
                                                                const uint16_t* svh_g, const uint16_t* svh_u,
                                                                uint16_t* act_h, float* y_f32,
                                                                const uint16_t* down_suh, __half* down_hi,
                                                                float* down_inv, int rows, int T) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const int warp = ((int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x) >> 5;
    const int lane = (int) threadIdx.x & 31;
    const int nb = rows / kHad;
    if (warp >= nb * T) return;
    const int b = warp % nb, t = warp / nb;
    float g[4], u[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int i = b * kHad + lane + 32 * r;
        g[r] = ug[(size_t) t * (size_t) rows + (size_t) i];
        u[r] = uu[(size_t) t * (size_t) rows + (size_t) i];
    }
    fwht128_warp(g, lane);
    fwht128_warp(u, lane);
    float h[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int i = b * kHad + lane + 32 * r;
        const float gv = g[r] * __half2float(__ushort_as_half(svh_g[i]));
        const float uv = u[r] * __half2float(__ushort_as_half(svh_u[i]));
        h[r] = (gv / (1.0f + expf(-gv))) * uv;
        if (act_h) act_h[(size_t) t * (size_t) rows + (size_t) i] = __bfloat16_as_ushort(__float2bfloat16_rn(h[r]));
        if (y_f32) y_f32[(size_t) t * (size_t) rows + (size_t) i] = h[r];
    }
    if (down_suh) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int i = b * kHad + lane + 32 * r;
            h[r] = h[r] * __half2float(__ushort_as_half(down_suh[i]));
        }
        fwht128_warp(h, lane);
        split128_hi_warp(h, down_hi, down_inv, 0, t, T, rows, b, lane);
    }
}

#if defined(BASALT_HIP) || defined(__HIP_PLATFORM_AMD__)
// Dedicated dense WMMA GEMM for T > 8: reads dense's tile-major hi[((m*K/16+kt)*T+t)*16+frag_pos] and
// inv[((m*nb+blk)*T+t)], decodes PAIR1 tiles straight into native gfx1201 WMMA operands, folds every 128-K block
// with inv, and writes inner_u [m][T][rows] (the caller's dense_out_stage applies svh).
using wd_f16x8 = _Float16 __attribute__((ext_vector_type(8)));
using wd_f32x8 = float __attribute__((ext_vector_type(8)));
__device__ __forceinline__ int wd_swz8(int row, int chunk) { return (chunk ^ (row & 7)) << 3; }
__device__ __forceinline__ int wd_swz4(int row, int chunk) { return (chunk ^ (row & 3)) << 3; }

// Uniform-base global word load: keeps the weight pointer in an SGPR pair and the per-lane word offset in 32 bits
// (one vector add per load instead of a 64-bit pointer add pair). All issued loads are awaited by gld_wait().
__device__ __forceinline__ uint32_t gld_u32_sbase(uint64_t sbase, uint32_t byte_off) {
    uint32_t v;
    asm volatile("global_load_b32 %0, %1, %2" : "=v"(v) : "v"(byte_off), "s"(sbase));
    return v;
}
__device__ __forceinline__ void gld_wait() { asm volatile("s_wait_loadcnt 0" ::: "memory"); }

template <class Policy, int BM>
__global__ void __launch_bounds__((BM == 16 ? 128 : 256), (BM == 16 ? 4 : 2)) stq_dense_wmma_kernel(DenseRowsArgs a, int force_mat) {
    using LW = typename Policy::LW;
    constexpr int BN = 64, BK = 64;
    constexpr int WQ = BM == 16 ? 4 : 2;
    constexpr int MT = BM == 16 ? 1 : 2;
    __shared__ __align__(16) uint16_t sA[BM][BK];
    __shared__ __align__(16) uint16_t sW[BN][BK];
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int n = a.n;
    const int W32 = n >> 1;
    const PairParams pp{a.mult, a.mask0, a.mask1};
    const LW lw = Policy::make(lane, n);
    const int kt_n = a.K / 16, nb = a.K / 128;
    const int n_tiles = a.rows / 64;
    const int mat = force_mat >= 0 ? force_mat : (int) blockIdx.x / n_tiles;
    const int block_n = force_mat >= 0 ? (int) blockIdx.x : (int) blockIdx.x % n_tiles;
    const int m0 = (int) blockIdx.y * BM;
    const uint32_t* wbase = (mat == 0 ? a.w0 : a.w1);
    const int pb_base = 2 * block_n;
    const int wm = BM == 16 ? 0 : (warp >> 2);
    const int wn = BM == 16 ? warp : (warp & 3);
    const int l16 = lane & 15, hi_l = lane >> 4;
    const int g = lane >> 2, t = lane & 3;
    const int rr = tid >> 2, part = tid & 3;
    const int tok_row = m0 + rr;
    const __half* hi_m = a.hi;   // the dense hi layout already carries the matrix index (m*(K/16)+kt)
    float* om = a.out + (size_t) mat * (size_t) a.T * (size_t) a.rows;
    const int n_stages = a.K / BK;
    const int wu = __hip_readfirstlane(warp);
    const int pb_my = pb_base + (BM == 16 ? (wu >> 1) : (wu >> 2));
    const int band_my = BM == 16 ? (wu & 1) : ((wu >> 1) & 1);
    const int ktbase_my = BM == 16 ? 0 : ((wu & 1) * 2);
    const int wstage0_off = (pb_my * kt_n + ktbase_my) * n + band_my * W32;
    const int hi_tok_off = (mat * kt_n * a.T + tok_row) * 16;
    const int act_kt_stride = a.T * 16;
    const int inv_m_off = mat * nb * a.T;
    int woff[WQ][4];
#pragma unroll
    for (int q = 0; q < WQ; ++q)
#pragma unroll
        for (int j = 0; j < LW::NW; ++j) woff[q][j] = (q * n + lw.idx[j]) * 4;
    const uint64_t wbase_s = __hip_readfirstlane((uint64_t) (uintptr_t) wbase + (uint64_t) wstage0_off * 4u);

    struct StageReg { uint4 act[2]; uint32_t ww[WQ][4]; };
    auto fetch_stage = [&](int st, StageReg& r) {
        if (rr < BM) {
            uint4 A = make_uint4(0, 0, 0, 0), B = make_uint4(0, 0, 0, 0);
            if (tok_row < a.T) {
                const __half* p = hi_m + (hi_tok_off + (st * 4 + part) * act_kt_stride);
                A = reinterpret_cast<const uint4*>(p)[0];
                B = reinterpret_cast<const uint4*>(p)[1];
            }
            r.act[0] = A;
            r.act[1] = B;
        }
        const uint64_t sb = wbase_s + (uint64_t) st * (uint64_t) (4 * n * 4);
#pragma unroll
        for (int q = 0; q < WQ; ++q) {
#pragma unroll
            for (int j = 0; j < LW::NW; ++j) r.ww[q][j] = gld_u32_sbase(sb, (uint32_t) woff[q][j]);
        }
    };

    wd_f32x8 rh[MT], c[MT][2];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) { rh[mt] = {}; c[mt][0] = {}; c[mt][1] = {}; }
    auto prepare_stage = [&](int st, const StageReg& cur) {
        gld_wait();
        if (rr < BM) {
            const uint4 A = cur.act[0], B = cur.act[1];
            *reinterpret_cast<uint4*>(&sA[rr][wd_swz8(rr, 2 * part)]) = make_uint4(A.x, A.z, B.x, B.z);
            *reinterpret_cast<uint4*>(&sA[rr][wd_swz8(rr, 2 * part + 1)]) = make_uint4(A.y, A.w, B.y, B.w);
        }
#pragma unroll
        for (int q = 0; q < WQ; ++q) {
            const int tile = warp * WQ + q;
            const int band_local = tile >> 2;
            const int kt_local = tile & 3;
            uint32_t wv[LW::NW], af[4];
#pragma unroll
            for (int j = 0; j < LW::NW; ++j) wv[j] = cur.ww[q][j];
            Policy::frag(lw, wv, pp, af);
            const int r0 = band_local * 16 + g, r1 = r0 + 8;
            *reinterpret_cast<uint32_t*>(&sW[r0][wd_swz8(r0, 2 * kt_local) + 2 * t]) = af[0];
            *reinterpret_cast<uint32_t*>(&sW[r1][wd_swz8(r1, 2 * kt_local) + 2 * t]) = af[1];
            *reinterpret_cast<uint32_t*>(&sW[r0][wd_swz8(r0, 2 * kt_local + 1) + 2 * t]) = af[2];
            *reinterpret_cast<uint32_t*>(&sW[r1][wd_swz8(r1, 2 * kt_local + 1) + 2 * t]) = af[3];
        }
        __syncthreads();
    };
    auto compute_stage = [&]() {
        const int rowW = wn * 16 + l16;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int chunk = ks * 2 + hi_l;
            const wd_f16x8 bvec = *reinterpret_cast<const wd_f16x8*>(&sW[rowW][wd_swz8(rowW, chunk)]);
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const int rowA = wm * 32 + mt * 16 + l16;
                const wd_f16x8 avec = *reinterpret_cast<const wd_f16x8*>(&sA[rowA][wd_swz8(rowA, chunk)]);
                c[mt][ks & 1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(avec, bvec, c[mt][ks & 1]);
            }
        }
        __syncthreads();
    };
    StageReg cur;
    fetch_stage(0, cur);
#pragma unroll 1
    for (int st = 0; st < n_stages; st += 2) {
        prepare_stage(st, cur);
        StageReg nxt;
        if (st + 1 < n_stages) fetch_stage(st + 1, nxt);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) { c[mt][0] = {}; c[mt][1] = {}; }
        compute_stage();
        if (st + 1 < n_stages) {
            prepare_stage(st + 1, nxt);
            if (st + 2 < n_stages) fetch_stage(st + 2, cur);
            compute_stage();
        }
        {
            const int b128 = st >> 1;
            const int inv_b_off = inv_m_off + b128 * a.T;
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const int tok = m0 + wm * 32 + mt * 16 + hi_l * 8;
                float iv[8];
#pragma unroll
                for (int q = 0; q < 8; ++q) iv[q] = __ldg(a.inv + (inv_b_off + min(tok + q, a.T - 1)));
#pragma unroll
                for (int q = 0; q < 8; ++q) rh[mt][q] = fmaf(c[mt][0][q] + c[mt][1][q], iv[q], rh[mt][q]);
            }
        }
    }

    const int row_out = block_n * 64 + wn * 16 + l16;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const int tok0 = m0 + wm * 32 + mt * 16 + hi_l * 8;
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const int tok = tok0 + q;
            if (tok < a.T) om[(size_t) tok * (size_t) a.rows + (size_t) row_out] = rh[mt][q];
        }
    }
}

template <class Policy>
void stq_dense_wmma_launch_impl(const DenseRowsArgs& a, int force_mat, unsigned gx, cudaStream_t st) {
    if (a.T <= 16) {
        const dim3 grd(gx, (unsigned) ((a.T + 15) / 16));
        stq_dense_wmma_kernel<Policy, 16><<<grd, 128, 0, st>>>(a, force_mat);
    } else {
        const dim3 grd(gx, (unsigned) ((a.T + 63) / 64));
        stq_dense_wmma_kernel<Policy, 64><<<grd, 256, 0, st>>>(a, force_mat);
    }
}

inline void stq_dense_wmma_dispatch(const DenseRowsArgs& a, int force_mat, unsigned gx, cudaStream_t st) {
    switch (a.n) {
        case 40: stq_dense_wmma_launch_impl<StaticDecodePolicy<40>>(a, force_mat, gx, st); break;
        case 46: stq_dense_wmma_launch_impl<StaticDecodePolicy<46>>(a, force_mat, gx, st); break;
        case 48: stq_dense_wmma_launch_impl<StaticDecodePolicy<48>>(a, force_mat, gx, st); break;
        case 50: stq_dense_wmma_launch_impl<StaticDecodePolicy<50>>(a, force_mat, gx, st); break;
        case 52: stq_dense_wmma_launch_impl<StaticDecodePolicy<52>>(a, force_mat, gx, st); break;
        case 54: stq_dense_wmma_launch_impl<StaticDecodePolicy<54>>(a, force_mat, gx, st); break;
        case 56: stq_dense_wmma_launch_impl<StaticDecodePolicy<56>>(a, force_mat, gx, st); break;
        case 58: stq_dense_wmma_launch_impl<StaticDecodePolicy<58>>(a, force_mat, gx, st); break;
        case 60: stq_dense_wmma_launch_impl<StaticDecodePolicy<60>>(a, force_mat, gx, st); break;
        case 62: stq_dense_wmma_launch_impl<StaticDecodePolicy<62>>(a, force_mat, gx, st); break;
        case 64: stq_dense_wmma_launch_impl<StaticDecodePolicy<64>>(a, force_mat, gx, st); break;
        default:
            if (a.n <= 42) stq_dense_wmma_launch_impl<DynDecodePolicy<1>>(a, force_mat, gx, st);
            else stq_dense_wmma_launch_impl<DynDecodePolicy<2>>(a, force_mat, gx, st);
            break;
    }
}

inline void launch_dense_wmma(const DenseRowsArgs& a, cudaStream_t st) {
    if (a.n_mat == 2 && a.n != a.n1) {
        // Mixed-rate dual (gate/up): launch each matrix with its own rate.
        for (int mi = 0; mi < 2; ++mi) {
            DenseRowsArgs b = a;
            b.n = mi == 0 ? a.n : a.n1;
            b.n1 = b.n;
            b.mult = mi == 0 ? a.mult : a.mult1;
            b.mask0 = mi == 0 ? a.mask0 : a.mask0_1;
            b.mask1 = mi == 0 ? a.mask1 : a.mask1_1;
            b.n_mat = 1;
            stq_dense_wmma_dispatch(b, mi, (unsigned) (a.rows / 64), st);
        }
        return;
    }
    stq_dense_wmma_dispatch(a, -1, (unsigned) (a.n_mat * (a.rows / 64)), st);
}
#endif

template<class Kernel>
void launch_t8_grid(Kernel kernel, dim3 grd, dim3 blk, cudaStream_t st, const DenseRowsArgs& a) {
    // Sub-wave grids (< 1 full wave = sm_count * 6 blk/SM, e.g. ffn_down/attn_o = 208, attn_qgkv = 272 on 70 SMs)
    // suffer severe CTA load imbalance under PDL when scheduled onto SMs still draining the preceding kernel
    // (+50 us/layer on ffn_down). Plain launches distribute sub-wave CTAs evenly across all SMs while preserving
    // post-K-loop pdl_launch_dependents() for the following stage.
    const unsigned wave = (unsigned) current_device_sm_count() * 6u;
    if (grd.x < wave) {
        (void) bk::pdl_consume_plain();
        kernel<<<grd, blk, 0, st>>>(a);
    } else {
        bk::launch_pdl(kernel, grd, blk, 0, st, a);
    }
}

void launch_rows(const DenseRowsArgs& a, cudaStream_t st) {
#if !(defined(BASALT_HIP) || defined(__HIP_PLATFORM_AMD__))
    if (a.T >= 9) {
        launch_dense_ws(a, st);
        check_cuda("stq_dense_ws");
        return;
    }
#endif
    const dim3 grd((unsigned) (a.n_mat * (a.rows / 32)));
    const dim3 blk(32 * kDecodeWarps);
#if defined(BASALT_HIP) || defined(__HIP_PLATFORM_AMD__)
    static const bool simt_old = std::getenv("BASALT_STQ_T8_OLD") != nullptr;
    const bool same_rate = a.n_mat == 1 || (a.n == a.n1 && a.mult == a.mult1 && a.mask0 == a.mask0_1 && a.mask1 == a.mask1_1);
    if (!simt_old && a.T >= 9 && (a.rows % 64) == 0 && (a.K % 128) == 0) {
        launch_dense_wmma(a, st);
        check_cuda("stq_dense_wmma");
        return;
    }
    if (!simt_old) {
        const dim3 grd_hip(grd.x, (unsigned) ((a.T + 7) / 8));
        auto launch_policy = [&](auto policy_tag) {
            using P = decltype(policy_tag);
            if (a.T == 1) {
                const dim3 g1(grd.x, 1);
                launch_t8_grid(stq_dense_simt_kernel<P, 1>, g1, blk, st, a);
            } else {
                launch_t8_grid(stq_dense_simt_kernel<P, 8>, grd_hip, blk, st, a);
            }
        };
        if (a.n_mat == 2 && a.n != a.n1) {
            if (a.n <= 42 && a.n1 <= 42) launch_policy(DynDecodePolicy<1>{});
            else launch_policy(DynDecodePolicy<2>{});
        } else {
            switch (a.n) {
                case 40: launch_policy(StaticDecodePolicy<40>{}); break;
                case 46: launch_policy(StaticDecodePolicy<46>{}); break;
                case 48: launch_policy(StaticDecodePolicy<48>{}); break;
                case 50: launch_policy(StaticDecodePolicy<50>{}); break;
                case 52: launch_policy(StaticDecodePolicy<52>{}); break;
                case 54: launch_policy(StaticDecodePolicy<54>{}); break;
                case 56: launch_policy(StaticDecodePolicy<56>{}); break;
                case 58: launch_policy(StaticDecodePolicy<58>{}); break;
                case 60: launch_policy(StaticDecodePolicy<60>{}); break;
                case 62: launch_policy(StaticDecodePolicy<62>{}); break;
                case 64: launch_policy(StaticDecodePolicy<64>{}); break;
                default:
                    if (a.n <= 42) launch_policy(DynDecodePolicy<1>{});
                    else launch_policy(DynDecodePolicy<2>{});
                    break;
            }
        }
        check_cuda("stq_dense_simt");
        return;
    }
#endif
    if (a.n_mat == 2 && a.n != a.n1) {
        // Mixed-rate dual: stq_dense_swiglu / stq_dense_mlp keep both rates within one Dyn bucket.
        if (a.n <= 42 && a.n1 <= 42) launch_t8_grid(stq_dense_t8_kernel<DynDecodePolicy<1>>, grd, blk, st, a);
        else launch_t8_grid(stq_dense_t8_kernel<DynDecodePolicy<2>>, grd, blk, st, a);
    } else {
        // Static rates: the hot 40..64 (the -v2 packs' 46..62 among them); every other rate runs dynamic.
        switch (a.n) {
            case 40: launch_t8_grid(stq_dense_t8_kernel<StaticDecodePolicy<40>>, grd, blk, st, a); break;
            case 46: launch_t8_grid(stq_dense_t8_kernel<StaticDecodePolicy<46>>, grd, blk, st, a); break;
            case 48: launch_t8_grid(stq_dense_t8_kernel<StaticDecodePolicy<48>>, grd, blk, st, a); break;
            case 50: launch_t8_grid(stq_dense_t8_kernel<StaticDecodePolicy<50>>, grd, blk, st, a); break;
            case 52: launch_t8_grid(stq_dense_t8_kernel<StaticDecodePolicy<52>>, grd, blk, st, a); break;
            case 54: launch_t8_grid(stq_dense_t8_kernel<StaticDecodePolicy<54>>, grd, blk, st, a); break;
            case 56: launch_t8_grid(stq_dense_t8_kernel<StaticDecodePolicy<56>>, grd, blk, st, a); break;
            case 58: launch_t8_grid(stq_dense_t8_kernel<StaticDecodePolicy<58>>, grd, blk, st, a); break;
            case 60: launch_t8_grid(stq_dense_t8_kernel<StaticDecodePolicy<60>>, grd, blk, st, a); break;
            case 62: launch_t8_grid(stq_dense_t8_kernel<StaticDecodePolicy<62>>, grd, blk, st, a); break;
            case 64: launch_t8_grid(stq_dense_t8_kernel<StaticDecodePolicy<64>>, grd, blk, st, a); break;
            default:
                if (a.n <= 42) launch_t8_grid(stq_dense_t8_kernel<DynDecodePolicy<1>>, grd, blk, st, a);
                else launch_t8_grid(stq_dense_t8_kernel<DynDecodePolicy<2>>, grd, blk, st, a);
                break;
        }
    }
    check_cuda("stq_dense_rows");
}

void validate_mat(const StqDenseMat& m, int T, const StqDecodeScratch& sc) {
    if (!m.trellis || !m.suh || !m.svh) throw std::invalid_argument("stq_dense: null matrix pointer");
    if (m.rows <= 0 || m.K <= 0 || m.rows % kHad != 0 || m.K % kHad != 0)
        throw std::invalid_argument("stq_dense: shape not divisible by 128");
    if (m.rate_n < 24 || m.rate_n > 64 || (m.rate_n & 1))
        throw std::invalid_argument("stq_dense: invalid PAIR1 rate_n");
    if (T < 1 || T > 64 || T > sc.max_rows) throw std::invalid_argument("stq_dense: T outside 1..max_rows");
    if (m.K > sc.max_k || m.rows > sc.max_out) throw std::invalid_argument("stq_dense: scratch too small");
}

DenseRowsArgs make_rows_args(const StqDenseMat& m0, const StqDenseMat* m1, int T, const StqDecodeScratch&,
                             float* out_u, const __half* hi, const float* inv) {
    const PairRow pr = pair_row(m0.rate_n);
    const PairRow pr1 = pair_row(m1 ? m1->rate_n : m0.rate_n);
    DenseRowsArgs a{};
    a.w0 = reinterpret_cast<const uint32_t*>(m0.trellis);
    a.w1 = m1 ? reinterpret_cast<const uint32_t*>(m1->trellis) : nullptr;
    a.hi = hi;
    a.inv = inv;
    a.out = out_u;
    a.K = (int) m0.K;
    a.rows = (int) m0.rows;
    a.T = T;
    a.n = m0.rate_n;
    a.n_mat = m1 ? 2 : 1;
    a.mult = pr.mult;
    a.mask0 = pr.mask0;
    a.mask1 = pair_mask1_rot3(pr);
    a.n1 = m1 ? m1->rate_n : m0.rate_n;
    a.mult1 = pr1.mult;
    a.mask0_1 = pr1.mask0;
    a.mask1_1 = pair_mask1_rot3(pr1);
    return a;
}

}  // namespace

size_t stq_decode_scratch_bytes(int rows, int64_t max_k, int64_t max_out) {
    Carve c;
    StqDecodeScratch s;
    carve_decode(c, s, rows, max_k, max_out);
    return c.at;
}

void stq_decode_scratch_init(StqDecodeScratch& s, void* base, int rows, int64_t max_k, int64_t max_out) {
    Carve c{reinterpret_cast<uintptr_t>(base), 0};
    carve_decode(c, s, rows, max_k, max_out);
}

size_t stq_prompt_scratch_bytes(int rows, int64_t max_e, int64_t max_f) {
    Carve c;
    StqPromptScratch s;
    carve_prompt(c, s, rows, max_e, max_f);
    return c.at;
}

void stq_prompt_scratch_init(StqPromptScratch& s, void* base, int rows, int64_t max_e, int64_t max_f) {
    Carve c{reinterpret_cast<uintptr_t>(base), 0};
    carve_prompt(c, s, rows, max_e, max_f);
}

void stq_dense_prepare_device() {
    // Decode kernels use <= 17 KiB static SMEM; cache current device SM count and configure MXFP8 prompt SMEM before capture.
    (void) current_device_sm_count();
    stq_prompt_mxfp8_prepare_device();
}

void stq_dense_gemm(const StqDenseMat& m, const void* x, bool x_bf16, float* y, int64_t ld_y, int T,
                    const StqDecodeScratch& sc, void* stream) {
    if (T <= 0) return;
    validate_mat(m, T, sc);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    __half* hi = reinterpret_cast<__half*>(sc.act_hi);
    bk::launch_pdl(stq_dense_in_kernel, dim3((unsigned) ((m.K / kHad) * T + 7) / 8), dim3(256), 0, st, x, x_bf16,
                   m.suh, m.suh, hi, sc.act_inv, (int) m.K, T, 1);
    check_cuda("stq_dense_in");
    launch_rows(make_rows_args(m, nullptr, T, sc, sc.inner_u, hi, sc.act_inv), st);
    bk::launch_pdl(stq_dense_out_kernel, dim3((unsigned) (((m.rows / kHad) * T + 7) / 8)), dim3(256), 0, st, sc.inner_u,
                   m.svh, y, (int) m.rows, ld_y, T);
    check_cuda("stq_dense_out");
}

void stq_dense_swiglu(const StqDenseMat& gate, const StqDenseMat& up, const void* x, bool x_bf16, uint16_t* act_h,
                      float* y_f32, int T, const StqDecodeScratch& sc, void* stream) {
    if (T <= 0) return;
    validate_mat(gate, T, sc);
    validate_mat(up, T, sc);
    if (gate.rows != up.rows || gate.K != up.K || 2 * gate.K > sc.max_k)
        throw std::invalid_argument("stq_dense_swiglu: gate/up shape or scratch mismatch");
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    __half* hi = reinterpret_cast<__half*>(sc.act_hi);
    bk::launch_pdl(stq_dense_in_kernel, dim3((unsigned) (2 * (gate.K / kHad) * T + 7) / 8), dim3(256), 0, st, x,
                   x_bf16, gate.suh, up.suh, hi, sc.act_inv, (int) gate.K, T, 2);
    check_cuda("stq_dense_in_gu");
    float* ug = sc.inner_u;
    float* uu = sc.inner_u + (size_t) T * (size_t) gate.rows;
    // Dual gate+up when the rates match or sit in one Dyn bucket (launch_rows dispatches a mixed-rate dual);
    // across buckets, one launch per matrix.
    if (gate.rate_n == up.rate_n || ((gate.rate_n <= 42) == (up.rate_n <= 42))) {
        launch_rows(make_rows_args(gate, &up, T, sc, sc.inner_u, hi, sc.act_inv), st);
    } else {
        launch_rows(make_rows_args(gate, nullptr, T, sc, ug, hi, sc.act_inv), st);
        launch_rows(make_rows_args(up, nullptr, T, sc, uu, hi + (size_t) T * (size_t) gate.K,
                                   sc.act_inv + (size_t) T * (size_t) (gate.K / kHad)),
                    st);
    }
    bk::launch_pdl(stq_dense_swiglu_kernel, dim3((unsigned) (((gate.rows / kHad) * T + 7) / 8)), dim3(256), 0, st, ug,
                   uu, gate.svh, up.svh, act_h, y_f32, nullptr, nullptr, nullptr, (int) gate.rows, T);
    check_cuda("stq_dense_swiglu");
}

void stq_dense_mlp(const StqDenseMat& gate, const StqDenseMat& up, const StqDenseMat& down, const void* x, bool x_bf16,
                   float* y, int64_t ld_y, int T, const StqDecodeScratch& sc, void* stream) {
    if (T <= 0) return;
    validate_mat(gate, T, sc);
    validate_mat(up, T, sc);
    validate_mat(down, T, sc);
    if (gate.rows != up.rows || gate.K != up.K || down.K != gate.rows || 2 * gate.K > sc.max_k)
        throw std::invalid_argument("stq_dense_mlp: gate/up/down shape or scratch mismatch");
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    __half* hi = reinterpret_cast<__half*>(sc.act_hi);
    bk::launch_pdl(stq_dense_in_kernel, dim3((unsigned) (2 * (gate.K / kHad) * T + 7) / 8), dim3(256), 0, st, x,
                   x_bf16, gate.suh, up.suh, hi, sc.act_inv, (int) gate.K, T, 2);
    check_cuda("stq_dense_in_mlp");
    float* ug = sc.inner_u;
    float* uu = sc.inner_u + (size_t) T * (size_t) gate.rows;
    // Dual gate+up when the rates match or sit in one Dyn bucket (launch_rows dispatches a mixed-rate dual);
    // across buckets, one launch per matrix.
    if (gate.rate_n == up.rate_n || ((gate.rate_n <= 42) == (up.rate_n <= 42))) {
        launch_rows(make_rows_args(gate, &up, T, sc, sc.inner_u, hi, sc.act_inv), st);
    } else {
        launch_rows(make_rows_args(gate, nullptr, T, sc, ug, hi, sc.act_inv), st);
        launch_rows(make_rows_args(up, nullptr, T, sc, uu, hi + (size_t) T * (size_t) gate.K,
                                   sc.act_inv + (size_t) T * (size_t) (gate.K / kHad)),
                    st);
    }
    bk::launch_pdl(stq_dense_swiglu_kernel, dim3((unsigned) (((gate.rows / kHad) * T + 7) / 8)), dim3(256), 0, st, ug,
                   uu, gate.svh, up.svh, nullptr, nullptr, down.suh, hi, sc.act_inv, (int) gate.rows, T);
    check_cuda("stq_dense_swiglu_down_in");
    launch_rows(make_rows_args(down, nullptr, T, sc, sc.inner_u, hi, sc.act_inv), st);
    bk::launch_pdl(stq_dense_out_kernel, dim3((unsigned) (((down.rows / kHad) * T + 7) / 8)), dim3(256), 0, st,
                   sc.inner_u, down.svh, y, (int) down.rows, ld_y, T);
    check_cuda("stq_dense_down_out");
}

void stq_dense_gemm_prepped(const StqDenseMat& m, float* y, int64_t ld_y, int T, const StqDecodeScratch& sc,
                            void* stream) {
    if (T <= 0) return;
    validate_mat(m, T, sc);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    __half* hi = reinterpret_cast<__half*>(sc.act_hi);
    launch_rows(make_rows_args(m, nullptr, T, sc, sc.inner_u, hi, sc.act_inv), st);
    bk::launch_pdl(stq_dense_out_kernel, dim3((unsigned) (((m.rows / kHad) * T + 7) / 8)), dim3(256), 0, st, sc.inner_u,
                   m.svh, y, (int) m.rows, ld_y, T);
    check_cuda("stq_dense_out_prepped");
}

}  // namespace basalt::models::museglimmer
