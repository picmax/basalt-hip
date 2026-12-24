// src/models/museglimmer/kernels/stq_prompt.cu - dense STQ-Trellis (PAIR1) prompt path for Muse Glimmer (M = 1..kChunk):
//   - Default prompt mode Mxfp8All: block-scaled MXFP8 (mxf8f6f4) for both Attention and MLP;
//     Hybrid (FP16 Attention + MXFP8 MLP) and Fp16 (FP16->FP32 reference) are retained for parity tests.
//   - Fused FP32 RMS norm + gate/up Hadamard-128 + FP16 block scaling (Fp16 path).
//   - Row-invariant across M, chunk splits, and multi-GPU splits with zero persistent weight dequantization buffer.
#include "basalt/models/museglimmer/stq_dense.hpp"
#include "stq_prompt_internal.cuh"

#include "basalt/kernels/pdl.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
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

#if defined(BASALT_HIP) || defined(__HIP_PLATFORM_AMD__)
std::atomic<int> g_prompt_mode{static_cast<int>(StqPromptMode::Fp16)};
#else
std::atomic<int> g_prompt_mode{static_cast<int>(StqPromptMode::Mxfp8All)};
#endif

// ---- FP32 RMS norm (same 1024-thread reduction order as glue.cu's ffn_end) -------------------------------------------

constexpr int kNormThreads = 1024;
constexpr int kNormHeld = 8;

__device__ __forceinline__ float block_sum_1024(float v) {
    __shared__ float part[kNormThreads / 32];
    __shared__ float total;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.f;
        for (int i = 0; i < kNormThreads / 32; ++i) s += part[i];
        total = s;
    }
    __syncthreads();
    const float r = total;
    __syncthreads();
    return r;
}

__global__ void __launch_bounds__(kNormThreads) stq_rms_norm_f32_kernel(const float* x, const float* w, float eps,
                                                                        int width, float* out) {
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    const int tid = (int) threadIdx.x, n = (width - tid + kNormThreads - 1) / kNormThreads;
    const float* xr = x + (size_t) blockIdx.x * (size_t) width;
    float* yr = out + (size_t) blockIdx.x * (size_t) width;
    float xv[kNormHeld], wv[kNormHeld];
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < kNormHeld; ++j) {
        wv[j] = j < n ? w[tid + j * kNormThreads] : 0.f;
        xv[j] = j < n ? xr[tid + j * kNormThreads] : 0.f;
        if (j < n) ss += xv[j] * xv[j];
    }
    const float inv = 1.0f / sqrtf(block_sum_1024(ss) / (float) width + eps);
#pragma unroll
    for (int j = 0; j < kNormHeld; ++j)
        if (j < n) yr[tid + j * kNormThreads] = xv[j] * inv * wv[j];
}

// ---- Stage 1: prompt input Hadamard-128 + per-128-block FP16 scaling (coalesced K-block-major inv) -------------------

__global__ void __launch_bounds__(kHad) stq_prompt_in_kernel(const void* x, bool x_bf16, const uint16_t* suh0,
                                                             const uint16_t* suh1, __half* hi, float* inv, int K,
                                                             int M) {
    __shared__ float sm[kHad];
    __shared__ float smax[4];
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    const int nb = K / kHad;
    const int m = (int) blockIdx.x / nb, b = (int) blockIdx.x % nb;
    const int t = (int) blockIdx.y, i128 = (int) threadIdx.x;
    const int i = b * kHad + i128;
    const uint16_t* suh = m == 0 ? suh0 : suh1;
    const float xv = load_act(x, x_bf16, (size_t) t * (size_t) K + (size_t) i);
    const float sv = __half2float(__ushort_as_half(suh[i]));
    const float v = fwht128(xv * sv, sm, i128);
    split128_hi_t(v, smax, hi, inv, m, t, M, K, b, (unsigned) i128);
}

// Fused FP32 RMS norm + gate/up input Hadamard-128 + FP16 block scaling (Fp16 mode Stage-3 fusion).
__global__ void __launch_bounds__(kNormThreads) stq_prompt_norm_fp16_in_kernel(
    const float* x, const float* norm_w, float eps, const uint16_t* suh0, const uint16_t* suh1,
    __half* hi, float* inv, int K, int M) {
    __shared__ float sm[8][kHad];
    __shared__ float smax[8][4];
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    const int t = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int grp = tid >> 7, i128 = tid & 127;
    const int nb = K / kHad;
    const int n_iter = (nb + 7) >> 3;
    const float* xr = x + (size_t) t * (size_t) K;
    float xv[kNormHeld];
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < kNormHeld; ++j) {
        const int blk = j * 8 + grp;
        if (blk < nb) {
            const float v = xr[(size_t) blk * kHad + (size_t) i128];
            xv[j] = v;
            ss += v * v;
        } else {
            xv[j] = 0.f;
        }
    }
    const float inv_rms = 1.0f / sqrtf(block_sum_1024(ss) / (float) K + eps);
    const int n_mat = suh1 ? 2 : 1;
    for (int j = 0; j < n_iter; ++j) {
        const int blk = j * 8 + grp;
        const bool live = blk < nb;
        const int idx = live ? (blk * kHad + i128) : 0;
        const float xn = live ? (xv[j] * inv_rms * norm_w[idx]) : 0.f;
        for (int m = 0; m < n_mat; ++m) {
            const uint16_t* suh = m == 0 ? suh0 : suh1;
            const float sv = live ? __half2float(__ushort_as_half(suh[idx])) : 0.f;
            const float vh = fwht128(xn * sv, sm[grp], i128);
            const int w = i128 >> 5, lane = i128 & 31;
            float mx = fabsf(vh);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            if (lane == 0) smax[grp][w] = mx;
            __syncthreads();
            if (live) {
                const float amax = fmaxf(fmaxf(smax[grp][0], smax[grp][1]), fmaxf(smax[grp][2], smax[grp][3]));
                const bool nz = amax >= 0x1p-100f;
                const int ex = nz ? (int) ((__float_as_uint(amax) >> 23) & 0xff) - 126 : 0;
                const float s = nz ? __uint_as_float((uint32_t) (127 + 6 - ex) << 23) : 0.f;
                const size_t row = (size_t) m * (size_t) M + (size_t) t;
                hi[row * (size_t) K + (size_t) blk * kHad + frag_pos(i128)] = __float2half_rn(vh * s);
                if (i128 == 0) {
                    inv[((size_t) m * (size_t) nb + (size_t) blk) * (size_t) M + (size_t) t] =
                        nz ? __uint_as_float((uint32_t) (127 + ex - 6) << 23) : 0.f;
                }
            }
            __syncthreads();
        }
    }
}

// ---- Stage 2: fused on-the-fly PAIR1 decode + row-invariant FP16 tensor-core GEMM (64 rows x 128 tokens/CTA) ---------
// ACC_F16 = false: FP16->FP32 exact block accum; ACC_F16 = true: 2x GeForce sm_120 rate FP16->FP16 per-128-K-block
// partial accum folded into FP32 outer accum (overflow-proof because split128_hi_t scales amax <= 64).

struct PromptGemmArgs {
    const uint32_t* w0;
    const uint32_t* w1;
    const __half* hi;
    const float* inv;
    float* out;
    int64_t ld_y;
    int K, M, row0, strip_rows, n, n_mat;
    uint32_t mult, mask0, mask1;
};

constexpr int kPromptWarps = 8;

template<int N>
struct StaticPromptPolicy {
    using LW = StaticPairWin<N>;
    static __device__ __forceinline__ LW make(int lane, int) { return LW(lane); }
    static __device__ __forceinline__ int rate_n(const PromptGemmArgs&) { return N; }
    static __device__ __forceinline__ void frag(const LW& lw, const uint32_t (&w)[LW::NW], const PromptGemmArgs&,
                                                uint32_t (&af)[4]) {
        lw.frag(w, af);
    }
};

template<int KIND>
struct DynPromptPolicy {
    using LW = DynPairWin<KIND>;
    static __device__ __forceinline__ LW make(int lane, int n) { return LW(lane, n); }
    static __device__ __forceinline__ int rate_n(const PromptGemmArgs& a) { return a.n; }
    static __device__ __forceinline__ void frag(const LW& lw, const uint32_t (&w)[LW::NW], const PromptGemmArgs& a,
                                                uint32_t (&af)[4]) {
        lw.frag(w, a.mult, a.mask0, a.mask1, af);
    }
};

template<class Policy, bool ACC_F16>
__device__ __forceinline__ void prompt_gemm_stage(const PromptGemmArgs& a, unsigned bx, unsigned by, unsigned tx,
                                                  uint2 (*bsmem)[4][128][4], uint32_t (*wsmem)[2][256]) {
    using LW = typename Policy::LW;
    const int n = Policy::rate_n(a);
    const int W = n >> 1;
    const int tid = (int) tx, warp = tid >> 5, lane = tid & 31;
    const int warp_n = warp >> 2;   // 0..1 (band-pair within the 64-row CTA tile)
    const int warp_m = warp & 3;    // 0..3 (32-token quarter within the 128-token CTA tile)
    const int gid = lane >> 2, tig = lane & 3;
    const LW lw = Policy::make(lane, n);

    const int n_tiles = a.strip_rows / 64;
    const int m = (int) bx / n_tiles;
    const int block_n = (int) bx % n_tiles;
    const int block_m = (int) by;
    const int kt_n = a.K / 16, nb = a.K / kHad;
    const int pb_base = (a.row0 >> 5) + 2 * block_n;
    const uint32_t* wbase = (m == 0 ? a.w0 : a.w1);
    const int w_grp = tid < n ? 0 : 1;
    const int w_idx = tid < n ? tid : (tid - n);
    const bool w_active = tid < 2 * n;
    const uint32_t* pt_my = wbase + (size_t) (pb_base + w_grp) * (size_t) kt_n * (size_t) n;

    auto issue_w = [&](int stage, int hidx) {
        if (w_active) {
            const uint4* src_w = reinterpret_cast<const uint4*>(pt_my + (size_t) (4 * hidx) * (size_t) n);
            cp_async_cg_16(reinterpret_cast<uint4*>(wsmem[stage][w_grp]) + w_idx, src_w + w_idx);
        }
    };

    // Preload stage-0 static weights via cp.async.cg before pdl_wait(); signal dependents only after the K-loop.
    if (nb > 0) issue_w(0, 0);
    bk::pdl_wait();

    const __half* hi_m = a.hi + (size_t) m * (size_t) a.M * (size_t) a.K;
    const int load_tok_local = tid >> 1;
    const int load_half = tid & 1;
    const int load_tok_global = min(128 * block_m + load_tok_local, a.M - 1);
    const __half* load_hi_row = hi_m + (size_t) load_tok_global * (size_t) a.K;

    auto issue_b = [&](int stage, int hidx) {
        const uint4* src_b = reinterpret_cast<const uint4*>(load_hi_row + (size_t) (64 * hidx)) + load_half;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint4* dst_b = reinterpret_cast<uint4*>(bsmem[stage][i][load_tok_local]) + load_half;
            cp_async_cg_16(dst_b, src_b + 2 * i);
        }
    };

    float rh0[4][4] = {};
    float rh1[4][4] = {};
    const int tok_base = 128 * block_m + 32 * warp_m;

    if (nb > 0) {
        issue_b(0, 0);
        cp_async_commit();
        int stage = 0;
#pragma unroll 1
        for (int b = 0; b < nb; ++b) {
            if constexpr (ACC_F16) {
                uint32_t dh0[4][2] = {};
                uint32_t dh1[4][2] = {};
#pragma unroll 1
                for (int half = 0; half < 2; ++half) {
                    const bool has_next = (half == 0) || (b + 1 < nb);
                    if (has_next) {
                        issue_b(stage ^ 1, 2 * b + half + 1);
                        issue_w(stage ^ 1, 2 * b + half + 1);
                        cp_async_commit();
                    }
                    if (has_next) cp_async_wait<1>();
                    else cp_async_wait<0>();
                    __syncthreads();
                    const uint32_t* wcur = wsmem[stage][warp_n];
#pragma unroll 1
                    for (int i = 0; i < 4; ++i) {
                        uint2 bv[4];
#pragma unroll
                        for (int g = 0; g < 4; ++g) bv[g] = bsmem[stage][i][32 * warp_m + 8 * g + gid][tig];
                        const uint32_t* t0 = wcur + i * n;
                        const uint32_t* t1 = t0 + W;
                        uint32_t w0[LW::NW], af[4];
#pragma unroll
                        for (int j = 0; j < LW::NW; ++j) w0[j] = t0[lw.idx[j]];
                        Policy::frag(lw, w0, a, af);
#pragma unroll
                        for (int g = 0; g < 4; ++g) mma16816_f16(dh0[g], af, bv[g].x, bv[g].y);
#pragma unroll
                        for (int j = 0; j < LW::NW; ++j) w0[j] = t1[lw.idx[j]];
                        Policy::frag(lw, w0, a, af);
#pragma unroll
                        for (int g = 0; g < 4; ++g) mma16816_f16(dh1[g], af, bv[g].x, bv[g].y);
                    }
                    __syncthreads();
                    stage ^= 1;
                }
                const float* inv_b = a.inv + ((size_t) m * (size_t) nb + (size_t) b) * (size_t) a.M;
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const int c0 = min(tok_base + 8 * g + 2 * tig, a.M - 1);
                    const int c1 = min(tok_base + 8 * g + 2 * tig + 1, a.M - 1);
                    const float s0 = __ldg(inv_b + c0);
                    const float s1 = __ldg(inv_b + c1);
                    const float2 p0a = __half22float2(*reinterpret_cast<const __half2*>(&dh0[g][0]));
                    const float2 p0b = __half22float2(*reinterpret_cast<const __half2*>(&dh0[g][1]));
                    const float2 p1a = __half22float2(*reinterpret_cast<const __half2*>(&dh1[g][0]));
                    const float2 p1b = __half22float2(*reinterpret_cast<const __half2*>(&dh1[g][1]));
                    rh0[g][0] = fmaf(p0a.x, s0, rh0[g][0]);
                    rh0[g][1] = fmaf(p0a.y, s1, rh0[g][1]);
                    rh0[g][2] = fmaf(p0b.x, s0, rh0[g][2]);
                    rh0[g][3] = fmaf(p0b.y, s1, rh0[g][3]);
                    rh1[g][0] = fmaf(p1a.x, s0, rh1[g][0]);
                    rh1[g][1] = fmaf(p1a.y, s1, rh1[g][1]);
                    rh1[g][2] = fmaf(p1b.x, s0, rh1[g][2]);
                    rh1[g][3] = fmaf(p1b.y, s1, rh1[g][3]);
                }
            } else {
                float dh0[4][4] = {};
                float dh1[4][4] = {};
#pragma unroll 1
                for (int half = 0; half < 2; ++half) {
                    const bool has_next = (half == 0) || (b + 1 < nb);
                    if (has_next) {
                        issue_b(stage ^ 1, 2 * b + half + 1);
                        issue_w(stage ^ 1, 2 * b + half + 1);
                        cp_async_commit();
                    }
                    if (has_next) cp_async_wait<1>();
                    else cp_async_wait<0>();
                    __syncthreads();
                    const uint32_t* wcur = wsmem[stage][warp_n];
#pragma unroll 1
                    for (int i = 0; i < 4; ++i) {
                        uint2 bv[4];
#pragma unroll
                        for (int g = 0; g < 4; ++g) bv[g] = bsmem[stage][i][32 * warp_m + 8 * g + gid][tig];
                        const uint32_t* t0 = wcur + i * n;
                        const uint32_t* t1 = t0 + W;
                        uint32_t w0[LW::NW], af[4];
#pragma unroll
                        for (int j = 0; j < LW::NW; ++j) w0[j] = t0[lw.idx[j]];
                        Policy::frag(lw, w0, a, af);
#pragma unroll
                        for (int g = 0; g < 4; ++g) mma16816(dh0[g], af, bv[g].x, bv[g].y);
#pragma unroll
                        for (int j = 0; j < LW::NW; ++j) w0[j] = t1[lw.idx[j]];
                        Policy::frag(lw, w0, a, af);
#pragma unroll
                        for (int g = 0; g < 4; ++g) mma16816(dh1[g], af, bv[g].x, bv[g].y);
                    }
                    __syncthreads();
                    stage ^= 1;
                }
                const float* inv_b = a.inv + ((size_t) m * (size_t) nb + (size_t) b) * (size_t) a.M;
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const int c0 = min(tok_base + 8 * g + 2 * tig, a.M - 1);
                    const int c1 = min(tok_base + 8 * g + 2 * tig + 1, a.M - 1);
                    const float s0 = __ldg(inv_b + c0);
                    const float s1 = __ldg(inv_b + c1);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float sc = (j & 1) ? s1 : s0;
                        rh0[g][j] = fmaf(dh0[g][j], sc, rh0[g][j]);
                        rh1[g][j] = fmaf(dh1[g][j], sc, rh1[g][j]);
                    }
                }
            }
        }
    }

    bk::pdl_launch_dependents();
    float* om = a.out + (size_t) m * (size_t) a.M * (size_t) a.ld_y;
    const int r0_0 = 64 * block_n + 32 * warp_n + gid;
    const int r1_0 = r0_0 + 8;
    const int r0_1 = r0_0 + 16;
    const int r1_1 = r0_1 + 8;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const int c0 = tok_base + 8 * g + 2 * tig;
        const int c1 = c0 + 1;
        if (c0 < a.M) {
            om[(size_t) c0 * (size_t) a.ld_y + r0_0] = rh0[g][0];
            om[(size_t) c0 * (size_t) a.ld_y + r1_0] = rh0[g][2];
            om[(size_t) c0 * (size_t) a.ld_y + r0_1] = rh1[g][0];
            om[(size_t) c0 * (size_t) a.ld_y + r1_1] = rh1[g][2];
        }
        if (c1 < a.M) {
            om[(size_t) c1 * (size_t) a.ld_y + r0_0] = rh0[g][1];
            om[(size_t) c1 * (size_t) a.ld_y + r1_0] = rh0[g][3];
            om[(size_t) c1 * (size_t) a.ld_y + r0_1] = rh1[g][1];
            om[(size_t) c1 * (size_t) a.ld_y + r1_1] = rh1[g][3];
        }
    }
}


#if defined(BASALT_HIP) || defined(__HIP_PLATFORM_AMD__)
using hp_f16x8 = _Float16 __attribute__((ext_vector_type(8)));
using hp_f32x8 = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ int hp_swz8(int row, int chunk) { return (chunk ^ (row & 7)) << 3; }

// Native gfx1201 WMMA (16x16x16 f16 -> f32) CTA tile: BM=128 tokens x BN=64 weight rows x BK=64 (4 k16 steps).
// Weights are decoded from the STQ PAIR1 trellis by the Policy fragment (NVIDIA m16k16 fragment layout) and written
// into an XOR-swizzled row-major shared tile in native WMMA operand layout (lane l: row l&15, 8 consecutive k halves).
// Activations come from hi_in's mma-order blocks (frag_pos permutation) and are un-permuted while staging.
template<class Policy, int BM>
__global__ void __launch_bounds__(BM == 128 ? 512 : 256) stq_prompt_gemm_hip_kernel(PromptGemmArgs a) {
    using LW = typename Policy::LW;
    constexpr int BN = 64, BK = 64;
    constexpr int WQ = BM == 128 ? 1 : 2;
    __shared__ __align__(16) uint16_t sA[BM][BK];
    __shared__ __align__(16) uint16_t sW[BN][BK];

    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int n = Policy::rate_n(a);
    const int W32 = n >> 1;
    const LW lw = Policy::make(lane, n);
    const int n_tiles = a.strip_rows / 64;
    const int m = (int) blockIdx.x / n_tiles;
    const int block_n = (int) blockIdx.x % n_tiles;
    const int m0 = (int) blockIdx.y * BM;
    const uint32_t* wbase = (m == 0 ? a.w0 : a.w1);
    const int kt_n = a.K / 16, nb = a.K / 128;
    const int pb_base = (a.row0 >> 5) + 2 * block_n;
    const int wm = warp >> 2;
    const int wn = warp & 3;
    const int l16 = lane & 15, hi_l = lane >> 4;
    const int g = lane >> 2, t = lane & 3;
    const int rr = tid >> 2, part = tid & 3;   // staging: row rr (0..63), ktile part (0..3)
    const int tok_row = m0 + rr;
    const __half* hi_plane = a.hi + (size_t) m * (size_t) a.M * (size_t) a.K;
    float* om = a.out + (size_t) m * (size_t) a.M * (size_t) a.ld_y;
    const int n_stages = a.K / 64;

    struct StageReg {
        uint4 act[2];         // 0 = first 8 stored halves, 1 = second 8
        uint32_t ww[WQ][4];   // [tile q][word]
    };
    auto fetch_stage = [&](int st, StageReg& r) {
        {
            const int gk = st * 64 + part * 16;
            uint4 A = make_uint4(0u, 0u, 0u, 0u), B = make_uint4(0u, 0u, 0u, 0u);
            if (tok_row < a.M) {
                const uint4* p = reinterpret_cast<const uint4*>(hi_plane + (size_t) tok_row * (size_t) a.K + gk);
                A = p[0];
                B = p[1];
            }
            r.act[0] = A;
            r.act[1] = B;
        }
#pragma unroll
        for (int q = 0; q < WQ; ++q) {
            const int tile = warp * WQ + q;
            const int band_local = tile >> 2;
            const int kt_local = tile & 3;
            const int kt_global = st * 4 + kt_local;
            const int pb = pb_base + (band_local >> 1);
            const int band = band_local & 1;
            const uint32_t* band_ptr = wbase + (((size_t) pb * (size_t) kt_n + (size_t) kt_global) * (size_t) n) +
                                       (size_t) band * (size_t) W32;
#pragma unroll
            for (int j = 0; j < LW::NW; ++j) r.ww[q][j] = band_ptr[lw.idx[j]];
        }
    };

    hp_f32x8 rh[2];
    hp_f32x8 c[2][2];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) { rh[mt] = {}; c[mt][0] = {}; c[mt][1] = {}; }

    StageReg cur;
    fetch_stage(0, cur);
#pragma unroll 1
    for (int st = 0; st < n_stages; ++st) {
        // store this stage's prefetched values into shared
        {
            const uint4 A = cur.act[0], B = cur.act[1];
            *reinterpret_cast<uint4*>(&sA[rr][hp_swz8(rr, 2 * part)]) = make_uint4(A.x, A.z, B.x, B.z);
            *reinterpret_cast<uint4*>(&sA[rr][hp_swz8(rr, 2 * part + 1)]) = make_uint4(A.y, A.w, B.y, B.w);
        }
#pragma unroll
        for (int q = 0; q < WQ; ++q) {
            const int tile = warp * WQ + q;
            const int band_local = tile >> 2;
            const int kt_local = tile & 3;
            uint32_t wv[LW::NW], af[4];
#pragma unroll
            for (int j = 0; j < LW::NW; ++j) wv[j] = cur.ww[q][j];
            Policy::frag(lw, wv, a, af);
            const int r0 = band_local * 16 + g, r1 = r0 + 8;
            *reinterpret_cast<uint32_t*>(&sW[r0][hp_swz8(r0, 2 * kt_local) + 2 * t]) = af[0];
            *reinterpret_cast<uint32_t*>(&sW[r1][hp_swz8(r1, 2 * kt_local) + 2 * t]) = af[1];
            *reinterpret_cast<uint32_t*>(&sW[r0][hp_swz8(r0, 2 * kt_local + 1) + 2 * t]) = af[2];
            *reinterpret_cast<uint32_t*>(&sW[r1][hp_swz8(r1, 2 * kt_local + 1) + 2 * t]) = af[3];
        }
        __syncthreads();
        StageReg nxt;
        if (st + 1 < n_stages) fetch_stage(st + 1, nxt);
        if ((st & 1) == 0) {
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) { c[mt][0] = {}; c[mt][1] = {}; }
        }
        {
            const int rowW = wn * 16 + l16;
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int chunk = ks * 2 + hi_l;
                const hp_f16x8 bvec = *reinterpret_cast<const hp_f16x8*>(&sW[rowW][hp_swz8(rowW, chunk)]);
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    const int rowA = wm * 32 + mt * 16 + l16;
                    const hp_f16x8 avec = *reinterpret_cast<const hp_f16x8*>(&sA[rowA][hp_swz8(rowA, chunk)]);
                    c[mt][ks & 1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(avec, bvec, c[mt][ks & 1]);
                }
            }
        }
        __syncthreads();
        if ((st & 1) == 1) {
            const int b128 = st >> 1;
            const float* inv_b = a.inv + ((size_t) m * (size_t) nb + (size_t) b128) * (size_t) a.M;
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int tok = m0 + wm * 32 + mt * 16 + hi_l * 8;
                float iv[8];
#pragma unroll
                for (int q = 0; q < 8; ++q) iv[q] = __ldg(inv_b + min(tok + q, a.M - 1));
#pragma unroll
                for (int q = 0; q < 8; ++q) rh[mt][q] = fmaf(c[mt][0][q] + c[mt][1][q], iv[q], rh[mt][q]);
            }
        }
        if (st + 1 < n_stages) cur = nxt;
    }

    const int row_out = block_n * 64 + wn * 16 + l16;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int tok0 = m0 + wm * 32 + mt * 16 + hi_l * 8;
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const int tok = tok0 + q;
            if (tok < a.M) om[(size_t) tok * (size_t) a.ld_y + (size_t) row_out] = rh[mt][q];
        }
    }
}
#endif

template<class Policy, bool ACC_F16>
__global__ void __launch_bounds__(32 * kPromptWarps, 2) stq_prompt_gemm_kernel(PromptGemmArgs a) {
    alignas(16) __shared__ uint2 bsmem[2][4][128][4];   // 32 KiB
    alignas(16) __shared__ uint32_t wsmem[2][2][256];   // 4 KiB
    prompt_gemm_stage<Policy, ACC_F16>(a, blockIdx.x, blockIdx.y, threadIdx.x, bsmem, wsmem);
}

// ---- Stage 3: in-place output Hadamard-128 * svh, and stripped SwiGLU + fused down input transform -------------------

__global__ void __launch_bounds__(kHad) stq_prompt_out_inplace_kernel(float* y, const uint16_t* svh, int64_t ld_y) {
    __shared__ float sm[kHad];
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    const int t = (int) blockIdx.y, i = (int) blockIdx.x * kHad + (int) threadIdx.x;
    float* p = y + (size_t) t * (size_t) ld_y + (size_t) i;
    *p = fwht128(*p, sm, (int) threadIdx.x) * __half2float(__ushort_as_half(svh[i]));
}

__global__ void __launch_bounds__(kHad) stq_prompt_swiglu_strip_kernel(const float* ug, const float* uu,
                                                                       const uint16_t* svh_g, const uint16_t* svh_u,
                                                                       int row0, int strip_rows, int total_rows, int M,
                                                                       float* y_f32, uint16_t* act_h,
                                                                       const uint16_t* down_suh, __half* down_hi,
                                                                       float* down_inv) {
    __shared__ float sm[kHad];
    __shared__ float smax[4];
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    const int t = (int) blockIdx.y;
    const int r_local = (int) blockIdx.x * kHad + (int) threadIdx.x;
    const int r = row0 + r_local;
    const size_t idx_s = (size_t) t * (size_t) strip_rows + (size_t) r_local;
    const float gv = fwht128(ug[idx_s], sm, (int) threadIdx.x) * __half2float(__ushort_as_half(svh_g[r]));
    const float uv = fwht128(uu[idx_s], sm, (int) threadIdx.x) * __half2float(__ushort_as_half(svh_u[r]));
    const float h = (gv / (1.0f + expf(-gv))) * uv;
    if (y_f32) y_f32[(size_t) t * (size_t) total_rows + (size_t) r] = h;
    if (act_h) act_h[(size_t) t * (size_t) total_rows + (size_t) r] = __bfloat16_as_ushort(__float2bfloat16_rn(h));
    if (down_suh) {
        const float dv = fwht128(h * __half2float(__ushort_as_half(down_suh[r])), sm, (int) threadIdx.x);
        split128_hi_t(dv, smax, down_hi, down_inv, 0, t, M, total_rows, (row0 / kHad) + (int) blockIdx.x, threadIdx.x);
    }
}

void validate_prompt_mat(const StqDenseMat& m, int M, const StqPromptScratch& sc) {
    if (!m.trellis || !m.suh || !m.svh) throw std::invalid_argument("stq_prompt: null matrix pointer");
    if (m.rows <= 0 || m.K <= 0 || m.rows % kHad != 0 || m.K % kHad != 0)
        throw std::invalid_argument("stq_prompt: shape not divisible by 128");
    if (m.rate_n < 24 || m.rate_n > 64 || (m.rate_n & 1))
        throw std::invalid_argument("stq_prompt: invalid PAIR1 rate_n");
    if (M < 1 || M > sc.max_rows) throw std::invalid_argument("stq_prompt: M outside 1..max_rows");
}

template<bool ACC_F16>
void launch_prompt_gemm_t(const PromptGemmArgs& a, cudaStream_t st) {
    const dim3 grd((unsigned) (a.n_mat * (a.strip_rows / 64)), (unsigned) ((a.M + 63) / 64));
    const dim3 blk(32 * kPromptWarps);
#if defined(BASALT_HIP) || defined(__HIP_PLATFORM_AMD__)
    static const bool use_old = std::getenv("BASALT_STQ_OLD") != nullptr;
    if (!use_old) {
        const bool wide = a.M >= 384;
        const unsigned wm = wide ? 128u : 64u;
        const dim3 grd_hip(grd.x, (unsigned) ((a.M + wm - 1) / wm));
        auto run = [&](auto policy_tag) {
            using P = decltype(policy_tag);
            if (wide) bk::launch_pdl(stq_prompt_gemm_hip_kernel<P, 128>, grd_hip, dim3(512), 0, st, a);
            else bk::launch_pdl(stq_prompt_gemm_hip_kernel<P, 64>, grd_hip, dim3(256), 0, st, a);
        };
        switch (a.n) {
            case 40: run(StaticPromptPolicy<40>{}); break;
            case 42: run(StaticPromptPolicy<42>{}); break;
            case 44: run(StaticPromptPolicy<44>{}); break;
            case 46: run(StaticPromptPolicy<46>{}); break;
            case 48: run(StaticPromptPolicy<48>{}); break;
            case 50: run(StaticPromptPolicy<50>{}); break;
            case 52: run(StaticPromptPolicy<52>{}); break;
            case 54: run(StaticPromptPolicy<54>{}); break;
            case 56: run(StaticPromptPolicy<56>{}); break;
            case 58: run(StaticPromptPolicy<58>{}); break;
            case 60: run(StaticPromptPolicy<60>{}); break;
            case 62: run(StaticPromptPolicy<62>{}); break;
            case 64: run(StaticPromptPolicy<64>{}); break;
            default:
                if (a.n <= 42) run(DynPromptPolicy<1>{});
                else run(DynPromptPolicy<2>{});
                break;
        }
        check_cuda("stq_prompt_gemm_hip");
        return;
    }
#endif
    switch (a.n) {
        case 40: bk::launch_pdl(stq_prompt_gemm_kernel<StaticPromptPolicy<40>, ACC_F16>, grd, blk, 0, st, a); break;
        case 48: bk::launch_pdl(stq_prompt_gemm_kernel<StaticPromptPolicy<48>, ACC_F16>, grd, blk, 0, st, a); break;
        case 56: bk::launch_pdl(stq_prompt_gemm_kernel<StaticPromptPolicy<56>, ACC_F16>, grd, blk, 0, st, a); break;
        case 64: bk::launch_pdl(stq_prompt_gemm_kernel<StaticPromptPolicy<64>, ACC_F16>, grd, blk, 0, st, a); break;
        default:
            if (a.n <= 42) bk::launch_pdl(stq_prompt_gemm_kernel<DynPromptPolicy<1>, ACC_F16>, grd, blk, 0, st, a);
            else bk::launch_pdl(stq_prompt_gemm_kernel<DynPromptPolicy<2>, ACC_F16>, grd, blk, 0, st, a);
            break;
    }
    check_cuda("stq_prompt_gemm");
}

PromptGemmArgs make_prompt_args(const StqDenseMat& m0, const StqDenseMat* m1, const __half* hi, const float* inv,
                                float* out, int64_t ld_y, int M, int row0, int strip_rows) {
    const PairRow pr = pair_row(m0.rate_n);
    PromptGemmArgs a{};
    a.w0 = reinterpret_cast<const uint32_t*>(m0.trellis);
    a.w1 = m1 ? reinterpret_cast<const uint32_t*>(m1->trellis) : nullptr;
    a.hi = hi;
    a.inv = inv;
    a.out = out;
    a.ld_y = ld_y;
    a.K = (int) m0.K;
    a.M = M;
    a.row0 = row0;
    a.strip_rows = strip_rows;
    a.n = m0.rate_n;
    a.n_mat = m1 ? 2 : 1;
    a.mult = pr.mult;
    a.mask0 = pr.mask0;
    a.mask1 = pair_mask1_rot3(pr);
    return a;
}

void run_swiglu_strips_fp16(const StqDenseMat& gate, const StqDenseMat& up, const void* x, bool x_bf16,
                            const float* norm_w, float eps, int M, float* y_f32, uint16_t* act_h,
                            const uint16_t* down_suh, __half* down_hi, float* down_inv,
                            const StqPromptScratch& sc, cudaStream_t st) {
    __half* hi_in = reinterpret_cast<__half*>(sc.hi_in);
    if (norm_w) {
        bk::launch_pdl(stq_prompt_norm_fp16_in_kernel, dim3((unsigned) M), dim3(kNormThreads), 0, st,
                       static_cast<const float*>(x), norm_w, eps, gate.suh, up.suh, hi_in, sc.inv_in,
                       (int) gate.K, M);
        check_cuda("stq_prompt_norm_fp16_in");
    } else {
        bk::launch_pdl(stq_prompt_in_kernel, dim3((unsigned) (2 * (gate.K / kHad)), (unsigned) M), dim3(kHad), 0, st,
                       x, x_bf16, gate.suh, up.suh, hi_in, sc.inv_in, (int) gate.K, M);
        check_cuda("stq_prompt_in_gu");
    }
    const int F = (int) gate.rows;
    for (int f0 = 0; f0 < F; f0 += StqPromptScratch::kStripRows) {
        const int strip = std::min(StqPromptScratch::kStripRows, F - f0);
        float* ug = sc.u_gu;
        float* uu = sc.u_gu + (size_t) M * (size_t) strip;
        if (gate.rate_n == up.rate_n) {
            launch_prompt_gemm_t<false>(make_prompt_args(gate, &up, hi_in, sc.inv_in, sc.u_gu, strip, M, f0, strip), st);
        } else {
            launch_prompt_gemm_t<false>(make_prompt_args(gate, nullptr, hi_in, sc.inv_in, ug, strip, M, f0, strip), st);
            launch_prompt_gemm_t<false>(make_prompt_args(up, nullptr, hi_in + (size_t) M * (size_t) gate.K,
                                                         sc.inv_in + (size_t) M * (size_t) (gate.K / kHad), uu, strip, M,
                                                         f0, strip),
                                        st);
        }
        bk::launch_pdl(stq_prompt_swiglu_strip_kernel, dim3((unsigned) (strip / kHad), (unsigned) M), dim3(kHad), 0,
                       st, ug, uu, gate.svh, up.svh, f0, strip, F, M, y_f32, act_h, down_suh, down_hi, down_inv);
        check_cuda("stq_prompt_swiglu_strip");
    }
}

}  // namespace

StqPromptMode stq_prompt_mode() {
    return static_cast<StqPromptMode>(g_prompt_mode.load(std::memory_order_acquire));
}

void stq_set_prompt_mode(StqPromptMode mode) { g_prompt_mode.store((int) mode, std::memory_order_release); }

void stq_rms_norm_f32(const float* x, const float* w, float eps, int rows, int width, float* out, void* stream) {
    if (rows <= 0) return;
    if (width <= 0 || width > kNormHeld * kNormThreads)
        throw std::invalid_argument("stq_rms_norm_f32: width outside 1..8192");
    bk::launch_pdl(stq_rms_norm_f32_kernel, dim3((unsigned) rows), dim3(kNormThreads), 0,
                   static_cast<cudaStream_t>(stream), x, w, eps, width, out);
    check_cuda("stq_rms_norm_f32");
}

void stq_prompt_gemm(const StqDenseMat& m, const void* x, bool x_bf16, float* y, int64_t ld_y, int M,
                     const StqPromptScratch& sc, void* stream) {
    if (M <= 0) return;
    validate_prompt_mat(m, M, sc);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const StqPromptMode mode = stq_prompt_mode();
    if (mode == StqPromptMode::Mxfp8All) {
        stq_prompt_mxfp8_gemm(m, x, x_bf16, y, ld_y, M, sc, st);
        return;
    }
    const bool use_wide = m.K > sc.max_e;
    if (use_wide && m.K > sc.max_f) throw std::invalid_argument("stq_prompt_gemm: K exceeds scratch");
    __half* hi = reinterpret_cast<__half*>(use_wide ? sc.hi_down : sc.hi_in);
    float* inv = use_wide ? sc.inv_down : sc.inv_in;
    bk::launch_pdl(stq_prompt_in_kernel, dim3((unsigned) (m.K / kHad), (unsigned) M), dim3(kHad), 0, st, x, x_bf16,
                   m.suh, m.suh, hi, inv, (int) m.K, M);
    check_cuda("stq_prompt_in");
    const PromptGemmArgs args = make_prompt_args(m, nullptr, hi, inv, y, ld_y, M, 0, (int) m.rows);
    if (mode == StqPromptMode::Hybrid) launch_prompt_gemm_t<true>(args, st);
    else launch_prompt_gemm_t<false>(args, st);
    bk::launch_pdl(stq_prompt_out_inplace_kernel, dim3((unsigned) (m.rows / kHad), (unsigned) M), dim3(kHad), 0, st, y,
                   m.svh, ld_y);
    check_cuda("stq_prompt_out_inplace");
}

void stq_prompt_swiglu(const StqDenseMat& gate, const StqDenseMat& up, const void* x, bool x_bf16, float* y_f32,
                       uint16_t* act_h, int M, const StqPromptScratch& sc, void* stream) {
    if (M <= 0) return;
    validate_prompt_mat(gate, M, sc);
    validate_prompt_mat(up, M, sc);
    if (gate.rows != up.rows || gate.K != up.K || gate.K > sc.max_e)
        throw std::invalid_argument("stq_prompt_swiglu: gate/up shape or scratch mismatch");
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (stq_prompt_mode() != StqPromptMode::Fp16) {
        stq_prompt_mxfp8_swiglu(gate, up, x, x_bf16, y_f32, act_h, M, sc, st);
        return;
    }
    run_swiglu_strips_fp16(gate, up, x, x_bf16, nullptr, 0.f, M, y_f32, act_h, nullptr, nullptr, nullptr, sc, st);
}

void stq_prompt_mlp(const StqDenseMat& gate, const StqDenseMat& up, const StqDenseMat& down, const void* x, bool x_bf16,
                    float* y, int64_t ld_y, int M, const StqPromptScratch& sc, void* stream) {
    if (M <= 0) return;
    validate_prompt_mat(gate, M, sc);
    validate_prompt_mat(up, M, sc);
    validate_prompt_mat(down, M, sc);
    if (gate.rows != up.rows || gate.K != up.K || down.K != gate.rows || gate.K > sc.max_e || down.K > sc.max_f)
        throw std::invalid_argument("stq_prompt_mlp: gate/up/down shape or scratch mismatch");
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (stq_prompt_mode() != StqPromptMode::Fp16) {
        stq_prompt_mxfp8_mlp(gate, up, down, x, x_bf16, nullptr, 0.f, y, ld_y, M, sc, st);
        return;
    }
    __half* hi_down = reinterpret_cast<__half*>(sc.hi_down);
    run_swiglu_strips_fp16(gate, up, x, x_bf16, nullptr, 0.f, M, nullptr, nullptr, down.suh, hi_down, sc.inv_down, sc, st);
    launch_prompt_gemm_t<false>(make_prompt_args(down, nullptr, hi_down, sc.inv_down, y, ld_y, M, 0, (int) down.rows), st);
    bk::launch_pdl(stq_prompt_out_inplace_kernel, dim3((unsigned) (down.rows / kHad), (unsigned) M), dim3(kHad), 0, st,
                   y, down.svh, ld_y);
    check_cuda("stq_prompt_down_out");
}

void stq_prompt_norm_mlp(const StqDenseMat& gate, const StqDenseMat& up, const StqDenseMat& down, const float* x,
                         const float* norm_w, float eps, float* y, int64_t ld_y, int M, const StqPromptScratch& sc,
                         void* stream) {
    if (M <= 0) return;
    validate_prompt_mat(gate, M, sc);
    validate_prompt_mat(up, M, sc);
    validate_prompt_mat(down, M, sc);
    if (gate.rows != up.rows || gate.K != up.K || down.K != gate.rows || gate.K > sc.max_e || down.K > sc.max_f ||
        gate.K > kNormHeld * kNormThreads)
        throw std::invalid_argument("stq_prompt_norm_mlp: shape or scratch mismatch");
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (stq_prompt_mode() != StqPromptMode::Fp16) {
        stq_prompt_mxfp8_mlp(gate, up, down, x, false, norm_w, eps, y, ld_y, M, sc, st);
        return;
    }
    __half* hi_down = reinterpret_cast<__half*>(sc.hi_down);
    run_swiglu_strips_fp16(gate, up, x, false, norm_w, eps, M, nullptr, nullptr, down.suh, hi_down, sc.inv_down, sc, st);
    launch_prompt_gemm_t<false>(make_prompt_args(down, nullptr, hi_down, sc.inv_down, y, ld_y, M, 0, (int) down.rows), st);
    bk::launch_pdl(stq_prompt_out_inplace_kernel, dim3((unsigned) (down.rows / kHad), (unsigned) M), dim3(kHad), 0, st,
                   y, down.svh, ld_y);
    check_cuda("stq_prompt_norm_down_out");
}


// ---- Predecoded MLP helpers: trellis -> row-major fp16 weights + Hadamard-transformed fp16 activations ----------------
namespace {

template <class Policy>
__global__ void __launch_bounds__(256) stq_decode_f16_kernel(PromptGemmArgs a, __half* out) {
    using LW = typename Policy::LW;
    __shared__ __align__(16) uint16_t sh[16][136];
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int kt_n = a.K / 16;
    const int kb_n = a.K / 128;
    const int kb = (int) blockIdx.x % kb_n, rb = (int) blockIdx.x / kb_n;
    const int row0 = rb * 16;
    const int kt = kb * 8 + warp;
    const int n = a.n, W32 = n >> 1;
    const LW lw = Policy::make(lane, n);
    const int pb = row0 / 32, band = (row0 % 32) / 16;
    const uint32_t* bp = a.w0 + (((size_t) pb * (size_t) kt_n + (size_t) kt) * (size_t) n) +
                          (size_t) band * (size_t) W32;
    uint32_t ww[LW::NW];
#pragma unroll
    for (int j = 0; j < LW::NW; ++j) ww[j] = bp[lw.idx[j]];
    uint32_t af[4];
    Policy::frag(lw, ww, a, af);
    const int g = lane >> 2, t = lane & 3;
    const int c0 = warp * 16 + 2 * t;
    *reinterpret_cast<uint32_t*>(&sh[g][c0]) = af[0];
    *reinterpret_cast<uint32_t*>(&sh[g][c0 + 8]) = af[2];
    *reinterpret_cast<uint32_t*>(&sh[g + 8][c0]) = af[1];
    *reinterpret_cast<uint32_t*>(&sh[g + 8][c0 + 8]) = af[3];
    __syncthreads();
    const int row = tid >> 4, seg = tid & 15;
    const int off = seg * 8;
    const uint4 v = *reinterpret_cast<const uint4*>(&sh[row][off]);
    *reinterpret_cast<uint4*>(out + (size_t) (row0 + row) * (size_t) a.K + (size_t) kb * 128u + (size_t) off) = v;
}
__global__ void __launch_bounds__(128) stq_prompt_had_f16_kernel(const float* x, const uint16_t* suh, __half* out,
                                                                   int M, int K) {
    __shared__ float sm[kHad];
    const int i = (int) threadIdx.x, b = (int) blockIdx.x, t = (int) blockIdx.y;
    if (t >= M) return;
    const size_t idx = (size_t) t * (size_t) K + (size_t) b * kHad + (size_t) i;
    const float sv = __half2float(__ushort_as_half(suh[b * kHad + i]));
    float v = fwht128(x[idx] * sv, sm, i);
    out[idx] = __float2half_rn(v);
}

__global__ void __launch_bounds__(128) stq_prompt_swiglu_down_f16_kernel(
    const float* ug, const float* uu, const uint16_t* svhg, const uint16_t* svhu, const uint16_t* down_suh,
    __half* out_down, float* y_f32, int M, int F) {
    __shared__ float sm[kHad];
    const int i = (int) threadIdx.x, b = (int) blockIdx.x, t = (int) blockIdx.y;
    if (t >= M) return;
    const size_t idx = (size_t) t * (size_t) F + (size_t) b * kHad + (size_t) i;
    float g = fwht128(ug[idx], sm, i) * __half2float(__ushort_as_half(svhg[b * kHad + i]));
    float u = fwht128(uu[idx], sm, i) * __half2float(__ushort_as_half(svhu[b * kHad + i]));
    const float h = (g / (1.0f + expf(-g))) * u;
    if (y_f32) y_f32[idx] = h;
    const float d = fwht128(h * __half2float(__ushort_as_half(down_suh[b * kHad + i])), sm, i);
    out_down[idx] = __float2half_rn(d);
}

__global__ void __launch_bounds__(128) stq_prompt_out_had_svh_kernel(float* y, const uint16_t* svh, int M, int N,
                                                                      int64_t ld_y) {
    __shared__ float sm[kHad];
    const int i = (int) threadIdx.x, b = (int) blockIdx.x, t = (int) blockIdx.y;
    if (t >= M) return;
    float* p = y + (size_t) t * (size_t) ld_y + (size_t) b * kHad + (size_t) i;
    *p = fwht128(*p, sm, i) * __half2float(__ushort_as_half(svh[b * kHad + i]));
}

}  // namespace

void stq_prompt_decode_f16(const StqDenseMat& m, void* out, void* stream) {
    if (m.rows <= 0 || m.K <= 0) return;
    if ((m.rows % 128) != 0 || (m.K % 128) != 0)
        throw std::invalid_argument("stq_prompt_decode_f16: rows/K not multiple of 128");
    const PairRow pr = pair_row(m.rate_n);
    PromptGemmArgs a{};
    a.w0 = reinterpret_cast<const uint32_t*>(m.trellis);
    a.K = (int) m.K;
    a.strip_rows = (int) m.rows;
    a.n = m.rate_n;
    a.mult = pr.mult;
    a.mask0 = pr.mask0;
    a.mask1 = pair_mask1_rot3(pr);
    const unsigned g = (unsigned) ((m.rows / 16) * (m.K / 128));
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    auto go = [&](auto tag) {
        using P = decltype(tag);
        stq_decode_f16_kernel<P><<<g, 256, 0, st>>>(a, reinterpret_cast<__half*>(out));
    };
    switch (m.rate_n) {
        case 40: go(StaticPromptPolicy<40>{}); break;
        case 42: go(StaticPromptPolicy<42>{}); break;
        case 44: go(StaticPromptPolicy<44>{}); break;
        case 46: go(StaticPromptPolicy<46>{}); break;
        case 48: go(StaticPromptPolicy<48>{}); break;
        case 50: go(StaticPromptPolicy<50>{}); break;
        case 52: go(StaticPromptPolicy<52>{}); break;
        case 54: go(StaticPromptPolicy<54>{}); break;
        case 56: go(StaticPromptPolicy<56>{}); break;
        case 58: go(StaticPromptPolicy<58>{}); break;
        case 60: go(StaticPromptPolicy<60>{}); break;
        case 62: go(StaticPromptPolicy<62>{}); break;
        case 64: go(StaticPromptPolicy<64>{}); break;
        default:
            if (m.rate_n <= 42) go(DynPromptPolicy<1>{});
            else go(DynPromptPolicy<2>{});
            break;
    }
    check_cuda("stq_prompt_decode_f16");
}

void stq_prompt_had_f16(const float* x, const uint16_t* suh, void* out, int M, int K, void* stream) {
    if (M <= 0 || K <= 0) return;
    if ((K % 128) != 0) throw std::invalid_argument("stq_prompt_had_f16: K not multiple of 128");
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    stq_prompt_had_f16_kernel<<<dim3((unsigned) (K / 128), (unsigned) M), 128, 0, st>>>(
        x, suh, reinterpret_cast<__half*>(out), M, K);
    check_cuda("stq_prompt_had_f16");
}

void stq_prompt_swiglu_down_f16(const float* ug, const float* uu, const uint16_t* svhg, const uint16_t* svhu,
                                const uint16_t* down_suh, void* out_down, float* y_f32, int M, int F, void* stream) {
    if (M <= 0 || F <= 0) return;
    if ((F % 128) != 0) throw std::invalid_argument("stq_prompt_swiglu_down_f16: F not multiple of 128");
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    stq_prompt_swiglu_down_f16_kernel<<<dim3((unsigned) (F / 128), (unsigned) M), 128, 0, st>>>(
        ug, uu, svhg, svhu, down_suh, reinterpret_cast<__half*>(out_down), y_f32, M, F);
    check_cuda("stq_prompt_swiglu_down_f16");
}

void stq_prompt_out_had_svh(float* y, const uint16_t* svh, int M, int N, int64_t ld_y, void* stream) {
    if (M <= 0 || N <= 0) return;
    if ((N % 128) != 0) throw std::invalid_argument("stq_prompt_out_had_svh: N not multiple of 128");
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    stq_prompt_out_had_svh_kernel<<<dim3((unsigned) (N / 128), (unsigned) M), 128, 0, st>>>(y, svh, M, N, ld_y);
    check_cuda("stq_prompt_out_had_svh");
}

}  // namespace basalt::models::museglimmer
