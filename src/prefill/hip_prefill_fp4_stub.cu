// src/prefill/hip_prefill_fp4_stub.cu - HIP (gfx1201) NVFP4 prompt dense implementation + moe_fp4 stubs.
#include "basalt/prefill/fp4_dense.hpp"
#include "basalt/prefill/moe_fp4.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"

#include <cuda_runtime.h>
#include <cuda_fp8.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#include <cmath>
#include <cstdint>
#include <algorithm>
#include <cstring>
#include <stdexcept>

using basalt::kernels::nvfp4p::scale_index;

__device__ __forceinline__ size_t wcode_off(int row, int byte_k, int K, int tiled) {
    if (!tiled) return (size_t) row * (size_t) (K / 2) + (size_t) byte_k;
    return basalt::kernels::nvfp4p::tiled_code_offset(row, byte_k, K);
}
__device__ __forceinline__ uint8_t wscale_at(const uint8_t* sc, int row, int group, int K, int tiled) {
    if (!tiled) return sc[scale_index(row, group, K)];
    return sc[basalt::kernels::nvfp4p::tiled_scale_offset(row, group, K)];
}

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
namespace {

constexpr int kBT = 256;
constexpr int kScaleTileBytes = 4096;


__device__ __forceinline__ uint16_t e4m3_half_bits(uint32_t b) {
    const uint32_t sign = (b & 0x80u) << 8;
    const uint32_t e = (b >> 3) & 0xfu, m = b & 7u;
    if (e != 0) return (uint16_t) (sign | ((e + 8u) << 10) | (m << 7));
    if (m == 0) return (uint16_t) sign;
    const __half h = __float2half_rn((float) m * (1.f / 512.f));
    return (uint16_t) (sign | __half_as_ushort(h));
}
__device__ __forceinline__ float e4m3_f(uint32_t b) {
    return __half2float(__ushort_as_half(e4m3_half_bits(b)));
}
__device__ __forceinline__ uint32_t e2m1_byte_h2(uint32_t byte) {
    const uint32_t sel = 0x040C040Cu ^ ((byte & 7u) << 8) ^ ((byte & 0x70u) << 20);
    const uint32_t g = __builtin_amdgcn_perm(0x3E3C3800u, 0x46444240u, sel);
    return g | ((byte & 8u) << 12) | ((byte & 0x80u) << 24);
}
__device__ __forceinline__ int e2m1_enc(float x) {
    float a = fabsf(x);
    if (!(a == a)) a = 6.0f;
    if (a > 6.0f) a = 6.0f;
    const int c = (a > 0.25f) + (a >= 0.75f) + (a > 1.25f) + (a >= 1.75f) + (a > 2.5f) + (a >= 3.5f) + (a > 5.0f);
    return c | (x < 0.f ? 8 : 0);
}
__device__ __forceinline__ float bf16_f(uint16_t u) { return __uint_as_float((uint32_t) u << 16); }
__device__ __forceinline__ uint16_t f32_bf16(float f) {
    const __hip_bfloat16 b = __float2bfloat16_rn(f);
    return *reinterpret_cast<const uint16_t*>(&b);
}
__device__ __forceinline__ uint64_t act_scale_off(int t, int group, int cols) {
    return ((uint64_t) (t / 256) * (uint64_t) (cols / 256) + (uint64_t) (group / 16)) * 4096ull +
           (uint64_t) ((t % 256) * 16 + (group % 16));
}
__device__ __forceinline__ int swz8(int row, int chunk) { return (chunk ^ (row & 7)) << 3; }

__device__ __forceinline__ uint8_t cvt_e4m3(float x) {
    return (uint8_t) __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
}

// ---------------- quantization kernels ----------------
template <bool NORM, bool AMAX, bool IN_BF16, bool XN_F32, bool XN_BF16, bool FIXED_G>
__global__ void __launch_bounds__(256) quantize_kernel(const void* xp, uint8_t* __restrict__ codes,
                                                       uint8_t* __restrict__ scales, float* __restrict__ gs,
                                                       int cols, int64_t ld, int64_t rows, int64_t padded_rows,
                                                       const float* __restrict__ nw, float eps, void* xnp,
                                                       const float* __restrict__ rowmax,
                                                       const float* __restrict__ fixed_g) {
    const int lane = (int) threadIdx.x & 31;
    const int row_in_blk = (int) threadIdx.x >> 5;
    const int64_t r = (int64_t) blockIdx.x * 8 + row_in_blk;
    if (r >= padded_rows) return;
    const int nb = cols / 16, ktiles = cols / 256;
    const int64_t tile_base = (r / kBT) * ktiles;
    uint8_t* srow = scales + (r % kBT) * 16;
    if (r >= rows) {
        for (int kt = lane; kt < ktiles; kt += 32)
            *reinterpret_cast<uint4*>(srow + (tile_base + kt) * kScaleTileBytes) = make_uint4(0, 0, 0, 0);
        return;
    }
    const auto load4 = [&](const void* p) -> float4 {
        if constexpr (IN_BF16) {
            const uint2 u = *reinterpret_cast<const uint2*>(p);
            return make_float4(bf16_f((uint16_t) (u.x & 0xffff)), bf16_f((uint16_t) (u.x >> 16)),
                               bf16_f((uint16_t) (u.y & 0xffff)), bf16_f((uint16_t) (u.y >> 16)));
        } else {
            return *reinterpret_cast<const float4*>(p);
        }
    };
    const char* xr = reinterpret_cast<const char*>(xp) + r * ld * (IN_BF16 ? 2 : 4);
    constexpr int kElem = IN_BF16 ? 2 : 4;
    float inv_rms = 1.0f;
    if constexpr (NORM) {
        float ss = 0.0f;
        for (int b = lane; b < nb; b += 32) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 v = load4(xr + (size_t) (16 * b + 4 * i) * kElem);
                ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        inv_rms = rsqrtf(ss / (float) cols + eps);
    }
    const auto val4 = [&](int c) -> float4 {
        float4 v = load4(xr + (size_t) c * kElem);
        if constexpr (NORM) {
            const float4 w = *reinterpret_cast<const float4*>(nw + c);
            v = make_float4(v.x * inv_rms * w.x, v.y * inv_rms * w.y, v.z * inv_rms * w.z, v.w * inv_rms * w.w);
        }
        return v;
    };
    float amax = 0.0f;
    if constexpr (AMAX) {
        amax = rowmax[r];
    } else if (!FIXED_G || (NORM && (XN_F32 || XN_BF16))) {
        for (int b = lane; b < nb; b += 32) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int c = 16 * b + 4 * i;
                const float4 v = val4(c);
                if constexpr (NORM && XN_F32) {
                    if (xnp) *reinterpret_cast<float4*>(reinterpret_cast<float*>(xnp) + r * cols + c) = v;
                } else if constexpr (NORM && XN_BF16) {
                    if (xnp) {
                        uint16_t* xnb = reinterpret_cast<uint16_t*>(xnp) + r * cols + c;
                        xnb[0] = f32_bf16(v.x); xnb[1] = f32_bf16(v.y);
                        xnb[2] = f32_bf16(v.z); xnb[3] = f32_bf16(v.w);
                    }
                }
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    }
    const float g = FIXED_G ? *fixed_g : amax * (1.0f / (6.0f * 448.0f));
    if (lane == 0) gs[r] = g;
    const float raw_inv_g = g > 0.0f ? 1.0f / g : 0.0f;
    const float inv_g = isfinite(raw_inv_g) ? raw_inv_g : 0.0f;
    for (int b = lane; b < nb; b += 32) {
        float v[16];
        float m = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 t = val4(16 * b + 4 * i);
            v[4 * i] = t.x; v[4 * i + 1] = t.y; v[4 * i + 2] = t.z; v[4 * i + 3] = t.w;
            m = fmaxf(m, fmaxf(fmaxf(fabsf(t.x), fabsf(t.y)), fmaxf(fabsf(t.z), fabsf(t.w))));
        }
        const uint8_t sb = cvt_e4m3(m * inv_g * (1.0f / 6.0f));
        const float sd = e4m3_f(sb);
        const float sd_g = sd * g;
        const float raw_inv = sd_g > 0.0f ? 1.0f / sd_g : 0.0f;
        const float inv = isfinite(raw_inv) ? raw_inv : 0.0f;
        uint32_t w[2] = {0, 0};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t c0 = (uint32_t) e2m1_enc(v[2 * j] * inv);
            const uint32_t c1 = (uint32_t) e2m1_enc(v[2 * j + 1] * inv);
            w[j >> 2] |= (c0 | (c1 << 4)) << (8 * (j & 3));
        }
        *reinterpret_cast<uint2*>(codes + r * (cols / 2) + 8 * b) = make_uint2(w[0], w[1]);
        srow[(tile_base + b / 16) * kScaleTileBytes + (b & 15)] = sb;
    }
}

// ---------------- dense product kernel ----------------
template <int MODE>   // 0 store f32, 1 store bf16, 2 add bf16, 3 swiglu bf16, 4 swiglu f32, 5 swiglu quantize static
struct ProdArgs {
    const void* w0;
    const void* w1;
    const float* ws0;
    const float* ws1;
    const void* act;
    const float* gs;
    int64_t K;
    int rows, tokens, ld;
    float* dst_f;
    uint16_t* dst_bf;
    float* amax;
    const float* input_scale;
    uint8_t* q_codes;
    uint8_t* q_scales;
    float* q_gs;
    int nodec;
    const uint16_t* act_h;
    const uint16_t* w0_h;
    const uint16_t* w1_h;
    int prew;
    int tiled0, tiled1;
};


__device__ __forceinline__ uint4 dec_chunk_half(uint32_t cw, uint8_t sb) {
    const __half sh = __ushort_as_half(e4m3_half_bits(sb));
    const __half2 sc2 = __halves2half2(sh, sh);
    uint32_t hw[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t pk = e2m1_byte_h2((cw >> (8 * j)) & 0xffu);
        __half2 hv = *reinterpret_cast<const __half2*>(&pk);
        hv = __hmul2(hv, sc2);
        hw[j] = *reinterpret_cast<const uint32_t*>(&hv);
    }
    return make_uint4(hw[0], hw[1], hw[2], hw[3]);
}

__global__ void __launch_bounds__(512) predecode_act_kernel(const uint8_t* __restrict__ codes,
                                                             const uint8_t* __restrict__ scales, int tokens, int K,
                                                             uint16_t* __restrict__ out) {
    const int chunks_per_row = K / 8;
    const int64_t total = (int64_t) tokens * (int64_t) chunks_per_row;
    for (int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (int64_t) gridDim.x * blockDim.x) {
        const int t = (int) (idx / chunks_per_row);
        const int ch = (int) (idx - (int64_t) t * chunks_per_row);
        const int kk = ch * 8;
        const uint32_t cw = *reinterpret_cast<const uint32_t*>(codes + (size_t) t * (size_t) (K / 2) + kk / 2);
        const uint8_t sb = scales[act_scale_off(t, kk / 16, K)];
        *reinterpret_cast<uint4*>(out + (size_t) t * (size_t) K + kk) = dec_chunk_half(cw, sb);
    }
}

__global__ void __launch_bounds__(512) predecode_w_kernel(const uint8_t* __restrict__ w,
                                                           const uint8_t* __restrict__ wsc, int rows, int K,
                                                           uint16_t* __restrict__ out, int tiled) {
    const int chunks_per_row = K / 8;
    const int64_t total = (int64_t) rows * (int64_t) chunks_per_row;
    for (int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (int64_t) gridDim.x * blockDim.x) {
        const int wr = (int) (idx / chunks_per_row);
        const int ch = (int) (idx - (int64_t) wr * chunks_per_row);
        const int kk = ch * 8;
        const uint32_t cw = *reinterpret_cast<const uint32_t*>(w + wcode_off(wr, kk / 2, K, tiled));
        const uint8_t sb = wscale_at(wsc, wr, kk / 16, K, tiled);
        *reinterpret_cast<uint4*>(out + (size_t) wr * (size_t) K + kk) = dec_chunk_half(cw, sb);
    }
}

static uint16_t* g_ws_a = nullptr;
static uint16_t* g_ws_w0 = nullptr;
static uint16_t* g_ws_w1 = nullptr;
static size_t g_ws_a_cap = 0, g_ws_w0_cap = 0, g_ws_w1_cap = 0;
static void ensure_ws(uint16_t*& ptr, size_t& cap, size_t need, const char* what) {
    if (need <= cap) return;
    if (ptr) { cudaFree(ptr); ptr = nullptr; cap = 0; }
    if (cudaMalloc(&ptr, need) != cudaSuccess) {
        cudaGetLastError();
        throw std::runtime_error(std::string("basalt HIP: NVFP4 predecode workspace ") + what + ": out of device memory");
    }
    cap = need;
}
static void ensure_ws_u8(uint8_t*& ptr, size_t& cap, size_t need, const char* what) {
    if (need <= cap) return;
    if (ptr) { cudaFree(ptr); ptr = nullptr; cap = 0; }
    if (cudaMalloc(&ptr, need) != cudaSuccess) {
        cudaGetLastError();
        throw std::runtime_error(std::string("basalt HIP: NVFP4 predecode workspace ") + what + ": out of device memory");
    }
    cap = need;
}

template <int MODE>
__global__ void __launch_bounds__(512) product_kernel(ProdArgs<MODE> p) {
    constexpr bool SWIGLU = (MODE >= 3 && MODE <= 5);
    constexpr int BN = 64, BM = 256, BK = 64;
    constexpr int kMT = BM / 16;
    __shared__ __align__(16) uint16_t sA[BM][BK];
    __shared__ __align__(16) uint16_t sW[SWIGLU ? 2 : 1][BN][BK];
    __shared__ uint16_t sE4[256];
    __shared__ uint32_t sE2[256];
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if (tid < 256) {
        sE4[tid] = e4m3_half_bits((uint32_t) tid);
        sE2[tid] = e2m1_byte_h2((uint32_t) tid);
    }
    __syncthreads();
    const int wg = warp >> 2, wn = warp & 3, l16 = lane & 15, hi_l = lane >> 4;
    const int bn0 = (int) blockIdx.y * BN, m0 = (int) blockIdx.x * BM;
    const int K = (int) p.K;
    const int rows = p.rows;
    const uint8_t* w0 = (const uint8_t*) p.w0;
    const uint8_t* w1 = (const uint8_t*) p.w1;
    const uint8_t* acodes = (const uint8_t*) p.act;
    const uint8_t* ascales = acodes + (size_t) p.tokens * (size_t) (p.K / 2);
    const uint8_t* ws0c = w0 + (size_t) rows * (size_t) (p.K / 2);
    const uint8_t* ws1c = SWIGLU ? (w1 + (size_t) rows * (size_t) (p.K / 2)) : nullptr;
    using f16x8 = _Float16 __attribute__((ext_vector_type(8)));
    using f32x8 = float __attribute__((ext_vector_type(8)));
    f32x8 cG[4], cU[4];
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        cG[mt] = {0, 0, 0, 0, 0, 0, 0, 0};
        cU[mt] = {0, 0, 0, 0, 0, 0, 0, 0};
    }
    struct RawStage {
        uint4 aq[4];
        uint32_t wc[SWIGLU ? 2 : 1];
        uint8_t ws[SWIGLU ? 2 : 1];
        uint4 wq[SWIGLU ? 2 : 1];
    };
    auto load_raw = [&](int k0, RawStage& r) {
        const int ch = tid & 7;
        const int kk = k0 + ch * 8;
#pragma unroll
        for (int ai = 0; ai < 4; ++ai) {
            const int idx = tid + ai * 512;
            const int tok = idx >> 3;
            const int t = m0 + tok;
            if (t < p.tokens)
                r.aq[ai] = *reinterpret_cast<const uint4*>(p.act_h + (size_t) t * (size_t) K + kk);
            else
                r.aq[ai] = make_uint4(0, 0, 0, 0);
        }
        const int row = tid >> 3;
        const int wr = bn0 + row;
        if (p.prew) {
#pragma unroll
            for (int mat = 0; mat < (SWIGLU ? 2 : 1); ++mat)
                r.wq[mat] = *reinterpret_cast<const uint4*>((mat ? p.w1_h : p.w0_h) + (size_t) wr * (size_t) K + kk);
        } else {
            r.wc[0] = *reinterpret_cast<const uint32_t*>(w0 + wcode_off(wr, kk / 2, (int) p.K, p.tiled0));
            r.ws[0] = wscale_at(ws0c, wr, kk / 16, (int) p.K, p.tiled0);
            if constexpr (SWIGLU) {
                r.wc[1] = *reinterpret_cast<const uint32_t*>(w1 + wcode_off(wr, kk / 2, (int) p.K, p.tiled1));
                r.ws[1] = wscale_at(ws1c, wr, kk / 16, (int) p.K, p.tiled1);
            }
        }
    };
    auto store_raw = [&](const RawStage& r) {
        const int ch = tid & 7;
#pragma unroll
        for (int ai = 0; ai < 4; ++ai) {
            const int idx = tid + ai * 512;
            const int tok = idx >> 3;
            *reinterpret_cast<uint4*>(&sA[tok][swz8(tok, ch)]) = r.aq[ai];
        }
        const int row = tid >> 3;
#pragma unroll
        for (int mat = 0; mat < (SWIGLU ? 2 : 1); ++mat) {
            uint4 q;
            if (p.prew) {
                q = r.wq[mat];
            } else {
                q = dec_chunk_half(r.wc[mat], r.ws[mat]);
                if (p.nodec) q = make_uint4(r.wc[mat], r.wc[mat], r.wc[mat], r.wc[mat]);
            }
            *reinterpret_cast<uint4*>(&sW[mat][row][swz8(row, ch)]) = q;
        }
    };
    RawStage raw;
    load_raw(0, raw);
    store_raw(raw);
    __syncthreads();
    for (int k0 = 0; k0 < K; k0 += BK) {
        const int kn = k0 + BK;
        RawStage rawn;
        if (kn < K) load_raw(kn, rawn);
        const int rowW = wn * 16 + l16;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int chunk = ks * 2 + hi_l;
            const f16x8 bvec = *reinterpret_cast<const f16x8*>(&sW[0][rowW][swz8(rowW, chunk)]);
            f16x8 bvec1;
            if constexpr (SWIGLU) bvec1 = *reinterpret_cast<const f16x8*>(&sW[1][rowW][swz8(rowW, chunk)]);
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                const int rowA = (wg * 4 + mt) * 16 + l16;
                const f16x8 avec = *reinterpret_cast<const f16x8*>(&sA[rowA][swz8(rowA, chunk)]);
                cG[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(avec, bvec, cG[mt]);
                if constexpr (SWIGLU) cU[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(avec, bvec1, cU[mt]);
            }
        }
        __syncthreads();
        if (kn < K) {
            store_raw(rawn);
        }
        __syncthreads();
    }
    const int wrow = bn0 + wn * 16 + l16;
    if (wrow >= rows) return;
    const float ws0 = *p.ws0;
    const float ws1 = SWIGLU ? *p.ws1 : 1.0f;
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        const int t = m0 + (wg * 4 + mt) * 16 + hi_l * 8 + q;
        const bool valid = t < p.tokens;
        const float gs_t = valid ? p.gs[t] : 0.f;
        if constexpr (MODE == 0 || MODE == 1 || MODE == 2 || MODE == 6) {
            const float v = cG[mt][q] * gs_t * ws0;
            const size_t idx = (size_t) t * (size_t) p.ld + (size_t) wrow;
            if (valid) {
                if constexpr (MODE == 0) {
                    p.dst_f[idx] = v;
                } else if constexpr (MODE == 6) {
                    p.dst_f[idx] += v;
                } else if constexpr (MODE == 1) {
                    p.dst_bf[idx] = f32_bf16(v);
                } else {
                    const float old = bf16_f(p.dst_bf[idx]);
                    p.dst_bf[idx] = f32_bf16(old + v);
                }
            }
        } else {
            const float g = cG[mt][q] * gs_t * ws0;
            const float u = cU[mt][q] * gs_t * ws1;
            const float h = (g / (1.0f + expf(-g))) * u;
            if constexpr (MODE == 3) {
                if (valid) {
                    p.dst_bf[(size_t) t * (size_t) p.ld + (size_t) wrow] = f32_bf16(h);
                    if (p.amax) {
                        const uint32_t bits = __float_as_uint(fabsf(h));
                        atomicMax(reinterpret_cast<unsigned*>(&p.amax[t]), bits);
                    }
                }
            } else if constexpr (MODE == 4) {
                if (valid) p.dst_f[(size_t) t * (size_t) p.ld + (size_t) wrow] = h;
            } else {
                float hm = fabsf(h);
#pragma unroll
                for (int o = 1; o < 16; o <<= 1) hm = fmaxf(hm, __shfl_xor_sync(0xffffffffu, hm, o));
                const float gq = valid ? *p.input_scale : 1.f;
                const float inv_g = gq > 0.f ? 1.f / gq : 0.f;
                const uint8_t sb = cvt_e4m3(hm * inv_g * (1.f / 6.f));
                const float sd = e4m3_f(sb);
                const float sden = sd * gq;
                const float inv = sden > 0.f ? 1.f / sden : 0.f;
                const uint32_t code = valid ? (uint32_t) e2m1_enc(h * inv) : 0u;
                const uint32_t c1 = __shfl_down_sync(0xffffffffu, code, 1);
                if (valid) {
                    if ((l16 & 1) == 0) {
                        const uint8_t byte = (uint8_t) ((code & 15u) | ((c1 & 15u) << 4));
                        p.q_codes[(size_t) t * (size_t) (rows / 2) + (size_t) (wrow / 2)] = byte;
                    }
                    if (l16 == 0) {
                        const int group = wrow / 16;
                        p.q_scales[act_scale_off(t, group, rows)] = sb;
                        if (blockIdx.y == 0 && wn == 0) p.q_gs[t] = gq;
                    }
                }
            }
        }
    }
    }
}


using i32x2v = int __attribute__((ext_vector_type(2)));
__device__ uint8_t g_fp8_lut[4096];
__global__ void init_fp8_lut_kernel() {
    const int i = (int) blockIdx.x * blockDim.x + (int) threadIdx.x;
    if (i >= 4096) return;
    const int sb = i >> 4, nib = i & 15;
    static const float ev[16] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
    const float sv = e4m3_f((uint8_t) sb);
    const float v = ev[nib] * sv * 0.125f;
    const uint32_t pk = __builtin_amdgcn_cvt_pk_fp8_f32(v, 0.0f, 0u, false);
    g_fp8_lut[i] = (uint8_t) (pk & 0xffu);
}
__device__ __forceinline__ void h8_to_f8x8(const uint4 hw, uint32_t& lo, uint32_t& hi) {
    union { uint4 u; _Float16 f[8]; } x;
    x.u = hw;
    const uint32_t p0 = __builtin_amdgcn_cvt_pk_fp8_f32((float) x.f[0] * 0.125f, (float) x.f[1] * 0.125f, 0u, false);
    const uint32_t p1 = __builtin_amdgcn_cvt_pk_fp8_f32((float) x.f[2] * 0.125f, (float) x.f[3] * 0.125f, 0u, false);
    const uint32_t p2 = __builtin_amdgcn_cvt_pk_fp8_f32((float) x.f[4] * 0.125f, (float) x.f[5] * 0.125f, 0u, false);
    const uint32_t p3 = __builtin_amdgcn_cvt_pk_fp8_f32((float) x.f[6] * 0.125f, (float) x.f[7] * 0.125f, 0u, false);
    lo = (p0 & 0xffffu) | ((p1 & 0xffffu) << 16);
    hi = (p2 & 0xffffu) | ((p3 & 0xffffu) << 16);
}
__device__ __forceinline__ i32x2v ld_f8_frag(const uint8_t* base, int row, int k8) {
    const uint2 u = *reinterpret_cast<const uint2*>(base + (size_t) row * 128 + (((k8 ^ (row & 15)) << 3)));
    return i32x2v{(int) u.x, (int) u.y};
}
static uint8_t* g_ws_a_f8 = nullptr;
static size_t g_ws_a_f8_cap = 0;
static bool g_fp8_lut_ready = false;
__global__ void __launch_bounds__(512) predecode_act_f8_kernel(const uint8_t* __restrict__ codes,
                                                                const uint8_t* __restrict__ scales, int tokens, int K,
                                                                uint8_t* __restrict__ out) {
    const int chunks_per_row = K / 8;
    const int64_t total = (int64_t) tokens * (int64_t) chunks_per_row;
    for (int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (int64_t) gridDim.x * blockDim.x) {
        const int t = (int) (idx / chunks_per_row);
        const int ch = (int) (idx - (int64_t) t * chunks_per_row);
        const int kk = ch * 8;
        const uint32_t cw = *reinterpret_cast<const uint32_t*>(codes + (size_t) t * (size_t) (K / 2) + kk / 2);
        const uint8_t sb = scales[act_scale_off(t, kk / 16, K)];
        const uint4 hv = dec_chunk_half(cw, sb);
        uint32_t lo, hi;
        h8_to_f8x8(hv, lo, hi);
        *reinterpret_cast<uint2*>(out + (size_t) t * (size_t) K + kk) = make_uint2(lo, hi);
    }
}

__device__ __forceinline__ int swz16_b8(int row, int k8) { return (k8 ^ (row & 15)) << 3; }
static uint8_t* g_ws_w0_f8 = nullptr;
static uint8_t* g_ws_w1_f8 = nullptr;
static size_t g_ws_w0_f8_cap = 0, g_ws_w1_f8_cap = 0;
__global__ void __launch_bounds__(512) predecode_w_f8_kernel(const uint8_t* __restrict__ w,
                                                               const uint8_t* __restrict__ wsc, int rows, int K,
                                                               uint8_t* __restrict__ out, int tiled) {
    const int chunks_per_row = K / 8;
    const int64_t total = (int64_t) rows * (int64_t) chunks_per_row;
    for (int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (int64_t) gridDim.x * blockDim.x) {
        const int wr = (int) (idx / chunks_per_row);
        const int ch = (int) (idx - (int64_t) wr * chunks_per_row);
        const int kk = ch * 8;
        const uint32_t cw = *reinterpret_cast<const uint32_t*>(w + wcode_off(wr, kk / 2, K, tiled));
        const uint8_t sb = wscale_at(wsc, wr, kk / 16, K, tiled);
        const uint4 hv = dec_chunk_half(cw, sb);
        uint32_t lo, hi;
        h8_to_f8x8(hv, lo, hi);
        *reinterpret_cast<uint2*>(out + (size_t) wr * (size_t) K + kk) = make_uint2(lo, hi);
    }
}

__global__ void __launch_bounds__(512) predecode_w_f8_tiled_kernel(const uint8_t* __restrict__ w,
                                                                     const uint8_t* __restrict__ wsc, int rows, int K,
                                                                     uint8_t* __restrict__ out, int tiled) {
    const int64_t tiles = (int64_t) (rows / 64) * (int64_t) (K / 128);
    const int64_t total = tiles * 1024;
    const int stages = K / 128;
    for (int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (int64_t) gridDim.x * blockDim.x) {
        const int64_t tile = idx >> 10;
        const int rem = (int) (idx & 1023);
        const int rb = (int) (tile / stages), stage = (int) (tile - (int64_t) rb * stages);
        const int wr = rb * 64 + (rem >> 4);
        const int ch = rem & 15;
        const int kk = stage * 128 + ch * 8;
        const uint32_t cw = *reinterpret_cast<const uint32_t*>(w + wcode_off(wr, kk / 2, K, tiled));
        const uint8_t sb = wscale_at(wsc, wr, kk / 16, K, tiled);
        const uint4 hv = dec_chunk_half(cw, sb);
        uint32_t lo, hi;
        h8_to_f8x8(hv, lo, hi);
        *reinterpret_cast<uint2*>(out + idx * 8) = make_uint2(lo, hi);
    }
}

template <int MODE, bool PREW>
__global__ void __launch_bounds__(512) product_f8_kernel(ProdArgs<MODE> p) {
    constexpr bool SWIGLU = (MODE >= 3 && MODE <= 5);
    constexpr int BN = 64, BM = 256, BK = 128;
    __shared__ __align__(16) uint8_t sA[BM][BK];
    __shared__ __align__(16) uint8_t sW[SWIGLU ? 2 : 1][BN][BK];
    __shared__ __align__(16) uint8_t sFP[256][16];
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    {
        const uint2* gl = reinterpret_cast<const uint2*>(g_fp8_lut);
        uint2* sh = reinterpret_cast<uint2*>(&sFP[0][0]);
        sh[tid] = gl[tid];
    }
    __syncthreads();
    const int wg = warp >> 2, wn = warp & 3, l16 = lane & 15, hi_l = lane >> 4;
    const int bn0 = (int) blockIdx.y * BN, m0 = (int) blockIdx.x * BM;
    const int K = (int) p.K;
    const int rows = p.rows;
    const uint8_t* w0 = (const uint8_t*) p.w0;
    const uint8_t* w1 = (const uint8_t*) p.w1;
    const uint8_t* act8 = p.act_h ? (const uint8_t*) p.act_h : (const uint8_t*) p.act;
    const uint8_t* ws0c = w0 + (size_t) rows * (size_t) (K / 2);
    const uint8_t* ws1c = SWIGLU ? (w1 + (size_t) rows * (size_t) (K / 2)) : nullptr;
    using f32x8 = float __attribute__((ext_vector_type(8)));
    f32x8 cG[4], cU[4];
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        cG[mt] = {0, 0, 0, 0, 0, 0, 0, 0};
        cU[mt] = {0, 0, 0, 0, 0, 0, 0, 0};
    }
    struct RawF8 {
        uint2 aq[8];
        union {
            uint2 wq[SWIGLU ? 4 : 2];
            struct { uint32_t wc[SWIGLU ? 4 : 2]; uint8_t ws[SWIGLU ? 4 : 2]; };
        };
    };
    auto load_raw = [&](int k0, RawF8& r) {
        const int ch = tid & 15;
        const int tok0 = tid >> 4;
#pragma unroll
        for (int ai = 0; ai < 8; ++ai) {
            const int tok = tok0 + ai * 32;
            const int t = m0 + tok;
            const int kk = k0 + ch * 8;
            r.aq[ai] = (t < p.tokens)
                ? *reinterpret_cast<const uint2*>(act8 + (size_t) t * (size_t) K + kk)
                : make_uint2(0, 0);
        }
#pragma unroll
        for (int cq = 0; cq < (SWIGLU ? 4 : 2); ++cq) {
            const int ci = tid + cq * 512;
            const int mat = SWIGLU ? (ci >> 10) : 0;
            const int local = ci & 1023;
            const int row = local >> 4, chw = local & 15;
            const int wr = bn0 + row;
            const int kk = k0 + chw * 8;
            if constexpr (PREW) {
                const uint8_t* wbase8 = mat ? (const uint8_t*) p.w1_h : (const uint8_t*) p.w0_h;
                const size_t off = ((size_t) (wr >> 6) * (size_t) (K / 128) + (size_t) (k0 >> 7)) * 8192u +
                                   (size_t) (wr & 63) * 128u + (size_t) (chw * 8);
                r.wq[cq] = *reinterpret_cast<const uint2*>(wbase8 + off);
            } else {
                const uint8_t* wbase = mat ? w1 : w0;
                const uint8_t* wsc = mat ? ws1c : ws0c;
                r.wc[cq] = *reinterpret_cast<const uint32_t*>(wbase + wcode_off(wr, kk / 2, K, mat ? p.tiled1 : p.tiled0));
                r.ws[cq] = wscale_at(wsc, wr, kk / 16, K, mat ? p.tiled1 : p.tiled0);
            }
        }
    };
    auto store_raw = [&](const RawF8& r) {
        const int ch = tid & 15;
        const int tok0 = tid >> 4;
#pragma unroll
        for (int ai = 0; ai < 8; ++ai) {
            const int tok = tok0 + ai * 32;
            *reinterpret_cast<uint2*>(&sA[tok][swz16_b8(tok, ch)]) = r.aq[ai];
        }
#pragma unroll
        for (int cq = 0; cq < (SWIGLU ? 4 : 2); ++cq) {
            const int ci = tid + cq * 512;
            const int mat = SWIGLU ? (ci >> 10) : 0;
            const int local = ci & 1023;
            const int row = local >> 4, chw = local & 15;
            uint2 q;
            if constexpr (PREW) {
                q = r.wq[cq];
            } else if (p.nodec) {
                q = make_uint2(r.wc[cq], r.wc[cq]);
            } else {
                const uint8_t* tb = &sFP[r.ws[cq]][0];
                const uint32_t cw = r.wc[cq];
                const uint32_t lo = (uint32_t) tb[cw & 15u] | ((uint32_t) tb[(cw >> 4) & 15u] << 8) |
                                    ((uint32_t) tb[(cw >> 8) & 15u] << 16) | ((uint32_t) tb[(cw >> 12) & 15u] << 24);
                const uint32_t hi = (uint32_t) tb[(cw >> 16) & 15u] | ((uint32_t) tb[(cw >> 20) & 15u] << 8) |
                                    ((uint32_t) tb[(cw >> 24) & 15u] << 16) | ((uint32_t) tb[(cw >> 28) & 15u] << 24);
                q = make_uint2(lo, hi);
            }
            *reinterpret_cast<uint2*>(&sW[mat][row][swz16_b8(row, chw)]) = q;
        }
    };
    RawF8 raw;
    load_raw(0, raw);
    store_raw(raw);
    __syncthreads();
    for (int k0 = 0; k0 < K; k0 += BK) {
        const int kn = k0 + BK;
        RawF8 rawn;
        if (kn < K) load_raw(kn, rawn);
        const int rowW = wn * 16 + l16;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int k8 = ks * 2 + hi_l;
            const i32x2v bvec = ld_f8_frag(&sW[0][0][0], rowW, k8);
            i32x2v bvec1{};
            if constexpr (SWIGLU) bvec1 = ld_f8_frag(&sW[1][0][0], rowW, k8);
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                const int rowA = (wg * 4 + mt) * 16 + l16;
                const i32x2v avec = ld_f8_frag(&sA[0][0], rowA, k8);
                cG[mt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(avec, bvec, cG[mt]);
                if constexpr (SWIGLU) cU[mt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(avec, bvec1, cU[mt]);
            }
        }
        __syncthreads();
        if (kn < K) store_raw(rawn);
        __syncthreads();
    }
    const int wrow = bn0 + wn * 16 + l16;
    if (wrow >= rows) return;
    const float ws0 = *p.ws0 * 64.0f;
    const float ws1 = SWIGLU ? *p.ws1 * 64.0f : 1.0f;
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        const int t = m0 + (wg * 4 + mt) * 16 + hi_l * 8 + q;
        const bool valid = t < p.tokens;
        const float gs_t = valid ? p.gs[t] : 0.f;
        if constexpr (MODE == 0 || MODE == 1 || MODE == 2 || MODE == 6) {
            const float v = cG[mt][q] * gs_t * ws0;
            const size_t idx = (size_t) t * (size_t) p.ld + (size_t) wrow;
            if (valid) {
                if constexpr (MODE == 0) {
                    p.dst_f[idx] = v;
                } else if constexpr (MODE == 6) {
                    p.dst_f[idx] += v;
                } else if constexpr (MODE == 1) {
                    p.dst_bf[idx] = f32_bf16(v);
                } else {
                    const float old = bf16_f(p.dst_bf[idx]);
                    p.dst_bf[idx] = f32_bf16(old + v);
                }
            }
        } else {
            const float g = cG[mt][q] * gs_t * ws0;
            const float u = cU[mt][q] * gs_t * ws1;
            const float h = (g / (1.0f + expf(-g))) * u;
            if constexpr (MODE == 3) {
                if (valid) {
                    p.dst_bf[(size_t) t * (size_t) p.ld + (size_t) wrow] = f32_bf16(h);
                    if (p.amax) {
                        const uint32_t bits = __float_as_uint(fabsf(h));
                        atomicMax(reinterpret_cast<unsigned*>(&p.amax[t]), bits);
                    }
                }
            } else if constexpr (MODE == 4) {
                if (valid) p.dst_f[(size_t) t * (size_t) p.ld + (size_t) wrow] = h;
            } else {
                float hm = fabsf(h);
#pragma unroll
                for (int o = 1; o < 16; o <<= 1) hm = fmaxf(hm, __shfl_xor_sync(0xffffffffu, hm, o));
                const float gq = valid ? *p.input_scale : 1.f;
                const float inv_g = gq > 0.f ? 1.f / gq : 0.f;
                const uint8_t sb = cvt_e4m3(hm * inv_g * (1.f / 6.f));
                const float sd = e4m3_f(sb);
                const float sden = sd * gq;
                const float inv = sden > 0.f ? 1.f / sden : 0.f;
                const uint32_t code = valid ? (uint32_t) e2m1_enc(h * inv) : 0u;
                const uint32_t c1 = __shfl_down_sync(0xffffffffu, code, 1);
                if (valid) {
                    if ((l16 & 1) == 0) {
                        const uint8_t byte = (uint8_t) ((code & 15u) | ((c1 & 15u) << 4));
                        p.q_codes[(size_t) t * (size_t) (rows / 2) + (size_t) (wrow / 2)] = byte;
                    }
                    if (l16 == 0) {
                        const int group = wrow / 16;
                        p.q_scales[act_scale_off(t, group, rows)] = sb;
                        if (blockIdx.y == 0 && wn == 0) p.q_gs[t] = gq;
                    }
                }
            }
        }
    }
    }
}


// NVFP4 weights against packed BF16 rows ([tokens][K]) for the block drafter's prompt products: the same
// 256-token / 64-row tiles and L2 weight reuse as the A4 product, with BF16 activations converted in staging.
__global__ void __launch_bounds__(512) product_bf16act_kernel(const uint8_t* __restrict__ w,
                                                               const uint16_t* __restrict__ act,
                                                               const float* __restrict__ w_scale, int rows,
                                                               int K, int tokens, float* __restrict__ y, int ld, int tiled) {
    constexpr int BN = 64, BM = 256, BK = 64;
    __shared__ __align__(16) uint16_t sA[BM][BK];
    __shared__ __align__(16) uint16_t sW[BN][BK];
    __shared__ uint16_t sE4[256];
    __shared__ uint32_t sE2[256];
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if (tid < 256) {
        sE4[tid] = e4m3_half_bits((uint32_t) tid);
        sE2[tid] = e2m1_byte_h2((uint32_t) tid);
    }
    __syncthreads();
    const int wg = warp >> 2, wn = warp & 3, l16 = lane & 15, hi_l = lane >> 4;
    const int bn0 = (int) blockIdx.y * BN, m0 = (int) blockIdx.x * BM;
    using f16x8 = _Float16 __attribute__((ext_vector_type(8)));
    using f32x8 = float __attribute__((ext_vector_type(8)));
    f32x8 cG[4];
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) cG[mt] = {};
    const uint8_t* wsc = w + (size_t) rows * (size_t) (K / 2);
    for (int k0 = 0; k0 < K; k0 += BK) {
#pragma unroll
        for (int ai = 0; ai < 4; ++ai) {
            const int idx = tid + ai * 512;
            const int tok = idx >> 3, ch = idx & 7;
            const int t = m0 + tok;
            const int kk = k0 + ch * 8;
            uint4 q = make_uint4(0, 0, 0, 0);
            if (t < tokens) {
                const uint4 raw = *reinterpret_cast<const uint4*>(act + (size_t) t * (size_t) K + (size_t) kk);
                const uint32_t qw[4] = {raw.x, raw.y, raw.z, raw.w};
                uint32_t hw[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const __half2 hv = __floats2half2_rn(__uint_as_float((uint32_t) (qw[j] & 0xffffu) << 16),
                                                         __uint_as_float((uint32_t) (qw[j] >> 16) << 16));
                    hw[j] = *reinterpret_cast<const uint32_t*>(&hv);
                }
                q = make_uint4(hw[0], hw[1], hw[2], hw[3]);
            }
            if (tok < BM) *reinterpret_cast<uint4*>(&sA[tok][swz8(tok, ch)]) = q;
        }
        {
            const int row = tid >> 3, ch = tid & 7;
            const int wr = bn0 + row;
            const int kk = k0 + ch * 8;
            const int group = kk / 16;
            const uint32_t cw = *reinterpret_cast<const uint32_t*>(w + wcode_off(wr, kk / 2, K, tiled));
            const uint8_t sb = wscale_at(wsc, wr, group, K, tiled);
            const __half sh = __ushort_as_half(sE4[sb]);
            const __half2 sc2 = __halves2half2(sh, sh);
            uint32_t hw[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t pk = sE2[(cw >> (8 * j)) & 0xffu];
                __half2 hv = *reinterpret_cast<const __half2*>(&pk);
                hv = __hmul2(hv, sc2);
                hw[j] = *reinterpret_cast<const uint32_t*>(&hv);
            }
            *reinterpret_cast<uint4*>(&sW[row][swz8(row, ch)]) = make_uint4(hw[0], hw[1], hw[2], hw[3]);
        }
        __syncthreads();
        const int rowW = wn * 16 + l16;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int chunk = ks * 2 + hi_l;
            const f16x8 bvec = *reinterpret_cast<const f16x8*>(&sW[rowW][swz8(rowW, chunk)]);
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                const int rowA = (wg * 4 + mt) * 16 + l16;
                const f16x8 avec = *reinterpret_cast<const f16x8*>(&sA[rowA][swz8(rowA, chunk)]);
                cG[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(avec, bvec, cG[mt]);
            }
        }
        __syncthreads();
    }
    const int wrow = bn0 + wn * 16 + l16;
    if (wrow >= rows) return;
    const float ws = *w_scale;
#pragma unroll
    for (int mt = 0; mt < 4; ++mt)
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const int t = m0 + (wg * 4 + mt) * 16 + hi_l * 8 + q;
            if (t < tokens) y[(size_t) t * (size_t) ld + (size_t) wrow] = cG[mt][q] * ws;
        }
}

static uint8_t* g_pre_pool = nullptr;
static size_t g_pre_cap = 0, g_pre_used = 0;
static bool g_pre_init_tried = false;
struct PreEntry { const void* ptr; uint8_t* dev; };
static PreEntry g_pre_entries[256];
static int g_pre_n = 0;
// The decoded FP8 weight cache is optional: a consumer that needs the card's spare memory (the vision encoder) can drop
// it here and the next prompt rebuilds it from the packed weights.
extern "C" void basalt_hip_prefill_fp8_cache_release() {
    if (g_pre_pool) {
        cudaFree(g_pre_pool);
        g_pre_pool = nullptr;
    }
    g_pre_cap = g_pre_used = 0;
    g_pre_n = 0;
    g_pre_init_tried = false;
}
static PreEntry* pre_lookup(const void* p) {
    for (int i = 0; i < g_pre_n; ++i) if (g_pre_entries[i].ptr == p) return &g_pre_entries[i];
    return nullptr;
}
static bool pre_pair(const void* p0, const void* p1, int rows, int64_t K, int tiled0, int tiled1, bool two,
                     uint8_t** d0, uint8_t** d1, void* stream) {
    const size_t bytes = (size_t) rows * (size_t) K;
    const size_t need = bytes * (two ? 2u : 1u);
    PreEntry* e0 = pre_lookup(p0);
    PreEntry* e1 = two ? pre_lookup(p1) : nullptr;
    if (e0 && (!two || e1)) { *d0 = e0->dev; if (two) *d1 = e1->dev; return true; }
    if (!g_pre_init_tried) {
        g_pre_init_tried = true;
        size_t freeb = 0, totalb = 0;
        if (cudaMemGetInfo(&freeb, &totalb) == cudaSuccess && freeb > (4ull << 30)) {
            size_t want = freeb - (2ull << 30);
            if (want > (11ull << 30)) want = (11ull << 30);
            want &= ~(size_t) 4095;
            if (cudaMalloc(&g_pre_pool, want) == cudaSuccess) g_pre_cap = want;
            else cudaGetLastError();
        }
    }
    if (!g_pre_pool || g_pre_used + need > g_pre_cap || g_pre_n + (two ? 2 : 1) > 256) return false;
    uint8_t* a = g_pre_pool + g_pre_used; g_pre_used += bytes;
    uint8_t* b = two ? g_pre_pool + g_pre_used : nullptr; if (two) g_pre_used += bytes;
    const int64_t chunks_per_row = K / 8;
    const int64_t total = (int64_t) rows * chunks_per_row;
    const unsigned blocks = (unsigned) std::min<int64_t>(65535, (total + 511) / 512);
    const uint8_t* w0 = static_cast<const uint8_t*>(p0);
    const uint8_t* sc0 = w0 + basalt::kernels::nvfp4p::scale_offset(rows, (int) K);
    predecode_w_f8_tiled_kernel<<<blocks, 512, 0, (cudaStream_t) stream>>>(w0, sc0, rows, (int) K, a, tiled0);
    if (two) {
        const uint8_t* w1 = static_cast<const uint8_t*>(p1);
        const uint8_t* sc1 = w1 + basalt::kernels::nvfp4p::scale_offset(rows, (int) K);
        predecode_w_f8_tiled_kernel<<<blocks, 512, 0, (cudaStream_t) stream>>>(w1, sc1, rows, (int) K, b, tiled1);
    }
    if (!e0) { g_pre_entries[g_pre_n] = {p0, a}; e0 = &g_pre_entries[g_pre_n++]; }
    if (two && !e1) { g_pre_entries[g_pre_n] = {p1, b}; e1 = &g_pre_entries[g_pre_n++]; }
    *d0 = e0->dev; if (two) *d1 = e1->dev;
    return true;
}

// separate ADD flag via MODE 6 for plain add float
template <int MODE>
void launch_prod(ProdArgs<MODE>& p, void* stream) {
    constexpr bool SWIGLU = (MODE >= 3 && MODE <= 5);
    static const int nodec_env = std::getenv("BASALT_NODEC") ? 1 : 0;
    p.nodec = nodec_env;
    static const int prew_env = std::getenv("BASALT_PREW") ? std::atoi(std::getenv("BASALT_PREW")) : -1;
    const int prew = prew_env >= 0 ? (prew_env ? 1 : 0) : 0;
    p.prew = prew;
    static const int fp8_env = std::getenv("BASALT_FP8") ? std::atoi(std::getenv("BASALT_FP8")) : 1;
    const dim3 grid((unsigned) ((p.tokens + 255) / 256), (unsigned) (p.rows / 64));
    if (fp8_env) {
        if (!g_fp8_lut_ready) {
            init_fp8_lut_kernel<<<16, 256, 0, (cudaStream_t) stream>>>();
            g_fp8_lut_ready = true;
        }
        const size_t an8 = (size_t) p.tokens * (size_t) p.K;
        ensure_ws_u8(g_ws_a_f8, g_ws_a_f8_cap, an8, "fp8 activation");
        {
            const int64_t total = (int64_t) p.tokens * (int64_t) (p.K / 8);
            const unsigned blocks = (unsigned) std::min<int64_t>(65535, (total + 511) / 512);
            predecode_act_f8_kernel<<<blocks, 512, 0, (cudaStream_t) stream>>>(
                static_cast<const uint8_t*>(p.act),
                static_cast<const uint8_t*>(p.act) + (size_t) p.tokens * (size_t) (p.K / 2), p.tokens, (int) p.K, g_ws_a_f8);
        }
        p.act_h = reinterpret_cast<const uint16_t*>(g_ws_a_f8);
        bool pre_hit = false;
        static const bool no_pcache = std::getenv("BASALT_PRE_CACHE") && std::atoi(std::getenv("BASALT_PRE_CACHE")) == 0;
        if (!prew && !no_pcache && p.tokens >= 512 && (p.rows >= 10000 || p.K >= 10000)) {
            uint8_t* d0 = nullptr; uint8_t* d1 = nullptr;
            const bool two = SWIGLU;
            if (pre_pair(p.w0, SWIGLU ? p.w1 : p.w0, p.rows, p.K, p.tiled0, SWIGLU ? p.tiled1 : 0, two, &d0, &d1, stream)) {
                p.prew = 1;
                p.w0_h = reinterpret_cast<const uint16_t*>(d0);
                if (SWIGLU) p.w1_h = reinterpret_cast<const uint16_t*>(d1);
                pre_hit = true;
            }
        }
        if (pre_hit) {
        } else if (prew) {
            const size_t wneed = (size_t) p.rows * (size_t) p.K;
            ensure_ws_u8(g_ws_w0_f8, g_ws_w0_f8_cap, wneed, "fp8 weights");
            const int64_t wtot = (int64_t) p.rows * (int64_t) (p.K / 8);
            const unsigned wblocks = (unsigned) std::min<int64_t>(65535, (wtot + 511) / 512);
            predecode_w_f8_kernel<<<wblocks, 512, 0, (cudaStream_t) stream>>>(
                static_cast<const uint8_t*>(p.w0),
                static_cast<const uint8_t*>(p.w0) + basalt::kernels::nvfp4p::scale_offset(p.rows, (int) p.K), p.rows, (int) p.K, g_ws_w0_f8,
                p.tiled0);
            p.w0_h = reinterpret_cast<const uint16_t*>(g_ws_w0_f8);
            if constexpr (SWIGLU) {
                ensure_ws_u8(g_ws_w1_f8, g_ws_w1_f8_cap, wneed, "fp8 weights up");
                predecode_w_f8_kernel<<<wblocks, 512, 0, (cudaStream_t) stream>>>(
                    static_cast<const uint8_t*>(p.w1),
                    static_cast<const uint8_t*>(p.w1) + basalt::kernels::nvfp4p::scale_offset(p.rows, (int) p.K), p.rows, (int) p.K, g_ws_w1_f8,
                    p.tiled1);
                p.w1_h = reinterpret_cast<const uint16_t*>(g_ws_w1_f8);
            }
        } else {
            p.w0_h = p.w1_h = nullptr;
        }
        if (p.prew && p.w0_h != nullptr)
            product_f8_kernel<MODE, true><<<grid, 512, 0, (cudaStream_t) stream>>>(p);
        else
            product_f8_kernel<MODE, false><<<grid, 512, 0, (cudaStream_t) stream>>>(p);
        return;
    }
    // FP16 path: predecode activations once, weights inline (optional predecode via BASALT_PREW).
    const size_t aneed = (size_t) p.tokens * (size_t) p.K * sizeof(uint16_t);
    ensure_ws(g_ws_a, g_ws_a_cap, aneed, "activation");
    p.act_h = g_ws_a;
    {
        const int64_t total = (int64_t) p.tokens * (int64_t) (p.K / 8);
        const unsigned blocks = (unsigned) std::min<int64_t>(65535, (total + 511) / 512);
        predecode_act_kernel<<<blocks, 512, 0, (cudaStream_t) stream>>>(
            static_cast<const uint8_t*>(p.act),
            static_cast<const uint8_t*>(p.act) + (size_t) p.tokens * (size_t) (p.K / 2), p.tokens, (int) p.K, g_ws_a);
    }
    if (prew) {
        const size_t wneed = (size_t) p.rows * (size_t) p.K * sizeof(uint16_t);
        ensure_ws(g_ws_w0, g_ws_w0_cap, wneed, "weights");
        const int64_t wtot = (int64_t) p.rows * (int64_t) (p.K / 8);
        const unsigned wblocks = (unsigned) std::min<int64_t>(65535, (wtot + 511) / 512);
        predecode_w_kernel<<<wblocks, 512, 0, (cudaStream_t) stream>>>(
            static_cast<const uint8_t*>(p.w0),
            static_cast<const uint8_t*>(p.w0) + (size_t) p.rows * (size_t) (p.K / 2), p.rows, (int) p.K, g_ws_w0,
            p.tiled0);
        p.w0_h = g_ws_w0;
        if constexpr (SWIGLU) {
            ensure_ws(g_ws_w1, g_ws_w1_cap, wneed, "weights up");
            predecode_w_kernel<<<wblocks, 512, 0, (cudaStream_t) stream>>>(
                static_cast<const uint8_t*>(p.w1),
                static_cast<const uint8_t*>(p.w1) + (size_t) p.rows * (size_t) (p.K / 2), p.rows, (int) p.K, g_ws_w1,
                p.tiled1);
            p.w1_h = g_ws_w1;
        }
    } else {
        p.w0_h = p.w1_h = nullptr;
    }
    product_kernel<MODE><<<grid, 512, 0, (cudaStream_t) stream>>>(p);
}

}  // namespace

size_t act_bytes(int64_t rows, int64_t cols) {
    const int64_t prow = (rows + 255) / 256 * 256;
    return (size_t) rows * (size_t) (cols / 2) + (size_t) prow * (size_t) (cols / 16);
}

void quantize(const float* x, int64_t rows, int64_t cols, int64_t ld, void* act, float* gs, void* stream) {
    if (rows <= 0) return;
    uint8_t* codes = (uint8_t*) act;
    uint8_t* scales = codes + (size_t) rows * (size_t) (cols / 2);
    const int64_t padded = (rows + kBT - 1) / kBT * kBT;
    const unsigned grid = (unsigned) ((padded + 7) / 8);
    quantize_kernel<false, false, false, false, false, false><<<grid, 256, 0, (cudaStream_t) stream>>>(
        x, codes, scales, gs, (int) cols, ld, rows, padded, nullptr, 0.f, nullptr, nullptr, nullptr);
}
void quantize_static(const float* x, int64_t rows, int64_t cols, int64_t ld, const float* input_scale, void* act,
                     float* gs, void* stream) {
    if (rows <= 0) return;
    uint8_t* codes = (uint8_t*) act;
    uint8_t* scales = codes + (size_t) rows * (size_t) (cols / 2);
    const int64_t padded = (rows + kBT - 1) / kBT * kBT;
    const unsigned grid = (unsigned) ((padded + 7) / 8);
    quantize_kernel<false, false, false, false, false, true><<<grid, 256, 0, (cudaStream_t) stream>>>(
        x, codes, scales, gs, (int) cols, ld, rows, padded, nullptr, 0.f, nullptr, nullptr, input_scale);
}
void rms_norm_quantize_static(const float* x, const float* w, float eps, int64_t rows, int64_t cols,
                              const float* input_scale, void* act, float* gs, void* stream) {
    if (rows <= 0) return;
    uint8_t* codes = (uint8_t*) act;
    uint8_t* scales = codes + (size_t) rows * (size_t) (cols / 2);
    const int64_t padded = (rows + kBT - 1) / kBT * kBT;
    const unsigned grid = (unsigned) ((padded + 7) / 8);
    quantize_kernel<true, false, false, false, false, true><<<grid, 256, 0, (cudaStream_t) stream>>>(
        x, codes, scales, gs, (int) cols, cols, rows, padded, w, eps, nullptr, nullptr, input_scale);
}
void quantize_amax(const uint16_t* x, const float* rowmax, int64_t rows, int64_t cols, int64_t ld, void* act,
                   float* gs, void* stream) {
    if (rows <= 0) return;
    uint8_t* codes = (uint8_t*) act;
    uint8_t* scales = codes + (size_t) rows * (size_t) (cols / 2);
    const int64_t padded = (rows + kBT - 1) / kBT * kBT;
    const unsigned grid = (unsigned) ((padded + 7) / 8);
    quantize_kernel<false, true, true, false, false, false><<<grid, 256, 0, (cudaStream_t) stream>>>(
        x, codes, scales, gs, (int) cols, ld, rows, padded, nullptr, 0.f, nullptr, rowmax, nullptr);
}
void rms_norm_quantize(const float* x, const float* w, float eps, int64_t rows, int64_t cols, void* act, float* gs,
                       float* xn, void* stream) {
    if (rows <= 0) return;
    uint8_t* codes = (uint8_t*) act;
    uint8_t* scales = codes + (size_t) rows * (size_t) (cols / 2);
    const int64_t padded = (rows + kBT - 1) / kBT * kBT;
    const unsigned grid = (unsigned) ((padded + 7) / 8);
    quantize_kernel<true, false, false, true, false, false><<<grid, 256, 0, (cudaStream_t) stream>>>(
        x, codes, scales, gs, (int) cols, cols, rows, padded, w, eps, xn, nullptr, nullptr);
}
void rms_norm_quantize(const uint16_t* x, const float* w, float eps, int64_t rows, int64_t cols, void* act, float* gs,
                       uint16_t* xn, void* stream) {
    if (rows <= 0) return;
    uint8_t* codes = (uint8_t*) act;
    uint8_t* scales = codes + (size_t) rows * (size_t) (cols / 2);
    const int64_t padded = (rows + kBT - 1) / kBT * kBT;
    const unsigned grid = (unsigned) ((padded + 7) / 8);
    quantize_kernel<true, false, true, false, true, false><<<grid, 256, 0, (cudaStream_t) stream>>>(
        x, codes, scales, gs, (int) cols, cols, rows, padded, w, eps, xn, nullptr, nullptr);
}

void product(const void* w, const float* w_scale, int64_t rows, int64_t K, const void* act, const float* gs,
             int64_t tokens, float* dst, int64_t ld, bool add, void* stream, bool tiled) {
    if (tokens <= 0) return;
    if (add) {
        // MODE 6: float add
        ProdArgs<6> p{};
        p.w0 = w; p.ws0 = w_scale; p.act = act; p.gs = gs; p.K = K; p.rows = (int) rows; p.tokens = (int) tokens;
        p.ld = (int) ld; p.dst_f = dst; p.tiled0 = tiled ? 1 : 0; p.tiled1 = p.tiled0;
        launch_prod(p, stream);
    } else {
        ProdArgs<0> p{};
        p.w0 = w; p.ws0 = w_scale; p.act = act; p.gs = gs; p.K = K; p.rows = (int) rows; p.tokens = (int) tokens;
        p.ld = (int) ld; p.dst_f = dst; p.tiled0 = tiled ? 1 : 0; p.tiled1 = p.tiled0;
        launch_prod(p, stream);
    }
}
void product_bf16(const void* w, const float* w_scale, int64_t rows, int64_t K, const void* act, const float* gs,
                  int64_t tokens, uint16_t* dst, int64_t ld, void* stream, bool tiled) {
    if (tokens <= 0) return;
    ProdArgs<1> p{};
    p.w0 = w; p.ws0 = w_scale; p.act = act; p.gs = gs; p.K = K; p.rows = (int) rows; p.tokens = (int) tokens;
    p.ld = (int) ld; p.dst_bf = dst; p.tiled0 = tiled ? 1 : 0; p.tiled1 = p.tiled0;
    launch_prod(p, stream);
}
void product_add_bf16(const void* w, const float* w_scale, int64_t rows, int64_t K, const void* act, const float* gs,
                      int64_t tokens, uint16_t* dst, int64_t ld, void* stream, bool tiled) {
    if (tokens <= 0) return;
    ProdArgs<2> p{};
    p.w0 = w; p.ws0 = w_scale; p.act = act; p.gs = gs; p.K = K; p.rows = (int) rows; p.tokens = (int) tokens;
    p.ld = (int) ld; p.dst_bf = dst; p.tiled0 = tiled ? 1 : 0; p.tiled1 = p.tiled0;
    launch_prod(p, stream);
}
void swiglu(const void* w_gate, const void* w_up, const float* s_gate, const float* s_up, int64_t rows, int64_t K,
            const void* act, const float* gs, int64_t tokens, uint16_t* dst, int64_t ld, void* stream, float* amax,
            bool tiled) {
    if (tokens <= 0) return;
    if (amax) cudaMemsetAsync(amax, 0, (size_t) tokens * 4, (cudaStream_t) stream);
    ProdArgs<3> p{};
    p.w0 = w_gate; p.w1 = w_up; p.ws0 = s_gate; p.ws1 = s_up; p.act = act; p.gs = gs; p.K = K; p.rows = (int) rows;
    p.tokens = (int) tokens; p.ld = (int) ld; p.dst_bf = dst; p.amax = amax;
    p.tiled0 = p.tiled1 = tiled ? 1 : 0;
    launch_prod(p, stream);
}
void swiglu_f32(const void* w_gate, const void* w_up, const float* s_gate, const float* s_up, int64_t rows, int64_t K,
                const void* act, const float* gs, int64_t tokens, float* dst, int64_t ld, void* stream, bool tiled) {
    if (tokens <= 0) return;
    ProdArgs<4> p{};
    p.w0 = w_gate; p.w1 = w_up; p.ws0 = s_gate; p.ws1 = s_up; p.act = act; p.gs = gs; p.K = K; p.rows = (int) rows;
    p.tokens = (int) tokens; p.ld = (int) ld; p.dst_f = dst; p.tiled0 = p.tiled1 = tiled ? 1 : 0;
    launch_prod(p, stream);
}
void swiglu_quantize_static(const void* w_gate, const void* w_up, const float* s_gate, const float* s_up, int64_t rows,
                            int64_t K, const void* act, const float* gs, int64_t tokens, const float* input_scale,
                            void* out, float* out_gs, void* stream, bool tiled) {
    if (tokens <= 0) return;
    ProdArgs<5> p{};
    p.w0 = w_gate; p.w1 = w_up; p.ws0 = s_gate; p.ws1 = s_up; p.act = act; p.gs = gs; p.K = K; p.rows = (int) rows;
    p.tokens = (int) tokens; p.input_scale = input_scale; p.q_codes = (uint8_t*) out;
    p.q_scales = p.q_codes + (size_t) tokens * (size_t) (rows / 2); p.q_gs = out_gs;
    p.tiled0 = p.tiled1 = tiled ? 1 : 0;
    launch_prod(p, stream);
}


void product_bf16act(const void* w, const float* w_scale, int64_t rows, int64_t K, const uint16_t* act, int64_t tokens,
                     float* y, int64_t ld, void* stream, bool tiled) {
    if (tokens <= 0) return;
    const dim3 grid((unsigned) ((tokens + 255) / 256), (unsigned) (rows / 64));
    product_bf16act_kernel<<<grid, 512, 0, (cudaStream_t) stream>>>(static_cast<const uint8_t*>(w), act, w_scale,
                                                                   (int) rows, (int) K, (int) tokens, y, (int) ld,
                                                                   tiled ? 1 : 0);
}
}  // namespace basalt::prefill::fp4_dense
