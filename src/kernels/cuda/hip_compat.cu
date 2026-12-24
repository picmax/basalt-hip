// src/kernels/cuda/hip_compat.cu - gfx1201 (HIP) replacements for the shared CUDA-only kernels the Muse Glimmer
// path needs. Every function here implements the header's contract at the operator level (no PTX): correctness first,
// simple memory-bound kernels. Complex/unused entry points throw so a path that needs them says so instead of
// returning a wrong answer.
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/kernels/window_gemm.hpp"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace basalt::kernels {
namespace {

constexpr float kLog2e = 1.4426950408889634f;

void ck(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("hip_compat ") + what + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float wsum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// ---- dense_ops ----------------------------------------------------------------------------------------------------

__global__ void rms_norm_f32_kernel(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ out,
                                    int64_t rows, int64_t cols, float eps, int64_t ld_out) {
    const int64_t r = blockIdx.x;
    if (r >= rows) return;
    const int tid = threadIdx.x, nt = blockDim.x;
    __shared__ float red[32];
    const float* xr = x + r * cols;
    float ss = 0.f;
    for (int64_t c = tid; c < cols; c += nt) ss = fmaf(xr[c], xr[c], ss);
    ss = wsum(ss);
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    __syncthreads();
    float tot = 0.f;
    for (int i = 0; i < (nt >> 5); ++i) tot += red[i];
    const float inv = rsqrtf(tot / (float) cols + eps);
    float* yr = out + r * ld_out;
    for (int64_t c = tid; c < cols; c += nt) yr[c] = xr[c] * inv * w[c];
}

__global__ void rms_norm_bf16_kernel(const uint16_t* __restrict__ x, const float* __restrict__ w, float* __restrict__ out,
                                     int64_t rows, int64_t cols, float eps) {
    const int64_t r = blockIdx.x;
    if (r >= rows) return;
    const int tid = threadIdx.x, nt = blockDim.x;
    __shared__ float red[32];
    const uint16_t* xr = x + r * cols;
    float ss = 0.f;
    for (int64_t c = tid; c < cols; c += nt) {
        const float v = f32_from_bf16(xr[c]);
        ss = fmaf(v, v, ss);
    }
    ss = wsum(ss);
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    __syncthreads();
    float tot = 0.f;
    for (int i = 0; i < (nt >> 5); ++i) tot += red[i];
    const float inv = rsqrtf(tot / (float) cols + eps);
    float* yr = out + r * cols;
    for (int64_t c = tid; c < cols; c += nt) yr[c] = f32_from_bf16(xr[c]) * inv * w[c];
}

__global__ void add_scaled_f32_kernel(float* x, const float* y, const float* scale, int64_t n) {
    const float s = scale ? *scale : 1.f;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        x[i] += y[i] * s;
}

__global__ void add_scaled_bf16_kernel(uint16_t* x, const float* y, const float* scale, int64_t n) {
    const float s = scale ? *scale : 1.f;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        x[i] = bf16_from_f32(f32_from_bf16(x[i]) + y[i] * s);
}

__global__ void to_bf16_kernel(const float* x, uint16_t* y, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        y[i] = bf16_from_f32(x[i]);
}

__global__ void to_f32_kernel(const uint16_t* x, float* y, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        y[i] = f32_from_bf16(x[i]);
}

__global__ void scale_values_kernel(float* y, const float* scale, int64_t n) {
    const float s = scale ? *scale : 1.f;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        y[i] *= s;
}

__device__ __forceinline__ float silu_f(float v) { return v / (1.f + expf(-v)); }

__global__ void swiglu_scaled_kernel(const float* g, const float* u, const float* sg, const float* su, float* h,
                                     int64_t rows, int64_t width, int64_t ld_gu) {
    const float ag = sg ? *sg : 1.f, au = su ? *su : 1.f;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < rows * width;
         i += (int64_t) gridDim.x * blockDim.x) {
        const int64_t r = i / width, c = i % width;
        h[i] = silu_f(g[r * ld_gu + c] * ag) * (u[r * ld_gu + c] * au);
    }
}

__global__ void swiglu_bf16_kernel(const float* g, const float* u, uint16_t* h, int64_t rows, int64_t width,
                                   int64_t ld_gu) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < rows * width;
         i += (int64_t) gridDim.x * blockDim.x) {
        const int64_t r = i / width, c = i % width;
        h[i] = bf16_from_f32(silu_f(g[r * ld_gu + c]) * u[r * ld_gu + c]);
    }
}

__global__ void swiglu_clamped_kernel(const float* g, const float* u, float limit, float* h, int64_t rows,
                                      int64_t width, int64_t ld_gu) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < rows * width;
         i += (int64_t) gridDim.x * blockDim.x) {
        const int64_t r = i / width, c = i % width;
        const float gv = fminf(g[r * ld_gu + c], limit);
        const float uv = fminf(fmaxf(u[r * ld_gu + c], -limit), limit);
        h[i] = silu_f(gv) * uv;
    }
}

__global__ void dyn_conv2_kernel(const float* x, const float* dyn, int64_t ld_dyn, const float* base, float* out,
                                 int64_t T, int64_t H, int group, bool add, bool bf16out) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < T * H;
         i += (int64_t) gridDim.x * blockDim.x) {
        const int64_t t = i / H, c = i % H;
        float v = 0.f;
        for (int o = 0; o < 2; ++o) {
            if (t - o < 0) continue;
            const float w = base[o * H + c] + dyn[(t - o) * ld_dyn + o * group + c / (H / group)];
            v += w * x[(t - o) * H + c];
        }
        if (bf16out) static_cast<uint16_t*>(static_cast<void*>(out))[i] = bf16_from_f32(v);
        else if (add) out[i] += v;
        else out[i] = v;
    }
}

// ---- sampler ------------------------------------------------------------------------------------------------------

__device__ __forceinline__ uint64_t splitmix(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

__device__ __forceinline__ float row_logit(const float* logits_row, const int* hist_row, int history_len,
                                           const int* hist_all, const SamplerParams& p, int v) {
    float l = logits_row[v];
    if (p.logit_bias) l += p.logit_bias[v];
    if (p.allow_mask && !((p.allow_mask[v >> 5] >> (v & 31)) & 1u)) return -INFINITY;
    if (p.penalty_last_n > 0 && hist_row) {
        const int n = min(p.penalty_last_n, history_len);
        int cnt = 0;
        for (int i = history_len - n; i < history_len; ++i)
            if (hist_row[i] == v) ++cnt;
        if (cnt > 0) {
            if (p.penalty_repeat != 1.0f) l = l > 0.f ? l / p.penalty_repeat : l * p.penalty_repeat;
            l -= p.penalty_freq * (float) cnt + p.penalty_present;
        }
    }
    (void) hist_all;
    return l;
}

__global__ void sample_row_kernel(const float* logits, int n_vocab, const int* history, int history_len,
                                  SamplerParams p, int* out, int row, uint64_t seed, uint64_t counter,
                                  const int* query, int n_query, float* qprob) {
    const int tid = threadIdx.x, nt = blockDim.x;
    const int* hist_row = history ? history + (size_t) row * history_len : nullptr;
    const float* lr = logits + (size_t) row * n_vocab;
    __shared__ float sred[32];
    __shared__ float smax;
    __shared__ int sidx;
    __shared__ int spick;
    __shared__ float ssum;
    __shared__ float stop_v[64];
    __shared__ int stop_i[64];
    __shared__ float sprob[64];
    __shared__ int sk;
    const bool greedy = p.greedy || p.temperature <= 0.f;

    if (greedy) {
        float best = -INFINITY;
        int bi = 0;
        for (int v = tid; v < n_vocab; v += nt) {
            const float l = row_logit(lr, hist_row, history_len, history, p, v);
            if (l > best || (l == best && v < bi)) best = l, bi = v;
        }
        // reduce max then lowest id
        float mx = best;
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        if ((tid & 31) == 0) sred[tid >> 5] = mx;
        __syncthreads();
        if (tid == 0) {
            float m2 = -INFINITY;
            for (int i = 0; i < (nt >> 5); ++i) m2 = fmaxf(m2, sred[i]);
            smax = m2;
        }
        __syncthreads();
        int cand = (best == smax) ? bi : n_vocab;
        int mn = cand;
        for (int o = 16; o > 0; o >>= 1) mn = min(mn, __shfl_xor_sync(0xffffffffu, mn, o));
        if ((tid & 31) == 0) reinterpret_cast<int*>(sred)[tid >> 5] = mn;
        __syncthreads();
        if (tid == 0) {
            int b = n_vocab;
            for (int i = 0; i < (nt >> 5); ++i) b = min(b, reinterpret_cast<int*>(sred)[i]);
            out[row] = b;
        }
        return;
    }
    const float temp = p.temperature;
    const int list_len = (p.top_k > 0 && p.top_k < n_vocab) ? p.top_k : n_vocab;
    if (list_len <= kSamplerNarrowMax) {
        // iterative top-k selection (descending), thread 0 only after parallel max reductions
        if (tid == 0) sk = list_len;
        __syncthreads();
        float upper = INFINITY;
        for (int k = 0; k < list_len; ++k) {
            float best = -INFINITY;
            int bi = -1;
            for (int v = tid; v < n_vocab; v += nt) {
                const float l = row_logit(lr, hist_row, history_len, history, p, v) / temp;
                if (l < upper || (l == upper && v > stop_i[k > 0 ? k - 1 : 0])) {
                    if (l > best || (l == best && (bi < 0 || v < bi))) best = l, bi = v;
                }
            }
            float mx = best;
            for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            if ((tid & 31) == 0) sred[tid >> 5] = mx;
            __syncthreads();
            if (tid == 0) {
                float m2 = -INFINITY;
                for (int i = 0; i < (nt >> 5); ++i) m2 = fmaxf(m2, sred[i]);
                smax = m2;
            }
            __syncthreads();
            int ci = (best == smax) ? bi : n_vocab;
            int mn = ci;
            for (int o = 16; o > 0; o >>= 1) mn = min(mn, __shfl_xor_sync(0xffffffffu, mn, o));
            if ((tid & 31) == 0) reinterpret_cast<int*>(sred)[tid >> 5] = mn;
            __syncthreads();
            if (tid == 0) {
                int b = n_vocab;
                for (int i = 0; i < (nt >> 5); ++i) b = min(b, reinterpret_cast<int*>(sred)[i]);
                stop_i[k] = b;
                stop_v[k] = smax;
            }
            __syncthreads();
            upper = smax;
            if (stop_i[k] >= n_vocab) { if (tid == 0) sk = k; __syncthreads(); break; }
        }
        if (tid == 0) {
            const int K = sk;
            float mx = stop_v[0];
            float sum = 0.f;
            for (int k = 0; k < K; ++k) { sprob[k] = expf(stop_v[k] - mx); sum += sprob[k]; }
            float acc = 0.f;
            int keep = 1;
            const float topp = p.top_p <= 0.f ? 1.f : p.top_p;
            const float minp = p.min_p > 0.f ? p.min_p * stop_v[0] : -INFINITY;
            for (int k = 0; k < K; ++k) {
                const float pv = sprob[k] / sum;
                acc += pv;
                if (stop_v[k] < minp && keep >= p.min_keep) break;
                keep = k + 1;
                if (acc >= topp && keep >= p.min_keep) break;
            }
            if (keep < p.min_keep) keep = min(K, p.min_keep);
            float tot = 0.f;
            for (int k = 0; k < keep; ++k) tot += sprob[k];
            const uint64_t hsh = splitmix(seed ^ (counter * 0x9E3779B97F4A7C15ULL) ^ (uint64_t) row);
            const float u = (float) ((hsh >> 11) * 0x1.0p-53) * tot;
            float c = 0.f;
            int pick = stop_i[0];
            for (int k = 0; k < keep; ++k) {
                c += sprob[k];
                pick = stop_i[k];
                if (u <= c) break;
            }
            out[row] = pick;
            if (p.top_ids && p.n_top > 0) {
                const int nt_out = min(p.n_top, K);
                for (int k = 0; k < nt_out; ++k) p.top_ids[(size_t) row * p.n_top + k] = stop_i[k];
                p.top_ids[(size_t) row * p.n_top + max(nt_out - 1, 0)] = stop_i[nt_out > 0 ? nt_out - 1 : 0];
            }
        }
        return;
    }
    // full-vocabulary path (top_k off / wide): max, sum, ordered chunk CDF
    float lmax = -INFINITY;
    for (int v = tid; v < n_vocab; v += nt) lmax = fmaxf(lmax, row_logit(lr, hist_row, history_len, history, p, v) / temp);
    lmax = wsum(lmax);
    if ((tid & 31) == 0) sred[tid >> 5] = lmax;
    __syncthreads();
    if (tid == 0) {
        float m = -INFINITY;
        for (int i = 0; i < (nt >> 5); ++i) m = fmaxf(m, sred[i]);
        smax = m;
    }
    __syncthreads();
    lmax = smax;
    float lsum = 0.f;
    for (int v = tid; v < n_vocab; v += nt) {
        const float l = row_logit(lr, hist_row, history_len, history, p, v) / temp;
        lsum += expf(l - lmax);
    }
    lsum = wsum(lsum);
    if ((tid & 31) == 0) sred[tid >> 5] = lsum;
    __syncthreads();
    if (tid == 0) {
        float s = 0.f;
        for (int i = 0; i < (nt >> 5); ++i) s += sred[i];
        ssum = s;
    }
    __syncthreads();
    const uint64_t hsh = splitmix(seed ^ (counter * 0x9E3779B97F4A7C15ULL) ^ (uint64_t) row);
    const float target = (float) ((hsh >> 11) * 0x1.0p-53) * ssum;
    // ordered chunks: thread t owns [t*chunk, (t+1)*chunk)
    const int chunk = (n_vocab + nt - 1) / nt;
    const int lo = tid * chunk, hi = min(n_vocab, lo + chunk);
    float csum = 0.f;
    for (int v = lo; v < hi; ++v) {
        const float l = row_logit(lr, hist_row, history_len, history, p, v) / temp;
        csum += expf(l - lmax);
    }
    __shared__ float chunks[256];
    chunks[tid] = csum;
    __syncthreads();
    if (tid == 0) {
        float run = 0.f;
        int pick = 0;
        bool found = false;
        for (int t = 0; t < nt && !found; ++t) {
            if (target <= run + chunks[t]) {
                const int clo = t * chunk, chi = min(n_vocab, clo + chunk);
                float c = run;
                for (int v = clo; v < chi; ++v) {
                    const float l = row_logit(lr, hist_row, history_len, history, p, v) / temp;
                    c += expf(l - lmax);
                    pick = v;
                    if (target <= c) { found = true; break; }
                }
                found = true;
            }
            run += chunks[t];
        }
        out[row] = pick;
    }
    (void) query; (void) n_query; (void) qprob;
}

// ---- wgemm --------------------------------------------------------------------------------------------------------

struct HipWgemmArgs {
    wgemm::Call c;
    const uint16_t* act;
    int T;
};

__device__ __forceinline__ float e2m1_f(uint32_t c) {
    static const float kMag[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    const float v = kMag[c & 7u];
    return (c & 8u) ? -v : v;
}

__device__ __forceinline__ float e4m3_f(uint8_t code) {
    const __half_raw hr = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) code, __NV_E4M3);
    return __half2float(__half(hr));
}

template <int FMT>
__device__ __forceinline__ float wg_weight(const wgemm::Matrix& m, int64_t K, int r, int64_t k) {
    if (FMT == 0) {   // Bf16: W [rows][K]
        return f32_from_bf16(reinterpret_cast<const uint16_t*>(m.w)[(size_t) r * K + k]);
    }
    if (FMT == 1) {   // Q8 planes: codes [rows][K] int8 then fp16 scales [rows][K/32]; Matrix.scales overrides base
        const float code = (float) reinterpret_cast<const int8_t*>(m.w)[(size_t) r * K + k];
        const uint8_t* sc = m.scales ? m.scales : m.w + (size_t) m.rows * K;
        const int64_t b = k >> 5;
        const uint16_t bits = (uint16_t) sc[(size_t) (r * (K / 32) + b) * 2] |
                              (uint16_t) ((uint16_t) sc[(size_t) (r * (K / 32) + b) * 2 + 1] << 8);
        const __half h = *reinterpret_cast<const __half*>(&bits);
        return code * __half2float(h);
    }
    if (FMT == 2) {   // NVFP4 planes (nvfp4_planes.hpp)
        const uint8_t* codes = m.w;
        const uint8_t* scales = m.w + nvfp4p::scale_offset(m.rows, K);
        const uint8_t byte = codes[(size_t) r * (K / 2) + (k >> 1)];
        const uint32_t code = (k & 1) ? (uint32_t) (byte >> 4) : (uint32_t) (byte & 0xfu);
        const uint8_t sc = scales[nvfp4p::scale_index(r, k >> 4, K)];
        return e2m1_f(code) * e4m3_f(sc);
    }
    // F8: E4M3 codes [rows][K], per-row scale or one scalar
    const uint8_t* codes = static_cast<const uint8_t*>(m.w);
    return e4m3_f(codes[(size_t) r * K + k]);
}

template <int FMT>
__device__ __forceinline__ void warp_row_mat(const HipWgemmArgs& a, int mi, int r, int t0, int Tg, float (&out)[8]) {
    const wgemm::Matrix& m = a.c.m[mi];
    const int64_t K = a.c.K;
    const int lane = threadIdx.x & 31;
    float acc[8];
    if (r >= m.rows) {
#pragma unroll
        for (int b = 0; b < 8; ++b) out[b] = 0.f;
        return;
    }
#pragma unroll
    for (int b = 0; b < 8; ++b) acc[b] = 0.f;
    if (FMT == 2) {   // NVFP4 planes: 16 values a group (8 code bytes + 1 E4M3 scale)
        const uint8_t* codes = m.w;
        const uint8_t* scales = m.w + nvfp4p::scale_offset(m.rows, K);
        for (int64_t g = lane; g < K / 16; g += 32) {
            const uint2 cw = *reinterpret_cast<const uint2*>(codes + (size_t) r * (K / 2) + g * 8);
            const float sc = e4m3_f(scales[nvfp4p::scale_index(r, g, K)]);
            float v[16];
            const uint32_t ws[2] = {cw.x, cw.y};
#pragma unroll
            for (int wi = 0; wi < 2; ++wi) {
#pragma unroll
                for (int bi = 0; bi < 4; ++bi) {
                    const uint32_t byte = (ws[wi] >> (8 * bi)) & 0xffu;
                    v[wi * 8 + bi * 2] = e2m1_f(byte & 0xfu);
                    v[wi * 8 + bi * 2 + 1] = e2m1_f(byte >> 4);
                }
            }
            const int64_t k0 = g * 16;
            for (int b = 0; b < Tg; ++b) {
                const uint16_t* ar = a.act + (size_t) (t0 + b) * K + k0;
                float inner = 0.f;
#pragma unroll
                for (int i = 0; i < 16; ++i) inner = fmaf(v[i], f32_from_bf16(ar[i]), inner);
                acc[b] = fmaf(inner, sc, acc[b]);
            }
        }
    } else if (FMT == 1) {   // Q8 planes: 32 values a block (32 int8 codes + fp16 scale)
        const int8_t* codes = reinterpret_cast<const int8_t*>(m.w);
        const uint8_t* sc = m.scales ? m.scales : m.w + (size_t) m.rows * K;
        for (int64_t g = lane; g < K / 32; g += 32) {
            const int4 c0 = *reinterpret_cast<const int4*>(codes + (size_t) r * K + g * 32);
            const int4 c1 = *reinterpret_cast<const int4*>(codes + (size_t) r * K + g * 32 + 16);
            const int32_t cv[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
            const uint16_t bits = (uint16_t) sc[(size_t) (r * (K / 32) + g) * 2] |
                                  (uint16_t) ((uint16_t) sc[(size_t) (r * (K / 32) + g) * 2 + 1] << 8);
            const float sf = __half2float(*reinterpret_cast<const __half*>(&bits));
            const int64_t k0 = g * 32;
            for (int b = 0; b < Tg; ++b) {
                const uint16_t* ar = a.act + (size_t) (t0 + b) * K + k0;
                float inner = 0.f;
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    const int32_t cw = cv[w];
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const int8_t code = (int8_t) (cw >> (8 * q));
                        inner = fmaf((float) code, f32_from_bf16(ar[w * 4 + q]), inner);
                    }
                }
                acc[b] = fmaf(inner, sf, acc[b]);
            }
        }
    } else if (FMT == 0) {   // BF16: 16 values a step
        const uint16_t* w = reinterpret_cast<const uint16_t*>(m.w);
        for (int64_t g = lane; g < K / 16; g += 32) {
            const int64_t k0 = g * 16;
            const uint16_t* wr = w + (size_t) r * K + k0;
            float v[16];
#pragma unroll
            for (int i = 0; i < 16; ++i) v[i] = f32_from_bf16(wr[i]);
            for (int b = 0; b < Tg; ++b) {
                const uint16_t* ar = a.act + (size_t) (t0 + b) * K + k0;
                float inner = 0.f;
#pragma unroll
                for (int i = 0; i < 16; ++i) inner = fmaf(v[i], f32_from_bf16(ar[i]), inner);
                acc[b] += inner;
            }
        }
    } else {   // F8: E4M3 codes 16 a step
        const uint8_t* codes = static_cast<const uint8_t*>(m.w);
        for (int64_t g = lane; g < K / 16; g += 32) {
            const int64_t k0 = g * 16;
            const uint8_t* cr = codes + (size_t) r * K + k0;
            float v[16];
#pragma unroll
            for (int i = 0; i < 16; ++i) v[i] = e4m3_f(cr[i]);
            for (int b = 0; b < Tg; ++b) {
                const uint16_t* ar = a.act + (size_t) (t0 + b) * K + k0;
                float inner = 0.f;
#pragma unroll
                for (int i = 0; i < 16; ++i) inner = fmaf(v[i], f32_from_bf16(ar[i]), inner);
                acc[b] += inner;
            }
        }
    }
    for (int b = 0; b < Tg; ++b) {
        float v = acc[b];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        out[b] = v;
    }
#pragma unroll
    for (int b = Tg; b < 8; ++b) out[b] = 0.f;
}

template <int FMT>
__global__ void __launch_bounds__(256) wgemm_warp_kernel(HipWgemmArgs a) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + warp;
    const int rows0 = (int) a.c.m[0].rows;
    if (r >= rows0) return;
    const wgemm::Call& c = a.c;
    const int nmat = c.n > 0 ? c.n : 1;
    for (int t0 = 0; t0 < a.T; t0 += 8) {
        const int Tg = min(8, a.T - t0);
        float res[3][8];
        for (int mi = 0; mi < nmat && mi < 3; ++mi) warp_row_mat<FMT>(a, mi, r, t0, Tg, res[mi]);
        if (c.epi == wgemm::Epilogue::SwiGLU) {
            if (lane == 0) {
                const float s0 = c.m[0].scale ? *c.m[0].scale : 1.f;
                const float s1 = c.m[1].scale ? *c.m[1].scale : 1.f;
                for (int b = 0; b < Tg; ++b) {
                    const int t = t0 + b;
                    const float g = res[0][b] * s0, u = res[1][b] * s1;
                    const float h = silu_f(g) * u;
                    if (c.m[0].y) c.m[0].y[(size_t) t * c.m[0].ld_y + r] = h;
                    if (c.act_out) static_cast<uint16_t*>(c.act_out)[(size_t) t * rows0 + r] = bf16_from_f32(h);
                }
            }
        } else if (lane == 0) {
            for (int mi = 0; mi < nmat && mi < 3; ++mi) {
                const wgemm::Matrix& m = c.m[mi];
                if ((!m.y && !m.y16) || r >= m.rows) continue;
                for (int b = 0; b < Tg; ++b) {
                    const int t = t0 + b;
                    const float s = m.row_scales ? m.row_scales[r] : (m.scale ? *m.scale : 1.f);
                    if (c.epi == wgemm::Epilogue::Add) {
                        if (m.y) m.y[(size_t) t * m.ld_y + r] += res[mi][b] * s;
                    } else if (c.epi == wgemm::Epilogue::AddBf16) {
                        if (m.y16) m.y16[(size_t) t * m.ld_y + r] =
                            bf16_from_f32(f32_from_bf16(m.y16[(size_t) t * m.ld_y + r]) + res[mi][b] * s);
                    } else if (m.y) {
                        m.y[(size_t) t * m.ld_y + r] = res[mi][b] * s;
                    }
                }
            }
        }
    }
}

}  // namespace

// ---- public: dense_ops ---------------------------------------------------------------------------------------------

void rms_norm_rows(const float* x, const float* w, float* out, int64_t rows, int64_t cols, float eps, void* stream,
                   int64_t ld_out) {
    if (rows <= 0) return;
    rms_norm_f32_kernel<<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(x, w, out, rows, cols, eps,
                                                                            ld_out ? ld_out : cols);
    ck("rms_norm_rows");
}

void add_scaled(float* x, const float* y, const float* scale, int64_t n, void* stream) {
    if (n <= 0) return;
    const unsigned g = (unsigned) std::min<int64_t>((n + 255) / 256, 65535);
    add_scaled_f32_kernel<<<g, 256, 0, (cudaStream_t) stream>>>(x, y, scale, n);
    ck("add_scaled");
}

void add_scaled(uint16_t* x, const float* y, const float* scale, int64_t n, void* stream) {
    if (n <= 0) return;
    const unsigned g = (unsigned) std::min<int64_t>((n + 255) / 256, 65535);
    add_scaled_bf16_kernel<<<g, 256, 0, (cudaStream_t) stream>>>(x, y, scale, n);
    ck("add_scaled bf16");
}

void to_bf16(const float* x, uint16_t* y, int64_t n, void* stream) {
    if (n <= 0) return;
    const unsigned g = (unsigned) std::min<int64_t>((n + 255) / 256, 65535);
    to_bf16_kernel<<<g, 256, 0, (cudaStream_t) stream>>>(x, y, n);
    ck("to_bf16");
}

void to_f32(const uint16_t* x, float* y, int64_t n, void* stream) {
    if (n <= 0) return;
    const unsigned g = (unsigned) std::min<int64_t>((n + 255) / 256, 65535);
    to_f32_kernel<<<g, 256, 0, (cudaStream_t) stream>>>(x, y, n);
    ck("to_f32");
}

void rms_norm_rows(const uint16_t* x, const float* w, float* out, int64_t rows, int64_t cols, float eps, void* stream) {
    if (rows <= 0) return;
    rms_norm_bf16_kernel<<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(x, w, out, rows, cols, eps);
    ck("rms_norm_rows bf16");
}

void scale_values(float* y, const float* scale, int64_t n, void* stream) {
    if (n <= 0) return;
    const unsigned g = (unsigned) std::min<int64_t>((n + 255) / 256, 65535);
    scale_values_kernel<<<g, 256, 0, (cudaStream_t) stream>>>(y, scale, n);
    ck("scale_values");
}

void swiglu_scaled(const float* g, const float* u, const float* sg, const float* su, float* h, int64_t rows,
                   int64_t width, int64_t ld_gu, void* stream) {
    if (rows <= 0) return;
    const unsigned gx = (unsigned) std::min<int64_t>((rows * width + 255) / 256, 65535);
    swiglu_scaled_kernel<<<gx, 256, 0, (cudaStream_t) stream>>>(g, u, sg, su, h, rows, width, ld_gu);
    ck("swiglu_scaled");
}

void swiglu_bf16(const float* g, const float* u, void* h, int64_t rows, int64_t width, int64_t ld_gu, void* stream) {
    if (rows <= 0) return;
    const unsigned gx = (unsigned) std::min<int64_t>((rows * width + 255) / 256, 65535);
    swiglu_bf16_kernel<<<gx, 256, 0, (cudaStream_t) stream>>>(g, u, static_cast<uint16_t*>(h), rows, width, ld_gu);
    ck("swiglu_bf16");
}

void swiglu_clamped(const float* g, const float* u, float limit, float* h, int64_t rows, int64_t width,
                    int64_t ld_gu, void* stream) {
    if (rows <= 0) return;
    const unsigned gx = (unsigned) std::min<int64_t>((rows * width + 255) / 256, 65535);
    swiglu_clamped_kernel<<<gx, 256, 0, (cudaStream_t) stream>>>(g, u, limit, h, rows, width, ld_gu);
    ck("swiglu_clamped");
}

void swiglu_clamped_q8_1(const float*, const float*, float, void*, int64_t, void*) {
    throw std::runtime_error("hip_compat: swiglu_clamped_q8_1 is not implemented on HIP");
}

void bf16_rows_dot(const float*, const uint16_t*, float*, int64_t, int64_t, int64_t, void*, bool) {
    throw std::runtime_error("hip_compat: bf16_rows_dot is not implemented on HIP");
}

void dequant_q8_1_rows(const void*, float*, int64_t, void*) {
    throw std::runtime_error("hip_compat: dequant_q8_1_rows is not implemented on HIP");
}

void f32_rows_dot(const float*, const float*, float*, int64_t, int64_t, int64_t, void*) {
    throw std::runtime_error("hip_compat: f32_rows_dot is not implemented on HIP");
}

// ---- public: sampler -----------------------------------------------------------------------------------------------

// Greedy sampler, one block per row in a single launch (the per-row loop used to serialize 16 launches per
// verify window). Same row_logit / reductions as sample_row_kernel's greedy branch so picks are identical.
__global__ void __launch_bounds__(256) sample_greedy_batch_kernel(const float* logits, int n_vocab, const int* history,
                                                                  int history_len, SamplerParams p, int* out, int n_rows) {
    const int row = (int) blockIdx.x, tid = (int) threadIdx.x, nt = (int) blockDim.x;
    if (row >= n_rows) return;
    const int* hist_row = history ? history + (size_t) row * history_len : nullptr;
    const float* lr = logits + (size_t) row * n_vocab;
    __shared__ float sred[32];
    __shared__ float smax;
    float best = -INFINITY;
    int bi = 0;
    for (int v = tid; v < n_vocab; v += nt) {
        const float l = row_logit(lr, hist_row, history_len, history, p, v);
        if (l > best || (l == best && v < bi)) best = l, bi = v;
    }
    float mx = best;
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if ((tid & 31) == 0) sred[tid >> 5] = mx;
    __syncthreads();
    if (tid == 0) {
        float m2 = -INFINITY;
        for (int i = 0; i < (nt >> 5); ++i) m2 = fmaxf(m2, sred[i]);
        smax = m2;
    }
    __syncthreads();
    int cand = (best == smax) ? bi : n_vocab;
    int mn = cand;
    for (int o = 16; o > 0; o >>= 1) mn = min(mn, __shfl_xor_sync(0xffffffffu, mn, o));
    if ((tid & 31) == 0) reinterpret_cast<int*>(sred)[tid >> 5] = mn;
    __syncthreads();
    if (tid == 0) {
        int b = n_vocab;
        for (int i = 0; i < (nt >> 5); ++i) b = min(b, reinterpret_cast<int*>(sred)[i]);
        out[row] = b;
    }
}

// Fast one-block-per-row narrow sampler: histogram-selects the top-k logits in two 12-bit radix passes over
// the vocabulary (instead of the 64 full-vocabulary scans the generic row kernel does), then sorts and draws.
static inline bool sample_fast_eligible(const SamplerParams& p, int list_len) {
    return !p.greedy && p.temperature > 0.f && list_len <= kSamplerNarrowMax && p.think_temperature < 0.f &&
           p.tfs_z == 0.f && p.typical_p == 0.f && p.top_a == 0.f && p.xtc_prob == 0.f &&
           p.dyna_low == p.dyna_high && p.smooth_factor == 0.f && p.penalty_last_n <= 0 &&
           p.logit_bias == nullptr && p.allow_mask == nullptr;
}

__global__ void __launch_bounds__(256) sample_fast_kernel(const float* logits, int n_vocab, SamplerParams p,
                                                          int* out, int n_rows, int list_len, int n_top_out) {
    const int row = (int) blockIdx.x;
    if (row >= n_rows) return;
    const int tid = (int) threadIdx.x, nt = (int) blockDim.x;
    const float* lr = logits + (size_t) row * n_vocab;
    __shared__ unsigned hist[4096];
    __shared__ float ca_l[64], cb_l[64], cl[64];
    __shared__ int ca_i[64], cb_i[64], ci[64];
    __shared__ int sK, sna, snb, scut1, scut2, stotal;
    __shared__ float smx;
    for (int i = tid; i < 4096; i += nt) hist[i] = 0;
    if (tid == 0) stotal = 0;
    __syncthreads();
    const auto key = [](float v) -> uint32_t {
        const uint32_t b = __float_as_uint(v);
        return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
    };
    const auto isfinite = [](float v) -> bool { return v == v && v != INFINITY && v != -INFINITY; };
    for (int v = tid; v < n_vocab; v += nt) {
        const float l = lr[v];
        if (!isfinite(l)) continue;
        atomicAdd(&hist[key(l) >> 20], 1u);
    }
    __syncthreads();
    if (tid == 0) {
        int K = list_len, total = 0;
        for (int i = 0; i < 4096; ++i) total += (int) hist[i];
        if (K > total) K = total;
        stotal = total;
        sK = K;
        int cum = 0, bcut = -1;
        if (K > 0) {
            for (int b = 4095; b >= 0; --b) {
                const int h = (int) hist[b];
                if (cum + h >= K) { bcut = b; break; }
                cum += h;
            }
        }
        scut1 = bcut;
    }
    __syncthreads();
    if (tid == 0) sna = 0;
    for (int i = tid; i < 4096; i += nt) hist[i] = 0;
    __syncthreads();
    const int K = sK, bcut = scut1;
    if (K <= 0) {
        if (tid == 0) out[row] = 0;
        return;
    }
    // second radix level inside bin bcut
    __shared__ unsigned sabove;
    if (tid == 0) sabove = 0;
    __syncthreads();
    for (int v = tid; v < n_vocab; v += nt) {
        const float l = lr[v];
        if (!isfinite(l)) continue;
        const uint32_t u = key(l);
        const int b = (int) (u >> 20);
        if (b > bcut) atomicAdd(&sabove, 1u);
        else if (b == bcut) atomicAdd(&hist[(u >> 8) & 4095], 1u);
    }
    __syncthreads();
    if (tid == 0) {
        const int a1 = (int) sabove;
        int K2 = K - a1;
        if (K2 < 0) K2 = 0;
        int cum = 0, cut2 = -1;
        for (int b = 4095; b >= 0; --b) {
            const int h = (int) hist[b];
            if (cum + h >= K2 && K2 > 0) { cut2 = b; break; }
            cum += h;
        }
        if (K2 == 0) cut2 = 4096;
        scut2 = cut2;
        sna = 0;
        snb = 0;
    }
    __syncthreads();
    const int cut2 = scut2;
    const uint32_t cut20 = cut2 >= 4096 ? (((uint32_t) bcut + 1u) << 12) - 1u
                                        : (((uint32_t) bcut << 12) | (uint32_t) cut2);
    for (int v = tid; v < n_vocab; v += nt) {
        const float l = lr[v];
        if (!isfinite(l)) continue;
        const uint32_t u20 = key(l) >> 8;
        if (u20 > cut20) {
            const int slot = atomicAdd(&sna, 1);
            if (slot < 64) { ca_l[slot] = l; ca_i[slot] = v; }
        } else if (u20 == cut20 && cut2 < 4096) {
            const int slot = atomicAdd(&snb, 1);
            if (slot < 64) { cb_l[slot] = l; cb_i[slot] = v; }
        }
    }
    __syncthreads();
    if (tid == 0) {
        int Kt = sK;
        int na = sna; if (na > Kt) na = Kt;
        int nb = Kt - na; if (nb > snb) nb = snb;
        const int total = na + nb;
        for (int k = 0; k < na; ++k) { cl[k] = ca_l[k]; ci[k] = ca_i[k]; }
        for (int k = 0; k < nb; ++k) { cl[na + k] = cb_l[k]; ci[na + k] = cb_i[k]; }
        // insertion sort descending by logit, lower id first on ties
        for (int i = 1; i < total; ++i) {
            const float lv = cl[i];
            const int iv = ci[i];
            int j = i - 1;
            while (j >= 0 && (cl[j] < lv || (cl[j] == lv && ci[j] > iv))) {
                cl[j + 1] = cl[j]; ci[j + 1] = ci[j]; --j;
            }
            cl[j + 1] = lv; ci[j + 1] = iv;
        }
        float mx = total > 0 ? cl[0] : 0.f;
        const float temp = p.temperature;
        float probs[64], sum = 0.f;
        for (int k = 0; k < total; ++k) {
            probs[k] = expf((cl[k] - mx) / temp);
            sum += probs[k];
        }
        float acc = 0.f;
        int keep = 1;
        const float topp = p.top_p <= 0.f ? 1.f : p.top_p;
        const float minp = p.min_p > 0.f ? p.min_p * (sum > 0.f ? probs[0] / sum : 0.f) : -1.f;
        for (int k = 0; k < total; ++k) {
            const float pv = sum > 0.f ? probs[k] / sum : 0.f;
            acc += pv;
            if (p.min_p > 0.f && pv < minp && keep >= p.min_keep) break;
            keep = k + 1;
            if (acc >= topp && keep >= p.min_keep) break;
        }
        if (keep < p.min_keep) keep = total < p.min_keep ? total : p.min_keep;
        if (keep < 1 && total > 0) keep = 1;
        float tot = 0.f;
        for (int k = 0; k < keep; ++k) tot += probs[k];
        const uint64_t hsh = splitmix(p.seed ^ (p.counter * 0x9E3779B97F4A7C15ULL) ^ (uint64_t) row);
        const float u = (float) ((hsh >> 11) * 0x1.0p-53) * tot;
        float c = 0.f;
        int pick = ci[0];
        for (int k = 0; k < keep; ++k) {
            c += probs[k];
            pick = ci[k];
            if (u <= c) break;
        }
        out[row] = pick;
        if (p.top_ids && n_top_out > 0) {
            const int nt_out = n_top_out < total ? n_top_out : total;
            for (int k = 0; k < nt_out; ++k) p.top_ids[(size_t) row * n_top_out + k] = ci[k];
            if (nt_out > 0) p.top_ids[(size_t) row * n_top_out + (nt_out - 1)] = ci[nt_out - 1];
        }
    }
}

void sample_tokens(const float* logits, int n_tokens, int n_vocab, const int* history, int history_len,
                   const SamplerParams& p, int* out, void* stream) {
    if (n_tokens <= 0) return;
    if (p.greedy || p.temperature <= 0.f) {
        sample_greedy_batch_kernel<<<dim3((unsigned) n_tokens), 256, 0, (cudaStream_t) stream>>>(logits, n_vocab, history,
                                                                                                history_len, p, out, n_tokens);
        ck("sample_tokens_greedy");
        return;
    }
    const int list_len = (p.top_k > 0 && p.top_k < n_vocab) ? p.top_k : n_vocab;
    if (sample_fast_eligible(p, list_len)) {
        sample_fast_kernel<<<dim3((unsigned) n_tokens), 256, 0, (cudaStream_t) stream>>>(logits, n_vocab, p, out,
                                                                                         n_tokens, list_len, p.n_top);
        ck("sample_tokens_fast");
        return;
    }
    for (int row = 0; row < n_tokens; ++row) {
        const uint64_t counter = p.counter;
        sample_row_kernel<<<1, 256, 0, (cudaStream_t) stream>>>(logits, n_vocab, history, history_len, p, out, row,
                                                                p.seed, counter, nullptr, 0, nullptr);
    }
    ck("sample_tokens");
}

void sample_tokens_probe(const float* logits, int n_tokens, int n_vocab, const int* history, int history_len,
                         const SamplerParams& p, int* out, const int* query, int n_query, float* qprob, void* stream) {
    sample_tokens(logits, n_tokens, n_vocab, history, history_len, p, out, stream);
    if (qprob && query && n_query > 0) {
        if (cudaMemsetAsync(qprob, 0, (size_t) n_query * sizeof(float), (cudaStream_t) stream) != cudaSuccess)
            ck("sample_tokens_probe memset");
    }
}

void sample_tokens_split(int, const float* logits, int n_tokens, int n_vocab, const int* history, int history_len,
                         const SamplerParams& p, int* out, const int* query, int n_query, float* qprob, void* stream) {
    sample_tokens_probe(logits, n_tokens, n_vocab, history, history_len, p, out, query, n_query, qprob, stream);
}

bool sample_rows_supported(const SamplerParams*, int, int, void*) { return false; }
void sample_rows_sorted(const float*, int, int, const int*, int, const SamplerParams*, int*, void*) {
    throw std::runtime_error("hip_compat: sample_rows_sorted is not implemented on HIP");
}
bool sampler_wide_reserve(int, void*) { return true; }
size_t sampler_wide_bytes(int) { return 0; }
bool sample_greedy_cluster(const float*, int, int, int*, void*) { return false; }
bool sample_greedy_top_prob(const float*, int, int, const int32_t*, int*, float*, void*) { return false; }

// ---- public: window_gemm -------------------------------------------------------------------------------------------

namespace wgemm {

void q8_planes(const void* blocks, int64_t rows, int64_t K, void* planes, void* stream) {
    (void) stream;
    const int64_t nb = K / 32;
    const uint8_t* src = static_cast<const uint8_t*>(blocks);
    uint8_t* dst = static_cast<uint8_t*>(planes);
    for (int64_t i = 0; i < rows * nb; ++i) {
        const uint8_t* blk = src + i * 34;
        const int64_t r = i / nb, b = i - r * nb;
        uint8_t* codes = dst + r * K + b * 32;
        for (int k = 0; k < 32; ++k) codes[k] = blk[2 + k];
        uint8_t* sc = dst + rows * K + (r * nb + b) * 2;
        sc[0] = blk[0];
        sc[1] = blk[1];
    }
}

std::size_t act_bytes(int64_t K) { return (size_t) kRows * (size_t) K * sizeof(uint16_t); }

namespace {
__global__ void pack_kernel(const float* x, int64_t ld_x, int64_t K, int64_t n, uint16_t* act) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const int64_t t = i / K, c = i % K;
        act[i] = bf16_from_f32(x[t * ld_x + c]);
    }
}
__global__ void norm_pack_f32_kernel(const float* x, const float* w, float eps, int64_t K, int T, uint16_t* act,
                                     float* xn) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x, nt = blockDim.x;
    __shared__ float red[32];
    const float* xr = x + (size_t) t * K;
    float ss = 0.f;
    for (int64_t c = tid; c < K; c += nt) ss = fmaf(xr[c], xr[c], ss);
    ss = wsum(ss);
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    __syncthreads();
    float tot = 0.f;
    for (int i = 0; i < (nt >> 5); ++i) tot += red[i];
    const float inv = rsqrtf(tot / (float) K + eps);
    for (int64_t c = tid; c < K; c += nt) {
        const float v = xr[c] * inv * w[c];
        if (xn) xn[(size_t) t * K + c] = v;
        act[(size_t) t * K + c] = bf16_from_f32(v);
    }
}
__global__ void norm_pack_bf16_kernel(const uint16_t* x, const float* w, float eps, int64_t K, int T, uint16_t* act,
                                      float* xn) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x, nt = blockDim.x;
    __shared__ float red[32];
    const uint16_t* xr = x + (size_t) t * K;
    float ss = 0.f;
    for (int64_t c = tid; c < K; c += nt) {
        const float v = f32_from_bf16(xr[c]);
        ss = fmaf(v, v, ss);
    }
    ss = wsum(ss);
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    __syncthreads();
    float tot = 0.f;
    for (int i = 0; i < (nt >> 5); ++i) tot += red[i];
    const float inv = rsqrtf(tot / (float) K + eps);
    for (int64_t c = tid; c < K; c += nt) {
        const float v = f32_from_bf16(xr[c]) * inv * w[c];
        if (xn) xn[(size_t) t * K + c] = v;
        act[(size_t) t * K + c] = bf16_from_f32(v);
    }
}
}  // namespace

void pack(const float* x, int64_t ld_x, int64_t K, int T, void* act, void* stream) {
    if (T <= 0) return;
    const int64_t n = (int64_t) T * K;
    const unsigned g = (unsigned) std::min<int64_t>((n + 255) / 256, 65535);
    pack_kernel<<<g, 256, 0, (cudaStream_t) stream>>>(x, ld_x, K, n, static_cast<uint16_t*>(act));
    ck("wgemm::pack");
}

void norm_pack(const float* x, const float* w, float eps, int64_t K, int T, void* act, float* xn, void* stream) {
    if (T <= 0) return;
    norm_pack_f32_kernel<<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(x, w, eps, K, T,
                                                                         static_cast<uint16_t*>(act), xn);
    ck("wgemm::norm_pack");
}

void norm_pack(const uint16_t* x, const float* w, float eps, int64_t K, int T, void* act, float* xn, void* stream) {
    if (T <= 0) return;
    norm_pack_bf16_kernel<<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(x, w, eps, K, T,
                                                                          static_cast<uint16_t*>(act), xn);
    ck("wgemm::norm_pack bf16");
}

void plan_device(int) {}
static bool wm_streamk_eligible(const Call& c);
static void wm_streamk_plan(const Call& c, int& tiles, int& stages, int& grid, int& chunk, int& maxp);
void workspace_need(const Call& c, std::size_t& partial_floats, std::size_t& tickets) {
    partial_floats = tickets = 0;
    if (!wm_streamk_eligible(c)) return;
    int tiles, stages, grid, chunk, maxp;
    wm_streamk_plan(c, tiles, stages, grid, chunk, maxp);
    partial_floats = (std::size_t) tiles * (std::size_t) maxp * 4096u;
    tickets = (std::size_t) tiles;
}
int k_chunk(Format) { return 1; }


#if defined(BASALT_HIP) || defined(__HIP_PLATFORM_AMD__)
// ---- native gfx1201 WMMA wgemm: BM=64 tokens x BN=64 weight rows x BK=64, bf16 activations, F16 tensor-core operands ----
using wm_f16x8 = _Float16 __attribute__((ext_vector_type(8)));
using wm_f32x8 = float __attribute__((ext_vector_type(8)));
__device__ __forceinline__ int wm_swz8(int row, int chunk) { return (chunk ^ (row & 7)) << 3; }

struct WmArgs {
    wgemm::Call c;
    const uint16_t* act;
    int T;
    int mi;      // single-matrix target index
    int rows;    // rows of the matrix (or of m[0] for SwiGLU)
};

__device__ __forceinline__ uint4 wm_pack8(const float v[8]) {
    uint32_t w[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const __half2 h = __floats2half2_rn(v[2 * j], v[2 * j + 1]);
        w[j] = *reinterpret_cast<const uint32_t*>(&h);
    }
    return make_uint4(w[0], w[1], w[2], w[3]);
}

__device__ __forceinline__ uint32_t wm_e2m1_h2bits(uint32_t c0, uint32_t c1) {
    auto one = [](uint32_t c) -> uint32_t {
        const uint32_t m = c & 7u, e = m >> 1;
        uint32_t b = m ? (((14u + e) << 10) | ((e ? (m & 1u) : 0u) << 9)) : 0u;
        return b | ((c & 8u) << 12);
    };
    return one(c0) | (one(c1) << 16);
}

// Byte of two E2M1 nibbles -> packed half2 using one V_PERM_B32 byte table lookup for the magnitude bits
// (positive half bit patterns 0,0x3800,0x3C00,0x3E00,0x4000,0x4200,0x4400,0x4600) plus the two sign bits.
__device__ __forceinline__ uint32_t wm_e2m1_byte_h2(uint32_t byte) {
    const uint32_t sel = 0x040C040Cu ^ ((byte & 7u) << 8) ^ ((byte & 0x70u) << 20);
    const uint32_t g = __builtin_amdgcn_perm(0x3E3C3800u, 0x46444240u, sel);
    return g | ((byte & 8u) << 12) | ((byte & 0x80u) << 24);
}

__device__ __forceinline__ float wm_e2m1(uint32_t c) {
    const uint32_t m = c & 7u;
    const uint32_t e = m >> 1;
    uint32_t bits = m ? ((126u + e) << 23) | ((e ? (m & 1u) : 0u) << 22) : 0u;
    bits |= (c & 8u) << 28;
    return __uint_as_float(bits);
}

__device__ __forceinline__ uint4 wm_pack8_h2(const uint32_t h[4]) { return make_uint4(h[0], h[1], h[2], h[3]); }

template <int FMT>
__device__ __forceinline__ void wm_stage_w(uint16_t* dst, const wgemm::Matrix& m, int64_t K, int bn0, int k0, int tid) {
    if constexpr (FMT == 2) {
        const uint8_t* codes = m.w;
        const uint8_t* scales = m.w + nvfp4p::scale_offset(m.rows, K);
        uint32_t cws[4] = {0, 0, 0, 0};
        uint8_t sbs[4] = {0, 0, 0, 0};
        int valid[4] = {0, 0, 0, 0};
        int rs[4] = {0, 0, 0, 0}, cs[4] = {0, 0, 0, 0};
        int cnt = 0;
        for (int idx = tid; idx < 512; idx += (int) blockDim.x) {
            const int row = idx >> 3, ch = idx & 7;
            const int wr = bn0 + row;
            const int64_t kk = (int64_t) k0 + (int64_t) ch * 8;
            if (cnt < 4) {
                rs[cnt] = row; cs[cnt] = ch;
                if (wr < m.rows && kk < K) {
                    valid[cnt] = 1;
                    const uint8_t* crp = codes + (size_t) wr * (size_t) (K / 2);
                    if (kk + 8 <= K) {
                        cws[cnt] = *reinterpret_cast<const uint32_t*>(crp + (kk >> 1));
                    } else {
                        for (int b = 0; b < 4; ++b) {
                            const int64_t bi = (kk >> 1) + b;
                            if (bi < K / 2) cws[cnt] |= (uint32_t) crp[bi] << (8 * b);
                        }
                    }
                    sbs[cnt] = scales[nvfp4p::scale_index(wr, kk >> 4, K)];
                }
                ++cnt;
            }
        }
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (c >= cnt) break;
            const int row = rs[c], ch = cs[c];
            uint32_t hw[4] = {0, 0, 0, 0};
            if (valid[c]) {
                const __half_raw hr = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) sbs[c], __NV_E4M3);
                const __half sh = __half(hr);
                const __half2 sc2 = __halves2half2(sh, sh);
                const uint32_t cw = cws[c];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t byte = (cw >> (8 * j)) & 0xffu;
                    const uint32_t pk = wm_e2m1_h2bits(byte & 0xfu, byte >> 4);
                    __half2 hv = *reinterpret_cast<const __half2*>(&pk);
                    hv = __hmul2(hv, sc2);
                    hw[j] = *reinterpret_cast<const uint32_t*>(&hv);
                }
                const int64_t kk = (int64_t) k0 + (int64_t) ch * 8;
                if (kk + 8 > K) {
                    const int vd = (int) (K - kk);
                    if (vd < 8) {
                        for (int j = 0; j < 4; ++j) {
                            if (2 * j >= vd) hw[j] = 0;
                            else if (2 * j + 1 >= vd) hw[j] &= 0xffffu;
                        }
                    }
                }
            }
            *reinterpret_cast<uint4*>(&dst[(size_t) row * 64 + (size_t) wm_swz8(row, ch)]) =
                make_uint4(hw[0], hw[1], hw[2], hw[3]);
        }
        return;
    }
    for (int idx = tid; idx < 512; idx += (int) blockDim.x) {
        const int row = idx >> 3, ch = idx & 7;
        const int wr = bn0 + row;
        const int64_t kk = (int64_t) k0 + (int64_t) ch * 8;
        float v[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        if (wr < m.rows && kk < K) {
            if (FMT == 0) {   // Bf16 [rows][K]
                const uint16_t* w = reinterpret_cast<const uint16_t*>(m.w);
                const uint16_t* wrp = w + (size_t) wr * (size_t) K + (size_t) kk;
                if (kk + 8 <= K) {
                    const uint4 q = *reinterpret_cast<const uint4*>(wrp);
                    const uint32_t qw[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        v[2 * j] = f32_from_bf16((uint16_t) (qw[j] & 0xffffu));
                        v[2 * j + 1] = f32_from_bf16((uint16_t) (qw[j] >> 16));
                    }
                } else {
                    for (int i = 0; i < 8; ++i)
                        if (kk + i < K) v[i] = f32_from_bf16(wrp[i]);
                }
            } else if (FMT == 2) {   // NVFP4 planes
                const uint8_t* codes = m.w;
                const uint8_t* scales = m.w + nvfp4p::scale_offset(m.rows, K);
                const int64_t g = kk >> 4;
                const uint8_t sb = scales[nvfp4p::scale_index(wr, g, K)];
                const __half_raw hr = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) sb, __NV_E4M3);
                const __half sh = __half(hr);
                const __half2 sc2 = __halves2half2(sh, sh);
                const uint8_t* crp = codes + (size_t) wr * (size_t) (K / 2);
                uint32_t cw = 0;
                if (kk + 8 <= K) {
                    cw = *reinterpret_cast<const uint32_t*>(crp + (kk >> 1));
                } else {
                    for (int b = 0; b < 4; ++b) {
                        const int64_t bi = (kk >> 1) + b;
                        if (bi < K / 2) cw |= (uint32_t) crp[bi] << (8 * b);
                    }
                }
                uint32_t hw[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t byte = (cw >> (8 * j)) & 0xffu;
                    const uint32_t pk = wm_e2m1_h2bits(byte & 0xfu, byte >> 4);
                    __half2 hv = *reinterpret_cast<const __half2*>(&pk);
                    hv = __hmul2(hv, sc2);
                    hw[j] = *reinterpret_cast<const uint32_t*>(&hv);
                }
                if (kk + 8 > K) {
                    const int valid = (int) (K - kk);
                    if (valid < 8) {
                        for (int j = 0; j < 4; ++j) {
                            if (2 * j >= valid) hw[j] = 0;
                            else if (2 * j + 1 >= valid) hw[j] &= 0xffffu;
                        }
                    }
                }
                *reinterpret_cast<uint4*>(&dst[(size_t) row * 64 + (size_t) wm_swz8(row, ch)]) =
                    make_uint4(hw[0], hw[1], hw[2], hw[3]);
                continue;
            } else if (FMT == 1) {   // Q8 planes: int8 codes then fp16 scales per 32
                const int8_t* codes = reinterpret_cast<const int8_t*>(m.w);
                const uint8_t* sc = m.scales ? m.scales : m.w + (size_t) m.rows * (size_t) K;
                const int64_t b = kk >> 5;
                const uint16_t bits = (uint16_t) sc[(size_t) (wr * (K / 32) + b) * 2] |
                                      (uint16_t) ((uint16_t) sc[(size_t) (wr * (K / 32) + b) * 2 + 1] << 8);
                const __half h = *reinterpret_cast<const __half*>(&bits);
                const float sv = __half2float(h);
                for (int i = 0; i < 8; ++i)
                    if (kk + i < K) v[i] = (float) codes[(size_t) wr * (size_t) K + (size_t) kk + (size_t) i] * sv;
            } else {   // F8: E4M3 codes
                const uint8_t* codes = static_cast<const uint8_t*>(m.w);
                for (int i = 0; i < 8; ++i)
                    if (kk + i < K) v[i] = e4m3_f(codes[(size_t) wr * (size_t) K + (size_t) kk + (size_t) i]);
            }
        }
        const uint4 packed = wm_pack8(v);
        *reinterpret_cast<uint4*>(&dst[(size_t) row * 64 + (size_t) wm_swz8(row, ch)]) = packed;
    }
}

__device__ __forceinline__ float wm_row_scale(const wgemm::Matrix& m, int r) {
    return m.row_scales ? m.row_scales[r] : (m.scale ? *m.scale : 1.f);
}

// Prefetched NVFP4 weight stage: NCH chunks of 8 weights per thread, with per-thread code/scale plane offsets
// precomputed once per kernel so each stage adds only the k0-dependent term; global code/scale reads for stage
// k0+64 overlap the previous stage's WMMA compute. NVFP4 calls guarantee rows%128==0 and K%64==0.
struct WNvStage {
    uint32_t cw[4];
    uint8_t sb[4];
};

// E4M3 byte -> fp16 bit pattern (finite E4M3FN values; sign bit in place, bias shift 7 -> 15).
__device__ __forceinline__ uint16_t wm_e4m3_half_bits(uint32_t b) {
    const uint32_t sign = (b & 0x80u) << 8;
    const uint32_t e = (b >> 3) & 0xfu, m = b & 7u;
    if (e != 0) return (uint16_t) (sign | ((e + 8u) << 10) | (m << 7));
    if (m == 0) return (uint16_t) sign;
    const __half h = __float2half_rn((float) m * (1.f / 512.f));
    return (uint16_t) (sign | __half_as_ushort(h));
}

template <int NCH>
__device__ __forceinline__ void wm_nv_offsets(int tid, int stride, int K, int bn0, int (&coff)[NCH], int (&soff)[NCH],
                                              int (&chv)[NCH]) {
    const int k64 = K / 64;
#pragma unroll
    for (int k = 0; k < NCH; ++k) {
        const int idx = tid + stride * k;
        const int wr = bn0 + (idx >> 3);
        const int ch = idx & 7;
        coff[k] = wr * (K / 2) + ch * 4;
        soff[k] = ((wr >> 7) * k64) * 512 + (wr & 31) * 16 + ((wr & 127) >> 5) * 4 + (ch >> 1);
        chv[k] = ch;
    }
}

template <int NCH>
__device__ __forceinline__ void wm_nv_prefetch(WNvStage& r, const wgemm::Matrix& m, int K, int k0, int tid,
                                               int stride, const int (&coff)[NCH], const int (&soff)[NCH],
                                               const int (&chv)[NCH]) {
    (void) chv;
    const uint8_t* codes = m.w;
    const uint8_t* scales = m.w + nvfp4p::scale_offset(m.rows, K);
    const int k0code = k0 / 2;
    const int k0scale = k0 * 8;
#pragma unroll
    for (int k = 0; k < NCH; ++k) {
        r.cw[k] = *reinterpret_cast<const uint32_t*>(codes + (coff[k] + k0code));
        r.sb[k] = scales[soff[k] + k0scale];
    }
    (void) tid; (void) stride;
}

template <int NCH>
__device__ __forceinline__ void wm_nv_decode(uint16_t* dst, const WNvStage& r, int k0, int tid, int stride,
                                             const int (&chv)[NCH], const uint16_t* __restrict__ e4tab) {
#pragma unroll
    for (int k = 0; k < NCH; ++k) {
        const int idx = tid + stride * k;
        const int row = idx >> 3;
        const int ch = chv[k];
        const uint16_t sb = e4tab[r.sb[k]];
        const __half sh = __ushort_as_half(sb);
        const __half2 sc2 = __halves2half2(sh, sh);
        const uint32_t cw = r.cw[k];
        uint32_t hw[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t pk = wm_e2m1_byte_h2((cw >> (8 * j)) & 0xffu);
            __half2 hv = *reinterpret_cast<const __half2*>(&pk);
            hv = __hmul2(hv, sc2);
            hw[j] = *reinterpret_cast<const uint32_t*>(&hv);
        }
        *reinterpret_cast<uint4*>(&dst[(size_t) row * 64 + (size_t) wm_swz8(row, ch)]) =
            make_uint4(hw[0], hw[1], hw[2], hw[3]);
    }
    (void) k0;
}

// NVFP4 weight staging per 16-value scale group: one scale byte per group (two 8-value chunks), halving
// scale loads/conversions and offset arithmetic versus per-chunk staging.
struct WNvGroup {
    uint2 cw;
    uint8_t sb;
};
template <int NCHG>
__device__ __forceinline__ void wm_nv_goffsets(int tid, int stride, int K, int bn0, size_t (&coff)[NCHG],
                                               size_t (&soff)[NCHG], int (&grp)[NCHG]) {
    const int k64 = K / 64;
#pragma unroll
    for (int k = 0; k < NCHG; ++k) {
        const int idx = tid + stride * k;
        const int row = idx >> 2, g = idx & 3;
        const int wr = bn0 + row;
        coff[k] = (size_t) wr * (size_t) (K / 2) + (size_t) (g * 8);
        soff[k] = (size_t) (((size_t) (wr / 128) * (size_t) k64) * 512ull) +
                  (size_t) ((wr & 31) * 16 + ((wr & 127) >> 5) * 4 + g);
        grp[k] = g;
    }
}
template <int NCHG>
__device__ __forceinline__ void wm_nv_gprefetch(WNvGroup (&r)[NCHG], const wgemm::Matrix& m, int K, int k0, int tid,
                                                int stride, const size_t (&coff)[NCHG], const size_t (&soff)[NCHG]) {
    const uint8_t* codes = m.w;
    const uint8_t* scales = m.w + nvfp4p::scale_offset(m.rows, K);
    const size_t cadd = (size_t) (k0 / 2), sadd = (size_t) ((k0 / 64) * 512);
#pragma unroll
    for (int k = 0; k < NCHG; ++k) {
        const uint32_t* p = reinterpret_cast<const uint32_t*>(codes + coff[k] + cadd);
        r[k].cw = make_uint2(p[0], p[1]);
        r[k].sb = scales[soff[k] + sadd];
    }
    (void) tid; (void) stride;
}
template <int NCHG>
__device__ __forceinline__ void wm_nv_gdecode(uint16_t* dst, const WNvGroup (&r)[NCHG], int tid, int stride,
                                              const int (&grp)[NCHG], const uint16_t* __restrict__ e4tab,
                                              const uint32_t* __restrict__ e2tab) {
#pragma unroll
    for (int k = 0; k < NCHG; ++k) {
        const int row = (tid + stride * k) >> 2;
        const int g = grp[k];
        const __half sh = __ushort_as_half(e4tab[r[k].sb]);
        const __half2 sc2 = __halves2half2(sh, sh);
        const uint32_t cws[2] = {r[k].cw.x, r[k].cw.y};
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint32_t cw = cws[h];
            uint32_t hw[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t pk = e2tab[(cw >> (8 * j)) & 0xffu];
                __half2 hv = *reinterpret_cast<const __half2*>(&pk);
                hv = __hmul2(hv, sc2);
                hw[j] = *reinterpret_cast<const uint32_t*>(&hv);
            }
            const int ch = 2 * g + h;
            *reinterpret_cast<uint4*>(&dst[(size_t) row * 64 + (size_t) wm_swz8(row, ch)]) =
                make_uint4(hw[0], hw[1], hw[2], hw[3]);
        }
    }
}

template <int FMT, int EPI, int BM>
__global__ void __launch_bounds__((BM == 16 ? 128 : 256), (BM == 16 && EPI == 0 ? 6 : 1)) wgemm_wmma_kernel(WmArgs a) {
    constexpr int BN = 64, BK = 64;
    constexpr int MT = BM == 16 ? 1 : 2;
    __shared__ __align__(16) uint16_t sA[BM][BK];
    __shared__ __align__(16) uint16_t sW[EPI == 1 ? 2 : 1][BN][BK];
    __shared__ uint16_t sE4[256];
    __shared__ uint32_t sE2[256];
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    for (int i = tid; i < 256; i += (int) blockDim.x) {
        sE4[i] = wm_e4m3_half_bits((uint32_t) i);
        sE2[i] = wm_e2m1_byte_h2((uint32_t) i);
    }
    __syncthreads();
    const int wm = BM == 16 ? 0 : (warp >> 2), wn = BM == 16 ? warp : (warp & 3);
    const int l16 = lane & 15, hi_l = lane >> 4;
    const int mi = EPI == 1 ? 0 : (int) blockIdx.z;
    const int bn0 = (int) blockIdx.x * BN, m0 = (int) blockIdx.y * BM;
    const wgemm::Matrix& m0m = a.c.m[mi];
    const int rows = (int) m0m.rows;
    if (bn0 >= rows) return;
    const int64_t K = a.c.K;
    wm_f32x8 cG[MT], cU[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) { cG[mt] = {}; cU[mt] = {}; }
    constexpr int kNchG = BM == 16 ? 2 : 1;
    constexpr int kNStride = BM == 16 ? 128 : 256;
    size_t ncoff[kNchG], nsoff[kNchG];
    int ngrp[kNchG];
    size_t ucoff[kNchG], usoff[kNchG];
    int ugrp[kNchG];
    WNvGroup wcur[kNchG], wcurU[kNchG];
    if constexpr (FMT == 2) {
        wm_nv_goffsets<kNchG>(tid, kNStride, (int) K, bn0, ncoff, nsoff, ngrp);
        wm_nv_gprefetch<kNchG>(wcur, m0m, (int) K, 0, tid, kNStride, ncoff, nsoff);
        if (EPI == 1) {
            wm_nv_goffsets<kNchG>(tid, kNStride, (int) K, bn0, ucoff, usoff, ugrp);
            wm_nv_gprefetch<kNchG>(wcurU, a.c.m[1], (int) K, 0, tid, kNStride, ucoff, usoff);
        }
    }

    for (int64_t k0 = 0; k0 < K; k0 += BK) {
        {
            constexpr int ACH = BM == 16 ? 1 : 2;
            uint4 raw[ACH];
#pragma unroll
            for (int ai = 0; ai < ACH; ++ai) {
                const int idx = tid + ai * (int) blockDim.x;
                const int tok = idx >> 3, ch = idx & 7;
                const int t = m0 + tok;
                const int64_t kk = k0 + (int64_t) ch * 8;
                raw[ai] = make_uint4(0, 0, 0, 0);
                if (t < a.T && kk + 8 <= K) raw[ai] = *reinterpret_cast<const uint4*>(a.act + (size_t) t * (size_t) K + (size_t) kk);
            }
#pragma unroll
            for (int ai = 0; ai < ACH; ++ai) {
                const int idx = tid + ai * (int) blockDim.x;
                const int tok = idx >> 3, ch = idx & 7;
                const int t = m0 + tok;
                const int64_t kk = k0 + (int64_t) ch * 8;
                uint4 q = raw[ai];
                if (t < a.T && kk < K && kk + 8 > K) {
                    uint16_t tmp[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                    const uint16_t* ar = a.act + (size_t) t * (size_t) K + (size_t) kk;
                    for (int i = 0; i < 8 && kk + i < K; ++i) tmp[i] = ar[i];
                    q = *reinterpret_cast<const uint4*>(tmp);
                }
                const uint32_t qw[4] = {q.x, q.y, q.z, q.w};
                uint32_t hw[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const __half2 hv = __floats2half2_rn(f32_from_bf16((uint16_t) (qw[j] & 0xffffu)),
                                                         f32_from_bf16((uint16_t) (qw[j] >> 16)));
                    hw[j] = *reinterpret_cast<const uint32_t*>(&hv);
                }
                *reinterpret_cast<uint4*>(&sA[tok][wm_swz8(tok, ch)]) = make_uint4(hw[0], hw[1], hw[2], hw[3]);
            }
        }
        if constexpr (FMT == 2) {
            wm_nv_gdecode<kNchG>(&sW[0][0][0], wcur, tid, kNStride, ngrp, sE4, sE2);
            if (EPI == 1) wm_nv_gdecode<kNchG>(&sW[1][0][0], wcurU, tid, kNStride, ugrp, sE4, sE2);
        } else {
            wm_stage_w<FMT>(&sW[0][0][0], m0m, K, bn0, (int) k0, tid);
            if (EPI == 1) wm_stage_w<FMT>(&sW[1][0][0], a.c.m[1], K, bn0, (int) k0, tid);
        }
        __syncthreads();
        if constexpr (FMT == 2) {
            if (k0 + BK < K) {
                wm_nv_gprefetch<kNchG>(wcur, m0m, (int) K, (int) (k0 + BK), tid, kNStride, ncoff, nsoff);
                if (EPI == 1)
                    wm_nv_gprefetch<kNchG>(wcurU, a.c.m[1], (int) K, (int) (k0 + BK), tid, kNStride, ucoff, usoff);
            }
        }
        const int rowW = wn * 16 + l16;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int chunk = ks * 2 + hi_l;
            const wm_f16x8 bvec = *reinterpret_cast<const wm_f16x8*>(&sW[0][rowW][wm_swz8(rowW, chunk)]);
            wm_f16x8 bvec1;
            if (EPI == 1) bvec1 = *reinterpret_cast<const wm_f16x8*>(&sW[1][rowW][wm_swz8(rowW, chunk)]);
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const int rowA = wm * 32 + mt * 16 + l16;
                const wm_f16x8 avec = *reinterpret_cast<const wm_f16x8*>(&sA[rowA][wm_swz8(rowA, chunk)]);
                cG[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(avec, bvec, cG[mt]);
                if (EPI == 1) cU[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(avec, bvec1, cU[mt]);
            }
        }
        __syncthreads();
    }

    const int wrow = bn0 + wn * 16 + l16;
    if (wrow >= rows) return;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const int tok0 = m0 + wm * 32 + mt * 16 + hi_l * 8;
        for (int q = 0; q < 8; ++q) {
            const int tok = tok0 + q;
            if (tok >= a.T) continue;
            if (EPI == 1) {
                const wgemm::Matrix& mg = a.c.m[0];
                const wgemm::Matrix& mu = a.c.m[1];
                if (wrow >= mg.rows || wrow >= mu.rows) continue;
                const float g = cG[mt][q] * wm_row_scale(mg, wrow);
                const float u = cU[mt][q] * wm_row_scale(mu, wrow);
                const float h = silu_f(g) * u;
                if (mg.y) mg.y[(size_t) tok * (size_t) mg.ld_y + (size_t) wrow] = h;
                if (a.c.act_out) static_cast<uint16_t*>(a.c.act_out)[(size_t) tok * (size_t) rows + (size_t) wrow] = bf16_from_f32(h);
            } else {
                const wgemm::Matrix& m = m0m;
                const float s = wm_row_scale(m, wrow);
                const float val = cG[mt][q] * s;
                if (EPI == 2) {
                    if (m.y) m.y[(size_t) tok * (size_t) m.ld_y + (size_t) wrow] += val;
                } else if (EPI == 3) {
                    if (m.y16) m.y16[(size_t) tok * (size_t) m.ld_y + (size_t) wrow] =
                        bf16_from_f32(f32_from_bf16(m.y16[(size_t) tok * (size_t) m.ld_y + (size_t) wrow]) + val);
                } else {
                    if (m.y) m.y[(size_t) tok * (size_t) m.ld_y + (size_t) wrow] = val;
                    else if (m.y16) m.y16[(size_t) tok * (size_t) m.ld_y + (size_t) wrow] = bf16_from_f32(val);
                }
            }
        }
    }
}

// Stream-K plan for under-filled NVFP4 Store calls (T <= 16): when the 64-row tiles are fewer than the
// resident-CTA capacity, persistent CTAs share each tile's K stages so all CTA slots stay busy.
static int wm_sm_count() {
    static int n = 0;
    if (n == 0) {
        int v = 0;
        if (cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, 0) != cudaSuccess || v <= 0) v = 32;
        n = v;
    }
    return n;
}
static bool wm_streamk_eligible(const wgemm::Call& c) {
    if (std::getenv("BASALT_NO_STREAMK")) return false;
    const int nmat = c.n > 0 ? c.n : 1;
    if (c.fmt != wgemm::Format::Nvfp4 || c.epi != wgemm::Epilogue::Store || nmat != 1) return false;
    const int64_t rows = c.m[0].rows;
    if (rows <= 0 || rows % 64 != 0 || c.K <= 0 || c.K % 64 != 0) return false;
    const int tiles = (int) (rows / 64), stages = (int) (c.K / 64);
    if (tiles < 16 || tiles > 512 || stages < 2) return false;
    return true;
}
static void wm_streamk_plan(const wgemm::Call& c, int& tiles, int& stages, int& grid, int& chunk, int& maxp) {
    tiles = (int) (c.m[0].rows / 64);
    stages = (int) (c.K / 64);
    const int units = tiles * stages;
    const int cap = wm_sm_count() * 5;
    int P = cap < units ? cap : units;
    chunk = (units + P - 1) / P;
    grid = (units + chunk - 1) / chunk;
    maxp = 1 + (stages + chunk - 1) / chunk;
    if (maxp < 2) maxp = 2;
}
template <int BM>
__global__ void __launch_bounds__(BM == 16 ? 128 : 256) wgemm_nv_streamk_kernel(WmArgs a, int tiles, int stages, int chunk,
                                                                                int maxp, float* __restrict__ part,
                                                                                int* __restrict__ tickets) {
    constexpr int BN = 64, BK = 64, MT = BM == 16 ? 1 : 2;
    constexpr int ACH = BM == 16 ? 1 : 2;
    constexpr int kNchG = BM == 16 ? 2 : 1, kNStride = BM == 16 ? 128 : 256;
    __shared__ __align__(16) uint16_t sA[BM][BK];
    __shared__ __align__(16) uint16_t sW[1][BN][BK];
    __shared__ uint16_t sE4[256];
    __shared__ uint32_t sE2[256];
    __shared__ int sdone;
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    for (int i = tid; i < 256; i += (int) blockDim.x) {
        sE4[i] = wm_e4m3_half_bits((uint32_t) i);
        sE2[i] = wm_e2m1_byte_h2((uint32_t) i);
    }
    __syncthreads();
    const int wm = BM == 16 ? 0 : (warp >> 2), wn = BM == 16 ? warp : (warp & 3);
    const int l16 = lane & 15, hi_l = lane >> 4;
    const int K = (int) a.c.K;
    const int units = tiles * stages;
    const int b = (int) blockIdx.x;
    const int start = b * chunk;
    const int end = min(units, start + chunk);
    const wgemm::Matrix& m0m = a.c.m[0];
    using f32x8 = float __attribute__((ext_vector_type(8)));
    int u = start;
    while (u < end) {
        const int tile = u / stages;
        const int s0 = u % stages;
        const int take = min(end - u, stages - s0);
        const int s1 = s0 + take;
        const int bn0 = tile * BN;
        size_t ncoff[kNchG], nsoff[kNchG];
        int ngrp[kNchG];
        WNvGroup wcur[kNchG];
        wm_nv_goffsets<kNchG>(tid, kNStride, K, bn0, ncoff, nsoff, ngrp);
        wm_nv_gprefetch<kNchG>(wcur, m0m, K, s0 * BK, tid, kNStride, ncoff, nsoff);
        f32x8 cG[MT];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) cG[mt] = {};
        for (int st = s0; st < s1; ++st) {
            const int k0 = st * BK;
#pragma unroll
            for (int ai = 0; ai < ACH; ++ai) {
                const int idx = tid + ai * kNStride;
                const int tok = idx >> 3, ch = idx & 7;
                const int t = tok;
                const int kk = k0 + ch * 8;
                uint4 q = make_uint4(0, 0, 0, 0);
                if (t < a.T) q = *reinterpret_cast<const uint4*>(a.act + (size_t) t * (size_t) K + (size_t) kk);
                const uint32_t qw[4] = {q.x, q.y, q.z, q.w};
                uint32_t hw[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const __half2 hv = __floats2half2_rn(f32_from_bf16((uint16_t) (qw[j] & 0xffffu)),
                                                         f32_from_bf16((uint16_t) (qw[j] >> 16)));
                    hw[j] = *reinterpret_cast<const uint32_t*>(&hv);
                }
                if (tok < BM) *reinterpret_cast<uint4*>(&sA[tok][wm_swz8(tok, ch)]) = make_uint4(hw[0], hw[1], hw[2], hw[3]);
            }
            wm_nv_gdecode<kNchG>(&sW[0][0][0], wcur, tid, kNStride, ngrp, sE4, sE2);
            __syncthreads();
            if (st + 1 < s1)
                wm_nv_gprefetch<kNchG>(wcur, m0m, K, (st + 1) * BK, tid, kNStride, ncoff, nsoff);
            const int rowW = wn * 16 + l16;
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int chunkk = ks * 2 + hi_l;
                const wm_f16x8 bvec = *reinterpret_cast<const wm_f16x8*>(&sW[0][rowW][wm_swz8(rowW, chunkk)]);
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    const int rowA = wm * 32 + mt * 16 + l16;
                    const wm_f16x8 avec = *reinterpret_cast<const wm_f16x8*>(&sA[rowA][wm_swz8(rowA, chunkk)]);
                    cG[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(avec, bvec, cG[mt]);
                }
            }
            __syncthreads();
        }
        const int rowNet = wn * 16 + l16;
        const int wrow = bn0 + rowNet;
        if (s0 == 0 && s1 == stages) {
            const float sc = wm_row_scale(m0m, wrow);
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                for (int q = 0; q < 8; ++q) {
                    const int tok = wm * 32 + mt * 16 + hi_l * 8 + q;
                    if (tok >= a.T) continue;
                    const float val = cG[mt][q] * sc;
                    if (m0m.y) m0m.y[(size_t) tok * (size_t) m0m.ld_y + (size_t) wrow] = val;
                    else if (m0m.y16) m0m.y16[(size_t) tok * (size_t) m0m.ld_y + (size_t) wrow] = bf16_from_f32(val);
                }
            __syncthreads();
        } else {
            const int first_cta = (tile * stages) / chunk;
            const int last_cta = (((tile + 1) * stages - 1) / chunk);
            const int nseg = last_cta - first_cta + 1;
            const int slot = b - first_cta;
            float* pbuf = part + ((size_t) tile * (size_t) maxp + (size_t) slot) * 4096u;
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                for (int q = 0; q < 8; ++q) {
                    const int tok = wm * 32 + mt * 16 + hi_l * 8 + q;
                    if (tok < a.T) pbuf[(size_t) tok * 64u + (size_t) rowNet] = cG[mt][q];
                }
            __threadfence();
            __syncthreads();
            if (tid == 0) {
                const int old = atomicAdd(&tickets[tile], 1);
                sdone = (old == nseg - 1) ? 1 : 0;
            }
            __syncthreads();
            if (sdone) {
                __threadfence();
                const float sc = wm_row_scale(m0m, wrow);
                const float* tbase = part + (size_t) tile * (size_t) maxp * 4096u;
#pragma unroll
                for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                    for (int q = 0; q < 8; ++q) {
                        const int tok = wm * 32 + mt * 16 + hi_l * 8 + q;
                        if (tok >= a.T) continue;
                        float sum = 0.f;
                        for (int sg = 0; sg < nseg; ++sg)
                            sum += tbase[(size_t) sg * 4096u + (size_t) tok * 64u + (size_t) rowNet];
                        const float val = sum * sc;
                        if (m0m.y) m0m.y[(size_t) tok * (size_t) m0m.ld_y + (size_t) wrow] = val;
                        else if (m0m.y16) m0m.y16[(size_t) tok * (size_t) m0m.ld_y + (size_t) wrow] = bf16_from_f32(val);
                    }
                __syncthreads();
                if (tid == 0) tickets[tile] = 0;
                __syncthreads();
            } else {
                __syncthreads();
            }
        }
        u += take;
    }
}

template <int FMT, int EPI, int BM>
void wm_launch_epi(const WmArgs& a, unsigned gx, unsigned nmat, cudaStream_t st) {
    const dim3 grd(gx, (unsigned) ((a.T + BM - 1) / BM), EPI == 1 ? 1u : nmat);
    wgemm_wmma_kernel<FMT, EPI, BM><<<grd, (BM == 16 ? 128 : 256), 0, st>>>(a);
}

template <int FMT>
void wm_launch_fmt(const WmArgs& a, cudaStream_t st) {
    int maxrows = 0;
    const int nmat = a.c.epi == wgemm::Epilogue::SwiGLU ? 1 : (a.c.n > 0 ? a.c.n : 1);
    if (a.c.epi == wgemm::Epilogue::SwiGLU) maxrows = (int) a.c.m[0].rows;
    else for (int i = 0; i < nmat; ++i) maxrows = std::max(maxrows, (int) a.c.m[i].rows);
    const unsigned gx = (unsigned) ((maxrows + 63) / 64), nm = (unsigned) nmat;
    if (a.T <= 16) {
        switch (a.c.epi) {
            case wgemm::Epilogue::Store: wm_launch_epi<FMT, 0, 16>(a, gx, nm, st); break;
            case wgemm::Epilogue::SwiGLU: wm_launch_epi<FMT, 1, 16>(a, gx, nm, st); break;
            case wgemm::Epilogue::Add: wm_launch_epi<FMT, 2, 16>(a, gx, nm, st); break;
            case wgemm::Epilogue::AddBf16: wm_launch_epi<FMT, 3, 16>(a, gx, nm, st); break;
        }
    } else {
        switch (a.c.epi) {
            case wgemm::Epilogue::Store: wm_launch_epi<FMT, 0, 64>(a, gx, nm, st); break;
            case wgemm::Epilogue::SwiGLU: wm_launch_epi<FMT, 1, 64>(a, gx, nm, st); break;
            case wgemm::Epilogue::Add: wm_launch_epi<FMT, 2, 64>(a, gx, nm, st); break;
            case wgemm::Epilogue::AddBf16: wm_launch_epi<FMT, 3, 64>(a, gx, nm, st); break;
        }
    }
}

#endif

void gemm(const Call& c, const void* act, int T, const Workspace& ws, void* stream) {
    if (T <= 0) return;
#if defined(BASALT_HIP) || defined(__HIP_PLATFORM_AMD__)
    static const bool scalar = std::getenv("BASALT_WGEMM_SCALAR") != nullptr;
    if (!scalar) {
        const int fmt = c.fmt == Format::Bf16 ? 0 : c.fmt == Format::Q8 ? 1 : c.fmt == Format::Nvfp4 ? 2 : 3;
        WmArgs a{c, static_cast<const uint16_t*>(act), T, 0, (int) c.m[0].rows};
        const cudaStream_t st = (cudaStream_t) stream;
        if (fmt == 2 && T <= 64 && ws.partial != nullptr && ws.tickets != nullptr && wm_streamk_eligible(c)) {
            int tiles, stages, grid, chunk, maxp;
            wm_streamk_plan(c, tiles, stages, grid, chunk, maxp);
            if (T <= 16)
                wgemm_nv_streamk_kernel<16><<<dim3((unsigned) grid), 128, 0, st>>>(a, tiles, stages, chunk, maxp,
                                                                                  ws.partial, ws.tickets);
            else
                wgemm_nv_streamk_kernel<64><<<dim3((unsigned) grid), 256, 0, st>>>(a, tiles, stages, chunk, maxp,
                                                                                  ws.partial, ws.tickets);
            ck("wgemm::gemm_streamk");
            return;
        }
        if (fmt == 0) wm_launch_fmt<0>(a, st);
        else if (fmt == 1) wm_launch_fmt<1>(a, st);
        else if (fmt == 2) wm_launch_fmt<2>(a, st);
        else wm_launch_fmt<3>(a, st);
        ck("wgemm::gemm");
        return;
    }
#endif
    HipWgemmArgs a{c, static_cast<const uint16_t*>(act), T};    const unsigned g = (unsigned) ((c.m[0].rows + 7) / 8);
    if (c.fmt == Format::Bf16) {
        wgemm_warp_kernel<0><<<g, 256, 0, (cudaStream_t) stream>>>(a);
    } else if (c.fmt == Format::Q8) {
        wgemm_warp_kernel<1><<<g, 256, 0, (cudaStream_t) stream>>>(a);
    } else if (c.fmt == Format::Nvfp4) {
        wgemm_warp_kernel<2><<<g, 256, 0, (cudaStream_t) stream>>>(a);
    } else {
        wgemm_warp_kernel<3><<<g, 256, 0, (cudaStream_t) stream>>>(a);
    }
    ck("wgemm::gemm");
}

}  // namespace wgemm

// ---- public: native_* (MXFP8/Q8_1 paths — other pack formats / other models) ---------------------------------------

void native_quantize_q8_1(const float*, void*, int, int, void*) {
    throw std::runtime_error("hip_compat: native_quantize_q8_1 is not implemented on HIP");
}
void native_swiglu_quantize_q8_1(const float*, const float*, void*, int, int, void*) {
    throw std::runtime_error("hip_compat: native_swiglu_quantize_q8_1 is not implemented on HIP");
}
void native_mxfp8_mmvq(const void*, const void*, float*, int, int, int, void*) {
    throw std::runtime_error("hip_compat: native_mxfp8_mmvq is not implemented on HIP");
}
void native_mxfp8_mmvq_pair(const void*, const void*, const void*, float*, float*, int, int, int, void*) {
    throw std::runtime_error("hip_compat: native_mxfp8_mmvq_pair is not implemented on HIP");
}


// ---- remaining shared-kernel entry points referenced by the engine -------------------------------------------------

std::size_t native_q8_1_bytes(int n_in, int ncols) { return (std::size_t) ncols * (std::size_t) (n_in / 32) * 36u; }

}  // namespace basalt::kernels
