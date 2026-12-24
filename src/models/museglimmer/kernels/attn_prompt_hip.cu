// src/models/museglimmer/kernels/attn_prompt_hip.cu - HIP (gfx1201) prompt attention for Muse Glimmer.
// A straightforward fp32 flash-style attention over the cached cells: one block per (row, head), tiles of 32 keys
// dequantized into shared memory. Correct for every KvType; no TMA/mbarrier (those do not exist on RDNA4).
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/museglimmer/kernels.hpp"
#include "kv_fp4.cuh"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <stdexcept>
#include <string>

namespace basalt::models::museglimmer {
namespace {

namespace bk = basalt::kernels;
constexpr int HD = kHeadDim;
constexpr int kTileK = 32;

__device__ __forceinline__ float e2m1_value(uint32_t code) {
    static const float kMag[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    const float v = kMag[code & 7u];
    return (code & 8u) ? -v : v;
}

struct KvReader {
    const uint8_t* base;
    KvType type;
    int n_kv;
    int64_t cap;
    int64_t cs;
    int64_t cell_stride_n4;

    __device__ __forceinline__ float at(int h, int d, int64_t pos) const {
        const int64_t cell = pos % cap;
        if (type == KvType::F16) {
            const int64_t off = kv_elem(cs, cell, n_kv, h, HD, 2) * 2 + (int64_t) d * 2;
            return __half2float(*reinterpret_cast<const __half*>(base + off));
        }
        if (type == KvType::F8) {
            const int64_t off = kv_elem(cs, cell, n_kv, h, HD, 1) + d;
            const __half_raw hr = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) base[off], __NV_E4M3);
            return __half2float(__half(hr));
        }
        if (type == KvType::I8) {
            const int64_t code_off = kv_elem(cs, cell, n_kv, h, HD, 1);
            const int code = static_cast<int8_t>(base[code_off + d]);
            const int64_t sc_off = kv_elem(cs, cell, n_kv, 0, HD, 1) + (int64_t) n_kv * HD +
                                   ((int64_t) h * (HD / kKvGroup) + d / kKvGroup) * 2;
            const float sc = __half2float(*reinterpret_cast<const __half*>(base + sc_off));
            return code * sc;
        }
        // N4: packed E2M1 codes [n_kv][HD/2] then E4M3 scales [n_kv][HD/16] inside a cell
        const int64_t cell_off = cs ? cell * cs : cell * cell_stride_n4;
        const int64_t rb = HD / 2;
        const uint8_t byte = base[cell_off + (int64_t) h * rb + d / 2];
        const uint32_t code = (d & 1) ? (uint32_t) (byte >> 4) : (uint32_t) (byte & 0xfu);
        const uint8_t sc_byte = base[cell_off + (int64_t) n_kv * rb + (int64_t) h * (HD / kKvGroup4) + d / kKvGroup4];
        const __half_raw hr = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) sc_byte, __NV_E4M3);
        return e2m1_value(code) * __half2float(__half(hr));
    }
};

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__global__ void __launch_bounds__(HD) attn_prompt_hip_kernel(const AttnPrompt p, int rows) {
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    extern __shared__ float smem[];
    float* qs = smem;                      // [HD]
    float* ks = qs + HD;                   // [kTileK][HD]
    float* vs = ks + kTileK * HD;          // [kTileK][HD]
    float* scores = vs + kTileK * HD;      // [kTileK]
    float* probs = scores + kTileK;        // [kTileK]
    float* shared = probs + kTileK;        // [4]: m, l, alpha, tilemax

    const int row = blockIdx.x, head = blockIdx.y;
    if (row >= rows || head >= p.sh.n_head) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    qs[tid] = p.q[((size_t) row * p.sh.n_head + head) * HD + tid];
    __syncthreads();

    const KvReader kr = {static_cast<const uint8_t*>(p.kv.k), p.kv_type, p.sh.n_kv, p.kv.cap, p.kv.cs,
                         kv_cell_bytes(KvType::N4, p.sh.n_kv, HD)};
    const KvReader vr = {static_cast<const uint8_t*>(p.kv.v), p.kv_type, p.sh.n_kv, p.kv.cap, p.kv.vcs,
                         kv_cell_bytes(KvType::N4, p.sh.n_kv, HD)};
    const int kvh = p.sh.n_kv > 0 ? head / (p.sh.n_head / p.sh.n_kv) : 0;
    const int64_t pos = p.pos0 + row;
    const int64_t lo = (p.sh.window > 0 && pos - p.sh.window + 1 > 0) ? pos - p.sh.window + 1 : 0;
    const int64_t hi = pos;

    float q4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) q4[i] = qs[lane * 4 + i];
    float o = 0.f;   // thread tid holds output dim tid

    float m = -INFINITY, l = 0.f;
    for (int64_t base_pos = lo; base_pos <= hi; base_pos += kTileK) {
        const int count = (int) min((int64_t) kTileK, hi - base_pos + 1);
        // Stage K and V tiles: each thread loads dim tid of every key in the tile.
        for (int k = 0; k < count; ++k) {
            ks[k * HD + tid] = kr.at(kvh, tid, base_pos + k);
            vs[k * HD + tid] = vr.at(kvh, tid, base_pos + k);
        }
        __syncthreads();
        // Scores: each warp handles keys k = warp, warp+4, ...
        for (int k = warp; k < count; k += 4) {
            float s = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) s = fmaf(q4[i], ks[k * HD + lane * 4 + i], s);
            s = warp_sum(s);
            if (lane == 0) scores[k] = s;
        }
        __syncthreads();
        // Softmax update on warp 0 (lane = key).
        if (warp == 0) {
            const float sv = lane < count ? scores[lane] : -INFINITY;
            float tmax = sv;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, off));
            const float new_m = fmaxf(m, tmax);
            const float alpha = (m == -INFINITY) ? 0.f : expf(m - new_m);
            const float pv = lane < count ? expf(sv - new_m) : 0.f;
            probs[lane] = pv;
            float psum = pv;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) psum += __shfl_xor_sync(0xffffffffu, psum, off);
            if (lane == 0) {
                shared[0] = new_m;
                shared[1] = l * alpha + psum;
            }
        }
        __syncthreads();
        const float new_m = shared[0];
        const float alpha = (m == -INFINITY) ? 0.f : expf(m - new_m);
        l = shared[1];
        m = new_m;
        float acc = o * alpha;
        for (int k = 0; k < count; ++k) acc = fmaf(probs[k], vs[k * HD + tid], acc);
        o = acc;
        __syncthreads();
    }
    const float gate = p.gate[(size_t) row * p.ld_gate + (size_t) head * HD + tid];
    const float sig = 1.0f / (1.0f + expf(-gate));
    const float inv = l > 0.f ? 1.0f / l : 0.f;
    p.out[((size_t) row * p.sh.n_head + head) * HD + tid] = o * inv * sig;
}

}  // namespace

void attn_prompt(const AttnPrompt& p, int rows, void* stream) {
    if (rows <= 0) return;
    if (p.sh.hd != HD || p.sh.n_kv < 1 || p.sh.n_head % p.sh.n_kv)
        throw std::invalid_argument("museglimmer attn_prompt (HIP): unsupported shape");
    const size_t smem = (2 * kTileK * HD + 2 * kTileK + HD + 4) * sizeof(float);
    attn_prompt_hip_kernel<<<dim3((unsigned) rows, (unsigned) p.sh.n_head), dim3(HD), smem,
                             (cudaStream_t) stream>>>(p, rows);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer attn_prompt (HIP): ") + cudaGetErrorString(e));
}

}  // namespace basalt::models::museglimmer
