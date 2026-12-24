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

__global__ void __launch_bounds__(256) attn_prompt_hip_kernel(const AttnPrompt p, int rows) {
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    constexpr int TK = 16;
    __shared__ float ks[TK * HD];
    __shared__ float vs[TK * HD];

    const int row = (int) blockIdx.x, kvh = (int) blockIdx.y;
    if (row >= rows) return;
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int n_head = p.sh.n_head, n_kv = p.sh.n_kv;
    if (n_kv <= 0 || n_head % n_kv) return;
    const int G = n_head / n_kv;
    if (G > kMaxGroup) return;
    constexpr int NW = 8;
    constexpr int HS = 2;   // HS = ceil(kMaxGroup / NW)
    const KvReader kr = {static_cast<const uint8_t*>(p.kv.k), p.kv_type, n_kv, p.kv.cap, p.kv.cs,
                         kv_cell_bytes(KvType::N4, n_kv, HD)};
    const KvReader vr = {static_cast<const uint8_t*>(p.kv.v), p.kv_type, n_kv, p.kv.cap, p.kv.vcs,
                         kv_cell_bytes(KvType::N4, n_kv, HD)};
    const int64_t pos = p.pos0 + row;
    const int64_t lo = (p.sh.window > 0 && pos - p.sh.window + 1 > 0) ? pos - p.sh.window + 1 : 0;
    const int64_t hi = pos;

    float q[HS][4], o[HS][4], m[HS], l[HS];
#pragma unroll
    for (int sl = 0; sl < HS; ++sl) {
        const int h_in = warp + NW * sl;
        const int hg = kvh * G + h_in;
        const bool ok = h_in < G;
#pragma unroll
        for (int i = 0; i < 4; ++i)
            q[sl][i] = ok ? p.q[((size_t) row * n_head + (size_t) hg) * HD + (size_t) lane * 4 + i] : 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) o[sl][i] = 0.f;
        m[sl] = -INFINITY;
        l[sl] = 0.f;
    }

    for (int64_t base_pos = lo; base_pos <= hi; base_pos += TK) {
        const int count = (int) min((int64_t) TK, hi - base_pos + 1);
        if (p.kv_type == KvType::I8 || p.kv_type == KvType::F16) {
            // 8-dim chunks: one thread per (key, 8 dims); vector codes/halves and one scale per I8 group.
            const int c = tid;             // blockDim == 256, TK * HD / 8 == 256
            const int k = c >> 4, g8 = c & 15;
            if (k < count) {
                const int64_t kp = base_pos + k;
                const int64_t kcell = kp % p.kv.cap;
                const int dim0 = g8 * 8;
                if (p.kv_type == KvType::I8) {
                    const uint8_t* kb = kr.base + (p.kv.cs ? kcell * (int64_t) p.kv.cs : kcell * (int64_t) n_kv * HD);
                    const uint8_t* vb = vr.base + (p.kv.vcs ? kcell * (int64_t) p.kv.vcs : kcell * (int64_t) n_kv * HD);
                    const uint2 kc = *reinterpret_cast<const uint2*>(kb + (size_t) kvh * HD + dim0);
                    const uint2 vc2 = *reinterpret_cast<const uint2*>(vb + (size_t) kvh * HD + dim0);
                    const uint16_t ks_bits = *reinterpret_cast<const uint16_t*>(kb + (size_t) n_kv * HD +
                                               (size_t) (kvh * (HD / kKvGroup) + (dim0 / kKvGroup)) * 2);
                    const uint16_t vs_bits = *reinterpret_cast<const uint16_t*>(vb + (size_t) n_kv * HD +
                                               (size_t) (kvh * (HD / kKvGroup) + (dim0 / kKvGroup)) * 2);
                    const float ksc = __half2float(__ushort_as_half(ks_bits));
                    const float vsc = __half2float(__ushort_as_half(vs_bits));
                    const uint32_t kw[2] = {kc.x, kc.y}, vw[2] = {vc2.x, vc2.y};
#pragma unroll
                    for (int w = 0; w < 2; ++w) {
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const int id = k * HD + dim0 + w * 4 + i;
                            ks[id] = (float) (int8_t) (kw[w] >> (8 * i)) * ksc;
                            vs[id] = (float) (int8_t) (vw[w] >> (8 * i)) * vsc;
                        }
                    }
                } else {
                    const uint8_t* kb = kr.base + (p.kv.cs ? kcell * (int64_t) p.kv.cs : kcell * (int64_t) n_kv * HD * 2);
                    const uint8_t* vb = vr.base + (p.kv.vcs ? kcell * (int64_t) p.kv.vcs : kcell * (int64_t) n_kv * HD * 2);
                    const uint4 kv4 = *reinterpret_cast<const uint4*>(kb + (size_t) kvh * HD * 2 + (size_t) dim0 * 2);
                    const uint4 vv4 = *reinterpret_cast<const uint4*>(vb + (size_t) kvh * HD * 2 + (size_t) dim0 * 2);
                    const uint32_t kw4[4] = {kv4.x, kv4.y, kv4.z, kv4.w};
                    const uint32_t vw4[4] = {vv4.x, vv4.y, vv4.z, vv4.w};
#pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        const __half2 hk = *reinterpret_cast<const __half2*>(&kw4[w]);
                        const __half2 hv = *reinterpret_cast<const __half2*>(&vw4[w]);
                        const float2 fk = __half22float2(hk), fv = __half22float2(hv);
                        ks[k * HD + dim0 + 2 * w] = fk.x;
                        ks[k * HD + dim0 + 2 * w + 1] = fk.y;
                        vs[k * HD + dim0 + 2 * w] = fv.x;
                        vs[k * HD + dim0 + 2 * w + 1] = fv.y;
                    }
                }
            }
        } else {
            for (int idx = tid; idx < TK * HD; idx += 256) {
                const int k = idx / HD, d = idx - k * HD;
                if (k < count) {
                    ks[idx] = kr.at(kvh, d, base_pos + k);
                    vs[idx] = vr.at(kvh, d, base_pos + k);
                }
            }
        }
        __syncthreads();
        for (int k = 0; k < count; ++k) {
            const float* krow = &ks[k * HD];
            const float* vrow = &vs[k * HD];
#pragma unroll
            for (int sl = 0; sl < HS; ++sl) {
                const int h_in = warp + NW * sl;
                if (h_in >= G) continue;
                float sc = 0.f;
#pragma unroll
                for (int i = 0; i < 4; ++i) sc = fmaf(q[sl][i], krow[lane * 4 + i], sc);
                sc = warp_sum(sc);
                const float nm = fmaxf(m[sl], sc);
                const float alpha = (m[sl] == -INFINITY) ? 0.f : exp2f((m[sl] - nm) * 1.4426950408889634f);
                const float pv = exp2f((sc - nm) * 1.4426950408889634f);
                m[sl] = nm;
                l[sl] = l[sl] * alpha + pv;
#pragma unroll
                for (int i = 0; i < 4; ++i) o[sl][i] = fmaf(pv, vrow[lane * 4 + i], o[sl][i] * alpha);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int sl = 0; sl < HS; ++sl) {
        const int h_in = warp + NW * sl;
        if (h_in >= G) continue;
        const int hg = kvh * G + h_in;
        const float inv = l[sl] > 0.f ? 1.0f / l[sl] : 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int d = lane * 4 + i;
            const float gate = p.gate[(size_t) row * (size_t) p.ld_gate + (size_t) hg * HD + (size_t) d];
            const float sig = 1.0f / (1.0f + expf(-gate));
            p.out[((size_t) row * n_head + (size_t) hg) * HD + (size_t) d] = o[sl][i] * inv * sig;
        }
    }
}

}  // namespace

void attn_prompt(const AttnPrompt& p, int rows, void* stream) {
    if (rows <= 0) return;
    if (p.sh.hd != HD || p.sh.n_kv < 1 || p.sh.n_head % p.sh.n_kv)
        throw std::invalid_argument("museglimmer attn_prompt (HIP): unsupported shape");
    if (p.sh.n_kv <= 0 || p.sh.n_head % p.sh.n_kv || p.sh.n_head / p.sh.n_kv > kMaxGroup)
        throw std::invalid_argument("museglimmer attn_prompt (HIP): unsupported group");
    attn_prompt_hip_kernel<<<dim3((unsigned) rows, (unsigned) p.sh.n_kv), dim3(256), 0,
                             (cudaStream_t) stream>>>(p, rows);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer attn_prompt (HIP): ") + cudaGetErrorString(e));
}

}  // namespace basalt::models::museglimmer
