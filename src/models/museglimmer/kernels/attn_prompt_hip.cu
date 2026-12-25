// src/models/museglimmer/kernels/attn_prompt_hip.cu - HIP (gfx1201) prompt attention for Muse Glimmer.
// A straightforward fp32 flash-style attention over the cached cells: one block per (row, head), tiles of 32 keys
// dequantized into shared memory. Correct for every KvType; no TMA/mbarrier (those do not exist on RDNA4).
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/museglimmer/kernels.hpp"
#include "kv_fp4.cuh"
#include "basalt/kernels/hip_wmma.cuh"
#include <cstdlib>

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <algorithm>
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
    constexpr int TK = 8;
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


// Native-WMMA flash-style prompt attention: one block per (16 query rows, query head), 8 warps.
// RDNA4 native operand layout (16x16x16 f16): operand lane (r=lane&15, hk=lane>>4) holds 8 contiguous halves of
// matrix row r at K=hk*8..+7; the output lane (l16,hk) holds D[row=hk*8+j][col=l16] in its 8 floats.
// Warp 0 keeps the 16x128 Q tile in registers, computes QK in 8 native WMMA steps per 16-key tile, runs the
// causal/window mask + online softmax across its 16-lane hk groups (8 query rows per register), publishes the P
// transpose and alpha factors in shared; all 8 warps then accumulate P * V in one native WMMA step each.
constexpr int kWmmaHD = kHeadDim;
constexpr int kKVStride = 136;

__device__ __forceinline__ uint32_t h2_pack_f(float x, float y) {
    __half2 h = __floats2half2_rn(x, y);
    return *reinterpret_cast<const uint32_t*>(&h);
}
using f16x8_t = _Float16 __attribute__((ext_vector_type(8)));
using f32x8_t = float __attribute__((ext_vector_type(8)));

__global__ void __launch_bounds__(256) attn_prompt_wmma_kernel(const AttnPrompt p, int rows, int64_t k_min) {
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    const int kvh = (int) blockIdx.y;
    const int group = (int) blockIdx.z;
    const int n_head = p.sh.n_head, n_kv = p.sh.n_kv;
    if (n_kv <= 0 || n_head % n_kv != 0 || kvh >= n_kv) return;
    const int G = n_head / n_kv;
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int l16 = lane & 15, hk = lane >> 4;
    const int64_t win64 = p.sh.window;
    int64_t qbase, base_start;
    if (win64 > 0) {
        const int64_t kblk = (int64_t) blockIdx.x + k_min;
        const int64_t pbase = 16 * kblk + (win64 - 1);
        qbase = pbase - p.pos0;
        base_start = 16 * kblk > 0 ? 16 * kblk : 0;
    } else {
        qbase = (int64_t) blockIdx.x * 16;
        base_start = 0;
    }
    const int64_t qfirst = std::max<int64_t>(0, qbase), qlast = std::min<int64_t>(rows - 1, qbase + 15);
    if (qfirst > qlast) return;
    const int head = kvh * G + group * 8 + warp;
    const bool head_ok = group * 8 + warp < G;

    __shared__ __align__(16) uint16_t sK[16][kKVStride];
    __shared__ __align__(16) uint16_t sVt[kWmmaHD][24];
    __shared__ __align__(16) uint32_t sP[8][16][8];   // per warp [query][keys 0..15 as halves], stride 32 B

    const KvReader kr = {static_cast<const uint8_t*>(p.kv.k), p.kv_type, n_kv, p.kv.cap, p.kv.cs,
                         kv_cell_bytes(KvType::N4, n_kv, kWmmaHD)};
    const KvReader vr = {static_cast<const uint8_t*>(p.kv.v), p.kv_type, n_kv, p.kv.cap, p.kv.vcs,
                         kv_cell_bytes(KvType::N4, n_kv, kWmmaHD)};

    const int64_t hi_max = p.pos0 + qlast;
    const int64_t lo_min = base_start;

    // Q fragments for this warp's head: lane (l16, hk) holds row l16 at dims ks*16 + hk*8 .. +7
    uint4 qf[8];
    if (head_ok) {
        const int64_t qstride = (int64_t) n_head * kWmmaHD;
        const int64_t r = qbase + l16;
        const float* qrow = (r >= 0 && r < rows) ? (p.q + (int64_t) r * qstride + (int64_t) head * kWmmaHD) : nullptr;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            uint32_t w[4];
            const int d0 = ks * 16 + hk * 8;
            if (qrow) {
#pragma unroll
                for (int j = 0; j < 4; ++j) w[j] = h2_pack_f(qrow[d0 + 2 * j], qrow[d0 + 2 * j + 1]);
            } else {
                w[0] = w[1] = w[2] = w[3] = 0u;
            }
            qf[ks] = make_uint4(w[0], w[1], w[2], w[3]);
        }
    }

    float mst[8], lst[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) { mst[j] = -INFINITY; lst[j] = 0.f; }
    f32x8_t oo[8];
#pragma unroll
    for (int db = 0; db < 8; ++db) oo[db] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const int key_tid = tid >> 4, g8 = tid & 15;

    for (int64_t base_pos = lo_min; base_pos <= hi_max; base_pos += 16) {
        const int count = (int) min((int64_t) 16, hi_max - base_pos + 1);
        if (key_tid < 16) {
            const int dim0 = g8 * 8;
            if (key_tid < count) {
                const int64_t kp = base_pos + key_tid;
                const int64_t kcell = kp % p.kv.cap;
                if (p.kv_type == KvType::F16) {
                    const uint8_t* kb = kr.base + (p.kv.cs ? kcell * (int64_t) p.kv.cs : kcell * (int64_t) n_kv * kWmmaHD * 2);
                    const uint8_t* vb = vr.base + (p.kv.vcs ? kcell * (int64_t) p.kv.vcs : kcell * (int64_t) n_kv * kWmmaHD * 2);
                    const uint4 kv = *reinterpret_cast<const uint4*>(kb + (size_t) kvh * kWmmaHD * 2 + (size_t) dim0 * 2);
                    const uint4 vv = *reinterpret_cast<const uint4*>(vb + (size_t) kvh * kWmmaHD * 2 + (size_t) dim0 * 2);
                    *reinterpret_cast<uint4*>(&sK[key_tid][dim0]) = kv;
                    const uint16_t* vp = reinterpret_cast<const uint16_t*>(&vv);
#pragma unroll
                    for (int i = 0; i < 8; ++i) sVt[dim0 + i][key_tid] = vp[i];
                } else if (p.kv_type == KvType::I8) {
                    const uint8_t* kb = kr.base + (p.kv.cs ? kcell * (int64_t) p.kv.cs : kcell * (int64_t) n_kv * kWmmaHD);
                    const uint8_t* vb = vr.base + (p.kv.vcs ? kcell * (int64_t) p.kv.vcs : kcell * (int64_t) n_kv * kWmmaHD);
                    const uint2 kc = *reinterpret_cast<const uint2*>(kb + (size_t) kvh * kWmmaHD + dim0);
                    const uint2 vc = *reinterpret_cast<const uint2*>(vb + (size_t) kvh * kWmmaHD + dim0);
                    const uint16_t ksb = *reinterpret_cast<const uint16_t*>(kb + (size_t) n_kv * kWmmaHD +
                                             (size_t) (kvh * (kWmmaHD / kKvGroup) + (dim0 / kKvGroup)) * 2);
                    const uint16_t vsb = *reinterpret_cast<const uint16_t*>(vb + (size_t) n_kv * kWmmaHD +
                                             (size_t) (kvh * (kWmmaHD / kKvGroup) + (dim0 / kKvGroup)) * 2);
                    const float ksc = __half2float(__ushort_as_half(ksb));
                    const float vsc = __half2float(__ushort_as_half(vsb));
                    const uint32_t kw[2] = {kc.x, kc.y}, vw[2] = {vc.x, vc.y};
                    uint32_t kh[4];
#pragma unroll
                    for (int w = 0; w < 2; ++w) {
                        kh[2 * w] = h2_pack_f((float) (int8_t) (kw[w] >> 0) * ksc, (float) (int8_t) (kw[w] >> 8) * ksc);
                        kh[2 * w + 1] = h2_pack_f((float) (int8_t) (kw[w] >> 16) * ksc, (float) (int8_t) (kw[w] >> 24) * ksc);
                        const uint32_t vh0 = h2_pack_f((float) (int8_t) (vw[w] >> 0) * vsc, (float) (int8_t) (vw[w] >> 8) * vsc);
                        const uint32_t vh1 = h2_pack_f((float) (int8_t) (vw[w] >> 16) * vsc, (float) (int8_t) (vw[w] >> 24) * vsc);
                        sVt[dim0 + 4 * w + 0][key_tid] = (uint16_t) (vh0 & 0xffffu);
                        sVt[dim0 + 4 * w + 1][key_tid] = (uint16_t) (vh0 >> 16);
                        sVt[dim0 + 4 * w + 2][key_tid] = (uint16_t) (vh1 & 0xffffu);
                        sVt[dim0 + 4 * w + 3][key_tid] = (uint16_t) (vh1 >> 16);
                    }
                    *reinterpret_cast<uint4*>(&sK[key_tid][dim0]) = make_uint4(kh[0], kh[1], kh[2], kh[3]);
                } else {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int d = dim0 + i;
                        *reinterpret_cast<__half*>(&sK[key_tid][d]) = __float2half_rn(kr.at(kvh, d, kp));
                        *reinterpret_cast<__half*>(&sVt[d][key_tid]) = __float2half_rn(vr.at(kvh, d, kp));
                    }
                }
            } else {
                *reinterpret_cast<uint4*>(&sK[key_tid][dim0]) = make_uint4(0, 0, 0, 0);
#pragma unroll
                for (int i = 0; i < 8; ++i) sVt[dim0 + i][key_tid] = 0;
            }
        }
        __syncthreads();

        if (head_ok) {
            // QK for this warp's head
            f32x8_t sc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const uint4 kk = *reinterpret_cast<const uint4*>(&sK[l16][ks * 16 + hk * 8]);
                const f16x8_t kf = *reinterpret_cast<const f16x8_t*>(&kk);
                const f16x8_t qv = *reinterpret_cast<const f16x8_t*>(&qf[ks]);
                sc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(qv, kf, sc);
            }
            const int64_t win = p.sh.window;
            const int64_t kp = base_pos + l16;
            const bool key_present = l16 < count;
            float alp[8];
            const float L2E = 1.4426950408889634f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int qr = hk * 8 + j;
                const int64_t qidx = qbase + qr;
                const bool qv_ok = qidx >= 0 && qidx < rows;
                const int64_t qpos = p.pos0 + qidx;
                const bool ok = key_present && qv_ok && kp <= qpos && (win == 0 || kp > qpos - win);
                const float s = ok ? sc[j] : -INFINITY;
                float mx = s;
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
                const float nm = fmaxf(mst[j], mx);
                const float al = (mst[j] == -INFINITY) ? 0.f : exp2f((mst[j] - nm) * L2E);
                const float p = (s == -INFINITY) ? 0.f : exp2f((s - nm) * L2E);
                float sum = p;
                sum += __shfl_xor_sync(0xffffffffu, sum, 1);
                sum += __shfl_xor_sync(0xffffffffu, sum, 2);
                sum += __shfl_xor_sync(0xffffffffu, sum, 4);
                sum += __shfl_xor_sync(0xffffffffu, sum, 8);
                mst[j] = nm;
                lst[j] = lst[j] * al + sum;
                alp[j] = al;
                reinterpret_cast<__half*>(&sP[warp][qr][0])[l16] = __float2half_rn(p);
            }
            __syncwarp();
            const uint4 pu = *reinterpret_cast<const uint4*>(&sP[warp][l16][hk * 4]);
            const f16x8_t pf = *reinterpret_cast<const f16x8_t*>(&pu);
#pragma unroll
            for (int db = 0; db < 8; ++db) {
#pragma unroll
                for (int j = 0; j < 8; ++j) oo[db][j] *= alp[j];
                const int dim = db * 16 + l16;
                const uint4 vu = *reinterpret_cast<const uint4*>(&sVt[dim][hk * 8]);
                const f16x8_t vf = *reinterpret_cast<const f16x8_t*>(&vu);
                oo[db] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(pf, vf, oo[db]);
            }
        }
        __syncthreads();
    }

    if (head_ok) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int qr = hk * 8 + j;
            const int64_t r = qbase + qr;
            if (r < 0 || r >= rows) continue;
            const float il = lst[j] > 0.f ? 1.f / lst[j] : 0.f;
            const int64_t gbase = r * p.ld_gate + (int64_t) head * kWmmaHD;
            const int64_t obase = (r * n_head + head) * kWmmaHD;
#pragma unroll
            for (int db = 0; db < 8; ++db) {
                const int dim = db * 16 + l16;
                const float gate = p.gate[gbase + dim];
                const float sig = 1.f / (1.f + expf(-gate));
                p.out[obase + dim] = oo[db][j] * il * sig;
            }
        }
    }
}



using i32x2_a = int __attribute__((ext_vector_type(2)));
__device__ __forceinline__ uint2 pack_f8x8(const float v[8]) {
    const uint32_t p0 = __builtin_amdgcn_cvt_pk_fp8_f32(v[0], v[1], 0u, false);
    const uint32_t p1 = __builtin_amdgcn_cvt_pk_fp8_f32(v[2], v[3], 0u, false);
    const uint32_t p2 = __builtin_amdgcn_cvt_pk_fp8_f32(v[4], v[5], 0u, false);
    const uint32_t p3 = __builtin_amdgcn_cvt_pk_fp8_f32(v[6], v[7], 0u, false);
    return make_uint2((p0 & 0xffffu) | ((p1 & 0xffffu) << 16), (p2 & 0xffffu) | ((p3 & 0xffffu) << 16));
}
__device__ __forceinline__ uint32_t pack_f8x4(const float v[4]) {
    const uint32_t p0 = __builtin_amdgcn_cvt_pk_fp8_f32(v[0], v[1], 0u, false);
    const uint32_t p1 = __builtin_amdgcn_cvt_pk_fp8_f32(v[2], v[3], 0u, false);
    return (p0 & 0xffffu) | ((p1 & 0xffffu) << 16);
}
__device__ __forceinline__ void kv_load4(const KvReader& rd, KvType type, int kvh, int dim0, int64_t pos,
                                          float out[4]) {
    const int64_t cell = pos % rd.cap;
    if (type == KvType::I8) {
        const uint8_t* base = rd.base + (int64_t) cell * (rd.cs ? rd.cs : (int64_t) rd.n_kv * HD);
        const uint32_t w = *reinterpret_cast<const uint32_t*>(base + (size_t) kvh * HD + dim0);
        const uint16_t sb = *reinterpret_cast<const uint16_t*>(base + (size_t) rd.n_kv * HD +
                            (size_t) (kvh * (HD / kKvGroup) + dim0 / kKvGroup) * 2);
        const float sc = __half2float(__ushort_as_half(sb));
#pragma unroll
        for (int i = 0; i < 4; ++i) out[i] = (float) (int8_t) (w >> (8 * i)) * sc;
        return;
    }
    if (type == KvType::F16) {
        const uint8_t* base = rd.base + (int64_t) cell * (rd.cs ? rd.cs : (int64_t) rd.n_kv * HD * 2);
        const uint2 w = *reinterpret_cast<const uint2*>(base + (size_t) kvh * HD * 2 + (size_t) dim0 * 2);
        const uint32_t hw[2] = {w.x, w.y};
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&hw[i]));
            out[2 * i] = f.x; out[2 * i + 1] = f.y;
        }
        return;
    }
    if (type == KvType::F8) {
        const uint8_t* base = rd.base + (int64_t) cell * (rd.cs ? rd.cs : (int64_t) rd.n_kv * HD);
        const uint32_t w = *reinterpret_cast<const uint32_t*>(base + (size_t) kvh * HD + dim0);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const __half_raw hr = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) ((w >> (8 * i)) & 0xffu), __NV_E4M3);
            out[i] = __half2float(__half(hr));
        }
        return;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) out[i] = rd.at(kvh, dim0 + i, pos);
}

// Decode the attention's key/value span once into FP8 buffers (K with a per-(key,kv-head) scale;
// V with the existing per-(kv-head,dim) vmax/vfin scale) so every query tile reads FP8 directly.
__global__ void __launch_bounds__(256) attn_fp8_predecode_kernel(const AttnPrompt p, int64_t key_base, int64_t nkeys,
                                                                   const float* __restrict__ vinv,
                                                                   uint8_t* __restrict__ kbuf,
                                                                   uint8_t* __restrict__ vbuf,
                                                                   float* __restrict__ kscale) {
    const int warp = (int) (threadIdx.x >> 5), lane = (int) threadIdx.x & 31;
    const int task = (int) blockIdx.x * 8 + warp;
    const int n_kv = p.sh.n_kv;
    if ((int64_t) task >= nkeys * n_kv) return;
    const int kvh = task % n_kv;
    const int64_t ji = task / n_kv;
    const int64_t pos = key_base + ji;
    const int dim0 = lane * 4;
    const KvReader kr = {static_cast<const uint8_t*>(p.kv.k), p.kv_type, n_kv, p.kv.cap, p.kv.cs,
                         kv_cell_bytes(KvType::N4, n_kv, HD)};
    const KvReader vr = {static_cast<const uint8_t*>(p.kv.v), p.kv_type, n_kv, p.kv.cap, p.kv.vcs,
                         kv_cell_bytes(KvType::N4, n_kv, HD)};
    float kv[4], vv[4];
    kv_load4(kr, p.kv_type, kvh, dim0, pos, kv);
    kv_load4(vr, p.kv_type, kvh, dim0, pos, vv);
    float lmax = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) lmax = fmaxf(lmax, fabsf(kv[i]));
#pragma unroll
    for (int o = 16; o; o >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, o));
    const float ks_ = lmax > 0.f ? lmax / 448.f : 0.f;
    const float invk = lmax > 0.f ? 448.f / lmax : 0.f;
    float kq[4], vq[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        kq[i] = kv[i] * invk;
        vq[i] = vv[i] * vinv[kvh * HD + dim0 + i];
    }
    const size_t base = ((size_t) ji * (size_t) n_kv + (size_t) kvh) * (size_t) HD + (size_t) dim0;
    *reinterpret_cast<uint32_t*>(kbuf + base) = pack_f8x4(kq);
    *reinterpret_cast<uint32_t*>(vbuf + base) = pack_f8x4(vq);
    if (lane == 0) kscale[(size_t) ji * (size_t) n_kv + (size_t) kvh] = ks_;
}

__global__ void attn_fp8_vmax_kernel(const AttnPrompt p, int64_t kend, uint32_t* __restrict__ vmax) {
    const int kvh = (int) blockIdx.x, d = (int) threadIdx.x;
    if (kvh >= p.sh.n_kv || d >= HD) return;
    const KvReader vr = {static_cast<const uint8_t*>(p.kv.v), p.kv_type, p.sh.n_kv, p.kv.cap, p.kv.vcs,
                         kv_cell_bytes(KvType::N4, p.sh.n_kv, HD)};
    const int64_t kstart = std::max<int64_t>(0, kend + 1 - p.kv.cap);
    float mx = 0.f;
    for (int64_t pos = kstart + (int64_t) blockIdx.y; pos <= kend; pos += (int64_t) gridDim.y)
        mx = fmaxf(mx, fabsf(vr.at(kvh, d, pos)));
    if (mx > 0.f) atomicMax(&vmax[kvh * HD + d], __float_as_uint(mx));
}
__global__ void attn_fp8_vfin_kernel(uint32_t* __restrict__ vmax, float* __restrict__ vfac,
                                      float* __restrict__ vinv, int n) {
    const int i = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (i >= n) return;
    const float mx = __uint_as_float(vmax[i]);
    const float inv = mx > 0.f ? 448.f / mx : 0.f;
    vinv[i] = inv;
    vfac[i] = inv > 0.f ? 1.f / (inv * 448.f) : 0.f;
}

__global__ void __launch_bounds__(256) attn_prompt_fp8_kernel(const AttnPrompt p, int rows, int64_t k_min,
                                                                const float* __restrict__ vfac,
                                                                const uint8_t* __restrict__ kbuf,
                                                                const uint8_t* __restrict__ vbuf,
                                                                const float* __restrict__ kscale,
                                                                int64_t key_base, int64_t key_end) {
    const int kvh = (int) blockIdx.y, group = (int) blockIdx.z;
    const int n_head = p.sh.n_head, n_kv = p.sh.n_kv;
    if (n_kv <= 0 || n_head % n_kv != 0 || kvh >= n_kv) return;
    const int G = n_head / n_kv;
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int l16 = lane & 15, hk = lane >> 4;
    const int64_t win64 = p.sh.window;
    int64_t qbase, base_start;
    if (win64 > 0) {
        const int64_t kblk = (int64_t) blockIdx.x + k_min;
        const int64_t pbase = 16 * kblk + (win64 - 1);
        qbase = pbase - p.pos0;
        base_start = 16 * kblk > 0 ? 16 * kblk : 0;
    } else {
        qbase = (int64_t) blockIdx.x * 16;
        base_start = 0;
    }
    const int64_t qfirst = std::max<int64_t>(0, qbase), qlast = std::min<int64_t>(rows - 1, qbase + 15);
    if (qfirst > qlast) return;
    const int head = kvh * G + group * 8 + warp;
    const bool active = group * 8 + warp < G;

    __shared__ __align__(16) uint8_t sK[32][136];
    __shared__ __align__(16) uint8_t sVt[2][kWmmaHD][24];
    __shared__ __align__(16) uint8_t sP[2][8][16][24];
    __shared__ float sQS[8][16];
    __shared__ float sKS[32];

    const KvReader kr = {static_cast<const uint8_t*>(p.kv.k), p.kv_type, n_kv, p.kv.cap, p.kv.cs,
                         kv_cell_bytes(KvType::N4, n_kv, kWmmaHD)};
    const KvReader vr = {static_cast<const uint8_t*>(p.kv.v), p.kv_type, n_kv, p.kv.cap, p.kv.vcs,
                         kv_cell_bytes(KvType::N4, n_kv, kWmmaHD)};
    const int64_t hi_max = p.pos0 + qlast;
    const int64_t lo_min = base_start;

    // Q: per query-row scale, FP8 fragments (lane (l16, hk) holds row l16, dims ks*16+hk*8..+7)
    i32x2_a qf8[8];
    if (active) {
        const int64_t qstride = (int64_t) n_head * kWmmaHD;
        const int64_t r = qbase + l16;
        const float* qrow = (r >= 0 && r < rows) ? (p.q + (int64_t) r * qstride + (int64_t) head * kWmmaHD) : nullptr;
        float lmax = 0.f;
        if (qrow) {
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const float* qp = qrow + ks * 16 + hk * 8;
#pragma unroll
                for (int i = 0; i < 8; ++i) lmax = fmaxf(lmax, fabsf(qp[i]));
            }
        }
        lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, 16));
        const float qs = lmax > 0.f ? lmax / 448.f : 0.f;
        const float invq = lmax > 0.f ? 448.f / lmax : 0.f;
        if (hk == 0) sQS[warp][l16] = qs;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            float v[8];
            if (qrow) {
                const float* qp = qrow + ks * 16 + hk * 8;
#pragma unroll
                for (int i = 0; i < 8; ++i) v[i] = qp[i] * invq;
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) v[i] = 0.f;
            }
            const uint2 q = pack_f8x8(v);
            qf8[ks] = i32x2_a{(int) q.x, (int) q.y};
        }
        __syncwarp();
    }
    float qsc[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) qsc[j] = active ? sQS[warp][hk * 8 + j] : 0.f;

    float mst[8], lst[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) { mst[j] = -INFINITY; lst[j] = 0.f; }
    f32x8_t oo[8];
#pragma unroll
    for (int db = 0; db < 8; ++db) oo[db] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const int key_lane = tid >> 4, g8 = tid & 15;
    const int dim0 = g8 * 8;

    for (int64_t base_pos = lo_min; base_pos <= hi_max; base_pos += 32) {
        const int count = (int) min((int64_t) 32, hi_max - base_pos + 1);
#pragma unroll
        for (int jt = 0; jt < 2; ++jt) {
            const int key_tid = key_lane + jt * 16;
            const int64_t kp = base_pos + key_tid;
            if (key_tid < count && kp >= key_base && kp <= key_end) {
                const size_t j = (size_t) (kp - key_base);
                const size_t off = (j * (size_t) n_kv + (size_t) kvh) * (size_t) kWmmaHD + (size_t) dim0;
                const uint2 kq = *reinterpret_cast<const uint2*>(kbuf + off);
                const uint2 vq = *reinterpret_cast<const uint2*>(vbuf + off);
                *reinterpret_cast<uint2*>(&sK[key_tid][dim0]) = kq;
                const uint8_t* v8 = reinterpret_cast<const uint8_t*>(&vq);
                const int panel = key_tid >> 4, kcol = key_tid & 15;
#pragma unroll
                for (int i = 0; i < 8; ++i) sVt[panel][dim0 + i][kcol] = v8[i];
                if (g8 == 0) sKS[key_tid] = kscale[j * (size_t) n_kv + (size_t) kvh];
            } else {
                *reinterpret_cast<uint2*>(&sK[key_tid][dim0]) = make_uint2(0, 0);
                const int panel = key_tid >> 4, kcol = key_tid & 15;
#pragma unroll
                for (int i = 0; i < 8; ++i) sVt[panel][dim0 + i][kcol] = 0;
                if (g8 == 0) sKS[key_tid] = 0.f;
            }
        }        __syncthreads();

        if (active) {
            f32x8_t sc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            f32x8_t sc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const uint2 kk0 = *reinterpret_cast<const uint2*>(&sK[l16][ks * 16 + hk * 8]);
                const i32x2_a kf0 = i32x2_a{(int) kk0.x, (int) kk0.y};
                const uint2 kk1 = *reinterpret_cast<const uint2*>(&sK[16 + l16][ks * 16 + hk * 8]);
                const i32x2_a kf1 = i32x2_a{(int) kk1.x, (int) kk1.y};
                sc0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(qf8[ks], kf0, sc0);
                sc1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(qf8[ks], kf1, sc1);
            }
            const float kscol0 = sKS[l16], kscol1 = sKS[16 + l16];
            const int64_t win = p.sh.window;
            const int64_t kp0 = base_pos + l16, kp1 = base_pos + 16 + l16;
            const bool kp_ok0 = l16 < count, kp_ok1 = 16 + l16 < count;
            const float L2E = 1.4426950408889634f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int qr = hk * 8 + j;
                const int64_t qidx = qbase + qr;
                const bool qv_ok = qidx >= 0 && qidx < rows;
                const int64_t qpos = p.pos0 + qidx;
                const bool ok0 = kp_ok0 && qv_ok && kp0 <= qpos && (win == 0 || kp0 > qpos - win);
                const bool ok1 = kp_ok1 && qv_ok && kp1 <= qpos && (win == 0 || kp1 > qpos - win);
                const float s0 = ok0 ? sc0[j] * qsc[j] * kscol0 : -INFINITY;
                const float s1 = ok1 ? sc1[j] * qsc[j] * kscol1 : -INFINITY;
                float mx = fmaxf(s0, s1);
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
                const float nm = fmaxf(mst[j], mx);
                const float al = (mst[j] == -INFINITY || nm == mst[j]) ? 1.f : exp2f((mst[j] - nm) * L2E);
                const float p0 = (s0 == -INFINITY) ? 0.f : exp2f((s0 - nm) * L2E);
                const float p1 = (s1 == -INFINITY) ? 0.f : exp2f((s1 - nm) * L2E);
                if (al != 1.f) {
#pragma unroll
                    for (int db = 0; db < 8; ++db) oo[db][j] *= al;
                }
                float sum = p0 + p1;
                sum += __shfl_xor_sync(0xffffffffu, sum, 1);
                sum += __shfl_xor_sync(0xffffffffu, sum, 2);
                sum += __shfl_xor_sync(0xffffffffu, sum, 4);
                sum += __shfl_xor_sync(0xffffffffu, sum, 8);
                mst[j] = nm;
                lst[j] = lst[j] * al + sum;
                sP[0][warp][qr][l16] = (uint8_t) (__builtin_amdgcn_cvt_pk_fp8_f32(p0 * 448.f, 0.f, 0u, false) & 0xffu);
                sP[1][warp][qr][l16] = (uint8_t) (__builtin_amdgcn_cvt_pk_fp8_f32(p1 * 448.f, 0.f, 0u, false) & 0xffu);
            }
            __syncwarp();
            const uint2 pu0 = *reinterpret_cast<const uint2*>(&sP[0][warp][l16][hk * 8]);
            const uint2 pu1 = *reinterpret_cast<const uint2*>(&sP[1][warp][l16][hk * 8]);
            const i32x2_a pf0 = i32x2_a{(int) pu0.x, (int) pu0.y};
            const i32x2_a pf1 = i32x2_a{(int) pu1.x, (int) pu1.y};
#pragma unroll
            for (int db = 0; db < 8; ++db) {
                const int dim = db * 16 + l16;
                const uint2 vu0 = *reinterpret_cast<const uint2*>(&sVt[0][dim][hk * 8]);
                const uint2 vu1 = *reinterpret_cast<const uint2*>(&sVt[1][dim][hk * 8]);
                const i32x2_a vf0 = i32x2_a{(int) vu0.x, (int) vu0.y};
                const i32x2_a vf1 = i32x2_a{(int) vu1.x, (int) vu1.y};
                oo[db] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(pf0, vf0, oo[db]);
                oo[db] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(pf1, vf1, oo[db]);
            }
        }
        __syncthreads();
    }

    if (active) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int qr = hk * 8 + j;
            const int64_t r = qbase + qr;
            if (r < 0 || r >= rows) continue;
            const float il = lst[j] > 0.f ? 1.f / lst[j] : 0.f;
            const int64_t gbase = r * p.ld_gate + (int64_t) head * kWmmaHD;
            const int64_t obase = (r * n_head + head) * kWmmaHD;
#pragma unroll
            for (int db = 0; db < 8; ++db) {
                const int dim = db * 16 + l16;
                const float gate = p.gate[gbase + dim];
                const float sig = 1.f / (1.f + expf(-gate));
                p.out[obase + dim] = oo[db][j] * il * sig * vfac[kvh * kWmmaHD + dim];
            }
        }
    }
}

static float* g_attn_vfac = nullptr;
static float* g_attn_vinv = nullptr;
static size_t g_attn_vcap = 0;
static uint8_t* g_attn_kfp8 = nullptr;
static uint8_t* g_attn_vfp8 = nullptr;
static float* g_attn_kscale = nullptr;
static size_t g_attn_kvcap = 0, g_attn_kscap = 0;

}  // namespace

void attn_prompt(const AttnPrompt& p, int rows, void* stream) {
    if (rows <= 0) return;
    if (p.sh.hd != HD || p.sh.n_kv < 1 || p.sh.n_head % p.sh.n_kv)
        throw std::invalid_argument("museglimmer attn_prompt (HIP): unsupported shape");
    if (p.sh.n_kv <= 0 || p.sh.n_head % p.sh.n_kv || p.sh.n_head / p.sh.n_kv > kMaxGroup)
        throw std::invalid_argument("museglimmer attn_prompt (HIP): unsupported group");
    static const bool attn_old = std::getenv("BASALT_ATTN_OLD") != nullptr;
    static const bool attn_f16 = std::getenv("BASALT_ATTN_F16") ? (std::atoi(std::getenv("BASALT_ATTN_F16")) != 0) : false;
    static const bool attn_fp8 = !attn_f16 && (std::getenv("BASALT_ATTN_FP8") ? (std::atoi(std::getenv("BASALT_ATTN_FP8")) != 0) : true);
    if (!attn_old && attn_fp8) {
        const int G = p.sh.n_head / p.sh.n_kv;
        const unsigned groups = (unsigned) ((G + 7) / 8);
        const int64_t win = p.sh.window;
        int64_t kmin = 0;
        unsigned rts;
        if (win > 0) {
            const auto floordiv16 = [](int64_t a) { return a >= 0 ? a / 16 : -((-a + 15) / 16); };
            const int64_t phase = win - 1;
            kmin = floordiv16(p.pos0 - phase);
            const int64_t kmax = floordiv16(p.pos0 + rows - 1 - phase);
            rts = (unsigned) (kmax - kmin + 1);
        } else {
            rts = (unsigned) ((rows + 15) / 16);
        }
        const size_t need = (size_t) p.sh.n_kv * (size_t) kWmmaHD * sizeof(float) * 2;
        if (need > g_attn_vcap) {
            if (g_attn_vfac) cudaFree(g_attn_vfac);
            if (g_attn_vinv) cudaFree(g_attn_vinv);
            g_attn_vfac = g_attn_vinv = nullptr;
            g_attn_vcap = 0;
            if (cudaMalloc(&g_attn_vfac, need / 2) != cudaSuccess ||
                cudaMalloc(&g_attn_vinv, need / 2) != cudaSuccess) {
                cudaGetLastError();
                throw std::runtime_error("museglimmer attn_prompt (HIP): FP8 scale workspace");
            }
            g_attn_vcap = need;
        }
        const int64_t kend = p.pos0 + rows - 1;
        const int64_t key_base = win > 0 ? std::max<int64_t>(0, (int64_t) 16 * kmin) : 0;
        const int64_t nkeys = kend - key_base + 1;
        const size_t kvneed = (size_t) nkeys * (size_t) p.sh.n_kv * (size_t) kWmmaHD;
        const size_t ksneed = (size_t) nkeys * (size_t) p.sh.n_kv;
        if (kvneed > g_attn_kvcap) {
            if (g_attn_kfp8) cudaFree(g_attn_kfp8);
            if (g_attn_vfp8) cudaFree(g_attn_vfp8);
            g_attn_kfp8 = g_attn_vfp8 = nullptr;
            g_attn_kvcap = 0;
            if (cudaMalloc(&g_attn_kfp8, kvneed) != cudaSuccess || cudaMalloc(&g_attn_vfp8, kvneed) != cudaSuccess) {
                cudaGetLastError();
                throw std::runtime_error("museglimmer attn_prompt (HIP): FP8 K/V workspace");
            }
            g_attn_kvcap = kvneed;
        }
        if (ksneed > g_attn_kscap) {
            if (g_attn_kscale) cudaFree(g_attn_kscale);
            g_attn_kscale = nullptr;
            g_attn_kscap = 0;
            if (cudaMalloc(&g_attn_kscale, ksneed * sizeof(float)) != cudaSuccess) {
                cudaGetLastError();
                throw std::runtime_error("museglimmer attn_prompt (HIP): FP8 K scale workspace");
            }
            g_attn_kscap = ksneed;
        }
        const int nchunks = 64;
        if (cudaMemsetAsync(g_attn_vfac, 0, need / 2, (cudaStream_t) stream) != cudaSuccess)
            throw std::runtime_error("museglimmer attn_prompt (HIP): FP8 scale clear");
        attn_fp8_vmax_kernel<<<dim3((unsigned) p.sh.n_kv, (unsigned) nchunks), dim3(128), 0, (cudaStream_t) stream>>>(
            p, kend, reinterpret_cast<uint32_t*>(g_attn_vfac));
        const int nscale = (int) p.sh.n_kv * kWmmaHD;
        attn_fp8_vfin_kernel<<<dim3((unsigned) ((nscale + 255) / 256)), dim3(256), 0, (cudaStream_t) stream>>>(
            reinterpret_cast<uint32_t*>(g_attn_vfac), g_attn_vfac, g_attn_vinv, nscale);
        if (nkeys > 0) {
            const int64_t tasks = nkeys * (int64_t) p.sh.n_kv;
            const unsigned pblocks = (unsigned) ((tasks + 7) / 8);
            attn_fp8_predecode_kernel<<<dim3(pblocks), dim3(256), 0, (cudaStream_t) stream>>>(
                p, key_base, nkeys, g_attn_vinv, g_attn_kfp8, g_attn_vfp8, g_attn_kscale);
        }
        attn_prompt_fp8_kernel<<<dim3(rts, (unsigned) p.sh.n_kv, groups), dim3(256), 0, (cudaStream_t) stream>>>(
            p, rows, kmin, g_attn_vfac, g_attn_kfp8, g_attn_vfp8, g_attn_kscale, key_base, kend);
    } else if (!attn_old) {
        const int G = p.sh.n_head / p.sh.n_kv;
        const unsigned groups = (unsigned) ((G + 7) / 8);
        const int64_t win = p.sh.window;
        int64_t kmin = 0;
        unsigned rts;
        if (win > 0) {
            const auto floordiv16 = [](int64_t a) { return a >= 0 ? a / 16 : -((-a + 15) / 16); };
            const int64_t phase = win - 1;
            kmin = floordiv16(p.pos0 - phase);
            const int64_t kmax = floordiv16(p.pos0 + rows - 1 - phase);
            rts = (unsigned) (kmax - kmin + 1);
        } else {
            rts = (unsigned) ((rows + 15) / 16);
        }
        attn_prompt_wmma_kernel<<<dim3(rts, (unsigned) p.sh.n_kv, groups), dim3(256), 0,
                                  (cudaStream_t) stream>>>(p, rows, kmin);
    } else {
        attn_prompt_hip_kernel<<<dim3((unsigned) rows, (unsigned) p.sh.n_kv), dim3(256), 0,
                                 (cudaStream_t) stream>>>(p, rows);
    }
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer attn_prompt (HIP): ") + cudaGetErrorString(e));
}

}  // namespace basalt::models::museglimmer
