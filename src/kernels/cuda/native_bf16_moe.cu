// src/kernels/cuda/native_bf16_moe.cu - the bf16 (type 30) experts: gate/up, the softcapped SwiGLU, and down.
//
// The shape is the grouped expert kernel's (one warp per weight row, one pass over the group's entries), but the
// weight row is plain 2-byte bf16 and the activation row is float, so the dot is a straight fp32 fma chain with
// no block scale to apply.  bf16 -> f32 is exact (the top half of an f32), so nothing is rounded on the weight
// side at all.
#include "basalt/kernels/native_bf16_moe.hpp"

#include "basalt/kernels/bf16_bits.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include "basalt/log.hpp"

namespace basalt::kernels {
namespace {

constexpr int kWarps = 8;          // 256 threads, one warp per weight row
constexpr int kThreads = 32 * kWarps;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ const uint8_t* group_blob(const unsigned long long* grp_ptr, const uint8_t* base,
                                                     int64_t stride, int g) {
    return grp_ptr != nullptr ? (const uint8_t*) grp_ptr[g] : base + (size_t) g * (size_t) stride;
}

// 2 * n_ff rows of gate|up; each entry is one token's float activation row.
__global__ void __launch_bounds__(kThreads) bf16_gu_kernel(const uint8_t* __restrict__ base, int64_t stride,
                                                           const unsigned long long* __restrict__ grp_ptr,
                                                           const int32_t* __restrict__ grp_start,
                                                           const int32_t* __restrict__ n_groups, int n_groups_value,
                                                           const int32_t* __restrict__ ent_tok,
                                                           const float* __restrict__ act, int64_t ld_act,
                                                           NativeExpertLayout L, float* __restrict__ gate,
                                                           int64_t ld_gate, float* __restrict__ up, int64_t ld_up) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * kWarps + warp;
    if (row >= 2 * L.n_ff) return;
    const bool is_up = row >= (int) L.n_ff;
    const int r = is_up ? row - (int) L.n_ff : row;
    const size_t w_off = (is_up ? L.up_off : 0) + (size_t) r * L.gu_row;
    const int nw = (int) (L.n_embd / 8);                 // 16-byte words per weight row
    float* dst = is_up ? up : gate;
    const int64_t ld = is_up ? ld_up : ld_gate;
    const int ng = n_groups != nullptr ? *n_groups : n_groups_value;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        if (e0 >= e1) continue;
        const uint4* w = (const uint4*) (group_blob(grp_ptr, base, stride, g) + w_off);
        for (int e = e0; e < e1; ++e) {
            const float* x = act + (int64_t) ent_tok[e] * ld_act;
            float s = 0.0f;
            for (int k = lane; k < nw; k += 32) {
                const uint4 v = w[k];
                const uint16_t* hb = (const uint16_t*) &v;
                const float* xf = x + (size_t) k * 8;
#pragma unroll
                for (int j = 0; j < 8; ++j) s += f32_from_bf16(hb[j]) * xf[j];
            }
            s = warp_sum(s);
            if (lane == 0) dst[(int64_t) e * ld + r] = s;
        }
    }
}

// h = cg tanh(g/cg) * sigmoid(g) * cu tanh(u/cu), the sigmoid on the RAW gate - the grouped kernel's form.
__global__ void bf16_swiglu_kernel(const float* __restrict__ gate, int64_t ld_gate, const float* __restrict__ up,
                                   int64_t ld_up, float* __restrict__ h, int64_t ld_h, int64_t entries, int n_ff,
                                   float cg, float cu) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= entries * n_ff) return;
    const int64_t e = i / n_ff;
    const int k = (int) (i - e * n_ff);
    const float g = gate[e * ld_gate + k], u = up[e * ld_up + k];
    const float gc = cg > 0.0f ? cg * tanhf(g / cg) : g;
    const float uc = cu > 0.0f ? cu * tanhf(u / cu) : u;
    h[e * ld_h + k] = gc * (1.0f / (1.0f + expf(-g))) * uc;
}

// n_embd rows of down; each entry reads its float H row and writes `ent_dst[e]`'s row.
__global__ void __launch_bounds__(kThreads) bf16_down_kernel(const uint8_t* __restrict__ base, int64_t stride,
                                                             const unsigned long long* __restrict__ grp_ptr,
                                                             const int32_t* __restrict__ grp_start,
                                                             const int32_t* __restrict__ n_groups, int n_groups_value,
                                                             const int32_t* __restrict__ ent_dst,
                                                             const float* __restrict__ h, int64_t ld_h,
                                                             NativeExpertLayout L, float* __restrict__ out,
                                                             int64_t ld_out) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * kWarps + warp;
    if (row >= (int) L.n_embd) return;
    const size_t w_off = L.down_off + (size_t) row * L.d_row;
    const int nw = (int) (L.n_ff / 8);
    const int ng = n_groups != nullptr ? *n_groups : n_groups_value;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        if (e0 >= e1) continue;
        const uint4* w = (const uint4*) (group_blob(grp_ptr, base, stride, g) + w_off);
        for (int e = e0; e < e1; ++e) {
            const float* x = h + (int64_t) e * ld_h;
            float s = 0.0f;
            for (int k = lane; k < nw; k += 32) {
                const uint4 v = w[k];
                const uint16_t* hb = (const uint16_t*) &v;
                const float* xf = x + (size_t) k * 8;
#pragma unroll
                for (int j = 0; j < 8; ++j) s += f32_from_bf16(hb[j]) * xf[j];
            }
            s = warp_sum(s);
            if (lane == 0) out[(int64_t) ent_dst[e] * ld_out + row] = s;
        }
    }
}

}  // namespace

size_t native_expert_bf16_scratch_bytes(int64_t entries, int64_t n_ff) {
    const size_t f = (size_t) entries * (size_t) n_ff * sizeof(float);
    return 3 * ((f + 255) & ~(size_t) 255);
}

void native_expert_grouped_bf16(const NativeExpertLayout& L, const uint8_t* base, int64_t stride,
                                const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                                int n_groups_value, const int32_t* ent_tok, const int32_t* ent_dst, int64_t cap_groups,
                                int64_t entries, const float* act, int64_t ld_act, float* gate, int64_t ld_gate,
                                float* up, int64_t ld_up, float* h, int64_t ld_h, float* out, int64_t ld_out,
                                void* stream, int64_t grid_groups) {
    if (L.n_embd % 8 != 0 || L.n_ff % 8 != 0 || L.gu_row % 16 != 0 || L.d_row % 16 != 0) {
        basalt::log::error("basalt", "bf16 experts: geometry %lld x %lld is not whole 16-byte words",
                           (long long) L.n_embd, (long long) L.n_ff);
        std::exit(1);
    }
    if (cap_groups <= 0 || entries <= 0) return;
    static const bool dbg = std::getenv("BASALT_BF16_DEBUG") != nullptr;
    if (dbg) {
        std::fprintf(stderr, "bf16 moe: n_embd %lld n_ff %lld gu_row %zu d_row %zu bytes %zu | cap_groups %lld entries %lld grid_groups %lld\n",
                     (long long) L.n_embd, (long long) L.n_ff, L.gu_row, L.d_row, L.bytes, (long long) cap_groups,
                     (long long) entries, (long long) grid_groups);
    }
    cudaStream_t s = (cudaStream_t) stream;
    int64_t gy = (grid_groups <= 0 || grid_groups > cap_groups) ? cap_groups : grid_groups;
    if (gy <= 0) return;
    const dim3 ggu((unsigned) ((2 * L.n_ff + kWarps - 1) / kWarps), (unsigned) gy);
    bf16_gu_kernel<<<ggu, kThreads, 0, s>>>(base, stride, grp_ptr, grp_start, n_groups, n_groups_value, ent_tok, act,
                                            ld_act, L, gate, ld_gate, up, ld_up);
    const long long nh = (long long) entries * (long long) L.n_ff;
    bf16_swiglu_kernel<<<(unsigned) ((nh + 255) / 256), 256, 0, s>>>(gate, ld_gate, up, ld_up, h, ld_h, entries,
                                                                     (int) L.n_ff, L.gate_softcap, L.up_softcap);
    const dim3 gd((unsigned) ((L.n_embd + kWarps - 1) / kWarps), (unsigned) gy);
    bf16_down_kernel<<<gd, kThreads, 0, s>>>(base, stride, grp_ptr, grp_start, n_groups, n_groups_value, ent_dst, h,
                                             ld_h, L, out, ld_out);
}

}  // namespace basalt::kernels
