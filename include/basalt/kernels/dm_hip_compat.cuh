// include/basalt/kernels/dm_hip_compat.cuh - HIP answers for the CUDA-only primitives the qwen4exp
// expert path uses.  On CUDA these are intrinsics or PTX; on RDNA 4 they are a clock read, a plain
// load, or a per-block fence.
#pragma once
#if defined(__HIP_PLATFORM_AMD__)
#include <hip/hip_runtime.h>

// __ldcv: CUDA's "load, do not cache" (PTX ld.global.cv).  The data here is streaming and read once;
// a plain load is the closest answer, and it is what the L2 policy would give us anyway.
template <class T>
__device__ __forceinline__ T __ldcv(const T* p) { return *p; }

namespace basalt::kernels {
// %globaltimer's stand-in: a nanosecond counter the whole card shares.
__device__ __forceinline__ unsigned long long dm_arch_now() { return clock64(); }
// fence.proxy.async.shared::cta: the generic/async proxy fence between a stage's writer and its readers.
__device__ __forceinline__ void dm_async_fence() { __threadfence_block(); }
}  // namespace basalt::kernels
#endif

#if defined(__HIP_PLATFORM_AMD__)
namespace basalt::kernels {
// gfx12's ocml carries no fp64 sqrt or divide (172 f64 symbols, none of them these), so a kernel that
// pins __dsqrt_rn / __ddiv_rn for bit-exactness cannot link.  These are the standard software forms:
// a float seed refined by Newton in fp64, then Markstein's residual correction, which returns the
// correctly-rounded double for every input the seed is within one ulp on.

// CUDA 12's vector/int8 helpers that this code uses: four packed signed bytes, abs of each.
__device__ __forceinline__ unsigned __vabs4(unsigned v) {
    unsigned r = 0u;
    for (int i = 0; i < 4; ++i) {
        int b = (int) ((v >> (8 * i)) & 0xffu);
        if (b >= 128) b -= 256;
        r |= (unsigned) (unsigned char) (b < 0 ? -b : b) << (8 * i);
    }
    return r;
}
__device__ __forceinline__ double dm_f64_rcp(double b) {
    double r = (double) (1.0f / (float) b);   // correctly rounded f32 seed
    for (int i = 0; i < 4; ++i) r = r * (2.0 - b * r);
    return r;
}
__device__ __forceinline__ double dm_f64_div(double a, double b) {
    const double r = dm_f64_rcp(b);
    const double q = a * r;
    return __builtin_fma(__builtin_fma(-b, q, a), r, q);
}
__device__ __forceinline__ double dm_f64_rsqrt(double x) {
    double r = (double) rsqrtf((float) x);
    for (int i = 0; i < 4; ++i) r = r * (1.5 - 0.5 * x * r * r);
    return r;
}
__device__ __forceinline__ double dm_f64_sqrt(double x) { return x * dm_f64_rsqrt(x); }
__device__ __forceinline__ double dm_up(double x) {
    unsigned long long u;
    __builtin_memcpy(&u, &x, sizeof(u));
    u += 1u;                       // positive values only: the exponents here are all >= 0
    __builtin_memcpy(&x, &u, sizeof(x));
    return x;
}
__device__ __forceinline__ double dm_mul_ru(double a, double b) {
    const double p = a * b;
    return __builtin_fma(a, b, -p) > 0.0 ? dm_up(p) : p;
}
__device__ __forceinline__ double dm_add_ru(double a, double b) {
    const double s = a + b;
    return (a - s) + b > 0.0 ? dm_up(s) : s;
}
__device__ __forceinline__ double dm_sqrt_ru(double x) {
    const double r = dm_f64_sqrt(x);
    return __builtin_fma(r, r, -x) < 0.0 ? dm_up(r) : r;   // r*r rounded down: the true root is above r
}
}  // namespace basalt::kernels
#endif
