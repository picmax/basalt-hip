// tests/kernels/native_bf16_moe_parity.cpp - the bf16 (type 30) expert kernels against a float64 host reference.
//
//     build/native_bf16_moe_parity    the checks (a ctest; needs the GPU)
//
// The contract: for every entry e of every group, gate/up rows are the fp32 dot of the weight row with the entry's
// float activation row, H is the softcapped SwiGLU of the pair, and the down rows are the fp32 dot of H.  The
// reference below computes that in double on the host from the same bytes, so it checks the element contract (row
// offsets, the up half of the blob, the down offset) and the call geometry (which entries write which rows) at once.
//
// The kernels' own order is fixed, so the tolerance is not "close enough": a wrong offset or a dropped scale shows
// up as an O(1) difference, while correct code agrees to ~1e-6 relative (fp32 accumulation vs double).
#include "basalt/kernels/native_bf16_moe.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = basalt::kernels;

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    std::printf("  %-58s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++failures;
}

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::printf("cuda: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

float bf16_round(float f) {   // the pack's own rounding, so the reference sees the bytes the kernel sees
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint32_t lsb = (u >> 16) & 1u;
    u = u + 0x7FFFu + lsb;
    const uint16_t h = (uint16_t) (u >> 16);
    const uint32_t back = (uint32_t) h << 16;
    std::memcpy(&f, &back, 4);
    return f;
}

float f32_of(uint16_t h) {
    const uint32_t u = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

}  // namespace

int main() {
    const int64_t E = 256, F = 64, n_expert = 4, n_groups = 3;
    const int64_t entries = 7;                       // 3 + 2 + 2 entries over 3 groups, group 3 empty
    const float cg = 4.0f, cu = 25.0f;

    k::NativeExpertLayout L = k::native_expert_layout(30, 30, E, F);
    L.gate_softcap = cg;
    L.up_softcap = cu;
    std::printf("bf16 experts: n_embd %lld, n_ff %lld, gu_row %zu, d_row %zu, blob %zu B\n", (long long) E,
                (long long) F, L.gu_row, L.d_row, L.bytes);

    // ---- the blobs: one per expert, random weights rounded to bf16 exactly as a pack would carry them
    std::mt19937 rng(12345);
    std::normal_distribution<float> nd(0.0f, 0.05f);
    std::vector<std::vector<uint16_t>> blob(n_expert);
    for (int64_t q = 0; q < n_expert; ++q) {
        blob[q].resize(L.bytes / 2);
        for (auto& w : blob[q]) {
            const float v = bf16_round(nd(rng));
            uint32_t u;
            std::memcpy(&u, &v, 4);
            w = (uint16_t) (u >> 16);
        }
    }
    std::vector<unsigned long long> host_ptr(n_expert);
    for (int64_t q = 0; q < n_expert; ++q) {
        void* d = nullptr;
        ck(cudaMalloc(&d, blob[q].size() * 2), "blob");
        ck(cudaMemcpy(d, blob[q].data(), blob[q].size() * 2, cudaMemcpyHostToDevice), "blob copy");
        host_ptr[q] = (unsigned long long) d;
    }
    unsigned long long* ptr = nullptr;   // the plan's pointer array lives on the device, as ex_ptr_ does
    ck(cudaMalloc(&ptr, host_ptr.size() * sizeof(unsigned long long)), "ptr");
    ck(cudaMemcpy(ptr, host_ptr.data(), host_ptr.size() * sizeof(unsigned long long), cudaMemcpyHostToDevice), "ptr copy");

    // ---- the plan: groups 0..2 with 3, 2, 2 entries; tokens scattered sc that the gather is exercised
    std::vector<int32_t> start = {0, 3, 5, 7};
    std::vector<int32_t> tok = {5, 1, 3, 6, 0, 4, 2};        // activation row per entry
    std::vector<int32_t> dst = {2, 0, 6, 5, 1, 3, 4};        // output row per entry (scattered)
    const int32_t rows = 7;
    std::vector<float> act((size_t) rows * E);
    for (auto& v : act) v = nd(rng) * 3.0f;

    int32_t *d_start = nullptr, *d_tok = nullptr, *d_dst = nullptr, *d_ng = nullptr;
    float *d_act = nullptr, *d_gate = nullptr, *d_up = nullptr, *d_h = nullptr, *d_out = nullptr;
    ck(cudaMalloc(&d_start, start.size() * 4), "start");
    ck(cudaMalloc(&d_tok, tok.size() * 4), "tok");
    ck(cudaMalloc(&d_dst, dst.size() * 4), "dst");
    ck(cudaMalloc(&d_ng, 4), "ng");
    ck(cudaMemcpy(d_start, start.data(), start.size() * 4, cudaMemcpyHostToDevice), "start copy");
    ck(cudaMemcpy(d_tok, tok.data(), tok.size() * 4, cudaMemcpyHostToDevice), "tok copy");
    ck(cudaMemcpy(d_dst, dst.data(), dst.size() * 4, cudaMemcpyHostToDevice), "dst copy");
    const int32_t ng = n_groups;
    ck(cudaMemcpy(d_ng, &ng, 4, cudaMemcpyHostToDevice), "ng copy");
    ck(cudaMalloc(&d_act, act.size() * 4), "act");
    ck(cudaMemcpy(d_act, act.data(), act.size() * 4, cudaMemcpyHostToDevice), "act copy");
    const size_t scr = k::native_expert_bf16_scratch_bytes(entries, F);
    ck(cudaMalloc(&d_gate, scr), "scratch");
    d_up = (float*) ((uint8_t*) d_gate + ((size_t) entries * F * 4 + 255) / 256 * 256);
    d_h = (float*) ((uint8_t*) d_gate + 2 * (((size_t) entries * F * 4 + 255) / 256 * 256));
    ck(cudaMalloc(&d_out, (size_t) rows * E * 4), "out");
    // NaN everywhere first: a row the call must not write stays NaN
    std::vector<float> nan0((size_t) rows * E, std::nanf(""));
    ck(cudaMemcpy(d_out, nan0.data(), nan0.size() * 4, cudaMemcpyHostToDevice), "nan fill");

    k::native_expert_grouped_bf16(L, nullptr, 0, ptr, d_start, d_ng, 0, d_tok, d_dst, n_groups, entries, d_act, E,
                                  d_gate, F, d_up, F, d_h, F, d_out, E, nullptr, n_groups);
    ck(cudaDeviceSynchronize(), "kernel");

    std::vector<float> h_gate((size_t) entries * F), h_up((size_t) entries * F), h_h((size_t) entries * F),
        h_out((size_t) rows * E);
    ck(cudaMemcpy(h_gate.data(), d_gate, h_gate.size() * 4, cudaMemcpyDeviceToHost), "gate");
    ck(cudaMemcpy(h_up.data(), d_up, h_up.size() * 4, cudaMemcpyDeviceToHost), "up");
    ck(cudaMemcpy(h_h.data(), d_h, h_h.size() * 4, cudaMemcpyDeviceToHost), "h");
    ck(cudaMemcpy(h_out.data(), d_out, h_out.size() * 4, cudaMemcpyDeviceToHost), "out");

    // ---- the reference, in double, from the same bytes
    double worst_gu = 0.0, worst_h = 0.0, worst_out = 0.0;
    double scale_gu = 0.0, scale_out = 0.0;
    for (int64_t g = 0; g < n_groups; ++g) {
        const uint16_t* b = blob[g].data();
        for (int64_t e = start[g]; e < start[g + 1]; ++e) {
            const float* x = act.data() + (size_t) tok[e] * E;
            for (int64_t r = 0; r < 2 * F; ++r) {
                const uint16_t* w = b + (r < F ? (size_t) r * (L.gu_row / 2)
                                               : L.up_off / 2 + (size_t) (r - F) * (L.up_row / 2));
                double s = 0.0;
                for (int64_t k = 0; k < E; ++k) s += (double) f32_of(w[k]) * (double) x[k];
                const double got = (r < F ? h_gate : h_up)[(size_t) e * F + (r < F ? r : r - F)];
                worst_gu = std::max(worst_gu, std::fabs(got - s));
                scale_gu = std::max(scale_gu, std::fabs(s));
            }
        }
    }
    // H and down through the reference chain
    std::vector<double> ref_h((size_t) entries * F, 0.0);
    for (int64_t e = 0; e < entries; ++e)
        for (int64_t k = 0; k < F; ++k) {
            const double g = h_gate[(size_t) e * F + k], u = h_up[(size_t) e * F + k];
            const double gc = cg * std::tanh(g / cg), uc = cu * std::tanh(u / cu);
            ref_h[(size_t) e * F + k] = gc * (1.0 / (1.0 + std::exp(-g))) * uc;
            worst_h = std::max(worst_h, std::fabs((double) h_h[(size_t) e * F + k] - ref_h[(size_t) e * F + k]));
        }
    for (int64_t g = 0; g < n_groups; ++g) {
        const uint16_t* b = blob[g].data() + L.down_off / 2;
        for (int64_t e = start[g]; e < start[g + 1]; ++e) {
            for (int64_t r = 0; r < E; ++r) {
                const uint16_t* w = b + r * (L.d_row / 2);
                double s = 0.0;
                for (int64_t k = 0; k < F; ++k) s += (double) f32_of(w[k]) * ref_h[(size_t) e * F + k];
                const double got = h_out[(size_t) dst[e] * E + r];
                worst_out = std::max(worst_out, std::fabs(got - s));
                scale_out = std::max(scale_out, std::fabs(s));
            }
        }
    }

    std::printf("\ngate/up : worst |diff| %.3e over max |value| %.3e  (rel %.2e)\n", worst_gu, scale_gu,
                worst_gu / scale_gu);
    std::printf("swiglu  : worst |diff| %.3e\n", worst_h);
    std::printf("down    : worst |diff| %.3e over max |value| %.3e  (rel %.2e)\n", worst_out, scale_out,
                worst_out / scale_out);

    check(worst_gu <= 1e-5 * scale_gu, "gate/up matches the float64 reference (rel <= 1e-5)");
    check(worst_h <= 1e-5, "SwiGLU matches the softcapped form");
    check(worst_out <= 1e-5 * scale_out, "down matches the float64 reference (rel <= 1e-5)");

    // geometry: only the dst rows of the entries that ran carry values; the rest stays NaN
    std::vector<char> written(rows, 0);
    for (int64_t e = 0; e < entries; ++e) written[dst[e]] = 1;
    bool rows_ok = true, nan_ok = true;
    for (int64_t r = 0; r < rows; ++r)
        for (int64_t k = 0; k < E; ++k) {
            const float v = h_out[(size_t) r * E + k];
            if (written[r] && !std::isfinite(v)) rows_ok = false;
            if (!written[r] && !std::isnan(v)) nan_ok = false;
        }
    check(rows_ok, "every entry's dst row is written");
    check(nan_ok, "rows outside the plan are untouched");

    // the empty group and a stale group count must not write: run with ng = 0 into a NaN buffer
    ck(cudaMemcpy(d_out, nan0.data(), nan0.size() * 4, cudaMemcpyHostToDevice), "nan refill");
    int32_t zero = 0;
    ck(cudaMemcpy(d_ng, &zero, 4, cudaMemcpyHostToDevice), "ng zero");
    k::native_expert_grouped_bf16(L, nullptr, 0, ptr, d_start, d_ng, 0, d_tok, d_dst, n_groups, entries, d_act, E,
                                  d_gate, F, d_up, F, d_h, F, d_out, E, nullptr, n_groups);
    ck(cudaDeviceSynchronize(), "kernel 0");
    ck(cudaMemcpy(h_out.data(), d_out, h_out.size() * 4, cudaMemcpyDeviceToHost), "out 0");
    bool quiet = true;
    for (float v : h_out)
        if (!std::isnan(v)) quiet = false;
    check(quiet, "a zero group count writes nothing");

    std::printf("\n%s (%d failure%s)\n", failures ? "FAILED" : "PASSED", failures, failures == 1 ? "" : "s");
    return failures ? 1 : 0;
}
