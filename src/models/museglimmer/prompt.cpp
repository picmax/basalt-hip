// src/models/museglimmer/prompt.cpp - the prompt path of a Muse Glimmer session (prompt.hpp).
#include "models/museglimmer/prompt.hpp"
#include "basalt/log.hpp"

#include "basalt/adapter/apply.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/model/beside.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/prefill/fp4_dense.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "models/museglimmer/model.hpp"
#include "models/museglimmer/places.hpp"
#include "models/museglimmer/split_blas.hpp"

#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include <cublas_v2.h>

namespace basalt::models::museglimmer {

namespace wg = basalt::kernels::wgemm;
namespace bk = basalt::kernels;
namespace fp4d = basalt::prefill::fp4_dense;
namespace mx = basalt::prefill::mxfp8;

// One allocation carved into the chunk's buffers; with no base it only counts, so the sizing and the allocation agree.
struct PromptPath::Carve {
    uint8_t* base = nullptr;
    size_t at = 0;
    template <class T>
    T* take(size_t n) {
        at = (at + 255) & ~(size_t) 255;
        T* p = base ? reinterpret_cast<T*>(base + at) : nullptr;
        at += n * sizeof(T);
        return p;
    }
};

void PromptPath::layout(Carve& c, const Geometry& g, bool drafter, bool has_stq, int64_t stage_cells, bool mx8,
                        size_t min_stage_bytes) {
    const size_t C = kChunk, E = (size_t) g.n_embd, qd = (size_t) g.n_head * g.hd, kd = (size_t) g.n_kv * g.hd, F = (size_t) g.n_ff;
    const bool use_draft = drafter && g.draft.layers > 0;
    io_ = c.take<int32_t>(2 * C);
    // The two projection outputs are dead during attention. Size their storage
    // for one pair of expanded key and value planes (or 2-slot host-VMM `int8` alias), shared by every layer.
    const size_t min_floats = (min_stage_bytes + sizeof(float) - 1) / sizeof(float);
    const size_t plane = std::max({C * E, ((size_t) stage_cells * kd + 1) / 2, min_floats});
    stage_bytes_ = plane * sizeof(float);
    x_ = c.take<float>(C * E), tmp_ = c.take<float>(plane), mlp_ = c.take<float>(plane);
    // Lay out qp_, qg_, att_ contiguously with qp_ first: during attn_qgkv (writes qg_) and attn_output (reads att_)
    // qp_ is dead and holds STQ's single-matrix hi_in[0]; during the MLP all three (qp_ + qg_ + att_) are dead and hold
    // both hi_in[0..1] and hi_down, saving ~130 MiB per card without touching attention/MLP lifetimes.
    const size_t qp_at = (c.at + 255) & ~(size_t) 255;
    qp_ = c.take<float>(C * qd);
    const size_t qp_bytes = c.at - qp_at;
    qg_ = c.take<float>(C * (2 * qd + 2 * kd));
    att_ = c.take<float>(C * qd);
    const size_t attn_pool_bytes = c.at - qp_at;
    ad_z_ = g.adapter_rank > 0 ? c.take<float>(bk::adapter::scratch_floats(bk::adapter::kMaxDests, (int64_t) C, g.adapter_rank)) : nullptr;
    a4_ = a4d_ = mxa_ = mxh_ = nullptr, gs_ = gsd_ = nullptr, h16_ = nullptr, plan_ = nullptr;
    if (mx8) {
        mxa_ = c.take<uint8_t>(mx::act_bytes((int64_t) C, (int64_t) std::max(E, qd)));
        mxh_ = c.take<uint8_t>(mx::act_bytes((int64_t) C, (int64_t) F));
        h16_ = c.take<uint16_t>(C * F);
        plan_ = c.take<int32_t>(4);
        plan_rows_ = 0;
    } else {
        a4_ = c.take<uint8_t>(fp4d::act_bytes((int64_t) C, (int64_t) std::max(E, qd)));
        a4d_ = c.take<uint8_t>(fp4d::act_bytes((int64_t) C, (int64_t) F));
        gs_ = c.take<float>(C), gsd_ = c.take<float>(C);
    }
    if (has_stq) {
        const int64_t max_e = (int64_t) std::max(E, qd);
        const size_t hi_in_one = C * (size_t) max_e * sizeof(uint16_t);
        const size_t hi_in_all = 2u * hi_in_one;
        const size_t hi_down_off = (hi_in_all + 255) & ~(size_t) 255;
        const size_t hi_down_bytes = C * F * sizeof(uint16_t);
        if (hi_in_one <= qp_bytes && hi_down_off + hi_down_bytes <= attn_pool_bytes) {
            stq_.max_rows = (int) C;
            stq_.max_e = max_e;
            stq_.max_f = (int64_t) F;
            stq_.hi_in = c.base ? reinterpret_cast<uint16_t*>(c.base + qp_at) : nullptr;
            stq_.hi_down = c.base ? reinterpret_cast<uint16_t*>(c.base + qp_at + hi_down_off) : nullptr;
            stq_.attn_pool_bytes = qp_bytes;
            stq_.mlp_pool_bytes = attn_pool_bytes;
            stq_.spare = reinterpret_cast<uint8_t*>(mlp_), stq_.spare_bytes = plane * sizeof(float);   // written after the attention
            stq_.inv_in = c.take<float>(2u * C * (size_t) (max_e / 128));
            stq_.inv_down = c.take<float>(C * (F / 128));
            stq_.u_gu = c.take<float>(2u * C * (size_t) StqPromptScratch::kStripRows);
        } else {
            uint8_t* p = c.take<uint8_t>(stq_prompt_scratch_bytes((int) C, max_e, (int64_t) F));
            stq_prompt_scratch_init(stq_, p, (int) C, max_e, (int64_t) F);
        }
    } else {
        stq_ = StqPromptScratch{};
    }
    wb_ = nullptr, blas_ws_ = nullptr, zero_ = nullptr, dacc_ = nullptr, dact_ = nullptr, cpos_ = nullptr;
    if (use_draft) {
        wb_ = c.take<uint16_t>(E * E);   // the drafter's matrices (its fc blocks [E][E] the largest)
        blas_ws_ = c.take<uint8_t>(kBlasWorkspace);
        zero_ = c.take<float>(1);
        dacc_ = c.take<float>(C * E), dact_ = c.take<uint16_t>(C * E), cpos_ = c.take<int32_t>(C * 3);
    }
}

uint64_t PromptPath::bytes(const Geometry& g, bool drafter, bool has_stq, int64_t stage_cells, bool mx8,
                           size_t min_stage_bytes) {
    PromptPath p;
    Carve c;
    p.layout(c, g, drafter, has_stq, stage_cells, mx8, min_stage_bytes);
    return c.at;
}

void PromptPath::free_kv_prefetch() {
    if (kv_copy_) cudaStreamSynchronize(kv_copy_);
    if (kv_k_) {
        cudaFree(kv_k_);
        kv_k_ = nullptr;
    }
    if (kv_v_) {
        cudaFree(kv_v_);
        kv_v_ = nullptr;
    }
    kv_cap_ = 0;
}

PromptPath::~PromptPath() {
    if (mlp_w0_) cudaFree(mlp_w0_);
    if (mlp_w1_) cudaFree(mlp_w1_);
    if (mlp_a0_) cudaFree(mlp_a0_);
    if (mlp_a1_) cudaFree(mlp_a1_);
    if (mlp_c0_) cudaFree(mlp_c0_);
    if (mlp_c1_) cudaFree(mlp_c1_);
    for (cudaEvent_t e : {pace_[0], pace_[1]})
        if (e) cudaEventDestroy(e);
    free_kv_prefetch();
    if (kv_ready_) cudaEventDestroy(kv_ready_);
    if (kv_done_) cudaEventDestroy(kv_done_);
    if (kv_copy_) cudaStreamDestroy(kv_copy_);
    if (beside_) cudaStreamDestroy(beside_);
    if (staged_) cudaEventDestroy(staged_);
    for (cudaEvent_t e : {tap_sent_, tap_used_})
        if (e) cudaEventDestroy(e);
    if (io_h_) cudaFreeHost(io_h_);
    if (cpos_h_) cudaFreeHost(cpos_h_);
    if (blas_) cublasDestroy((cublasHandle_t) blas_);
    if (base_) cudaFree(base_);
}

bool PromptPath::init(const MuseGlimmerModel& m, std::string& err) {
    m_ = &m;
    const bool use_draft = m.has_drafter();
    if (cudaMallocHost((void**) &io_h_, 2 * (size_t) kChunk * 4) != cudaSuccess ||
        (use_draft && cudaMallocHost((void**) &cpos_h_, 3 * (size_t) kChunk * 4) != cudaSuccess) ||
        cudaEventCreateWithFlags(&staged_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&pace_[0], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&pace_[1], cudaEventDisableTiming) != cudaSuccess) {
        cudaGetLastError();
        err = "out of memory for the prompt path's staging";
        return false;
    }
    int lo = 0, hi = 0;
    cudaDeviceGetStreamPriorityRange(&lo, &hi);
    if (cudaStreamCreateWithPriority(&beside_, cudaStreamNonBlocking, hi) != cudaSuccess) {
        cudaGetLastError();
        err = "cannot create the prompt path's stream";
        return false;
    }
    if (use_draft) {
        cublasHandle_t h = nullptr;
        if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) {
            err = "cannot open cuBLAS for the prompt path";
            return false;
        }
        blas_ = h;
        int dev = 0;
        cudaGetDevice(&dev);
        if (m.cut().split() && dev != m.device()) {   // [split] a later card: its products take the main card's algorithms
            main_bits_ = std::make_unique<MainCardBlas>();
            if (!main_bits_->init(m.device(), err)) return false;
            bool ok = cudaEventCreateWithFlags(&tap_sent_, cudaEventDisableTiming) == cudaSuccess;
            const core::OnDevice on(m.device());
            ok = ok && cudaEventCreateWithFlags(&tap_used_, cudaEventDisableTiming) == cudaSuccess;
            if (!ok) {
                cudaGetLastError();
                err = "cannot create the prompt path's tap events";
                return false;
            }
        }
        cublasSetMathMode(h, CUBLAS_DEFAULT_MATH);
        cublasSetPointerMode(h, CUBLAS_POINTER_MODE_DEVICE);   // the matrices' tensor scales are on the device
    }
    if (!m.cut().split() && (m.geo().n_embd % 128) == 0 && (m.geo().n_ff % 128) == 0) {
        if (ensure_mlp_bufs(kChunk, m.geo().n_embd, m.geo().n_ff) && blas_) {
            // Warm the fp16 GEMM path once at load so the first long prompt does not pay rocBLAS setup.
            const cublasHandle_t h = (cublasHandle_t) blas_;
            cublasSetStream(h, beside_);
            cublasSetPointerMode(h, CUBLAS_POINTER_MODE_HOST);
            const float one = 1.f, zero = 0.f;
            (void) cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, 128, 1, 128, &one, mlp_w0_, CUDA_R_16F, 128,
                                mlp_a0_, CUDA_R_16F, 128, &zero, mlp_c0_, CUDA_R_32F, 128, CUBLAS_COMPUTE_32F,
                                CUBLAS_GEMM_DEFAULT);
            cudaStreamSynchronize(beside_);
            cublasSetPointerMode(h, CUBLAS_POINTER_MODE_DEVICE);
        }
    }
    return unpark(err);
}

void PromptPath::park() {
    if (!base_ && !kv_k_ && !kv_v_) return;
    cudaDeviceSynchronize();   // every chunk's stream has finished with them
    free_kv_prefetch();
    if (base_) {
        cudaFree(base_);
        base_ = nullptr;
    }
}

bool PromptPath::unpark(std::string& err) {
    if (base_) return true;
    const bool use_draft = m_->has_drafter();
    const bool has_stq = m_->pack().has_stq, mx8 = m_->pack().mx8;
    Carve c;
    const int64_t cells = (m_->kv_host_vmm() || (!m_->cut().split() && m_->kv_type() != KvType::F16)) ? m_->context() : 0;
    const size_t min_stage_bytes =
        (m_->kv_host_vmm() && !m_->cut().split() && m_->sessions() == 1)
            ? host_vmm_alias_bytes(m_->geo(), m_->context(), m_->kv_type())
            : 0;
    layout(c, m_->geo(), use_draft, has_stq, cells, mx8, min_stage_bytes);
    if (cudaMalloc(&base_, c.at) != cudaSuccess) {
        cudaGetLastError();
        base_ = nullptr;
        err = "out of memory for the prompt path's buffers";
        return false;
    }
    c = Carve{static_cast<uint8_t*>(base_)};
    layout(c, m_->geo(), use_draft, has_stq, cells, mx8, min_stage_bytes);
    if (zero_) cudaMemset(zero_, 0, sizeof(float));
    return true;
}

const int32_t* PromptPath::positions(int rows, int64_t pos0, cudaStream_t st) {
    cudaEventSynchronize(staged_);
    for (int i = 0; i < rows; ++i) io_h_[kChunk + i] = (int32_t) (pos0 + i);
    cudaMemcpyAsync(io_ + kChunk, io_h_ + kChunk, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaEventRecord(staged_, st);
    return io_ + kChunk;
}

void PromptPath::picture(const float* rows, int n, int64_t pos0, const std::vector<SegKv>& caches, cudaStream_t st, int l1, int adapter) {
    const int E = m_->geo().n_embd;
    const int32_t* pos = positions(n, pos0, st);
    cudaMemcpyAsync(x_, rows, (size_t) n * E * 4, cudaMemcpyHostToDevice, st);
    cudaStreamSynchronize(st);   // `rows` may be pageable and go away after the call
    forward(0, l1 < 0 ? m_->geo().n_layers : l1, n, pos0, pos, caches, st, false, adapter);
}

void PromptPath::chunk(const int32_t* tokens, int rows, int64_t pos0, const std::vector<SegKv>& caches, cudaStream_t st, bool paced,
                       int l1, int adapter) {
    const MuseGlimmerModel& m = *m_;
    const Geometry& g = m.geo();
    cudaEventSynchronize(staged_);
    for (int i = 0; i < rows; ++i) {
        io_h_[i] = tokens[i];
        io_h_[kChunk + i] = (int32_t) (pos0 + i);
    }
    cudaMemcpyAsync(io_, io_h_, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(io_ + kChunk, io_h_ + kChunk, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaEventRecord(staged_, st);
    if (const int at = embed_place(g); adapter >= 0 && m.adapters()->host(at, adapter) != nullptr) {   // the step comes before the rows' norm
        const adapter::Bank& bank = *m.adapters();
        embed_tokens(m, io_, rows, tmp_, st, false);
        bk::adapter::embed_chunk(io_, g.n_vocab, {bank.slots(at, m.device()) + (size_t) adapter * bank.stride(), tmp_, g.n_embd, g.n_embd}, rows, st);
        bk::rms_norm_rows(tmp_, m.ones(), x_, rows, g.n_embd, g.rms_eps, st);
    } else {
        embed_tokens(m, io_, rows, x_, st);
    }
    const int32_t* pos = io_ + kChunk;
    forward(0, l1 < 0 ? g.n_layers : l1, rows, pos0, pos, caches, st, paced, adapter);
}

void PromptPath::tail_logits(int rows, float* logits, cudaStream_t st) {
    const MuseGlimmerModel& m = *m_;
    const Geometry& g = m.geo();
    const int E = g.n_embd;
    bk::rms_norm_rows(x_ + (size_t) (rows - 1) * (size_t) E, m.output_norm(), tmp_, 1, E, g.rms_eps, st);
    uint16_t* act = reinterpret_cast<uint16_t*>(qg_);
    wg::pack(tmp_, E, E, 1, act, st);
    const Mat& hm = m.head();
    product(hm, mlp_, hm.rows, act, 1, st);
    softcap_rows(mlp_, hm.rows, 1, g.n_vocab, g.out_mult, g.softcap, logits, st);
}

// The drafter's products: the release's NVFP4 weights against bf16 rows on the BF16 tensor cores (cuBLAS, FP32
// accumulation) from the matrix's values written out as bf16 for the call (exact), its tensor scale applied to the sums.
void PromptPath::product(const Mat& w, float* y, int64_t ld, const void* act, int rows, cudaStream_t st) {
#if defined(BASALT_HIP) || defined(__HIP_PLATFORM_AMD__)
    if (!main_bits_) {
        fp4d::product_bf16act(w.w, w.scale, w.rows, w.K, static_cast<const uint16_t*>(act), rows, y, ld, st, w.tiled);
        return;
    }
#endif
    bk::nvfp4p::to_bf16(w.w, w.rows, w.K, wb_, st, w.tiled);
    const uint16_t* wb = wb_;
    const cublasHandle_t h = (cublasHandle_t) blas_;
    cublasSetStream(h, st);
    cublasSetWorkspace(h, blas_ws_, kBlasWorkspace);
    if (main_bits_) {   // [split] a later card: the main card's algorithm
        if (!main_bits_->gemm(w.rows, rows, w.K, w.scale, wb, act, zero_, y, ld, blas_ws_, kBlasWorkspace, st))
            throw std::runtime_error("museglimmer prompt: the main card's cuBLAS algorithm does not run on this card");
        return;
    }
    const cublasStatus_t e = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) w.rows, rows, (int) w.K, w.scale, wb, CUDA_R_16BF,
                                          (int) w.K, act, CUDA_R_16BF, (int) w.K, zero_, y, CUDA_R_32F, (int) ld,
                                          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("museglimmer prompt: cuBLAS status " + std::to_string((int) e));
}

// The base's products and scales, with gate, up and their SwiGLU in FP32 between them. The attention's rows (qp_, qg_ and att_, one
// after the other) are free here and hold a slice's.
bool PromptPath::ensure_mlp_bufs(int rows, int E, int F) {
    const size_t wbytes = (size_t) std::max<size_t>((size_t) E * (size_t) F, 1) * sizeof(__half);
    const size_t abytes = (size_t) rows * (size_t) std::max(E, F) * sizeof(__half);
    const size_t cbytes = (size_t) rows * (size_t) F * sizeof(float);
    auto grow = [&](void*& p, size_t& cap, size_t need, const char* what) -> bool {
        if (p && cap >= need) return true;
        void* np = nullptr;
        if (cudaMalloc(&np, need) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        if (p) {
            cudaDeviceSynchronize();
            cudaFree(p);
        }
        p = np;
        if (need > cap) cap = need;
        (void) what;
        return true;
    };
    if (!grow(mlp_w0_, mlp_wcap_, wbytes, "w0")) return false;
    if (!grow(mlp_w1_, mlp_wcap_, wbytes, "w1")) return false;
    if (!grow(mlp_a0_, mlp_acap_, abytes, "a0")) return false;
    if (!grow(mlp_a1_, mlp_acap_, abytes, "a1")) return false;
    if (!grow(mlp_c0_, mlp_ccap_, cbytes, "c0")) return false;
    if (!grow(mlp_c1_, mlp_ccap_, cbytes, "c1")) return false;
    return true;
}

bool PromptPath::qkv_predecoded(int l, int rows, cudaStream_t st) {
    const MuseGlimmerModel& m = *m_;
    const Geometry& g = m.geo();
    const LayerWeights& w = m.layer(l);
    if (!w.stq_qgkv.blob || m.cut().split() || blas_ == nullptr) return false;
    const int E = g.n_embd;
    const int64_t qd = (int64_t) g.n_head * g.hd, kd = (int64_t) g.n_kv * g.hd, QG = 2 * qd + 2 * kd;
    if ((E % 128) != 0 || (QG % 128) != 0) return false;
    if (!ensure_mlp_bufs(rows, E, g.n_ff)) return false;
    const StqDenseMat& mq = dense_of(w.stq_qgkv);
    stq_prompt_decode_f16(mq, mlp_w0_, st);
    stq_prompt_had_f16(tmp_, mq.suh, mlp_a0_, rows, E, st);
    const cublasHandle_t h = (cublasHandle_t) blas_;
    cublasSetStream(h, st);
    cublasSetPointerMode(h, CUBLAS_POINTER_MODE_HOST);
    static const float kOne = 1.f, kZero = 0.f;
    const cublasStatus_t e = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) QG, rows, E, &kOne, mlp_w0_,
                                          CUDA_R_16F, E, mlp_a0_, CUDA_R_16F, E, &kZero, qg_, CUDA_R_32F, (int) QG,
                                          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    cublasSetPointerMode(h, CUBLAS_POINTER_MODE_DEVICE);
    if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("museglimmer qkv gemm " + std::to_string((int) e));
    stq_prompt_out_had_svh(qg_, mq.svh, rows, (int) QG, QG, st);
    return true;
}

bool PromptPath::o_predecoded(int l, int rows, float* y, int64_t ld_y, cudaStream_t st) {
    const MuseGlimmerModel& m = *m_;
    const Geometry& g = m.geo();
    const LayerWeights& w = m.layer(l);
    if (!w.stq_o.blob || m.cut().split() || blas_ == nullptr) return false;
    const int E = g.n_embd, K = (int) ((int64_t) g.n_head * g.hd);
    if ((E % 128) != 0 || (K % 128) != 0) return false;
    if (!ensure_mlp_bufs(rows, E, g.n_ff)) return false;
    const StqDenseMat& mo = dense_of(w.stq_o);
    stq_prompt_decode_f16(mo, mlp_w0_, st);
    stq_prompt_had_f16(att_, mo.suh, mlp_a0_, rows, K, st);
    const cublasHandle_t h = (cublasHandle_t) blas_;
    cublasSetStream(h, st);
    cublasSetPointerMode(h, CUBLAS_POINTER_MODE_HOST);
    static const float kOne = 1.f, kZero = 0.f;
    const cublasStatus_t e = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, E, rows, K, &kOne, mlp_w0_, CUDA_R_16F, K,
                                          mlp_a0_, CUDA_R_16F, K, &kZero, y, CUDA_R_32F, (int) ld_y,
                                          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    cublasSetPointerMode(h, CUBLAS_POINTER_MODE_DEVICE);
    if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("museglimmer o gemm " + std::to_string((int) e));
    stq_prompt_out_had_svh(y, mo.svh, rows, E, ld_y, st);
    return true;
}

bool PromptPath::mlp_predecoded(int l, int rows, float* y, int64_t ld_y, cudaStream_t st) {
    const MuseGlimmerModel& m = *m_;
    const Geometry& g = m.geo();
    const LayerWeights& w = m.layer(l);
    if (!(w.stq_gate.blob && w.stq_up.blob && w.stq_down.blob)) return false;
    if (m.cut().split() || blas_ == nullptr) return false;
    const int E = g.n_embd, F = g.n_ff;
    if ((E % 128) != 0 || (F % 128) != 0) return false;
    if (!ensure_mlp_bufs(rows, E, F)) return false;
    const StqDenseMat& gate = dense_of(w.stq_gate);
    const StqDenseMat& up = dense_of(w.stq_up);
    const StqDenseMat& down = dense_of(w.stq_down);
    __half* W0 = static_cast<__half*>(mlp_w0_);
    __half* W1 = static_cast<__half*>(mlp_w1_);
    __half* A0 = static_cast<__half*>(mlp_a0_);
    __half* A1 = static_cast<__half*>(mlp_a1_);
    float* C0 = static_cast<float*>(mlp_c0_);
    float* C1 = static_cast<float*>(mlp_c1_);
    static const bool mprof = std::getenv("BASALT_MLP_PROF") != nullptr;
    auto mus = [](){ return (long long) std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    auto mmark = [&](const char* tag, long long& t0){
        if (!mprof) return;
        cudaStreamSynchronize(st);
        long long now = mus();
        if (tag) { const char* nm = tag; basalt::log::info("basalt mb", "l=%d %s %.2fms", l, nm, (now - t0) / 1000.0); }
        t0 = now;
    };
    if (mprof) cudaStreamSynchronize(st);
    long long mt0 = mprof ? mus() : 0;
    stq_prompt_decode_f16(gate, W0, st);
    stq_prompt_decode_f16(up, W1, st);
    mmark("decode_gateup", mt0);
    stq_rms_norm_f32(x_, w.ffn_norm, g.rms_eps, rows, E, tmp_, st);
    stq_prompt_had_f16(tmp_, gate.suh, A0, rows, E, st);
    stq_prompt_had_f16(tmp_, up.suh, A1, rows, E, st);
    mmark("norm_had_in", mt0);
    const cublasHandle_t h = (cublasHandle_t) blas_;
    cublasSetStream(h, st);
    cublasSetPointerMode(h, CUBLAS_POINTER_MODE_HOST);
    static const float kOne = 1.f, kZero = 0.f;
    const float* one_dev = &kOne;
    const float* zero_dev = &kZero;
    auto gemm = [&](float* C, const __half* W, const __half* A, int N, int K, int ldc, const char* tag) -> bool {
        const cublasStatus_t e = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, N, rows, K, one_dev, W, CUDA_R_16F, K,
                                              A, CUDA_R_16F, K, zero_dev, C, CUDA_R_32F, ldc, CUBLAS_COMPUTE_32F,
                                              CUBLAS_GEMM_DEFAULT);
        if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(std::string("museglimmer mb: ") + tag + " " + std::to_string((int) e));
        return true;
    };
    gemm(C0, W0, A0, F, E, F, "gate");
    gemm(C1, W1, A1, F, E, F, "up");
    mmark("gemm_gateup", mt0);
    stq_prompt_swiglu_down_f16(C0, C1, gate.svh, up.svh, down.suh, A0, nullptr, rows, F, st);
    mmark("swiglu_downin", mt0);
    stq_prompt_decode_f16(down, W0, st);
    mmark("decode_down", mt0);
    gemm(y, W0, A0, E, F, (int) ld_y, "down");
    cublasSetPointerMode(h, CUBLAS_POINTER_MODE_DEVICE);
    mmark("gemm_down", mt0);
    stq_prompt_out_had_svh(y, down.svh, rows, E, ld_y, st);
    mmark("out_had", mt0);
    return true;
}

void PromptPath::adapted_mlp(int l, int rows, int adapter, cudaStream_t st) {
    using adapter::Num;
    const MuseGlimmerModel& m = *m_;
    const Geometry& g = m.geo();
    const LayerWeights& w = m.layer(l);
    const int64_t E = g.n_embd, F = g.n_ff, room = (int64_t) kChunk * (4 * (int64_t) g.n_head * g.hd + 2 * (int64_t) g.n_kv * g.hd);
    const int slice = (int) std::min<int64_t>(kChunk, room / (2 * F));
    float *gate = qp_, *up = qp_ + (size_t) slice * F;
    for (int t0 = 0; t0 < rows; t0 += slice) {
        const int n = std::min(slice, rows - t0);
        const float* x = x_ + (size_t) t0 * E;
        float* y = mlp_ + (size_t) t0 * E;
        fp4d::rms_norm_quantize_static(x, w.ffn_norm, g.rms_eps, n, E, w.in_gate_up, a4_, gs_, st);
        fp4d::product(w.gate.w, w.gate.scale, F, E, a4_, gs_, n, gate, F, false, st, w.gate.tiled);
        fp4d::product(w.up.w, w.up.scale, F, E, a4_, gs_, n, up, F, false, st, w.up.tiled);
        stq_rms_norm_f32(x, w.ffn_norm, g.rms_eps, n, (int) E, tmp_, st);
        const adapter::Step gu[] = {{place_of(l, At::MlpGate), gate, F}, {place_of(l, At::MlpUp), up, F}}, dn{place_of(l, At::Down), y, E};
        adapter::chunk(*m.adapters(), m.device(), adapter, gu, tmp_, Num::F32, Num::F32, n, ad_z_, st);
        bk::swiglu_scaled(gate, up, nullptr, nullptr, gate, n, F, F, st);
        fp4d::quantize_static(gate, n, F, F, w.in_down, a4d_, gsd_, st);
        fp4d::product(w.down.w, w.down.scale, E, F, a4d_, gsd_, n, y, E, false, st, w.down.tiled);
        adapter::chunk(*m.adapters(), m.device(), adapter, {&dn, 1}, gate, Num::F32, Num::F32, n, ad_z_, st);
    }
}

void PromptPath::forward(int l0, int l1, int rows, int64_t pos0, const int32_t* pos, const std::vector<SegKv>& caches,
                         cudaStream_t st, bool paced, int adapter) {
    const MuseGlimmerModel& m = *m_;
    const Geometry& g = m.geo();
    const bool mx8 = m.pack().mx8;
    const int E = g.n_embd;
    const int64_t qd = (int64_t) g.n_head * g.hd, kd = (int64_t) g.n_kv * g.hd, QG = 2 * qd + 2 * kd, F = g.n_ff;
    bk::PdlScope pdl(m.pack().has_stq, true);
    // The attention output is spent before the MLP writes its rows. Share that space on the first card
    // of a pipelined split so tmp_ can hold the previous chunk's tap sum throughout the next chunk.
    float* const out = l0 == 0 && m.has_drafter() && split_ahead(m.pack(), m.cut(), true) ? mlp_ : tmp_;
    // a layer's attention input, its norm on the card of the layer before (model.cpp): the next layer's at a layer's end
    const auto attn_input = [&](int l) {
        if (mx8 || m.layer(l).stq_qgkv.blob) stq_rms_norm_f32(x_, m.layer(l).attn_norm, g.rms_eps, rows, E, tmp_, st);
        else fp4d::rms_norm_quantize(x_, m.layer(l).attn_norm, g.rms_eps, rows, E, a4_, gs_, nullptr, st);
    };
    if (l0 == 0) attn_input(0);
    // an 8-bit pack: the rows of this call as the one dense matrix of the block-scaled product, its plan written when
    // the rows change
    if (mx8 && rows != plan_rows_) {
        const int32_t bounds[2] = {0, rows};
        cudaMemcpyAsync(plan_, bounds, sizeof bounds, cudaMemcpyHostToDevice, st);   // pageable: copied before the call returns
        mx::plan_blocks(plan_, 1, plan_ + 2, st);
        plan_rows_ = rows;
    }
    const auto one = [&](const Mat& w, const void* act) {   // w times the MXFP8 planes of `rows` rows in `act`
        mx::Product p;
        p.base = w.w, p.w_rows = w.rows, p.w_cols = w.K, p.n = 1;
        p.act = act, p.act_rows = rows, p.bounds = plan_, p.blk_off = plan_ + 2, p.blocks = mx::max_blocks(rows, 1);
        return p;
    };
    const auto has = [&](int l, std::initializer_list<At> at) {
        return adapter >= 0 && std::any_of(at.begin(), at.end(), [&](At a) { return m.adapters()->host(place_of(l, a), adapter) != nullptr; });
    };
    const auto adapt = [&](int l, std::initializer_list<std::pair<At, float*>> to, int64_t ld, const float* x) {
        std::vector<adapter::Step> steps;
        for (const auto& [at, y] : to) steps.push_back({place_of(l, at), y, ld});
        adapter::chunk(*m.adapters(), m.device(), adapter, steps, x, adapter::Num::F32, adapter::Num::F32, rows, ad_z_, st);
    };
    // Async DMA prefetch of `[0 .. pos0)` raw host-VMM global KV behind intervening layers/GEMMs.
    const bool use_kv_prefetch = m.kv_host_vmm() && pos0 > 0 && !m.cut().split();
    const uint64_t kv_keep = std::max<uint64_t>(256ull << 20, m.pool_spare(0));
    const auto ensure_kv_buf = [&](size_t need_bytes) -> bool {
        if (!use_kv_prefetch || need_bytes == 0) return false;
        if (need_bytes <= kv_cap_) return kv_k_ && kv_v_ && kv_copy_ && kv_ready_ && kv_done_;
        if (kv_k_ || kv_v_) {
            cudaStreamSynchronize(st);
            free_kv_prefetch();
        }
        size_t free_b = 0, total_b = 0;
        if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess || free_b <= kv_keep ||
            need_bytes * 2 > free_b - kv_keep)
            return false;
        if (!kv_copy_) {
            if (cudaStreamCreateWithFlags(&kv_copy_, cudaStreamNonBlocking) != cudaSuccess ||
                cudaEventCreateWithFlags(&kv_ready_, cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&kv_done_, cudaEventDisableTiming) != cudaSuccess) {
                cudaGetLastError();
                return false;
            }
        }
        const size_t alloc_b = std::min((size_t) (free_b - kv_keep) / 2, need_bytes + need_bytes / 4);
        if (cudaMalloc((void**) &kv_k_, alloc_b) != cudaSuccess || cudaMalloc((void**) &kv_v_, alloc_b) != cudaSuccess) {
            cudaGetLastError();
            free_kv_prefetch();
            return false;
        }
        kv_cap_ = alloc_b;
        return true;
    };
    const auto next_global = [&](int from) {
        for (int k = from; k < l1; ++k)
            if (m.layer(k).sh.window == 0) return k;
        return l1;
    };
    int prefetched_l = -1;
    const auto start_prefetch = [&](int gl) {
        if (!use_kv_prefetch || gl >= l1) return;
        const LayerShape& gs = m.layer(gl).sh;
        const int64_t cb = (int64_t) kv_cell_bytes(m.layer_kv_type(gl), gs.n_kv, gs.hd);
        const SegKv& gk = caches[(size_t) gl];
        if (cb <= 0 || gk.cap < pos0 + rows || (gk.cs && gk.cs != cb) || (gk.vcs && gk.vcs != cb)) return;
        const size_t need_bytes = (size_t) (pos0 + rows) * (size_t) cb;
        if (!ensure_kv_buf(need_bytes)) return;
        const size_t pfx_bytes = (size_t) pos0 * (size_t) cb;
        if (cudaEventRecord(kv_ready_, st) == cudaSuccess &&
            cudaStreamWaitEvent(kv_copy_, kv_ready_, 0) == cudaSuccess &&
            cudaMemcpyAsync(kv_k_, gk.k, pfx_bytes, cudaMemcpyDefault, kv_copy_) == cudaSuccess &&
            cudaMemcpyAsync(kv_v_, gk.v, pfx_bytes, cudaMemcpyDefault, kv_copy_) == cudaSuccess &&
            cudaEventRecord(kv_done_, kv_copy_) == cudaSuccess) {
            prefetched_l = gl;
        } else {
            cudaGetLastError();
        }
    };
    if (use_kv_prefetch) start_prefetch(next_global(l0));
    constexpr int kSlice = 4;
    static const bool pprof = std::getenv("BASALT_PROMPT_PROF") != nullptr;
    for (int l = l0; l < l1; ++l) {
        const bool pp = pprof && (l == 0 || l == 1 || l == 50 || l == 51);
        long long pt[8] = {};
        auto pus = [](){ return (long long) std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
        auto pmark = [&](int i){ if (pp) { cudaStreamSynchronize(st); pt[i] = pus(); } };
        pmark(0);
        if (paced && l % kSlice == 0) {
            const int i = l / kSlice;
            if (i >= 2) cudaEventSynchronize(pace_[i % 2]);
            model::beside_take(((int64_t) rows * std::min(kSlice, g.n_layers - l) + g.n_layers - 1) / g.n_layers);
        }
        const LayerWeights& w = m.layer(l);
        const LayerShape& s = w.sh;
        if (mx8) {
            mx::quantize_tokens(tmp_, rows, E, E, mxa_, st);
            mx::Product p = one(w.qgkv, mxa_);
            p.dst = qg_, p.ld_dst = QG;
            mx::run(p, st);
        } else if (w.stq_qgkv.blob) {
            static const bool old_mlp = std::getenv("BASALT_MLP_OLD") != nullptr;
            if (old_mlp || rows < 384 || !qkv_predecoded(l, rows, st))
                stq_prompt_gemm(dense_of(w.stq_qgkv), tmp_, false, qg_, QG, rows, stq_, st);
        } else fp4d::product(w.qgkv.w, w.qgkv.scale, QG, E, a4_, gs_, rows, qg_, QG, false, st, w.qgkv.tiled);
        pmark(1);
        if (has(l, {At::Q, At::Gate, At::K, At::V})) {   // the projections' input again, not rounded to FP4
            stq_rms_norm_f32(x_, w.attn_norm, g.rms_eps, rows, E, tmp_, st);
            adapt(l, {{At::Q, qg_}, {At::Gate, qg_ + qd}, {At::K, qg_ + 2 * qd}, {At::V, qg_ + 2 * qd + kd}}, QG, tmp_);
        }
        Prep p;
        p.q = qg_, p.k = qg_ + 2 * qd, p.v = qg_ + 2 * qd + kd, p.ldq = p.ldk = p.ldv = QG, p.pos = pos;
        p.q_scale = g.q_scale / std::sqrt((float) g.hd), p.rope = w.rope, p.eps = g.rms_eps, p.sh = s, p.kv_type = m.layer_kv_type(l);
        p.q_out = qp_;
        p.kv.c[0] = caches[(size_t) l];
        attn_prep(p, rows, st);
        AttnPrompt a;
        a.q = qp_, a.pos0 = pos0, a.gate = qg_ + qd, a.ld_gate = QG, a.sh = s, a.kv_type = m.layer_kv_type(l), a.kv = caches[(size_t) l];
        a.out = att_;
        const bool stage_host = m.kv_host_vmm() && s.window == 0;
        const bool used_prefetch = stage_host && prefetched_l == l;
        if (used_prefetch) {
            const int64_t cb = (int64_t) kv_cell_bytes(a.kv_type, s.n_kv, s.hd);
            const size_t pfx_bytes = (size_t) pos0 * (size_t) cb;
            const size_t tail_bytes = (size_t) rows * (size_t) cb;
            cudaStreamWaitEvent(st, kv_done_, 0);
            cudaMemcpyAsync(kv_k_ + pfx_bytes, static_cast<const uint8_t*>(a.kv.k) + pfx_bytes, tail_bytes,
                            cudaMemcpyDefault, st);
            cudaMemcpyAsync(kv_v_ + pfx_bytes, static_cast<const uint8_t*>(a.kv.v) + pfx_bytes, tail_bytes,
                            cudaMemcpyDefault, st);
            a.kv.k = kv_k_;
            a.kv.v = kv_v_;
            a.kv.cap = pos0 + rows;
            a.kv.cs = a.kv.vcs = cb;
            prefetched_l = -1;
        }
        const SplitStage stage = split_stage(m.pack(), m.cut(), l0, a.kv_type);
        const bool need_stage = (stage_host && !used_prefetch) ||
                                (a.kv_type != KvType::F16 && (!m.cut().split() || stage != SplitStage::None) && rows >= 128 && pos0 + rows >= 4096);
        a.host_vmm = stage_host && !used_prefetch;
        if (need_stage) {
            a.stage_k = tmp_;
            a.stage_v = mlp_;
            a.stage_bytes = stage_bytes_;
            if (stage == SplitStage::Slabs) {
                // The first card may be holding a tap sum in tmp_. Only it can borrow wb_:
                // on the second card that buffer holds taps awaiting projection.
                if (l0 == 0 && wb_) {
                    a.stage_k = wb_;
                    a.stage_bytes = std::min(stage_bytes_, (size_t) E * E * sizeof(*wb_));
                }
                // Each card needs its packed down input only in the feed-forward step that follows.
                a.stage_state = a4d_;
                a.stage_state_bytes = fp4d::act_bytes(kChunk, F);
            }
        }
        pmark(2);
        attn_prompt(a, rows, st);
        pmark(3);
        if (used_prefetch) start_prefetch(next_global(l + 1));
        if (mx8) {
            mx::quantize_tokens(att_, rows, qd, qd, mxa_, st);
            mx::Product p = one(w.o, mxa_);
            p.dst = out, p.ld_dst = E;
            mx::run(p, st);
        } else if (w.stq_o.blob) {
            static const bool old_mlp2 = std::getenv("BASALT_MLP_OLD") != nullptr;
            if (old_mlp2 || rows < 384 || !o_predecoded(l, rows, out, E, st))
                stq_prompt_gemm(dense_of(w.stq_o), att_, false, out, E, rows, stq_, st);
        } else {
            fp4d::quantize(att_, rows, qd, qd, a4_, gs_, st);
            fp4d::product(w.o.w, w.o.scale, E, qd, a4_, gs_, rows, out, E, false, st, w.o.tiled);
        }
        pmark(4);
        if (has(l, {At::O})) adapt(l, {{At::O, out}}, E, att_);
        add_norm(x_, out, w.post_attn, g.post_eps, rows, E, st);
        if (mx8) {   // the SwiGLU of gate and up fused into their product, its fp16 rows rounded again for down
            stq_rms_norm_f32(x_, w.ffn_norm, g.rms_eps, rows, E, tmp_, st);
            mx::quantize_tokens(tmp_, rows, E, E, mxa_, st);
            mx::Product gu = one(w.gate_up, mxa_);
            gu.dst_f16 = h16_, gu.ld_dst = F, gu.swiglu = true;
            mx::run(gu, st);
            mx::quantize_f16(h16_, rows, F, F, mxh_, st);
            mx::Product dn = one(w.down, mxh_);
            dn.dst = mlp_, dn.ld_dst = E;
            mx::run(dn, st);
        } else if (w.stq_gate.blob && w.stq_up.blob && w.stq_down.blob) {
            static const bool mlp_old = std::getenv("BASALT_MLP_OLD") != nullptr;
            bool done = false;
            if (!mlp_old && rows >= 384) done = mlp_predecoded(l, rows, mlp_, E, st);
            if (!done) {
                static const bool mprof2 = std::getenv("BASALT_MLP_PROF") != nullptr;
                long long ot0 = 0;
                if (mprof2) { cudaStreamSynchronize(st); ot0 = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
                stq_prompt_norm_mlp(dense_of(w.stq_gate), dense_of(w.stq_up), dense_of(w.stq_down), x_, w.ffn_norm,
                                    g.rms_eps, mlp_, E, rows, stq_, st);
                if (mprof2) {
                    cudaStreamSynchronize(st);
                    const long long now = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
                    basalt::log::info("basalt mb", "l=%d old_mlp %.2fms", l, (now - ot0) / 1000.0);
                }
            }
        } else if (has(l, {At::MlpGate, At::MlpUp, At::Down})) {
            adapted_mlp(l, rows, adapter, st);
        } else if (!w.stq_gate.blob && !w.stq_up.blob && !w.stq_down.blob) {
            fp4d::rms_norm_quantize_static(x_, w.ffn_norm, g.rms_eps, rows, E, w.in_gate_up, a4_, gs_, st);
            fp4d::swiglu_quantize_static(w.gate.w, w.up.w, w.gate.scale, w.up.scale, F, E, a4_, gs_, rows, w.in_down, a4d_, gsd_, st, w.gate.tiled);
            fp4d::product(w.down.w, w.down.scale, E, F, a4d_, gsd_, rows, mlp_, E, false, st, w.down.tiled);
        } else {
            throw std::runtime_error("museglimmer prompt: mixed STQ and NVFP4 within one layer's MLP is not supported");
        }
        pmark(5);
        FfnEnd fe;
        fe.x = x_, fe.mlp = mlp_, fe.n_post = w.post_ffw, fe.eps_post = g.post_eps, fe.eps = g.rms_eps;
        const bool next_stq = (l + 1 < g.n_layers) && (mx8 || m.layer(l + 1).stq_qgkv.blob != nullptr);
        if (next_stq) fe.next_w = m.layer(l + 1).attn_norm, fe.xn = tmp_;
        ffn_end(fe, rows, E, st);
        if (has(l, {At::Stream})) adapt(l, {{At::Stream, x_}}, E, x_);
        if (l + 1 < g.n_layers && !next_stq) attn_input(l + 1);
        pmark(6);
        if (pp) basalt::log::info("basalt mb", "p20 l=%d w=%d rows=%d qkv=%.2f attnprep=%.2f attn=%.2f o=%.2f mlp=%.2f rest=%.2f ms", l, w.sh.window, rows,
            (pt[1]-pt[0])/1000.0, (pt[2]-pt[1])/1000.0, (pt[3]-pt[2])/1000.0, (pt[4]-pt[3])/1000.0, (pt[5]-pt[4])/1000.0, (pt[6]-pt[5])/1000.0);
        for (int j = 0; j < kTaps; ++j)
            if (kTapLayers[j] == l) drafter_tap(j, x_, rows, st);
        if (paced && (l % kSlice == kSlice - 1 || l + 1 == l1)) cudaEventRecord(pace_[(l / kSlice) % 2], st);
    }
}

}  // namespace basalt::models::museglimmer
