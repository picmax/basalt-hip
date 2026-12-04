// include/basalt/kernels/native_bf16_moe.hpp - the MoE for bf16 (type 30) expert blobs.
//
// A UD pack can keep a few expert layers at bf16 instead of re-quantising them to NVFP4 (unsloth's "XL" layers).
// The pack's layout already records a type per layer, and this engine can represent such a blob - the arithmetic
// below is the same gate/up -> SwiGLU -> down chain the quantised kernels run, with the weights read as 2-byte
// bf16 instead of a block format.
//
// ACTIVATIONS ARE FLOAT, NOT q8_1.  Every block-quantised path rounds its activations per 32 values first; a layer
// whose weights are kept exact would lose that benefit to a rounded activation, so this path reads the raw float
// rows (`nrm` at decode, `nrm` gathered by token at prefill) and does the dots in fp32.  That also keeps it out of
// the q8_1 plumbing: no activation buffer, no dequant.
#pragma once

#include <cstdint>

#include "basalt/kernels/iq_kernels.hpp"

namespace basalt::kernels {

/// The plan is the same one `native_expert_grouped` consumes: groups are contiguous entry ranges
/// `grp_start[g] .. grp_start[g+1]`, entry `e` reads activation row `ent_tok[e]` and writes output row
/// `ent_dst[e]`.  `grp_ptr` (device array of blob pointers) or `base` + `g * stride` names the group's blob;
/// `n_groups` (device) or `n_groups_value` gives the number of groups in use.
///
/// gate/up/get_h/out are caller buffers with explicit strides, because the two call sites differ: the decode path
/// keeps gate and up in separate scratch arrays (stride `n_ff`), while the prompt path writes them into its
/// [gate; up] pair buffer (stride `2 * n_ff`, `up` at `gate + n_ff`) and the down product into the same buffer.
/// The SwiGLU applies `L.gate_softcap` / `L.up_softcap` when they are set - the softcapped form
/// `cg tanh(g/cg) sigmoid(g) cu tanh(u/cu)` with the sigmoid on the raw gate, as the grouped kernel's does.
void native_expert_grouped_bf16(const NativeExpertLayout& L, const uint8_t* base, int64_t stride,
                                const unsigned long long* grp_ptr, const int32_t* grp_start,
                                const int32_t* n_groups, int n_groups_value, const int32_t* ent_tok,
                                const int32_t* ent_dst, int64_t cap_groups, int64_t entries, const float* act,
                                int64_t ld_act, float* gate, int64_t ld_gate, float* up, int64_t ld_up, float* h,
                                int64_t ld_h, float* out, int64_t ld_out, void* stream, int64_t grid_groups);


/// Diagnostic: a deterministic checksum of a buffer (fixed block tree over thread-strided partials), written to
/// `out` on the device so it can be taken from inside a captured graph and read after the replay.
void ck_sum_f32(const float* x, int64_t n, double* out, void* stream);
void ck_sum_i32(const int32_t* x, int64_t n, double* out, void* stream);

/// The scratch bytes that fit gate, up and h for `entries` rows of `n_ff` (the same three float arrays the
/// grouped kernel's scratch starts with).
size_t native_expert_bf16_scratch_bytes(int64_t entries, int64_t n_ff);

}  // namespace basalt::kernels
