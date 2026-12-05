// src/models/qwen4exp/kernels/mid_chain_hip.cpp - the mid chain on a HIP build.
//
// The chain is a TMA ring: bulk copies, mbarriers and a cluster-wide exchange, none of which exist on
// RDNA 4.  mid_chain_supported() reports that, and every caller (decode/verify/record_layer.cpp) takes the
// plain unfused kernels instead, so these four symbols are all this build needs.
#include "basalt/models/qwen4exp/kernels/mid_chain.hpp"

#include <stdexcept>

namespace basalt::kernels {

void mid_chain_init() {}

bool mid_chain_supported(const MidChainArgs&) { return false; }

int mid_chain_ring_slots(int, int, int) { return 1; }

void mid_chain(const MidChainArgs&, void* stream) {
    (void) stream;
    throw std::logic_error("mid_chain is not available in a HIP build");
}

}  // namespace basalt::kernels
