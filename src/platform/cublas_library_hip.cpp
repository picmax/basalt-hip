// src/platform/cublas_library_hip.cpp - the cuBLAS library probe on a HIP build: hipBLAS/hipBLASLt are linked
// directly (the hip_shim maps the names), so this reports them loaded.
#include "basalt/platform/cublas_library.hpp"

namespace basalt::platform {
namespace {
const CublasLibrary kLoaded = [] {
    CublasLibrary l;
    l.loaded = true;
    l.file = "libhipblas.so";
    l.path = "linked";
    l.major = 1;
    return l;
}();
}  // namespace
const CublasLibrary& cublas_library() { return kLoaded; }
std::string cublas_missing_line(const CublasLibrary& lib) {
    return "hipBLAS did not load (" + lib.problem + ")";
}
}  // namespace basalt::platform
