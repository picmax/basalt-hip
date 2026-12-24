// include/basalt/hip_shim/cuda.h - CUDA driver-API types on a HIP build.
// The host code names the driver's types; the runtime shim (cuda_runtime.h) maps the calls.
#pragma once
#include <cuda_runtime.h>
#include <hip/hip_runtime_api.h>

#ifndef CUDAAPI
#define CUDAAPI
#endif
#ifndef CUDA_SUCCESS
#define CUDA_SUCCESS hipSuccess
#endif
#ifndef CUDA_ERROR_OUT_OF_MEMORY
#define CUDA_ERROR_OUT_OF_MEMORY hipErrorOutOfMemory
#endif
#ifndef CUDA_ERROR_NOT_FOUND
#define CUDA_ERROR_NOT_FOUND hipErrorNotFound
#endif

using CUresult = hipError_t;
using CUdevice = int;
using CUdeviceptr = hipDeviceptr_t;
using CUcontext = hipCtx_t;
using CUstream = hipStream_t;
using CUfunction = hipFunction_t;
using CUmodule = void*;
using CUlibrary = void*;
using CUkernel = void*;
