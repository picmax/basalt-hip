// include/basalt/hip_shim/cublasLt.h - cuBLASLt's surface, answered by hipBLASLt on a HIP build.
//
// hipblasLtMatmul takes the same argument order as cublasLtMatmul, and the descriptors, preference objects
// and heuristic results have one-for-one counterparts, so the model's prompt GEMM compiles unchanged and
// runs on the vendor's tuned library (the alternative, a hand-written GEMM, costs most of the prefill rate).
#pragma once
#if defined(__HIP_PLATFORM_AMD__)

#include <hipblaslt/hipblaslt.h>
#include <hipblas/hipblas.h>

// handles, descriptors and results
using cublasLtHandle_t = hipblasLtHandle_t;
using cublasLtMatrixLayout_t = hipblasLtMatrixLayout_t;
using cublasLtMatmulDesc_t = hipblasLtMatmulDesc_t;
using cublasLtMatmulPreference_t = hipblasLtMatmulPreference_t;
using cublasLtMatmulAlgo_t = hipblasLtMatmulAlgo_t;
using cublasLtMatmulHeuristicResult_t = hipblasLtMatmulHeuristicResult_t;
using cublasHandle_t = hipblasHandle_t;
using cublasStatus_t = hipblasStatus_t;
using cudaDataType_t = hipDataType;

// entry points
#define cublasLtCreate hipblasLtCreate
#define cublasLtDestroy hipblasLtDestroy
#define cublasLtMatmul hipblasLtMatmul
#define cublasLtMatmulDescCreate hipblasLtMatmulDescCreate
#define cublasLtMatmulDescDestroy hipblasLtMatmulDescDestroy
#define cublasLtMatmulDescSetAttribute hipblasLtMatmulDescSetAttribute
#define cublasLtMatrixLayoutCreate hipblasLtMatrixLayoutCreate
#define cublasLtMatrixLayoutDestroy hipblasLtMatrixLayoutDestroy
#define cublasLtMatrixLayoutSetAttribute hipblasLtMatrixLayoutSetAttribute
#define cublasLtMatmulPreferenceCreate hipblasLtMatmulPreferenceCreate
#define cublasLtMatmulPreferenceDestroy hipblasLtMatmulPreferenceDestroy
#define cublasLtMatmulPreferenceSetAttribute hipblasLtMatmulPreferenceSetAttribute
#define cublasLtMatmulAlgoGetHeuristic hipblasLtMatmulAlgoGetHeuristic

// attributes and types
#define CUBLASLT_MATMUL_DESC_TRANSA HIPBLASLT_MATMUL_DESC_TRANSA
#define CUBLASLT_MATMUL_DESC_TRANSB HIPBLASLT_MATMUL_DESC_TRANSB
#define CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES
#define CUDA_R_16F HIP_R_16F
#define CUDA_R_16BF HIP_R_16BF
#define CUDA_R_32F HIP_R_32F
#define CUBLAS_OP_N HIPBLAS_OP_N
#define CUBLAS_OP_T HIPBLAS_OP_T
#define CUBLAS_STATUS_SUCCESS HIPBLAS_STATUS_SUCCESS
#define CUBLAS_COMPUTE_32F HIPBLAS_COMPUTE_32F

// the cuBLAS (v2) calls the fallback product uses
#define cublasCreate hipblasCreate
#define cublasDestroy hipblasDestroy
#define cublasSetStream hipblasSetStream
#define cublasSetWorkspace hipblasSetWorkspace
#define cublasSetMathMode hipblasSetMathMode
#define cublasGemmEx hipblasGemmEx
#define cublasOperation_t hipblasOperation_t
#define CUBLAS_DEFAULT_MATH HIPBLAS_DEFAULT_MATH
#define CUBLAS_GEMM_DEFAULT HIPBLAS_GEMM_DEFAULT


// Extended surface used by the 0.11 tree
using cudaDataType = hipDataType;
using cublasLtPointerMode_t = hipblasLtPointerMode_t;
#define cublasSetPointerMode hipblasSetPointerMode
#define cublasSetPointerMode_v2 hipblasSetPointerMode
#define cublasGetPointerMode hipblasGetPointerMode
#define CUBLAS_POINTER_MODE_DEVICE HIPBLAS_POINTER_MODE_DEVICE
#define CUBLAS_POINTER_MODE_HOST HIPBLAS_POINTER_MODE_HOST
#define CUBLASLT_POINTER_MODE_DEVICE HIPBLASLT_POINTER_MODE_DEVICE
#define CUBLASLT_MATMUL_DESC_POINTER_MODE HIPBLASLT_MATMUL_DESC_POINTER_MODE
#define CUBLASLT_MATMUL_DESC_TRANSA HIPBLASLT_MATMUL_DESC_TRANSA
#define CUBLASLT_MATMUL_DESC_TRANSB HIPBLASLT_MATMUL_DESC_TRANSB
#define CUBLASLT_MATMUL_DESC_EPILOGUE HIPBLASLT_MATMUL_DESC_EPILOGUE
#define CUBLASLT_EPILOGUE_DEFAULT HIPBLASLT_EPILOGUE_DEFAULT
#define CUBLASLT_MATMUL_ALGO_CONFIG_SPLITK_NUM HIPBLASLT_MATMUL_ALGO_CONFIG_SPLITK_NUM
#define CUBLASLT_MATMUL_ALGO_CONFIG_REDUCTION_SCHEME HIPBLASLT_MATMUL_ALGO_CONFIG_REDUCTION_SCHEME
#define cublasLtMatmulAlgoConfigGetAttribute hipblasLtMatmulAlgoConfigGetAttribute
#define cublasLtMatmulDescDestroy hipblasLtMatmulDescDestroy
#define cublasLtMatrixLayoutDestroy hipblasLtMatrixLayoutDestroy
#define cublasLtMatmulPreferenceDestroy hipblasLtMatmulPreferenceDestroy
#define cublasLtMatmulGetAlgo hipblasLtMatmulGetAlgo
#define cublasHgetrsBatched hipblasHgetrsBatched
#define cublasSgemm_v2 hipblasSgemm
#define cublasSgemm hipblasSgemm
#define cublasHgemm hipblasHgemm
#define cublasGemmStridedBatchedEx hipblasGemmStridedBatchedEx
#define cublasCreate_v2 hipblasCreate
#define cublasDestroy_v2 hipblasDestroy
#define cublasSetStream_v2 hipblasSetStream
#define cublasSetWorkspace_v2 hipblasSetWorkspace
#define cublasGetProperty hipblasGetProperty
using cublasMath_t = hipblasMath_t;
using cublasPointerMode_t = hipblasPointerMode_t;
using cublasComputeType_t = hipblasComputeType_t;
using cublasGemmAlgo_t = hipblasGemmAlgo_t;
using libraryPropertyType = hipblasLibraryProperty_t;


// hipBLASLt (ROCm 7.14) has no algo check: accept the heuristic's algorithm and report an empty workspace.
inline cublasStatus_t cublasLtMatmulAlgoCheck(cublasLtHandle_t, cublasLtMatmulDesc_t, cublasLtMatrixLayout_t,
                                              cublasLtMatrixLayout_t, cublasLtMatrixLayout_t, cublasLtMatrixLayout_t,
                                              const cublasLtMatmulAlgo_t*, cublasLtMatmulHeuristicResult_t* r) {
    if (r) {
        r->workspaceSize = 0;
        r->state = CUBLAS_STATUS_SUCCESS;
    }
    return CUBLAS_STATUS_SUCCESS;
}

#endif  // __HIP_PLATFORM_AMD__
