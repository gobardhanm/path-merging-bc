#ifndef KERNELS_CUH
#define KERNELS_CUH

#include <cuda_runtime.h>

// Initialize global arrays for a batch
__global__ void initBatchKernel(
    int* globalDist,
    float* globalSigma,
    float* globalDelta,
    unsigned long long* Status,
    int numVertices,
    int batchSize
);

// Initialize sources
__global__ void initSourcesKernel(
    const int* sources,
    int numSources,
    int* globalDist,
    float* globalSigma,
    unsigned long long* Status,
    float* sigmaBuf,
    int2* Qcurr,
    int* QcurrSize,
    int4* Stack,
    int* StackSize,
    int* frontierCounter,
    int* Offset
);

// Forward BFS kernel
__global__ void bfsForwardKernel(
    const int* rowPtr,
    const int* colIdx,
    int* globalDist,
    float* globalSigma,
    unsigned long long* Status,
    const int2* Qcurr,
    int QcurrSize,
    int2* Qnext,
    int* QnextSize,
    float* sigmaBufCurr,
    float* sigmaBufNext,
    int4* Stack,
    int* StackSize,
    int* frontierCounter,
    int* Offset,
    int currentLevel
);

// Backward dependency accumulation kernel
__global__ void dependencyBackwardKernel(
    const int* rowPtr,
    const int* colIdx,
    int* globalDist,
    unsigned long long* Status,
    const int4* Stack,
    int stackStart,
    int stackEnd,
    float* sigmaBuf,
    float* deltaBuf,
    float* BC
);

// Clear buffer kernel
__global__ void clearBufferKernel(float* buffer, int size);
__global__ void clearIntBufferKernel(int* buffer, int size);

// Utility device functions
__device__ inline int getValueIndex(int vertex, int source, const int* Offset, const int* frontierCounter);
__device__ inline bool isSourceActive(unsigned long long status, int source);
__device__ inline void setSourceActive(unsigned long long* status, int source);

#endif // KERNELS_CUH