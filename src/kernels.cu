#include "kernels.cuh"
#include <limits>

#define INF (std::numeric_limits<int>::max())
#define BLOCK_SIZE 256

// Device utility functions
__device__ inline bool isSourceActive(unsigned long long status, int source) {
    return (status & (1ULL << source)) != 0;
}

__device__ inline void setSourceActive(unsigned long long* status, int source) {
    atomicOr(status, (1ULL << source));
}

__device__ inline int getValueIndex(int vertex, int source, const int* Offset, const int* frontierCounter) {
    // This is simplified - in practice you'd maintain proper indexing
    return Offset[source] + vertex;  // Placeholder logic
}

// Initialize batch arrays
__global__ void initBatchKernel(
    int* globalDist,
    float* globalSigma,
    float* globalDelta,
    unsigned long long* Status,
    int numVertices,
    int batchSize) {
    
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v < numVertices) {
        globalDist[v] = INF;
        globalSigma[v] = 0.0f;
        globalDelta[v] = 0.0f;
        Status[v] = 0ULL;
    }
}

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
    int* Offset) {
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numSources) {
        int s = sources[idx];
        
        globalDist[s] = 0;
        globalSigma[s] = 1.0f;
        setSourceActive(&Status[s], idx);
        
        // Add to queue
        int qPos = atomicAdd(QcurrSize, 1);
        Qcurr[qPos] = make_int2(s, idx);  // (vertex, source_id)
        
        // Add to stack
        int sPos = atomicAdd(StackSize, 1);
        Stack[sPos] = make_int4(s, idx, 0, idx);  // (vertex, source, level, sigma_idx)
        
        // Initialize sigma buffer
        sigmaBuf[idx] = 1.0f;
        
        // Initialize counters
        frontierCounter[idx] = 0;
        Offset[idx] = idx * 10000;  // Rough allocation
    }
}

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
    int currentLevel) {
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= QcurrSize) return;
    
    int2 vsPair = Qcurr[idx];
    int v = vsPair.x;
    int s = vsPair.y;
    
    float sigma_v = sigmaBufCurr[s];
    
    // Iterate over neighbors
    int start = rowPtr[v];
    int end = rowPtr[v + 1];
    
    for (int i = start; i < end; i++) {
        int w = colIdx[i];
        int oldDist = atomicCAS(&globalDist[w], INF, currentLevel + 1);
        
        if (oldDist == INF) {
            // First discovery
            atomicAdd(&globalSigma[w], sigma_v);
            setSourceActive(&Status[w], s);
            
            // Add to next frontier
            int qPos = atomicAdd(QnextSize, 1);
            Qnext[qPos] = make_int2(w, s);
            
            // Add to stack
            int sPos = atomicAdd(StackSize, 1);
            Stack[sPos] = make_int4(w, s, currentLevel + 1, s);
            
            atomicAdd(&sigmaBufNext[s], sigma_v);
            
        } else if (oldDist == currentLevel + 1) {
            // Same level discovery - merge paths
            atomicAdd(&globalSigma[w], sigma_v);
            atomicAdd(&sigmaBufNext[s], sigma_v);
            setSourceActive(&Status[w], s);
        }
    }
}

// Backward dependency accumulation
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
    float* BC) {
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stackIdx = stackStart + idx;
    
    if (stackIdx >= stackEnd) return;
    
    int4 entry = Stack[stackIdx];
    int v = entry.x;
    int s = entry.y;
    int level = entry.z;
    
    float sigma_v = sigmaBuf[s];
    float delta_v = deltaBuf[s];
    
    // Propagate to predecessors
    int start = rowPtr[v];
    int end = rowPtr[v + 1];
    
    for (int i = start; i < end; i++) {
        int u = colIdx[i];
        
        if (isSourceActive(Status[u], s) && globalDist[v] == globalDist[u] + 1) {
            float sigma_u = sigmaBuf[s];  // Simplified
            float contribution = (sigma_u / sigma_v) * (1.0f + delta_v);
            atomicAdd(&deltaBuf[s], contribution);
        }
    }
    
    // Accumulate to BC (skip source itself)
    if (v != s) {
        atomicAdd(&BC[v], delta_v);
    }
}

// Clear buffer kernels
__global__ void clearBufferKernel(float* buffer, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        buffer[idx] = 0.0f;
    }
}

__global__ void clearIntBufferKernel(int* buffer, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        buffer[idx] = 0;
    }
}