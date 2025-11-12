#include "galloit.h"
#include "kernels.cuh"
#include "utils.h"
#include <iostream>
#include <cmath>
#include <cstring>

#define BLOCK_SIZE 256

GalloitBC::GalloitBC(CSRGraph* g, int batch, bool verb) 
    : graph(g), batchSize(batch), verbose(verb) {
    
    if (verbose) {
        std::cout << "Initializing Galloit BC with batch size: " << batchSize << std::endl;
    }
    
    allocateMemory();
}

GalloitBC::~GalloitBC() {
    freeMemory();
}

void GalloitBC::allocateMemory() {
    int N = graph->numVertices;
    
    // Estimate max frontier and stack sizes
    maxFrontierSize = N * batchSize;
    maxStackSize = N * batchSize * 2;  // Conservative estimate
    
    if (verbose) {
        std::cout << "Allocating memory for " << N << " vertices..." << std::endl;
    }
    
    // Global arrays
    CUDA_CHECK(cudaMallocManaged(&d_BC, N * sizeof(float)));
    CUDA_CHECK(cudaMallocManaged(&d_globalDist, N * sizeof(int)));
    CUDA_CHECK(cudaMallocManaged(&d_globalSigma, N * sizeof(float)));
    CUDA_CHECK(cudaMallocManaged(&d_globalDelta, N * sizeof(float)));
    CUDA_CHECK(cudaMallocManaged(&d_Status, N * sizeof(unsigned long long)));
    
    // Initialize BC to zero
    std::memset(d_BC, 0, N * sizeof(float));
    
    // Workspace buffers
    size_t bufferSize = N * batchSize;
    CUDA_CHECK(cudaMallocManaged(&d_sigmaBufA, bufferSize * sizeof(float)));
    CUDA_CHECK(cudaMallocManaged(&d_sigmaBufB, bufferSize * sizeof(float)));
    CUDA_CHECK(cudaMallocManaged(&d_deltaBufA, bufferSize * sizeof(float)));
    CUDA_CHECK(cudaMallocManaged(&d_deltaBufB, bufferSize * sizeof(float)));
    
    // Frontiers
    CUDA_CHECK(cudaMallocManaged(&d_Qcurr, maxFrontierSize * sizeof(int2)));
    CUDA_CHECK(cudaMallocManaged(&d_Qnext, maxFrontierSize * sizeof(int2)));
    CUDA_CHECK(cudaMallocManaged(&d_QcurrSize, sizeof(int)));
    CUDA_CHECK(cudaMallocManaged(&d_QnextSize, sizeof(int)));
    
    // Stack
    CUDA_CHECK(cudaMallocManaged(&d_Stack, maxStackSize * sizeof(int4)));
    CUDA_CHECK(cudaMallocManaged(&d_StackSize, sizeof(int)));
    
    // Per-source counters
    CUDA_CHECK(cudaMallocManaged(&d_frontierCounter, batchSize * sizeof(int)));
    CUDA_CHECK(cudaMallocManaged(&d_Offset, batchSize * sizeof(int)));
    
    if (verbose) {
        size_t totalMB = (N * sizeof(float) * 4 + 
                         N * sizeof(int) + 
                         N * sizeof(unsigned long long) +
                         bufferSize * sizeof(float) * 4 +
                         maxFrontierSize * sizeof(int2) * 2 +
                         maxStackSize * sizeof(int4)) / (1024 * 1024);
        std::cout << "Total memory allocated: ~" << totalMB << " MB" << std::endl;
    }
}

void GalloitBC::freeMemory() {
    if (d_BC) cudaFree(d_BC);
    if (d_globalDist) cudaFree(d_globalDist);
    if (d_globalSigma) cudaFree(d_globalSigma);
    if (d_globalDelta) cudaFree(d_globalDelta);
    if (d_Status) cudaFree(d_Status);
    if (d_sigmaBufA) cudaFree(d_sigmaBufA);
    if (d_sigmaBufB) cudaFree(d_sigmaBufB);
    if (d_deltaBufA) cudaFree(d_deltaBufA);
    if (d_deltaBufB) cudaFree(d_deltaBufB);
    if (d_Qcurr) cudaFree(d_Qcurr);
    if (d_Qnext) cudaFree(d_Qnext);
    if (d_QcurrSize) cudaFree(d_QcurrSize);
    if (d_QnextSize) cudaFree(d_QnextSize);
    if (d_Stack) cudaFree(d_Stack);
    if (d_StackSize) cudaFree(d_StackSize);
    if (d_frontierCounter) cudaFree(d_frontierCounter);
    if (d_Offset) cudaFree(d_Offset);
}

void GalloitBC::initializeBatch(const std::vector<int>& sources) {
    int N = graph->numVertices;
    
    // Initialize global arrays
    int blocks = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;
    initBatchKernel<<<blocks, BLOCK_SIZE>>>(
        d_globalDist, d_globalSigma, d_globalDelta, d_Status, N, batchSize
    );
    CUDA_CHECK_LAST();
    
    // Clear queue sizes
    *d_QcurrSize = 0;
    *d_QnextSize = 0;
    *d_StackSize = 0;
    
    // Copy sources to device
    int* d_sources;
    CUDA_CHECK(cudaMallocManaged(&d_sources, sources.size() * sizeof(int)));
    std::memcpy(d_sources, sources.data(), sources.size() * sizeof(int));
    
    // Initialize sources
    int srcBlocks = (sources.size() + BLOCK_SIZE - 1) / BLOCK_SIZE;
    initSourcesKernel<<<srcBlocks, BLOCK_SIZE>>>(
        d_sources, sources.size(),
        d_globalDist, d_globalSigma, d_Status,
        d_sigmaBufA, d_Qcurr, d_QcurrSize,
        d_Stack, d_StackSize,
        d_frontierCounter, d_Offset
    );
    CUDA_CHECK_LAST();
    CUDA_CHECK(cudaDeviceSynchronize());
    
    cudaFree(d_sources);
}

void GalloitBC::forwardPhase(const std::vector<int>& sources) {
    float* sigmaBufCurr = d_sigmaBufA;
    float* sigmaBufNext = d_sigmaBufB;
    int currentLevel = 0;
    
    while (*d_QcurrSize > 0) {
        int qSize = *d_QcurrSize;
        *d_QnextSize = 0;
        
        // Process current frontier
        int blocks = (qSize + BLOCK_SIZE - 1) / BLOCK_SIZE;
        bfsForwardKernel<<<blocks, BLOCK_SIZE>>>(
            graph->rowPtr, graph->colIdx,
            d_globalDist, d_globalSigma, d_Status,
            d_Qcurr, qSize,
            d_Qnext, d_QnextSize,
            sigmaBufCurr, sigmaBufNext,
            d_Stack, d_StackSize,
            d_frontierCounter, d_Offset,
            currentLevel
        );
        CUDA_CHECK_LAST();
        CUDA_CHECK(cudaDeviceSynchronize());
        
        // Swap queues and buffers
        std::swap(d_Qcurr, d_Qnext);
        std::swap(d_QcurrSize, d_QnextSize);
        std::swap(sigmaBufCurr, sigmaBufNext);
        
        currentLevel++;
        
        if (currentLevel > graph->numVertices) {
            std::cerr << "ERROR: BFS exceeded vertex count - possible cycle" << std::endl;
            break;
        }
    }
}

void GalloitBC::backwardPhase(const std::vector<int>& sources) {
    int stackSize = *d_StackSize;
    
    if (stackSize == 0) return;
    
    // Clear delta buffers
    size_t bufferSize = graph->numVertices * batchSize;
    int blocks = (bufferSize + BLOCK_SIZE - 1) / BLOCK_SIZE;
    clearBufferKernel<<<blocks, BLOCK_SIZE>>>(d_deltaBufA, bufferSize);
    CUDA_CHECK_LAST();
    
    // Process stack in reverse (LIFO)
    blocks = (stackSize + BLOCK_SIZE - 1) / BLOCK_SIZE;
    dependencyBackwardKernel<<<blocks, BLOCK_SIZE>>>(
        graph->rowPtr, graph->colIdx,
        d_globalDist, d_Status,
        d_Stack, 0, stackSize,
        d_sigmaBufA, d_deltaBufA,
        d_BC
    );
    CUDA_CHECK_LAST();
    CUDA_CHECK(cudaDeviceSynchronize());
}

std::vector<float> GalloitBC::compute() {
    int N = graph->numVertices;
    Timer timer;
    
    if (verbose) {
        std::cout << "\nStarting Galloit BC computation..." << std::endl;
    }
    
    timer.startTimer();
    
    // Process in batches
    int numBatches = (N + batchSize - 1) / batchSize;
    
    for (int b = 0; b < numBatches; b++) {
        int start = b * batchSize;
        int end = std::min(start + batchSize, N);
        
        std::vector<int> sources;
        for (int i = start; i < end; i++) {
            sources.push_back(i);
        }
        
        if (verbose) {
            printProgress(b + 1, numBatches, "Processing batches");
        }
        
        initializeBatch(sources);
        forwardPhase(sources);
        backwardPhase(sources);
    }
    
    float elapsedTime = timer.stopTimer();
    
    if (verbose) {
        std::cout << "Computation completed in " << elapsedTime / 1000.0f << " seconds" << std::endl;
    }
    
    // Copy results to vector
    std::vector<float> bc(N);
    std::memcpy(bc.data(), d_BC, N * sizeof(float));
    
    // Normalize
    normalize(bc, N);
    
    return bc;
}

void GalloitBC::normalize(std::vector<float>& bc, int numVertices) {
    // For undirected graphs: normalize by (n-1)(n-2)/2
    if (numVertices <= 2) return;
    
    float norm = (numVertices - 1) * (numVertices - 2) / 2.0f;
    
    for (auto& val : bc) {
        val /= norm;
    }
}