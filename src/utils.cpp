#include "../include/utils.h"
#include <iostream>
#include <fstream>
#include <iomanip>
#include <algorithm>

Timer::Timer() : started(false) {
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
}

Timer::~Timer() {
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
}

void Timer::startTimer() {
    CUDA_CHECK(cudaEventRecord(start, 0));
    started = true;
}

float Timer::stopTimer() {
    if (!started) return 0.0f;
    
    CUDA_CHECK(cudaEventRecord(stop, 0));
    CUDA_CHECK(cudaEventSynchronize(stop));
    
    float elapsedTime;
    CUDA_CHECK(cudaEventElapsedTime(&elapsedTime, start, stop));
    started = false;
    
    return elapsedTime;
}

void saveBCToFile(const std::string& filename, 
                  const std::vector<float>& bc,
                  bool verbose) {
    if (verbose) {
        std::cout << "Saving BC scores to: " << filename << std::endl;
    }
    
    std::ofstream file(filename);
    if (!file.is_open()) {
        std::cerr << "ERROR: Cannot create output file: " << filename << std::endl;
        return;
    }
    
    // Write header
    file << "# Betweenness Centrality (Normalized)\n";
    file << "# VertexID\tBC_Score\n";
    
    // Write BC scores in ascending order by vertex ID
    file << std::fixed << std::setprecision(10);
    for (size_t i = 0; i < bc.size(); i++) {
        file << i << "\t" << bc[i] << "\n";
    }
    
    file.close();
    
    if (verbose) {
        std::cout << "Successfully saved " << bc.size() << " BC scores" << std::endl;
        
        // Print some statistics
        float maxBC = *std::max_element(bc.begin(), bc.end());
        float minBC = *std::min_element(bc.begin(), bc.end());
        float sumBC = 0.0f;
        for (float val : bc) sumBC += val;
        float avgBC = sumBC / bc.size();
        
        std::cout << "BC Statistics:" << std::endl;
        std::cout << "  Min: " << minBC << std::endl;
        std::cout << "  Max: " << maxBC << std::endl;
        std::cout << "  Avg: " << avgBC << std::endl;
    }
}

void printProgress(int current, int total, const std::string& message) {
    int barWidth = 50;
    float progress = (float)current / total;
    int pos = barWidth * progress;
    
    std::cout << message << " [";
    for (int i = 0; i < barWidth; i++) {
        if (i < pos) std::cout << "=";
        else if (i == pos) std::cout << ">";
        else std::cout << " ";
    }
    std::cout << "] " << int(progress * 100.0) << "%\r";
    std::cout.flush();
    
    if (current == total) {
        std::cout << std::endl;
    }
}

void printVerbose(const std::string& message, bool verbose) {
    if (verbose) {
        std::cout << message << std::endl;
    }
}

void printDeviceInfo() {
    int deviceCount;
    CUDA_CHECK(cudaGetDeviceCount(&deviceCount));
    
    if (deviceCount == 0) {
        std::cerr << "ERROR: No CUDA-capable devices found" << std::endl;
        return;
    }
    
    std::cout << "\n=== CUDA Device Information ===" << std::endl;
    
    for (int dev = 0; dev < deviceCount; dev++) {
        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
        
        std::cout << "Device " << dev << ": " << prop.name << std::endl;
        std::cout << "  Compute Capability: " << prop.major << "." << prop.minor << std::endl;
        std::cout << "  Total Global Memory: " << (prop.totalGlobalMem / (1024 * 1024)) << " MB" << std::endl;
        std::cout << "  Shared Memory per Block: " << (prop.sharedMemPerBlock / 1024) << " KB" << std::endl;
        std::cout << "  Max Threads per Block: " << prop.maxThreadsPerBlock << std::endl;
        std::cout << "  Multiprocessors: " << prop.multiProcessorCount << std::endl;
        std::cout << "  Warp Size: " << prop.warpSize << std::endl;
    }
    
    std::cout << "================================\n" << std::endl;
}