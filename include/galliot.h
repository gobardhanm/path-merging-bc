#ifndef GALLOIT_H
#define GALLOIT_H

#include "graph.h"
#include <vector>

// Main Galloit Betweenness Centrality class
class GalloitBC {
private:
    CSRGraph* graph;
    int batchSize;
    bool verbose;
    
    // Device arrays (unified memory)
    float* d_BC;              // Final BC scores
    int* d_globalDist;        // Merged distances
    float* d_globalSigma;     // Merged sigma values
    float* d_globalDelta;     // Merged delta values
    unsigned long long* d_Status; // Status bitmask per vertex
    
    // Workspace arrays
    float* d_sigmaBufA;
    float* d_sigmaBufB;
    float* d_deltaBufA;
    float* d_deltaBufB;
    
    // Frontier queues
    int2* d_Qcurr;
    int2* d_Qnext;
    int* d_QcurrSize;
    int* d_QnextSize;
    
    // Stack for backward phase
    int4* d_Stack;  // (vertex, source, level, sigma_index)
    int* d_StackSize;
    
    // Per-source counters
    int* d_frontierCounter;
    int* d_Offset;
    
    size_t maxFrontierSize;
    size_t maxStackSize;
    
    void allocateMemory();
    void freeMemory();
    void initializeBatch(const std::vector<int>& sources);
    void forwardPhase(const std::vector<int>& sources);
    void backwardPhase(const std::vector<int>& sources);
    
public:
    GalloitBC(CSRGraph* g, int batch = 64, bool verb = true);
    ~GalloitBC();
    
    // Compute betweenness centrality for all vertices
    std::vector<float> compute();
    
    // Normalize BC scores
    static void normalize(std::vector<float>& bc, int numVertices);
};

#endif // GALLOIT_H