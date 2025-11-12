#include "graph.h"
#include "utils.h"
#include <fstream>
#include <sstream>
#include <algorithm>
#include <set>
#include <iostream>
#include <cstring>

CSRGraph::~CSRGraph() {
    free();
}

void CSRGraph::allocate(int vertices, int edges) {
    numVertices = vertices;
    numEdges = edges;
    
    // Allocate unified memory for GPU access
    CUDA_CHECK(cudaMallocManaged(&rowPtr, (numVertices + 1) * sizeof(int)));
    CUDA_CHECK(cudaMallocManaged(&colIdx, numEdges * sizeof(int)));
    
    // Initialize
    std::memset(rowPtr, 0, (numVertices + 1) * sizeof(int));
    std::memset(colIdx, 0, numEdges * sizeof(int));
}

void CSRGraph::free() {
    if (rowPtr) {
        cudaFree(rowPtr);
        rowPtr = nullptr;
    }
    if (colIdx) {
        cudaFree(colIdx);
        colIdx = nullptr;
    }
    numVertices = 0;
    numEdges = 0;
}

CSRGraph* loadGraphFromTSV(const std::string& filename, bool verbose) {
    if (verbose) {
        std::cout << "Loading graph from: " << filename << std::endl;
    }
    
    std::ifstream file(filename);
    if (!file.is_open()) {
        std::cerr << "ERROR: Cannot open file: " << filename << std::endl;
        return nullptr;
    }
    
    std::vector<Edge> edges;
    std::set<int> vertices;
    std::string line;
    int lineNum = 0;
    
    // Read edges from TSV
    while (std::getline(file, line)) {
        lineNum++;
        
        // Skip empty lines
        if (line.empty() || line[0] == '#') continue;
        
        std::istringstream iss(line);
        int src, dst;
        double weight; // Read but ignore
        
        if (!(iss >> src >> dst)) {
            std::cerr << "WARNING: Invalid line " << lineNum << ": " << line << std::endl;
            continue;
        }
        
        // Try to read weight (optional, ignore it)
        iss >> weight;
        
        // Add vertices
        vertices.insert(src);
        vertices.insert(dst);
        
        // Add both directions for undirected graph
        edges.push_back(Edge(src, dst));
        if (src != dst) { // Avoid duplicate self-loops
            edges.push_back(Edge(dst, src));
        }
    }
    
    file.close();
    
    if (edges.empty()) {
        std::cerr << "ERROR: No valid edges found in file" << std::endl;
        return nullptr;
    }
    
    // Sort and deduplicate edges
    std::sort(edges.begin(), edges.end());
    edges.erase(std::unique(edges.begin(), edges.end()), edges.end());
    
    // Map vertices to contiguous IDs [0, n-1]
    std::vector<int> vertexList(vertices.begin(), vertices.end());
    std::sort(vertexList.begin(), vertexList.end());
    
    std::map<int, int> vertexMap;
    for (size_t i = 0; i < vertexList.size(); i++) {
        vertexMap[vertexList[i]] = i;
    }
    
    // Remap edges
    for (auto& e : edges) {
        e.src = vertexMap[e.src];
        e.dst = vertexMap[e.dst];
    }
    
    int numVertices = vertexList.size();
    int numEdges = edges.size();
    
    if (verbose) {
        std::cout << "  Original vertices: " << vertices.size() << std::endl;
        std::cout << "  Mapped vertices: " << numVertices << std::endl;
        std::cout << "  Total edges (after dedup): " << numEdges << std::endl;
    }
    
    // Convert to CSR
    CSRGraph* graph = new CSRGraph();
    convertToCSR(edges, numVertices, graph);
    
    return graph;
}

void convertToCSR(const std::vector<Edge>& edges, int numVertices, CSRGraph* graph) {
    graph->allocate(numVertices, edges.size());
    
    // Count degree of each vertex
    std::vector<int> degree(numVertices, 0);
    for (const auto& e : edges) {
        degree[e.src]++;
    }
    
    // Build rowPtr (prefix sum)
    graph->rowPtr[0] = 0;
    for (int i = 0; i < numVertices; i++) {
        graph->rowPtr[i + 1] = graph->rowPtr[i] + degree[i];
    }
    
    // Fill colIdx
    std::vector<int> offset(numVertices, 0);
    for (const auto& e : edges) {
        int pos = graph->rowPtr[e.src] + offset[e.src];
        graph->colIdx[pos] = e.dst;
        offset[e.src]++;
    }
    
    // Sort neighbors for each vertex (optional, but good for cache)
    for (int i = 0; i < numVertices; i++) {
        int start = graph->rowPtr[i];
        int end = graph->rowPtr[i + 1];
        std::sort(graph->colIdx + start, graph->colIdx + end);
    }
}

void printGraphStats(const CSRGraph* graph) {
    std::cout << "\n=== Graph Statistics ===" << std::endl;
    std::cout << "Vertices: " << graph->numVertices << std::endl;
    std::cout << "Edges: " << graph->numEdges << std::endl;
    std::cout << "Avg Degree: " << (float)graph->numEdges / graph->numVertices << std::endl;
    
    // Find max degree
    int maxDegree = 0;
    for (int i = 0; i < graph->numVertices; i++) {
        int deg = graph->rowPtr[i + 1] - graph->rowPtr[i];
        maxDegree = std::max(maxDegree, deg);
    }
    std::cout << "Max Degree: " << maxDegree << std::endl;
    std::cout << "========================\n" << std::endl;
}