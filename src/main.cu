#include "graph.h"
#include "galloit.h"
#include "utils.h"
#include <iostream>
#include <cstdlib>

void printUsage(const char* progName) {
    std::cout << "Usage: " << progName << " <input.tsv> <output.txt> [batch_size]" << std::endl;
    std::cout << "\nArguments:" << std::endl;
    std::cout << "  input.tsv   - Input graph file in TSV format (src dst [weight])" << std::endl;
    std::cout << "  output.txt  - Output file for BC scores" << std::endl;
    std::cout << "  batch_size  - Optional batch size (default: 64)" << std::endl;
    std::cout << "\nExample:" << std::endl;
    std::cout << "  " << progName << " graph.tsv bc_scores.txt 128" << std::endl;
}

int main(int argc, char** argv) {
    std::cout << "\n========================================" << std::endl;
    std::cout << "  Galloit Betweenness Centrality (GPU)" << std::endl;
    std::cout << "========================================\n" << std::endl;
    
    // Parse command line arguments
    if (argc < 3) {
        printUsage(argv[0]);
        return EXIT_FAILURE;
    }
    
    std::string inputFile = argv[1];
    std::string outputFile = argv[2];
    int batchSize = 64;  // Default
    
    if (argc >= 4) {
        batchSize = std::atoi(argv[3]);
        if (batchSize <= 0 || batchSize > 64) {
            std::cerr << "ERROR: Invalid batch size. Must be between 1 and 64." << std::endl;
            std::cerr << "       Using default batch size of 64." << std::endl;
            batchSize = 64;
        }
    }
    
    std::cout << "Configuration:" << std::endl;
    std::cout << "  Input file: " << inputFile << std::endl;
    std::cout << "  Output file: " << outputFile << std::endl;
    std::cout << "  Batch size: " << batchSize << std::endl;
    std::cout << std::endl;
    
    // Print device info
    printDeviceInfo();
    
    // Load graph
    std::cout << "Step 1/3: Loading graph..." << std::endl;
    CSRGraph* graph = loadGraphFromTSV(inputFile, true);
    
    if (!graph) {
        std::cerr << "ERROR: Failed to load graph from " << inputFile << std::endl;
        return EXIT_FAILURE;
    }
    
    printGraphStats(graph);
    
    // Validate batch size with graph size
    if (batchSize > 64) {
        std::cerr << "WARNING: Batch size limited to 64 due to Status bitmask constraints" << std::endl;
        batchSize = 64;
    }
    
    // Compute BC
    std::cout << "Step 2/3: Computing betweenness centrality..." << std::endl;
    
    try {
        GalloitBC bcComputer(graph, batchSize, true);
        std::vector<float> bc = bcComputer.compute();
        
        std::cout << "\nStep 3/3: Saving results..." << std::endl;
        saveBCToFile(outputFile, bc, true);
        
        std::cout << "\n========================================" << std::endl;
        std::cout << "  Computation completed successfully!" << std::endl;
        std::cout << "========================================\n" << std::endl;
        
    } catch (const std::exception& e) {
        std::cerr << "ERROR: Exception during computation: " << e.what() << std::endl;
        delete graph;
        return EXIT_FAILURE;
    }
    
    // Cleanup
    delete graph;
    
    // Reset device
    CUDA_CHECK(cudaDeviceReset());
    
    return EXIT_SUCCESS;
}