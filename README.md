# Galloit Betweenness Centrality (GPU Implementation)

A high-performance GPU-accelerated implementation of the Galloit path-merging-based betweenness centrality algorithm using CUDA.

## Overview

This implementation computes betweenness centrality for all vertices in an undirected, unweighted graph using batch-parallel BFS traversals on the GPU. It processes multiple source vertices simultaneously to maximize GPU utilization.

## Features

- **Batch Processing**: Processes up to 64 sources concurrently
- **CSR Format**: Efficient Compressed Sparse Row graph representation
- **Unified Memory**: Simplified memory management with CUDA Unified Memory
- **Path Merging**: Efficiently merges shortest paths from multiple sources
- **Normalized Output**: BC scores normalized for undirected graphs
- **Verbose Logging**: Detailed progress and error reporting

## Requirements

- NVIDIA GPU with Compute Capability 8.9+ (RTX 4000 Ada or similar)
- CUDA Toolkit 12.0+
- g++ with C++14 support
- Make build system

## Project Structure

```
galloit-bc/
├── include/
│   ├── graph.h              # Graph data structures
│   ├── galloit.h            # Main algorithm interface
│   ├── kernels.cuh          # CUDA kernel declarations
│   └── utils.h              # Utility functions
├── src/
│   ├── graph.cpp            # Graph loading and CSR conversion
│   ├── galloit.cu           # Main algorithm implementation
│   ├── kernels.cu           # CUDA kernel implementations
│   ├── utils.cpp            # Utility implementations
│   └── main.cu              # Entry point
├── Makefile                 # Build configuration
└── README.md                # This file
```

## Building

### Quick Build

```bash
make
```

### Clean Build

```bash
make clean
make
```

### Custom Architecture

If you need to target a different GPU architecture, edit the `ARCH` variable in the Makefile:

```makefile
ARCH = -arch=sm_XX
```

Common values:
- `sm_89`: RTX 4000 Ada, RTX 4090
- `sm_86`: RTX 3090, A6000
- `sm_80`: A100
- `sm_75`: RTX 2080, T4

## Usage

### Basic Usage

```bash
./bin/galloit_bc <input.tsv> <output.txt>
```

### With Custom Batch Size

```bash
./bin/galloit_bc <input.tsv> <output.txt> [batch_size]
```

### Examples

```bash
# Using default batch size (64)
./bin/galloit_bc graph.tsv bc_scores.txt

# Using custom batch size of 32
./bin/galloit_bc graph.tsv bc_scores.txt 32
```

## Input Format

The input file should be in TSV (Tab-Separated Values) format with 2 or 3 columns:

```
source_vertex    destination_vertex    [weight]
```

- **Columns 1-2**: Vertex IDs (integers)
- **Column 3**: Edge weight (optional, will be ignored)
- **Comments**: Lines starting with `#` are ignored
- **Graph Type**: Assumes undirected graph (edges are automatically duplicated)

### Example Input

```
0    1
0    2
1    2
1    3
2    3
```

## Output Format

The output file contains normalized betweenness centrality scores sorted by vertex ID:

```
# Betweenness Centrality (Normalized)
# VertexID    BC_Score
0    0.0000000000
1    0.5000000000
2    0.5000000000
3    0.0000000000
```

## Algorithm Details

### Forward Phase (Multi-source BFS)
- Processes multiple source vertices simultaneously
- Level-synchronous traversal
- Path merging when vertices are discovered by multiple sources
- Tracks σ (shortest path counts) per source

### Backward Phase (Dependency Accumulation)
- Processes stack in reverse order (LIFO)
- Computes dependency values (δ)
- Accumulates contributions to BC scores

### Normalization
For undirected graphs, BC scores are normalized by:
```
BC_normalized = BC_raw / ((n-1)(n-2)/2)
```

## Performance Considerations

### Batch Size
- Default: 64 sources per batch
- Optimal range: 32-64 for most graphs
- Larger batches → better GPU utilization but more memory
- Smaller batches → less memory but more kernel launches

### Memory Usage
Approximate memory requirements:
- Graph (CSR): `O(V + E)`
- Global arrays: `O(V × batch_size)`
- Frontiers: `O(V × batch_size)`
- Stack: `O(V × batch_size)`

For a 10K vertex graph with batch size 64:
- Estimated: ~500MB - 1GB

### Optimization Tips
1. **Graph Preprocessing**: Remove duplicate edges, self-loops
2. **Batch Size Tuning**: Experiment with different batch sizes
3. **Memory**: Ensure sufficient GPU memory for large graphs
4. **Compute Capability**: Use latest GPU architecture for best performance

## Troubleshooting

### Common Errors

**Error: Cannot open file**
```
ERROR: Cannot open file: graph.tsv
```
- Solution: Check file path and permissions

**Error: No valid edges found**
```
ERROR: No valid edges found in file
```
- Solution: Verify TSV format and that file is not empty

**Error: Out of memory**
```
CUDA Error: out of memory
```
- Solution: Reduce batch size or use a GPU with more memory

**Error: Invalid batch size**
```
ERROR: Invalid batch size. Must be between 1 and 64.
```
- Solution: Use batch size in valid range

### Verbose Output

The program provides detailed progress information:
- Graph loading statistics
- Memory allocation details
- Batch processing progress
- Computation timing
- BC score statistics

## Testing

### Small Graph Test

Create a test graph (`test.tsv`):
```
0    1
1    2
2    3
0    2
```

Run:
```bash
./bin/galloit_bc test.tsv test_output.txt
```

### Validation

Compare results with NetworkX (Python):
```python
import networkx as nx

G = nx.read_edgelist('test.tsv')
bc = nx.betweenness_centrality(G, normalized=True)
print(bc)
```

## Performance Benchmarks

Approximate performance on RTX 4000 Ada:

| Vertices | Edges | Batch Size | Time (sec) |
|----------|-------|------------|------------|
| 1K       | 5K    | 64         | ~0.1       |
| 10K      | 50K   | 64         | ~1-2       |
| 100K     | 500K  | 64         | ~15-30     |

*Note: Actual performance depends on graph structure and density*

## Known Limitations

1. **Batch Size**: Limited to 64 sources per batch due to Status bitmask (64-bit)
2. **Graph Size**: Limited by GPU memory
3. **Graph Type**: Currently supports undirected, unweighted graphs only
4. **Disconnected Components**: Handles but may be inefficient

## Future Improvements

- [ ] Support for directed graphs
- [ ] Support for weighted graphs
- [ ] Dynamic batch size optimization
- [ ] Multi-GPU support
- [ ] Graph partitioning for very large graphs
- [ ] Additional centrality metrics

## References

- Galloit algorithm: Path-merging-based betweenness centrality
- CUDA Programming Guide: https://docs.nvidia.com/cuda/
- Graph algorithms: Introduction to Graph Algorithms (MIT)

## License

This implementation is provided as-is for educational and research purposes.

## Contact

For issues, questions, or contributions, please refer to the project documentation.