# Galloit Betweenness Centrality Makefile

# Compiler
NVCC = nvcc
CXX = g++

# Target architecture (NVIDIA RTX 4000 Ada - Compute Capability 8.9)
ARCH = -arch=sm_89

# Directories
SRCDIR = src
INCDIR = include
OBJDIR = obj
BINDIR = bin

# Target executable
TARGET = $(BINDIR)/galloit_bc

# Source files
CU_SOURCES = $(SRCDIR)/main.cu $(SRCDIR)/galloit.cu $(SRCDIR)/kernels.cu
CPP_SOURCES = $(SRCDIR)/graph.cpp $(SRCDIR)/utils.cpp

# Object files
CU_OBJECTS = $(patsubst $(SRCDIR)/%.cu, $(OBJDIR)/%.o, $(CU_SOURCES))
CPP_OBJECTS = $(patsubst $(SRCDIR)/%.cpp, $(OBJDIR)/%.o, $(CPP_SOURCES))
OBJECTS = $(CU_OBJECTS) $(CPP_OBJECTS)

# Compiler flags
NVCCFLAGS = -O3 $(ARCH) -I$(INCDIR) --std=c++14 -Xcompiler -Wall
CXXFLAGS = -O3 -I$(INCDIR) -std=c++14 -Wall

# Linker flags
LDFLAGS = -lcudart

# Default target
all: directories $(TARGET)

# Create directories
directories:
	@mkdir -p $(OBJDIR)
	@mkdir -p $(BINDIR)

# Link
$(TARGET): $(OBJECTS)
	@echo "Linking $@..."
	$(NVCC) $(ARCH) $(OBJECTS) -o $@ $(LDFLAGS)
	@echo "Build complete: $@"

# Compile CUDA files
$(OBJDIR)/%.o: $(SRCDIR)/%.cu
	@echo "Compiling $<..."
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

# Compile C++ files
$(OBJDIR)/%.o: $(SRCDIR)/%.cpp
	@echo "Compiling $<..."
	$(CXX) $(CXXFLAGS) -c $< -o $@

# Clean
clean:
	@echo "Cleaning..."
	rm -rf $(OBJDIR) $(BINDIR)
	@echo "Clean complete"

# Rebuild
rebuild: clean all

# Run (example)
run: $(TARGET)
	@echo "Usage: $(TARGET) <input.tsv> <output.txt> [batch_size]"

# Help
help:
	@echo "Galloit Betweenness Centrality - Build System"
	@echo ""
	@echo "Targets:"
	@echo "  all      - Build the project (default)"
	@echo "  clean    - Remove build artifacts"
	@echo "  rebuild  - Clean and build"
	@echo "  run      - Show usage information"
	@echo "  help     - Show this help message"
	@echo ""
	@echo "Usage:"
	@echo "  make"
	@echo "  make clean"
	@echo "  make rebuild"
	@echo ""
	@echo "Run the program:"
	@echo "  ./bin/galloit_bc <input.tsv> <output.txt> [batch_size]"

.PHONY: all clean rebuild run help directories