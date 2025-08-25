# CUDA-Accelerated Neural Network Makefile

# Compiler and flags
NVCC = nvcc
CXX = g++
CC = gcc

# CUDA paths (adjust these based on your system)
CUDA_PATH ?= /usr/local/cuda
CUDA_INC = $(CUDA_PATH)/include
CUDA_LIB = $(CUDA_PATH)/lib64

# Compiler flags
NVCC_FLAGS = -O3 -arch=sm_60 -std=c++14 -Xcompiler -fPIC
CXX_FLAGS = -O3 -std=c++14 -fPIC -Wall -Wextra
C_FLAGS = -O3 -fPIC -Wall -Wextra

# Include directories
INCLUDES = -I$(CUDA_INC) -Isrc/headers

# Library directories and libraries
LIB_DIRS = -L$(CUDA_LIB)
LIBS = -lcudart -lcublas -lcurand -lm

# Source directories
CUDA_SRC_DIR = src/cuda
CPP_SRC_DIR = src/cpp
HEADERS_DIR = src/headers
EXAMPLES_DIR = examples
TESTS_DIR = tests
BUILD_DIR = build

# Source files
CUDA_SOURCES = $(wildcard $(CUDA_SRC_DIR)/*.cu)
CPP_SOURCES = $(wildcard $(CPP_SRC_DIR)/*.cpp)
EXAMPLE_SOURCES = $(wildcard $(EXAMPLES_DIR)/*.cpp)
TEST_SOURCES = $(wildcard $(TESTS_DIR)/*.cpp)

# Object files
CUDA_OBJECTS = $(CUDA_SOURCES:$(CUDA_SRC_DIR)/%.cu=$(BUILD_DIR)/%.o)
CPP_OBJECTS = $(CPP_SOURCES:$(CPP_SRC_DIR)/%.cpp=$(BUILD_DIR)/%.o)
EXAMPLE_OBJECTS = $(EXAMPLE_SOURCES:$(EXAMPLES_DIR)/%.cpp=$(BUILD_DIR)/%.o)
TEST_OBJECTS = $(TEST_SOURCES:$(TESTS_DIR)/%.cpp=$(BUILD_DIR)/%.o)

# Executables
CNN_EXAMPLE = $(BUILD_DIR)/cnn_example
MLP_EXAMPLE = $(BUILD_DIR)/mlp_example
TEST_NETWORK = $(BUILD_DIR)/test_network

# Default target
all: $(BUILD_DIR) $(CNN_EXAMPLE) $(MLP_EXAMPLE) $(TEST_NETWORK)

# Create build directory
$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

# Build CUDA objects
$(BUILD_DIR)/%.o: $(CUDA_SRC_DIR)/%.cu
	$(NVCC) $(NVCC_FLAGS) $(INCLUDES) -c $< -o $@

# Build C++ objects
$(BUILD_DIR)/%.o: $(CPP_SRC_DIR)/%.cpp
	$(CXX) $(CXX_FLAGS) $(INCLUDES) -c $< -o $@

# Build example objects
$(BUILD_DIR)/%.o: $(EXAMPLES_DIR)/%.cpp
	$(CXX) $(CXX_FLAGS) $(INCLUDES) -c $< -o $@

# Build test objects
$(BUILD_DIR)/%.o: $(TESTS_DIR)/%.cpp
	$(CXX) $(CXX_FLAGS) $(INCLUDES) -c $< -o $@

# Build CNN example
$(CNN_EXAMPLE): $(BUILD_DIR)/cnn_example.o $(CUDA_OBJECTS) $(CPP_OBJECTS)
	$(CXX) $^ $(LIB_DIRS) $(LIBS) -o $@

# Build MLP example
$(MLP_EXAMPLE): $(BUILD_DIR)/mlp_example.o $(CUDA_OBJECTS) $(CPP_OBJECTS)
	$(CXX) $^ $(LIB_DIRS) $(LIBS) -o $@

# Build test network
$(TEST_NETWORK): $(BUILD_DIR)/test_network.o $(CUDA_OBJECTS) $(CPP_OBJECTS)
	$(CXX) $^ $(LIB_DIRS) $(LIBS) -o $@

# Build shared library
lib: $(BUILD_DIR) $(CUDA_OBJECTS) $(CPP_OBJECTS)
	$(CXX) -shared $(CUDA_OBJECTS) $(CPP_OBJECTS) $(LIB_DIRS) $(LIBS) -o $(BUILD_DIR)/libcuda_nn.so

# Clean build files
clean:
	rm -rf $(BUILD_DIR)

# Install dependencies (Ubuntu/Debian)
install-deps-ubuntu:
	sudo apt-get update
	sudo apt-get install -y build-essential
	sudo apt-get install -y nvidia-cuda-toolkit
	sudo apt-get install -y nvidia-cuda-dev

# Install dependencies (CentOS/RHEL)
install-deps-centos:
	sudo yum groupinstall -y "Development Tools"
	sudo yum install -y cuda-toolkit

# Install dependencies (macOS)
install-deps-macos:
	brew install cuda
	brew install gcc

# Check CUDA installation
check-cuda:
	@echo "Checking CUDA installation..."
	@nvcc --version || echo "CUDA compiler not found"
	@nvidia-smi || echo "NVIDIA driver not found"
	@ls $(CUDA_PATH)/include/cuda.h || echo "CUDA headers not found"
	@ls $(CUDA_LIB)/libcudart.so || echo "CUDA libraries not found"

# Run examples
run-cnn: $(CNN_EXAMPLE)
	./$(CNN_EXAMPLE)

run-mlp: $(MLP_EXAMPLE)
	./$(MLP_EXAMPLE)

# Run tests
test: $(TEST_NETWORK)
	./$(TEST_NETWORK)

# Performance benchmark
benchmark: $(BUILD_DIR)/benchmark
	./$(BUILD_DIR)/benchmark

# Build benchmark tool
$(BUILD_DIR)/benchmark: $(BUILD_DIR)/benchmark.o $(CUDA_OBJECTS) $(CPP_OBJECTS)
	$(CXX) $^ $(LIB_DIRS) $(LIBS) -o $@

# Documentation
docs:
	doxygen Doxyfile

# Package for distribution
package: clean all
	mkdir -p dist
	cp -r $(BUILD_DIR)/* dist/
	cp README.md dist/
	cp LICENSE dist/
	tar -czf cuda-neural-network.tar.gz dist/

# Help target
help:
	@echo "Available targets:"
	@echo "  all              - Build all executables"
	@echo "  lib              - Build shared library"
	@echo "  clean            - Clean build files"
	@echo "  install-deps-ubuntu - Install dependencies on Ubuntu/Debian"
	@echo "  install-deps-centos - Install dependencies on CentOS/RHEL"
	@echo "  install-deps-macos - Install dependencies on macOS"
	@echo "  check-cuda       - Check CUDA installation"
	@echo "  run-cnn          - Run CNN example"
	@echo "  run-mlp          - Run MLP example"
	@echo "  test             - Run tests"
	@echo "  benchmark        - Run performance benchmark"
	@echo "  docs             - Generate documentation"
	@echo "  package          - Create distribution package"
	@echo "  help             - Show this help message"

# Phony targets
.PHONY: all clean install-deps-ubuntu install-deps-centos install-deps-macos check-cuda run-cnn run-mlp test benchmark docs package help

# Dependencies
$(BUILD_DIR)/cnn_example.o: $(EXAMPLES_DIR)/cnn_example.cpp $(HEADERS_DIR)/neural_network.h $(HEADERS_DIR)/layers.h $(HEADERS_DIR)/cuda_utils.h
$(BUILD_DIR)/mlp_example.o: $(EXAMPLES_DIR)/mlp_example.cpp $(HEADERS_DIR)/neural_network.h $(HEADERS_DIR)/layers.h $(HEADERS_DIR)/cuda_utils.h
$(BUILD_DIR)/test_network.o: $(TESTS_DIR)/test_network.cpp $(HEADERS_DIR)/neural_network.h $(HEADERS_DIR)/layers.h $(HEADERS_DIR)/cuda_utils.h

# Print build info
print-info:
	@echo "Build Configuration:"
	@echo "  CUDA_PATH: $(CUDA_PATH)"
	@echo "  NVCC: $(NVCC)"
	@echo "  CXX: $(CXX)"
	@echo "  Build directory: $(BUILD_DIR)"
	@echo "  CUDA sources: $(CUDA_SOURCES)"
	@echo "  C++ sources: $(CPP_SOURCES)"
	@echo "  Examples: $(EXAMPLE_SOURCES)"
	@echo "  Tests: $(TEST_SOURCES)"
