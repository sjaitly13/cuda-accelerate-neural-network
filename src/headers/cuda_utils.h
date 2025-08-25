#ifndef CUDA_UTILS_H
#define CUDA_UTILS_H

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <iostream>
#include <stdexcept>

// CUDA error checking macro
#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__ << " - " \
                      << cudaGetErrorString(err) << std::endl; \
            throw std::runtime_error("CUDA error"); \
        } \
    } while(0)

// CUBLAS error checking macro
#define CUBLAS_CHECK(call) \
    do { \
        cublasStatus_t status = call; \
        if (status != CUBLAS_STATUS_SUCCESS) { \
            std::cerr << "CUBLAS error at " << __FILE__ << ":" << __LINE__ << " - " \
                      << status << std::endl; \
            throw std::runtime_error("CUBLAS error"); \
        } \
    } while(0)

namespace cuda_utils {

// Initialize CUDA context
inline void init_cuda() {
    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaFree(0)); // Warm up GPU
}

// Get device properties
inline void print_device_info() {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    
    std::cout << "Device: " << prop.name << std::endl;
    std::cout << "Compute Capability: " << prop.major << "." << prop.minor << std::endl;
    std::cout << "Global Memory: " << prop.totalGlobalMem / (1024*1024*1024) << " GB" << std::endl;
    std::cout << "Shared Memory per Block: " << prop.sharedMemPerBlock / 1024 << " KB" << std::endl;
    std::cout << "Max Threads per Block: " << prop.maxThreadsPerBlock << std::endl;
    std::cout << "Max Threads per SM: " << prop.maxThreadsPerMultiProcessor << std::endl;
    std::cout << "Number of SMs: " << prop.multiProcessorCount << std::endl;
}

// Memory management utilities
template<typename T>
T* allocate_gpu(size_t size) {
    T* ptr;
    CUDA_CHECK(cudaMalloc(&ptr, size * sizeof(T)));
    return ptr;
}

template<typename T>
void free_gpu(T* ptr) {
    if (ptr) {
        CUDA_CHECK(cudaFree(ptr));
    }
}

template<typename T>
void copy_to_gpu(const T* host_ptr, T* gpu_ptr, size_t size) {
    CUDA_CHECK(cudaMemcpy(gpu_ptr, host_ptr, size * sizeof(T), cudaMemcpyHostToDevice));
}

template<typename T>
void copy_from_gpu(T* host_ptr, const T* gpu_ptr, size_t size) {
    CUDA_CHECK(cudaMemcpy(host_ptr, gpu_ptr, size * sizeof(T), cudaMemcpyDeviceToHost));
}

template<typename T>
void copy_gpu_to_gpu(T* dst, const T* src, size_t size) {
    CUDA_CHECK(cudaMemcpy(dst, src, size * sizeof(T), cudaMemcpyDeviceToDevice));
}

// Unified memory utilities
template<typename T>
T* allocate_unified(size_t size) {
    T* ptr;
    CUDA_CHECK(cudaMallocManaged(&ptr, size * sizeof(T)));
    return ptr;
}

template<typename T>
void free_unified(T* ptr) {
    if (ptr) {
        CUDA_CHECK(cudaFree(ptr));
    }
}

// Synchronization utilities
inline void sync_device() {
    CUDA_CHECK(cudaDeviceSynchronize());
}

inline void sync_stream(cudaStream_t stream) {
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

// Kernel launch configuration
struct KernelConfig {
    dim3 block_size;
    dim3 grid_size;
    
    KernelConfig(int block_x = 256, int block_y = 1, int block_z = 1) 
        : block_size(block_x, block_y, block_z) {}
    
    void set_grid_size(int total_elements) {
        int blocks = (total_elements + block_size.x - 1) / block_size.x;
        grid_size = dim3(blocks, 1, 1);
    }
    
    void set_grid_size_2d(int width, int height) {
        int blocks_x = (width + block_size.x - 1) / block_size.x;
        int blocks_y = (height + block_size.y - 1) / block_size.y;
        grid_size = dim3(blocks_x, blocks_y, 1);
    }
};

} // namespace cuda_utils

#endif // CUDA_UTILS_H
