#include "../headers/layers.h"
#include <cstring>
#include <stdexcept>

// Tensor implementation
Tensor::Tensor(const std::vector<int>& shape, bool requires_grad) 
    : shape(shape), requires_grad(requires_grad), gpu_data_ptr(nullptr), gpu_grad_ptr(nullptr), gpu_allocated(false) {
    
    int total = total_size();
    data = new float[total];
    grad = new float[total];
    
    // Initialize with zeros
    std::memset(data, 0, total * sizeof(float));
    std::memset(grad, 0, total * sizeof(float));
}

Tensor::Tensor(const Tensor& other) 
    : shape(other.shape), requires_grad(other.requires_grad), gpu_data_ptr(nullptr), gpu_grad_ptr(nullptr), gpu_allocated(false) {
    
    int total = total_size();
    data = new float[total];
    grad = new float[total];
    
    std::memcpy(data, other.data, total * sizeof(float));
    std::memcpy(grad, other.grad, total * sizeof(float));
}

Tensor::~Tensor() {
    delete[] data;
    delete[] grad;
    if (gpu_allocated) {
        free_gpu();
    }
}

void Tensor::allocate_gpu() {
    if (gpu_allocated) return;
    
    int total = total_size();
    gpu_data_ptr = cuda_utils::allocate_gpu<float>(total);
    if (requires_grad) {
        gpu_grad_ptr = cuda_utils::allocate_gpu<float>(total);
    }
    gpu_allocated = true;
}

void Tensor::free_gpu() {
    if (!gpu_allocated) return;
    
    cuda_utils::free_gpu(gpu_data_ptr);
    if (requires_grad) {
        cuda_utils::free_gpu(gpu_grad_ptr);
    }
    gpu_data_ptr = nullptr;
    gpu_grad_ptr = nullptr;
    gpu_allocated = false;
}

void Tensor::copy_to_gpu() {
    if (!gpu_allocated) allocate_gpu();
    
    int total = total_size();
    cuda_utils::copy_to_gpu(data, gpu_data_ptr, total);
}

void Tensor::copy_from_gpu() {
    if (!gpu_allocated) return;
    
    int total = total_size();
    cuda_utils::copy_from_gpu(data, gpu_data_ptr, total);
}

int Tensor::total_size() const {
    int total = 1;
    for (int dim : shape) {
        total *= dim;
    }
    return total;
}

void Tensor::reshape(const std::vector<int>& new_shape) {
    int new_total = 1;
    for (int dim : new_shape) {
        new_total *= dim;
    }
    
    if (new_total != total_size()) {
        throw std::runtime_error("Reshape dimensions must preserve total size");
    }
    
    shape = new_shape;
}

float& Tensor::at(const std::vector<int>& indices) {
    if (indices.size() != shape.size()) {
        throw std::runtime_error("Index dimensions don't match tensor dimensions");
    }
    
    int idx = 0;
    int stride = 1;
    
    for (int i = indices.size() - 1; i >= 0; --i) {
        if (indices[i] < 0 || indices[i] >= shape[i]) {
            throw std::out_of_range("Index out of bounds");
        }
        idx += indices[i] * stride;
        stride *= shape[i];
    }
    
    return data[idx];
}

const float& Tensor::at(const std::vector<int>& indices) const {
    if (indices.size() != shape.size()) {
        throw std::runtime_error("Index dimensions don't match tensor dimensions");
    }
    
    int idx = 0;
    int stride = 1;
    
    for (int i = indices.size() - 1; i >= 0; --i) {
        if (indices[i] < 0 || indices[i] >= shape[i]) {
            throw std::out_of_range("Index out of bounds");
        }
        idx += indices[i] * stride;
        stride *= shape[i];
    }
    
    return data[idx];
}
