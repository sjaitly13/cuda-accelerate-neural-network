#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <curand.h>
#include <iostream>
#include <cstring>

// Include all kernel implementations
#include "matrix_ops.cu"
#include "conv_kernels.cu"
#include "activation_kernels.cu"

// Global variables for CUDA context
static cublasHandle_t cublas_handle = nullptr;
static curandGenerator_t curand_gen = nullptr;
static cudaStream_t default_stream = nullptr;

// Initialize CUDA context and libraries
extern "C" int cuda_init() {
    cudaError_t cuda_status;
    cublasStatus_t cublas_status;
    curandStatus_t curand_status;
    
    // Initialize CUDA
    cuda_status = cudaSetDevice(0);
    if (cuda_status != cudaSuccess) {
        std::cerr << "CUDA SetDevice failed: " << cudaGetErrorString(cuda_status) << std::endl;
        return -1;
    }
    
    // Create default stream
    cuda_status = cudaStreamCreate(&default_stream);
    if (cuda_status != cudaSuccess) {
        std::cerr << "CUDA StreamCreate failed: " << cudaGetErrorString(cuda_status) << std::endl;
        return -1;
    }
    
    // Initialize cuBLAS
    cublas_status = cublasCreate(&cublas_handle);
    if (cublas_status != CUBLAS_STATUS_SUCCESS) {
        std::cerr << "cuBLAS Create failed: " << cublas_status << std::endl;
        return -1;
    }
    
    // Set cuBLAS stream
    cublas_status = cublasSetStream(cublas_handle, default_stream);
    if (cublas_status != CUBLAS_STATUS_SUCCESS) {
        std::cerr << "cuBLAS SetStream failed: " << cublas_status << std::endl;
        return -1;
    }
    
    // Initialize cuRAND
    curand_status = curandCreateGenerator(&curand_gen, CURAND_RNG_PSEUDO_DEFAULT);
    if (curand_status != CURAND_STATUS_SUCCESS) {
        std::cerr << "cuRAND CreateGenerator failed: " << curand_status << std::endl;
        return -1;
    }
    
    // Set cuRAND seed
    curand_status = curandSetPseudoRandomGeneratorSeed(curand_gen, 12345ULL);
    if (curand_status != CURAND_STATUS_SUCCESS) {
        std::cerr << "cuRAND SetSeed failed: " << curand_status << std::endl;
        return -1;
    }
    
    std::cout << "CUDA context initialized successfully" << std::endl;
    return 0;
}

// Cleanup CUDA context and libraries
extern "C" void cuda_cleanup() {
    if (cublas_handle) {
        cublasDestroy(cublas_handle);
        cublas_handle = nullptr;
    }
    
    if (curand_gen) {
        curandDestroyGenerator(curand_gen);
        curand_gen = nullptr;
    }
    
    if (default_stream) {
        cudaStreamDestroy(default_stream);
        default_stream = nullptr;
    }
    
    std::cout << "CUDA context cleaned up" << std::endl;
}

// Get default stream
extern "C" cudaStream_t get_default_stream() {
    return default_stream;
}

// Get cuBLAS handle
extern "C" cublasHandle_t get_cublas_handle() {
    return cublas_handle;
}

// Get cuRAND generator
extern "C" curandGenerator_t get_curand_generator() {
    return curand_gen;
}

// High-level neural network operations

// Forward pass for a batch of inputs
extern "C" void cuda_forward_pass(
    const float* input_batch, float* output_batch,
    const float* weights, const float* bias,
    int batch_size, int input_size, int output_size,
    const char* activation_type,
    cudaStream_t stream
) {
    if (!stream) stream = default_stream;
    
    // Matrix multiplication: output = input * weights^T + bias
    cublasSgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T,
                 output_size, batch_size, input_size,
                 &alpha, weights, output_size,
                 input_batch, input_size,
                 &beta, output_batch, output_size);
    
    // Add bias
    for (int b = 0; b < batch_size; ++b) {
        cuda_matrix_add(output_batch + b * output_size, bias, 
                       output_batch + b * output_size, 1, output_size, stream);
    }
    
    // Apply activation function
    if (strcmp(activation_type, "relu") == 0) {
        cuda_relu_forward(output_batch, output_batch, batch_size * output_size, stream);
    } else if (strcmp(activation_type, "sigmoid") == 0) {
        cuda_sigmoid_forward(output_batch, output_batch, batch_size * output_size, stream);
    } else if (strcmp(activation_type, "tanh") == 0) {
        cuda_tanh_forward(output_batch, output_batch, batch_size * output_size, stream);
    }
    // Add more activation functions as needed
}

// Backward pass for a batch of inputs
extern "C" void cuda_backward_pass(
    const float* input_batch, const float* output_batch,
    const float* output_grad, float* input_grad,
    float* weight_grad, float* bias_grad,
    int batch_size, int input_size, int output_size,
    const char* activation_type,
    cudaStream_t stream
) {
    if (!stream) stream = default_stream;
    
    // Compute activation gradients
    if (strcmp(activation_type, "relu") == 0) {
        cuda_relu_backward(input_batch, output_grad, output_grad, batch_size * output_size, stream);
    } else if (strcmp(activation_type, "sigmoid") == 0) {
        cuda_sigmoid_backward(output_batch, output_grad, output_grad, batch_size * output_size, stream);
    } else if (strcmp(activation_type, "tanh") == 0) {
        cuda_tanh_backward(output_batch, output_grad, output_grad, batch_size * output_size, stream);
    }
    
    // Compute bias gradients
    for (int b = 0; b < batch_size; ++b) {
        cuda_matrix_add(bias_grad, output_grad + b * output_size, bias_grad, 1, output_size, stream);
    }
    
    // Compute weight gradients: weight_grad = output_grad * input_batch^T
    cublasSgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T,
                 output_size, input_size, batch_size,
                 &alpha, output_grad, output_size,
                 input_batch, input_size,
                 &beta, weight_grad, output_size);
    
    // Compute input gradients: input_grad = output_grad * weights
    cublasSgemm(cublas_handle, CUBLAS_OP_T, CUBLAS_OP_N,
                 input_size, batch_size, output_size,
                 &alpha, weights, output_size,
                 output_grad, output_size,
                 &beta, input_grad, input_size);
}

// Convolutional forward pass
extern "C" void cuda_conv_forward(
    const float* input, float* output,
    const float* kernel, const float* bias,
    int batch_size, int in_channels, int out_channels,
    int input_height, int input_width,
    int kernel_size, int stride, int padding,
    cudaStream_t stream
) {
    if (!stream) stream = default_stream;
    
    // Perform convolution
    cuda_conv2d_forward(input, kernel, output,
                        batch_size, in_channels, out_channels,
                        input_height, input_width,
                        kernel_size, stride, padding, stream);
    
    // Add bias
    int output_height = (input_height + 2 * padding - kernel_size) / stride + 1;
    int output_width = (input_width + 2 * padding - kernel_size) / stride + 1;
    
    for (int b = 0; b < batch_size; ++b) {
        for (int c = 0; c < out_channels; ++c) {
            for (int h = 0; h < output_height; ++h) {
                for (int w = 0; w < output_width; ++w) {
                    int idx = b * out_channels * output_height * output_width + 
                             c * output_height * output_width + h * output_width + w;
                    output[idx] += bias[c];
                }
            }
        }
    }
}

// Convolutional backward pass
extern "C" void cuda_conv_backward(
    const float* input, const float* output_grad, float* input_grad,
    float* kernel_grad, float* bias_grad,
    int batch_size, int in_channels, int out_channels,
    int input_height, int input_width,
    int kernel_size, int stride, int padding,
    cudaStream_t stream
) {
    if (!stream) stream = default_stream;
    
    int output_height = (input_height + 2 * padding - kernel_size) / stride + 1;
    int output_width = (input_width + 2 * padding - kernel_size) / stride + 1;
    
    // Compute input gradients
    cuda_conv2d_backward_input(output_grad, kernel_grad, input_grad,
                               batch_size, in_channels, out_channels,
                               input_height, input_width,
                               kernel_size, stride, padding,
                               output_height, output_width, stream);
    
    // Compute kernel gradients
    cuda_conv2d_backward_weight(input, output_grad, kernel_grad,
                                batch_size, in_channels, out_channels,
                                input_height, input_width,
                                kernel_size, stride, padding,
                                output_height, output_width, stream);
    
    // Compute bias gradients
    for (int c = 0; c < out_channels; ++c) {
        bias_grad[c] = 0.0f;
        for (int b = 0; b < batch_size; ++b) {
            for (int h = 0; h < output_height; ++h) {
                for (int w = 0; w < output_width; ++w) {
                    int idx = b * out_channels * output_height * output_width + 
                             c * output_height * output_width + h * output_width + w;
                    bias_grad[c] += output_grad[idx];
                }
            }
        }
    }
}

// Pooling forward pass
extern "C" void cuda_pool_forward(
    const float* input, float* output, int* max_indices,
    int batch_size, int channels, int height, int width,
    int kernel_size, int stride, int padding,
    const char* pool_type,
    cudaStream_t stream
) {
    if (!stream) stream = default_stream;
    
    int output_height = (height + 2 * padding - kernel_size) / stride + 1;
    int output_width = (width + 2 * padding - kernel_size) / stride + 1;
    
    // Simple max pooling implementation
    if (strcmp(pool_type, "max") == 0) {
        for (int b = 0; b < batch_size; ++b) {
            for (int c = 0; c < channels; ++c) {
                for (int h = 0; h < output_height; ++h) {
                    for (int w = 0; w < output_width; ++w) {
                        float max_val = -INFINITY;
                        int max_idx = -1;
                        
                        for (int kh = 0; kh < kernel_size; ++kh) {
                            for (int kw = 0; kw < kernel_size; ++kw) {
                                int in_h = h * stride + kh - padding;
                                int in_w = w * stride + kw - padding;
                                
                                if (in_h >= 0 && in_h < height && in_w >= 0 && in_w < width) {
                                    int in_idx = b * channels * height * width + 
                                               c * height * width + in_h * width + in_w;
                                    if (input[in_idx] > max_val) {
                                        max_val = input[in_idx];
                                        max_idx = in_idx;
                                    }
                                }
                            }
                        }
                        
                        int out_idx = b * channels * output_height * output_width + 
                                    c * output_height * output_width + h * output_width + w;
                        output[out_idx] = max_val;
                        max_indices[out_idx] = max_idx;
                    }
                }
            }
        }
    }
    // Add average pooling implementation as needed
}

// Pooling backward pass
extern "C" void cuda_pool_backward(
    const float* output_grad, float* input_grad,
    const int* max_indices,
    int batch_size, int channels, int height, int width,
    int kernel_size, int stride, int padding,
    const char* pool_type,
    cudaStream_t stream
) {
    if (!stream) stream = default_stream;
    
    int output_height = (height + 2 * padding - kernel_size) / stride + 1;
    int output_width = (width + 2 * padding - kernel_size) / stride + 1;
    
    // Initialize input gradients to zero
    cuda_matrix_fill(input_grad, 0.0f, batch_size * channels * height * width, 1, stream);
    
    // Max pooling backward
    if (strcmp(pool_type, "max") == 0) {
        for (int b = 0; b < batch_size; ++b) {
            for (int c = 0; c < channels; ++c) {
                for (int h = 0; h < output_height; ++h) {
                    for (int w = 0; w < output_width; ++w) {
                        int out_idx = b * channels * output_height * output_width + 
                                    c * output_height * output_width + h * output_width + w;
                        int max_idx = max_indices[out_idx];
                        
                        if (max_idx >= 0) {
                            input_grad[max_idx] += output_grad[out_idx];
                        }
                    }
                }
            }
        }
    }
    // Add average pooling backward implementation as needed
}

// Batch normalization forward pass
extern "C" void cuda_batch_norm_forward(
    const float* input, float* output,
    const float* gamma, const float* beta,
    float* running_mean, float* running_var,
    float* batch_mean, float* batch_var,
    float momentum, float epsilon,
    int batch_size, int channels, int height, int width,
    cudaStream_t stream
) {
    if (!stream) stream = default_stream;
    
    cuda_batch_norm_forward(input, output, gamma, beta,
                           running_mean, running_var,
                           batch_mean, batch_var,
                           momentum, epsilon,
                           batch_size, channels, height, width, stream);
}

// Batch normalization backward pass
extern "C" void cuda_batch_norm_backward(
    const float* input, const float* output_grad, float* input_grad,
    const float* gamma, float* gamma_grad, float* beta_grad,
    const float* batch_mean, const float* batch_var,
    float epsilon,
    int batch_size, int channels, int height, int width,
    cudaStream_t stream
) {
    if (!stream) stream = default_stream;
    
    cuda_batch_norm_backward(input, output_grad, input_grad,
                            gamma, gamma_grad, beta_grad,
                            batch_mean, batch_var, epsilon,
                            batch_size, channels, height, width, stream);
}

// Dropout forward pass
extern "C" void cuda_dropout_forward(
    const float* input, float* output, unsigned int* mask,
    float dropout_rate, int size,
    cudaStream_t stream
) {
    if (!stream) stream = default_stream;
    
    cuda_dropout_forward(input, output, mask, dropout_rate, size, stream);
}

// Dropout backward pass
extern "C" void cuda_dropout_backward(
    const float* output_grad, float* input_grad, const unsigned int* mask,
    float dropout_rate, int size,
    cudaStream_t stream
) {
    if (!stream) stream = default_stream;
    
    cuda_dropout_backward(output_grad, input_grad, mask, dropout_rate, size, stream);
}

// Utility functions

// Generate random weights using Xavier initialization
extern "C" void cuda_generate_xavier_weights(
    float* weights, int input_size, int output_size,
    cudaStream_t stream
) {
    if (!stream) stream = default_stream;
    
    // Generate random numbers
    curandGenerateNormal(curand_gen, weights, input_size * output_size, 0.0f, 1.0f);
    
    // Scale by sqrt(2.0 / (input_size + output_size))
    float scale = sqrtf(2.0f / (input_size + output_size));
    cuda_matrix_scale(weights, weights, scale, input_size, output_size, stream);
}

// Generate random weights using He initialization
extern "C" void cuda_generate_he_weights(
    float* weights, int input_size, int output_size,
    cudaStream_t stream
) {
    if (!stream) stream = default_stream;
    
    // Generate random numbers
    curandGenerateNormal(curand_gen, weights, input_size * output_size, 0.0f, 1.0f);
    
    // Scale by sqrt(2.0 / input_size)
    float scale = sqrtf(2.0f / input_size);
    cuda_matrix_scale(weights, weights, scale, input_size, output_size, stream);
}

// Generate random weights using uniform distribution
extern "C" void cuda_generate_uniform_weights(
    float* weights, int input_size, int output_size,
    float min_val, float max_val,
    cudaStream_t stream
) {
    if (!stream) stream = default_stream;
    
    // Generate random numbers in [0, 1)
    curandGenerateUniform(curand_gen, weights, input_size * output_size);
    
    // Scale to [min_val, max_val)
    float range = max_val - min_val;
    cuda_matrix_scale(weights, weights, range, input_size, output_size, stream);
    cuda_matrix_add(weights, weights, min_val, input_size, output_size, stream);
}

// Initialize bias to zero
extern "C" void cuda_init_bias(
    float* bias, int size,
    cudaStream_t stream
) {
    if (!stream) stream = default_stream;
    
    cuda_matrix_fill(bias, 0.0f, size, 1, stream);
}

// Initialize bias to a constant value
extern "C" void cuda_init_bias_constant(
    float* bias, float value, int size,
    cudaStream_t stream
) {
    if (!stream) stream = default_stream;
    
    cuda_matrix_fill(bias, value, size, 1, stream);
}

// Constants for cuBLAS operations
static const float alpha = 1.0f;
static const float beta = 0.0f;
