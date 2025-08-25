#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <iostream>

// ReLU activation kernel
__global__ void relu_forward_kernel(
    const float* input, float* output,
    int size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < size) {
        output[idx] = max(0.0f, input[idx]);
    }
}

// ReLU backward kernel
__global__ void relu_backward_kernel(
    const float* input, const float* output_grad, float* input_grad,
    int size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < size) {
        input_grad[idx] = (input[idx] > 0.0f) ? output_grad[idx] : 0.0f;
    }
}

// Leaky ReLU activation kernel
__global__ void leaky_relu_forward_kernel(
    const float* input, float* output,
    float negative_slope, int size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < size) {
        float x = input[idx];
        output[idx] = (x > 0.0f) ? x : negative_slope * x;
    }
}

// Leaky ReLU backward kernel
__global__ void leaky_relu_backward_kernel(
    const float* input, const float* output_grad, float* input_grad,
    float negative_slope, int size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < size) {
        input_grad[idx] = (input[idx] > 0.0f) ? output_grad[idx] : negative_slope * output_grad[idx];
    }
}

// Sigmoid activation kernel
__global__ void sigmoid_forward_kernel(
    const float* input, float* output,
    int size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < size) {
        float x = input[idx];
        // Clamp to avoid overflow
        x = max(-88.0f, min(88.0f, x));
        output[idx] = 1.0f / (1.0f + expf(-x));
    }
}

// Sigmoid backward kernel
__global__ void sigmoid_backward_kernel(
    const float* output, const float* output_grad, float* input_grad,
    int size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < size) {
        float s = output[idx];
        input_grad[idx] = output_grad[idx] * s * (1.0f - s);
    }
}

// Tanh activation kernel
__global__ void tanh_forward_kernel(
    const float* input, float* output,
    int size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < size) {
        float x = input[idx];
        // Clamp to avoid overflow
        x = max(-88.0f, min(88.0f, x));
        output[idx] = tanhf(x);
    }
}

// Tanh backward kernel
__global__ void tanh_backward_kernel(
    const float* output, const float* output_grad, float* input_grad,
    int size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < size) {
        float t = output[idx];
        input_grad[idx] = output_grad[idx] * (1.0f - t * t);
    }
}

// Softmax forward kernel
__global__ void softmax_forward_kernel(
    const float* input, float* output,
    int batch_size, int num_classes
) {
    __shared__ float max_val;
    __shared__ float sum_val;
    
    int tx = threadIdx.x;
    int batch = blockIdx.x;
    
    if (batch >= batch_size) return;
    
    // Find max value for numerical stability
    if (tx == 0) {
        max_val = input[batch * num_classes];
        for (int i = 1; i < num_classes; ++i) {
            max_val = max(max_val, input[batch * num_classes + i]);
        }
    }
    __syncthreads();
    
    // Compute exp and sum
    float exp_val = expf(input[batch * num_classes + tx] - max_val);
    output[batch * num_classes + tx] = exp_val;
    
    // Reduce sum
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        __syncthreads();
        if (tx < stride) {
            output[batch * num_classes + tx] += output[batch * num_classes + tx + stride];
        }
    }
    
    __syncthreads();
    
    // Normalize
    if (tx == 0) {
        sum_val = output[batch * num_classes];
    }
    __syncthreads();
    
    output[batch * num_classes + tx] /= sum_val;
}

// Softmax backward kernel
__global__ void softmax_backward_kernel(
    const float* output, const float* output_grad, float* input_grad,
    int batch_size, int num_classes
) {
    int tx = threadIdx.x;
    int batch = blockIdx.x;
    
    if (batch >= batch_size || tx >= num_classes) return;
    
    __shared__ float sum_val;
    
    // Compute sum of gradients
    float grad_sum = 0.0f;
    for (int i = 0; i < num_classes; ++i) {
        grad_sum += output_grad[batch * num_classes + i] * output[batch * num_classes + i];
    }
    
    // Compute gradient
    input_grad[batch * num_classes + tx] = output[batch * num_classes + tx] * 
                                          (output_grad[batch * num_classes + tx] - grad_sum);
}

// ELU activation kernel
__global__ void elu_forward_kernel(
    const float* input, float* output,
    float alpha, int size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < size) {
        float x = input[idx];
        output[idx] = (x > 0.0f) ? x : alpha * (expf(x) - 1.0f);
    }
}

// ELU backward kernel
__global__ void elu_backward_kernel(
    const float* input, const float* output_grad, float* input_grad,
    float alpha, int size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < size) {
        float x = input[idx];
        input_grad[idx] = (x > 0.0f) ? output_grad[idx] : 
                          output_grad[idx] * alpha * expf(x);
    }
}

// GELU activation kernel
__global__ void gelu_forward_kernel(
    const float* input, float* output,
    int size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < size) {
        float x = input[idx];
        // GELU approximation: x * 0.5 * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
        float cdf = 0.5f * (1.0f + tanhf(0.797885f * (x + 0.044715f * x * x * x)));
        output[idx] = x * cdf;
    }
}

// GELU backward kernel
__global__ void gelu_backward_kernel(
    const float* input, const float* output_grad, float* input_grad,
    int size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < size) {
        float x = input[idx];
        // Derivative of GELU
        float cdf = 0.5f * (1.0f + tanhf(0.797885f * (x + 0.044715f * x * x * x)));
        float pdf = 0.5f * (1.0f + cdf) + 0.5f * x * (1.0f - cdf * cdf) * 
                    0.797885f * (1.0f + 3.0f * 0.044715f * x * x);
        input_grad[idx] = output_grad[idx] * pdf;
    }
}

// Swish activation kernel
__global__ void swish_forward_kernel(
    const float* input, float* output,
    int size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < size) {
        float x = input[idx];
        // Clamp to avoid overflow
        x = max(-88.0f, min(88.0f, x));
        float sigmoid = 1.0f / (1.0f + expf(-x));
        output[idx] = x * sigmoid;
    }
}

// Swish backward kernel
__global__ void swish_backward_kernel(
    const float* input, const float* output, const float* output_grad, float* input_grad,
    int size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < size) {
        float x = input[idx];
        float s = output[idx] / x; // sigmoid(x)
        input_grad[idx] = output_grad[idx] * (s + x * s * (1.0f - s));
    }
}

// Dropout forward kernel
__global__ void dropout_forward_kernel(
    const float* input, float* output, unsigned int* mask,
    float dropout_rate, int size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < size) {
        float random_val = (float)curand_uniform(&curand_states[idx]);
        mask[idx] = (random_val > dropout_rate) ? 1 : 0;
        output[idx] = input[idx] * mask[idx] / (1.0f - dropout_rate);
    }
}

// Dropout backward kernel
__global__ void dropout_backward_kernel(
    const float* output_grad, float* input_grad, const unsigned int* mask,
    float dropout_rate, int size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < size) {
        input_grad[idx] = output_grad[idx] * mask[idx] / (1.0f - dropout_rate);
    }
}

// Batch normalization forward kernel
__global__ void batch_norm_forward_kernel(
    const float* input, float* output,
    const float* gamma, const float* beta,
    float* running_mean, float* running_var,
    float* batch_mean, float* batch_var,
    float momentum, float epsilon,
    int batch_size, int channels, int height, int width
) {
    __shared__ float shared_mean[TILE_SIZE];
    __shared__ float shared_var[TILE_SIZE];
    
    int tx = threadIdx.x;
    int c = blockIdx.x;
    
    if (c >= channels) return;
    
    int spatial_size = height * width;
    int total_size = batch_size * spatial_size;
    
    // Compute batch mean
    if (tx == 0) {
        float sum = 0.0f;
        for (int b = 0; b < batch_size; ++b) {
            for (int s = 0; s < spatial_size; ++s) {
                sum += input[b * channels * spatial_size + c * spatial_size + s];
            }
        }
        batch_mean[c] = sum / total_size;
    }
    __syncthreads();
    
    // Compute batch variance
    if (tx == 0) {
        float sum_sq = 0.0f;
        float mean = batch_mean[c];
        for (int b = 0; b < batch_size; ++b) {
            for (int s = 0; s < spatial_size; ++s) {
                float diff = input[b * channels * spatial_size + c * spatial_size + s] - mean;
                sum_sq += diff * diff;
            }
        }
        batch_var[c] = sum_sq / total_size;
    }
    __syncthreads();
    
    // Update running statistics
    if (tx == 0) {
        running_mean[c] = momentum * running_mean[c] + (1.0f - momentum) * batch_mean[c];
        running_var[c] = momentum * running_var[c] + (1.0f - momentum) * batch_var[c];
    }
    __syncthreads();
    
    // Normalize and scale
    float mean = batch_mean[c];
    float var = batch_var[c];
    float gamma_val = gamma[c];
    float beta_val = beta[c];
    
    for (int b = 0; b < batch_size; ++b) {
        for (int s = tx; s < spatial_size; s += blockDim.x) {
            int idx = b * channels * spatial_size + c * spatial_size + s;
            float normalized = (input[idx] - mean) / sqrtf(var + epsilon);
            output[idx] = gamma_val * normalized + beta_val;
        }
    }
}

// Batch normalization backward kernel
__global__ void batch_norm_backward_kernel(
    const float* input, const float* output_grad, float* input_grad,
    const float* gamma, float* gamma_grad, float* beta_grad,
    const float* batch_mean, const float* batch_var,
    float epsilon,
    int batch_size, int channels, int height, int width
) {
    __shared__ float shared_gamma_grad[TILE_SIZE];
    __shared__ float shared_beta_grad[TILE_SIZE];
    
    int tx = threadIdx.x;
    int c = blockIdx.x;
    
    if (c >= channels) return;
    
    int spatial_size = height * width;
    int total_size = batch_size * spatial_size;
    
    // Compute gradients for gamma and beta
    if (tx == 0) {
        float gamma_sum = 0.0f;
        float beta_sum = 0.0f;
        float mean = batch_mean[c];
        float var = batch_var[c];
        
        for (int b = 0; b < batch_size; ++b) {
            for (int s = 0; s < spatial_size; ++s) {
                int idx = b * channels * spatial_size + c * spatial_size + s;
                float normalized = (input[idx] - mean) / sqrtf(var + epsilon);
                gamma_sum += output_grad[idx] * normalized;
                beta_sum += output_grad[idx];
            }
        }
        
        gamma_grad[c] = gamma_sum;
        beta_grad[c] = beta_sum;
    }
    __syncthreads();
    
    // Compute input gradients
    float mean = batch_mean[c];
    float var = batch_var[c];
    float gamma_val = gamma[c];
    
    for (int b = 0; b < batch_size; ++b) {
        for (int s = tx; s < spatial_size; s += blockDim.x) {
            int idx = b * channels * spatial_size + c * spatial_size + s;
            float normalized = (input[idx] - mean) / sqrtf(var + epsilon);
            
            float grad_norm = output_grad[idx] * gamma_val;
            float grad_input = (grad_norm - 
                              (gamma_val * (output_grad[idx] * normalized + 
                                           output_grad[idx] * mean / sqrtf(var + epsilon)))) / 
                              sqrtf(var + epsilon);
            
            input_grad[idx] = grad_input;
        }
    }
}

// Wrapper functions for CPU calls
extern "C" {

void cuda_relu_forward(
    const float* input, float* output,
    int size, cudaStream_t stream
) {
    int block_size = 256;
    int grid_size = (size + block_size - 1) / block_size;
    
    relu_forward_kernel<<<grid_size, block_size, 0, stream>>>(input, output, size);
}

void cuda_relu_backward(
    const float* input, const float* output_grad, float* input_grad,
    int size, cudaStream_t stream
) {
    int block_size = 256;
    int grid_size = (size + block_size - 1) / block_size;
    
    relu_backward_kernel<<<grid_size, block_size, 0, stream>>>(input, output_grad, input_grad, size);
}

void cuda_leaky_relu_forward(
    const float* input, float* output,
    float negative_slope, int size, cudaStream_t stream
) {
    int block_size = 256;
    int grid_size = (size + block_size - 1) / block_size;
    
    leaky_relu_forward_kernel<<<grid_size, block_size, 0, stream>>>(
        input, output, negative_slope, size);
}

void cuda_leaky_relu_backward(
    const float* input, const float* output_grad, float* input_grad,
    float negative_slope, int size, cudaStream_t stream
) {
    int block_size = 256;
    int grid_size = (size + block_size - 1) / block_size;
    
    leaky_relu_backward_kernel<<<grid_size, block_size, 0, stream>>>(
        input, output_grad, input_grad, negative_slope, size);
}

void cuda_sigmoid_forward(
    const float* input, float* output,
    int size, cudaStream_t stream
) {
    int block_size = 256;
    int grid_size = (size + block_size - 1) / block_size;
    
    sigmoid_forward_kernel<<<grid_size, block_size, 0, stream>>>(input, output, size);
}

void cuda_sigmoid_backward(
    const float* output, const float* output_grad, float* input_grad,
    int size, cudaStream_t stream
) {
    int block_size = 256;
    int grid_size = (size + block_size - 1) / block_size;
    
    sigmoid_backward_kernel<<<grid_size, block_size, 0, stream>>>(
        output, output_grad, input_grad, size);
}

void cuda_tanh_forward(
    const float* input, float* output,
    int size, cudaStream_t stream
) {
    int block_size = 256;
    int grid_size = (size + block_size - 1) / block_size;
    
    tanh_forward_kernel<<<grid_size, block_size, 0, stream>>>(input, output, size);
}

void cuda_tanh_backward(
    const float* output, const float* output_grad, float* input_grad,
    int size, cudaStream_t stream
) {
    int block_size = 256;
    int grid_size = (size + block_size - 1) / block_size;
    
    tanh_backward_kernel<<<grid_size, block_size, 0, stream>>>(
        output, output_grad, input_grad, size);
}

void cuda_softmax_forward(
    const float* input, float* output,
    int batch_size, int num_classes, cudaStream_t stream
) {
    int block_size = 256;
    int grid_size = batch_size;
    
    softmax_forward_kernel<<<grid_size, block_size, 0, stream>>>(
        input, output, batch_size, num_classes);
}

void cuda_softmax_backward(
    const float* output, const float* output_grad, float* input_grad,
    int batch_size, int num_classes, cudaStream_t stream
) {
    int block_size = 256;
    int grid_size = batch_size;
    
    softmax_backward_kernel<<<grid_size, block_size, 0, stream>>>(
        output, output_grad, input_grad, batch_size, num_classes);
}

void cuda_elu_forward(
    const float* input, float* output,
    float alpha, int size, cudaStream_t stream
) {
    int block_size = 256;
    int grid_size = (size + block_size - 1) / block_size;
    
    elu_forward_kernel<<<grid_size, block_size, 0, stream>>>(
        input, output, alpha, size);
}

void cuda_elu_backward(
    const float* input, const float* output_grad, float* input_grad,
    float alpha, int size, cudaStream_t stream
) {
    int block_size = 256;
    int grid_size = (size + block_size - 1) / block_size;
    
    elu_backward_kernel<<<grid_size, block_size, 0, stream>>>(
        input, output_grad, input_grad, alpha, size);
}

void cuda_gelu_forward(
    const float* input, float* output,
    int size, cudaStream_t stream
) {
    int block_size = 256;
    int grid_size = (size + block_size - 1) / block_size;
    
    gelu_forward_kernel<<<grid_size, block_size, 0, stream>>>(input, output, size);
}

void cuda_gelu_backward(
    const float* input, const float* output_grad, float* input_grad,
    int size, cudaStream_t stream
) {
    int block_size = 256;
    int grid_size = (size + block_size - 1) / block_size;
    
    gelu_backward_kernel<<<grid_size, block_size, 0, stream>>>(
        input, output_grad, input_grad, size);
}

void cuda_swish_forward(
    const float* input, float* output,
    int size, cudaStream_t stream
) {
    int block_size = 256;
    int grid_size = (size + block_size - 1) / block_size;
    
    swish_forward_kernel<<<grid_size, block_size, 0, stream>>>(input, output, size);
}

void cuda_swish_backward(
    const float* input, const float* output, const float* output_grad, float* input_grad,
    int size, cudaStream_t stream
) {
    int block_size = 256;
    int grid_size = (size + block_size - 1) / block_size;
    
    swish_backward_kernel<<<grid_size, block_size, 0, stream>>>(
        input, output, output_grad, input_grad, size);
}

void cuda_dropout_forward(
    const float* input, float* output, unsigned int* mask,
    float dropout_rate, int size, cudaStream_t stream
) {
    int block_size = 256;
    int grid_size = (size + block_size - 1) / block_size;
    
    dropout_forward_kernel<<<grid_size, block_size, 0, stream>>>(
        input, output, mask, dropout_rate, size);
}

void cuda_dropout_backward(
    const float* output_grad, float* input_grad, const unsigned int* mask,
    float dropout_rate, int size, cudaStream_t stream
) {
    int block_size = 256;
    int grid_size = (size + block_size - 1) / block_size;
    
    dropout_backward_kernel<<<grid_size, block_size, 0, stream>>>(
        output_grad, input_grad, mask, dropout_rate, size);
}

void cuda_batch_norm_forward(
    const float* input, float* output,
    const float* gamma, const float* beta,
    float* running_mean, float* running_var,
    float* batch_mean, float* batch_var,
    float momentum, float epsilon,
    int batch_size, int channels, int height, int width,
    cudaStream_t stream
) {
    int block_size = 256;
    int grid_size = channels;
    
    batch_norm_forward_kernel<<<grid_size, block_size, 0, stream>>>(
        input, output, gamma, beta, running_mean, running_var,
        batch_mean, batch_var, momentum, epsilon,
        batch_size, channels, height, width);
}

void cuda_batch_norm_backward(
    const float* input, const float* output_grad, float* input_grad,
    const float* gamma, float* gamma_grad, float* beta_grad,
    const float* batch_mean, const float* batch_var,
    float epsilon,
    int batch_size, int channels, int height, int width,
    cudaStream_t stream
) {
    int block_size = 256;
    int grid_size = channels;
    
    batch_norm_backward_kernel<<<grid_size, block_size, 0, stream>>>(
        input, output_grad, input_grad, gamma, gamma_grad, beta_grad,
        batch_mean, batch_var, epsilon,
        batch_size, channels, height, width);
}

} // extern "C"
