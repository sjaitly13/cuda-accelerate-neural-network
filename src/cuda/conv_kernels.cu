#include <cuda_runtime.h>
#include <iostream>

// Constants
#define TILE_SIZE 16
#define MAX_KERNEL_SIZE 7

// Forward convolution kernel
__global__ void conv2d_forward_kernel(
    const float* input, const float* kernel, float* output,
    int batch_size, int in_channels, int out_channels,
    int input_height, int input_width,
    int kernel_size, int stride, int padding,
    int output_height, int output_width
) {
    __shared__ float shared_input[TILE_SIZE + MAX_KERNEL_SIZE - 1][TILE_SIZE + MAX_KERNEL_SIZE - 1];
    __shared__ float shared_kernel[MAX_KERNEL_SIZE][MAX_KERNEL_SIZE];
    
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int bx = blockIdx.x;
    int by = blockIdx.y;
    int bz = blockIdx.z;
    
    int out_h = by * TILE_SIZE + ty;
    int out_w = bx * TILE_SIZE + tx;
    int out_c = bz;
    
    if (out_h >= output_height || out_w >= output_width || out_c >= out_channels) {
        return;
    }
    
    float sum = 0.0f;
    
    // Load kernel into shared memory
    if (tx < kernel_size && ty < kernel_size) {
        shared_kernel[ty][tx] = kernel[out_c * in_channels * kernel_size * kernel_size + 
                                      tx * kernel_size + ty];
    }
    
    // Process each input channel
    for (int in_c = 0; in_c < in_channels; ++in_c) {
        // Load input tile into shared memory
        for (int i = 0; i < TILE_SIZE + kernel_size - 1; i += TILE_SIZE) {
            for (int j = 0; j < TILE_SIZE + kernel_size - 1; j += TILE_SIZE) {
                int load_h = out_h * stride + i - padding;
                int load_w = out_w * stride + j - padding;
                
                if (load_h >= 0 && load_h < input_height && load_w >= 0 && load_w < input_width) {
                    shared_input[ty + i][tx + j] = input[batch_size * in_channels * input_height * input_width + 
                                                        in_c * input_height * input_width + 
                                                        load_h * input_width + load_w];
                } else {
                    shared_input[ty + i][tx + j] = 0.0f;
                }
            }
        }
        
        __syncthreads();
        
        // Compute convolution
        for (int kh = 0; kh < kernel_size; ++kh) {
            for (int kw = 0; kw < kernel_size; ++kw) {
                sum += shared_input[ty + kh][tx + kw] * shared_kernel[kh][kw];
            }
        }
        
        __syncthreads();
    }
    
    // Write output
    output[batch_size * out_channels * output_height * output_width + 
           out_c * output_height * output_width + 
           out_h * output_width + out_w] = sum;
}

// Backward convolution kernel for input gradients
__global__ void conv2d_backward_input_kernel(
    const float* output_grad, const float* kernel, float* input_grad,
    int batch_size, int in_channels, int out_channels,
    int input_height, int input_width,
    int kernel_size, int stride, int padding,
    int output_height, int output_width
) {
    __shared__ float shared_output_grad[TILE_SIZE][TILE_SIZE];
    __shared__ float shared_kernel[MAX_KERNEL_SIZE][MAX_KERNEL_SIZE];
    
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int bx = blockIdx.x;
    int by = blockIdx.y;
    int bz = blockIdx.z;
    
    int in_h = by * TILE_SIZE + ty;
    int in_w = bx * TILE_SIZE + tx;
    int in_c = bz;
    
    if (in_h >= input_height || in_w >= input_width || in_c >= in_channels) {
        return;
    }
    
    float sum = 0.0f;
    
    // Load kernel into shared memory
    if (tx < kernel_size && ty < kernel_size) {
        shared_kernel[ty][tx] = kernel[tx * kernel_size + ty];
    }
    
    // Process each output channel
    for (int out_c = 0; out_c < out_channels; ++out_c) {
        // Load output gradient tile into shared memory
        for (int i = 0; i < TILE_SIZE; i += TILE_SIZE) {
            for (int j = 0; j < TILE_SIZE; j += TILE_SIZE) {
                int out_h = (in_h + padding - i) / stride;
                int out_w = (in_w + padding - j) / stride;
                
                if (out_h >= 0 && out_h < output_height && out_w >= 0 && out_w < output_width) {
                    shared_output_grad[ty + i][tx + j] = output_grad[batch_size * out_channels * output_height * output_width + 
                                                                   out_c * output_height * output_width + 
                                                                   out_h * output_width + out_w];
                } else {
                    shared_output_grad[ty + i][tx + j] = 0.0f;
                }
            }
        }
        
        __syncthreads();
        
        // Compute gradient
        for (int kh = 0; kh < kernel_size; ++kh) {
            for (int kw = 0; kw < kernel_size; ++kw) {
                int out_h = (in_h + padding - kh) / stride;
                int out_w = (in_w + padding - kw) / stride;
                
                if (out_h >= 0 && out_h < output_height && out_w >= 0 && out_w < output_width) {
                    sum += shared_output_grad[out_h][out_w] * shared_kernel[kh][kw];
                }
            }
        }
        
        __syncthreads();
    }
    
    // Write input gradient
    input_grad[batch_size * in_channels * input_height * input_width + 
               in_c * input_height * input_width + 
               in_h * input_width + in_w] = sum;
}

// Backward convolution kernel for weight gradients
__global__ void conv2d_backward_weight_kernel(
    const float* input, const float* output_grad, float* weight_grad,
    int batch_size, int in_channels, int out_channels,
    int input_height, int input_width,
    int kernel_size, int stride, int padding,
    int output_height, int output_width
) {
    __shared__ float shared_input[TILE_SIZE + MAX_KERNEL_SIZE - 1][TILE_SIZE + MAX_KERNEL_SIZE - 1];
    __shared__ float shared_output_grad[TILE_SIZE][TILE_SIZE];
    
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int bx = blockIdx.x;
    int by = blockIdx.y;
    int bz = blockIdx.z;
    
    int kh = bx;
    int kw = by;
    int out_c = bz;
    
    if (kh >= kernel_size || kw >= kernel_size || out_c >= out_channels) {
        return;
    }
    
    float sum = 0.0f;
    
    // Process each input channel
    for (int in_c = 0; in_c < in_channels; ++in_c) {
        // Process each batch
        for (int b = 0; b < batch_size; ++b) {
            // Load input tile into shared memory
            for (int i = 0; i < TILE_SIZE + kernel_size - 1; i += TILE_SIZE) {
                for (int j = 0; j < TILE_SIZE + kernel_size - 1; j += TILE_SIZE) {
                    int in_h = i - padding;
                    int in_w = j - padding;
                    
                    if (in_h >= 0 && in_h < input_height && in_w >= 0 && in_w < input_width) {
                        shared_input[ty + i][tx + j] = input[b * in_channels * input_height * input_width + 
                                                            in_c * input_height * input_width + 
                                                            in_h * input_width + in_w];
                    } else {
                        shared_input[ty + i][tx + j] = 0.0f;
                    }
                }
            }
            
            // Load output gradient tile into shared memory
            for (int i = 0; i < TILE_SIZE; i += TILE_SIZE) {
                for (int j = 0; j < TILE_SIZE; j += TILE_SIZE) {
                    int out_h = i;
                    int out_w = j;
                    
                    if (out_h < output_height && out_w < output_width) {
                        shared_output_grad[ty + i][tx + j] = output_grad[b * out_channels * output_height * output_width + 
                                                                       out_c * output_height * output_width + 
                                                                       out_h * output_width + out_w];
                    } else {
                        shared_output_grad[ty + i][tx + j] = 0.0f;
                    }
                }
            }
            
            __syncthreads();
            
            // Compute gradient
            for (int out_h = 0; out_h < output_height; ++out_h) {
                for (int out_w = 0; out_w < output_width; ++out_w) {
                    int in_h = out_h * stride + kh - padding;
                    int in_w = out_w * stride + kw - padding;
                    
                    if (in_h >= 0 && in_h < input_height && in_w >= 0 && in_w < input_width) {
                        sum += shared_input[in_h][in_w] * shared_output_grad[out_h][out_w];
                    }
                }
            }
            
            __syncthreads();
        }
    }
    
    // Write weight gradient
    weight_grad[out_c * in_channels * kernel_size * kernel_size + 
                in_c * kernel_size * kernel_size + 
                kh * kernel_size + kw] = sum;
}

// Im2col kernel for efficient convolution
__global__ void im2col_kernel(
    const float* input, float* output,
    int batch_size, int channels, int height, int width,
    int kernel_size, int stride, int padding,
    int output_height, int output_width
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * output_height * output_width * channels * kernel_size * kernel_size;
    
    if (idx >= total_elements) {
        return;
    }
    
    // Calculate indices
    int batch = idx / (output_height * output_width * channels * kernel_size * kernel_size);
    int out_h = (idx % (output_height * output_width * channels * kernel_size * kernel_size)) / 
                (output_width * channels * kernel_size * kernel_size);
    int out_w = (idx % (output_width * channels * kernel_size * kernel_size)) / 
                (channels * kernel_size * kernel_size);
    int channel = (idx % (channels * kernel_size * kernel_size)) / (kernel_size * kernel_size);
    int kh = (idx % (kernel_size * kernel_size)) / kernel_size;
    int kw = idx % kernel_size;
    
    int in_h = out_h * stride + kh - padding;
    int in_w = out_w * stride + kw - padding;
    
    if (in_h >= 0 && in_h < height && in_w >= 0 && in_w < width) {
        output[idx] = input[batch * channels * height * width + 
                           channel * height * width + 
                           in_h * width + in_w];
    } else {
        output[idx] = 0.0f;
    }
}

// Col2im kernel for efficient convolution
__global__ void col2im_kernel(
    const float* input, float* output,
    int batch_size, int channels, int height, int width,
    int kernel_size, int stride, int padding,
    int output_height, int output_width
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * height * width * channels;
    
    if (idx >= total_elements) {
        return;
    }
    
    // Calculate indices
    int batch = idx / (height * width * channels);
    int h = (idx % (height * width * channels)) / (width * channels);
    int w = (idx % (width * channels)) / channels;
    int channel = idx % channels;
    
    float sum = 0.0f;
    
    // Find all contributions to this position
    for (int kh = 0; kh < kernel_size; ++kh) {
        for (int kw = 0; kw < kernel_size; ++kw) {
            int out_h = (h + padding - kh) / stride;
            int out_w = (w + padding - kw) / stride;
            
            if (out_h >= 0 && out_h < output_height && out_w >= 0 && out_w < output_width) {
                int col_idx = batch * output_height * output_width * channels * kernel_size * kernel_size + 
                             out_h * output_width * channels * kernel_size * kernel_size + 
                             out_w * channels * kernel_size * kernel_size + 
                             channel * kernel_size * kernel_size + 
                             kh * kernel_size + kw;
                sum += input[col_idx];
            }
        }
    }
    
    output[idx] = sum;
}

// Wrapper functions for CPU calls
extern "C" {

void cuda_conv2d_forward(
    const float* input, const float* kernel, float* output,
    int batch_size, int in_channels, int out_channels,
    int input_height, int input_width,
    int kernel_size, int stride, int padding,
    cudaStream_t stream
) {
    int output_height = (input_height + 2 * padding - kernel_size) / stride + 1;
    int output_width = (input_width + 2 * padding - kernel_size) / stride + 1;
    
    dim3 block_size(TILE_SIZE, TILE_SIZE);
    dim3 grid_size((output_width + TILE_SIZE - 1) / TILE_SIZE, 
                   (output_height + TILE_SIZE - 1) / TILE_SIZE, 
                   out_channels);
    
    conv2d_forward_kernel<<<grid_size, block_size, 0, stream>>>(
        input, kernel, output,
        batch_size, in_channels, out_channels,
        input_height, input_width,
        kernel_size, stride, padding,
        output_height, output_width
    );
}

void cuda_conv2d_backward_input(
    const float* output_grad, const float* kernel, float* input_grad,
    int batch_size, int in_channels, int out_channels,
    int input_height, int input_width,
    int kernel_size, int stride, int padding,
    int output_height, int output_width,
    cudaStream_t stream
) {
    dim3 block_size(TILE_SIZE, TILE_SIZE);
    dim3 grid_size((input_width + TILE_SIZE - 1) / TILE_SIZE, 
                   (input_height + TILE_SIZE - 1) / TILE_SIZE, 
                   in_channels);
    
    conv2d_backward_input_kernel<<<grid_size, block_size, 0, stream>>>(
        output_grad, kernel, input_grad,
        batch_size, in_channels, out_channels,
        input_height, input_width,
        kernel_size, stride, padding,
        output_height, output_width
    );
}

void cuda_conv2d_backward_weight(
    const float* input, const float* output_grad, float* weight_grad,
    int batch_size, int in_channels, int out_channels,
    int input_height, int input_width,
    int kernel_size, int stride, int padding,
    int output_height, int output_width,
    cudaStream_t stream
) {
    dim3 block_size(1, 1);
    dim3 grid_size(kernel_size, kernel_size, out_channels);
    
    conv2d_backward_weight_kernel<<<grid_size, block_size, 0, stream>>>(
        input, output_grad, weight_grad,
        batch_size, in_channels, out_channels,
        input_height, input_width,
        kernel_size, stride, padding,
        output_height, output_width
    );
}

void cuda_im2col(
    const float* input, float* output,
    int batch_size, int channels, int height, int width,
    int kernel_size, int stride, int padding,
    cudaStream_t stream
) {
    int output_height = (height + 2 * padding - kernel_size) / stride + 1;
    int output_width = (width + 2 * padding - kernel_size) / stride + 1;
    int total_elements = batch_size * output_height * output_width * channels * kernel_size * kernel_size;
    
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    im2col_kernel<<<grid_size, block_size, 0, stream>>>(
        input, output,
        batch_size, channels, height, width,
        kernel_size, stride, padding,
        output_height, output_width
    );
}

void cuda_col2im(
    const float* input, float* output,
    int batch_size, int channels, int height, int width,
    int kernel_size, int stride, int padding,
    int output_height, int output_width,
    cudaStream_t stream
) {
    int total_elements = batch_size * height * width * channels;
    
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    col2im_kernel<<<grid_size, block_size, 0, stream>>>(
        input, output,
        batch_size, channels, height, width,
        kernel_size, stride, padding,
        output_height, output_width
    );
}

} // extern "C"
