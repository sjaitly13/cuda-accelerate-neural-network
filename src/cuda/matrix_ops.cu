#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <iostream>
#include <cstring>

// Matrix multiplication kernel using shared memory
__global__ void matrix_multiply_kernel(
    const float* A, const float* B, float* C,
    int M, int N, int K,
    int lda, int ldb, int ldc
) {
    __shared__ float sA[TILE_SIZE][TILE_SIZE];
    __shared__ float sB[TILE_SIZE][TILE_SIZE];
    
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int bx = blockIdx.x;
    int by = blockIdx.y;
    
    int row = by * TILE_SIZE + ty;
    int col = bx * TILE_SIZE + tx;
    
    float sum = 0.0f;
    
    for (int tile = 0; tile < (K + TILE_SIZE - 1) / TILE_SIZE; ++tile) {
        // Load tiles into shared memory
        if (row < M && tile * TILE_SIZE + tx < K) {
            sA[ty][tx] = A[row * lda + tile * TILE_SIZE + tx];
        } else {
            sA[ty][tx] = 0.0f;
        }
        
        if (tile * TILE_SIZE + ty < K && col < N) {
            sB[ty][tx] = B[(tile * TILE_SIZE + ty) * ldb + col];
        } else {
            sB[ty][tx] = 0.0f;
        }
        
        __syncthreads();
        
        // Compute partial sum
        for (int k = 0; k < TILE_SIZE; ++k) {
            sum += sA[ty][k] * sB[k][tx];
        }
        
        __syncthreads();
    }
    
    // Write result
    if (row < M && col < N) {
        C[row * ldc + col] = sum;
    }
}

// Matrix addition kernel
__global__ void matrix_add_kernel(
    const float* A, const float* B, float* C,
    int rows, int cols
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = rows * cols;
    
    if (idx < total_elements) {
        C[idx] = A[idx] + B[idx];
    }
}

// Matrix subtraction kernel
__global__ void matrix_subtract_kernel(
    const float* A, const float* B, float* C,
    int rows, int cols
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = rows * cols;
    
    if (idx < total_elements) {
        C[idx] = A[idx] - B[idx];
    }
}

// Element-wise multiplication kernel
__global__ void matrix_elementwise_multiply_kernel(
    const float* A, const float* B, float* C,
    int rows, int cols
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = rows * cols;
    
    if (idx < total_elements) {
        C[idx] = A[idx] * B[idx];
    }
}

// Matrix transpose kernel
__global__ void matrix_transpose_kernel(
    const float* input, float* output,
    int rows, int cols
) {
    __shared__ float tile[TILE_SIZE][TILE_SIZE + 1]; // +1 to avoid bank conflicts
    
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int bx = blockIdx.x;
    int by = blockIdx.y;
    
    int in_row = by * TILE_SIZE + ty;
    int in_col = bx * TILE_SIZE + tx;
    int out_row = bx * TILE_SIZE + ty;
    int out_col = by * TILE_SIZE + tx;
    
    // Load tile
    if (in_row < rows && in_col < cols) {
        tile[ty][tx] = input[in_row * cols + in_col];
    } else {
        tile[ty][tx] = 0.0f;
    }
    
    __syncthreads();
    
    // Store transposed tile
    if (out_row < cols && out_col < rows) {
        output[out_row * rows + out_col] = tile[tx][ty];
    }
}

// Matrix scale kernel (multiply by scalar)
__global__ void matrix_scale_kernel(
    const float* input, float* output,
    float scale, int rows, int cols
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = rows * cols;
    
    if (idx < total_elements) {
        output[idx] = input[idx] * scale;
    }
}

// Matrix fill kernel (set all elements to a value)
__global__ void matrix_fill_kernel(
    float* matrix, float value,
    int rows, int cols
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = rows * cols;
    
    if (idx < total_elements) {
        matrix[idx] = value;
    }
}

// Matrix copy kernel
__global__ void matrix_copy_kernel(
    const float* src, float* dst,
    int rows, int cols
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = rows * cols;
    
    if (idx < total_elements) {
        dst[idx] = src[idx];
    }
}

// Matrix sum reduction kernel
__global__ void matrix_sum_kernel(
    const float* matrix, float* result,
    int rows, int cols
) {
    __shared__ float shared_sum[TILE_SIZE];
    
    int tx = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tx;
    int total_elements = rows * cols;
    
    float local_sum = 0.0f;
    
    // Sum elements assigned to this thread
    for (int i = idx; i < total_elements; i += gridDim.x * blockDim.x) {
        local_sum += matrix[i];
    }
    
    shared_sum[tx] = local_sum;
    __syncthreads();
    
    // Reduction in shared memory
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tx < stride) {
            shared_sum[tx] += shared_sum[tx + stride];
        }
        __syncthreads();
    }
    
    // Write result
    if (tx == 0) {
        atomicAdd(result, shared_sum[0]);
    }
}

// Matrix max reduction kernel
__global__ void matrix_max_kernel(
    const float* matrix, float* result,
    int rows, int cols
) {
    __shared__ float shared_max[TILE_SIZE];
    
    int tx = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tx;
    int total_elements = rows * cols;
    
    float local_max = -INFINITY;
    
    // Find max in elements assigned to this thread
    for (int i = idx; i < total_elements; i += gridDim.x * blockDim.x) {
        local_max = max(local_max, matrix[i]);
    }
    
    shared_max[tx] = local_max;
    __syncthreads();
    
    // Reduction in shared memory
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tx < stride) {
            shared_max[tx] = max(shared_max[tx], shared_max[tx + stride]);
        }
        __syncthreads();
    }
    
    // Write result
    if (tx == 0) {
        atomicMax((int*)result, __float_as_int(shared_max[0]));
    }
}

// Matrix min reduction kernel
__global__ void matrix_min_kernel(
    const float* matrix, float* result,
    int rows, int cols
) {
    __shared__ float shared_min[TILE_SIZE];
    
    int tx = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tx;
    int total_elements = rows * cols;
    
    float local_min = INFINITY;
    
    // Find min in elements assigned to this thread
    for (int i = idx; i < total_elements; i += gridDim.x * blockDim.x) {
        local_min = min(local_min, matrix[i]);
    }
    
    shared_min[tx] = local_min;
    __syncthreads();
    
    // Reduction in shared memory
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tx < stride) {
            shared_min[tx] = min(shared_min[tx], shared_min[tx + stride]);
        }
        __syncthreads();
    }
    
    // Write result
    if (tx == 0) {
        atomicMin((int*)result, __float_as_int(shared_min[0]));
    }
}

// Matrix mean reduction kernel
__global__ void matrix_mean_kernel(
    const float* matrix, float* result,
    int rows, int cols
) {
    __shared__ float shared_sum[TILE_SIZE];
    
    int tx = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tx;
    int total_elements = rows * cols;
    
    float local_sum = 0.0f;
    
    // Sum elements assigned to this thread
    for (int i = idx; i < total_elements; i += gridDim.x * blockDim.x) {
        local_sum += matrix[i];
    }
    
    shared_sum[tx] = local_sum;
    __syncthreads();
    
    // Reduction in shared memory
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tx < stride) {
            shared_sum[tx] += shared_sum[tx + stride];
        }
        __syncthreads();
    }
    
    // Write result
    if (tx == 0) {
        atomicAdd(result, shared_sum[0]);
    }
}

// Matrix variance reduction kernel
__global__ void matrix_variance_kernel(
    const float* matrix, float mean, float* result,
    int rows, int cols
) {
    __shared__ float shared_sum[TILE_SIZE];
    
    int tx = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tx;
    int total_elements = rows * cols;
    
    float local_sum = 0.0f;
    
    // Sum squared differences
    for (int i = idx; i < total_elements; i += gridDim.x * blockDim.x) {
        float diff = matrix[i] - mean;
        local_sum += diff * diff;
    }
    
    shared_sum[tx] = local_sum;
    __syncthreads();
    
    // Reduction in shared memory
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tx < stride) {
            shared_sum[tx] += shared_sum[tx + stride];
        }
        __syncthreads();
    }
    
    // Write result
    if (tx == 0) {
        atomicAdd(result, shared_sum[0]);
    }
}

// Constants
#define TILE_SIZE 16

// Wrapper functions for CPU calls
extern "C" {

void cuda_matrix_multiply(
    const float* A, const float* B, float* C,
    int M, int N, int K,
    int lda, int ldb, int ldc,
    cudaStream_t stream
) {
    dim3 block_size(TILE_SIZE, TILE_SIZE);
    dim3 grid_size((N + TILE_SIZE - 1) / TILE_SIZE, (M + TILE_SIZE - 1) / TILE_SIZE);
    
    matrix_multiply_kernel<<<grid_size, block_size, 0, stream>>>(
        A, B, C, M, N, K, lda, ldb, ldc
    );
}

void cuda_matrix_add(
    const float* A, const float* B, float* C,
    int rows, int cols,
    cudaStream_t stream
) {
    int block_size = 256;
    int grid_size = (rows * cols + block_size - 1) / block_size;
    
    matrix_add_kernel<<<grid_size, block_size, 0, stream>>>(A, B, C, rows, cols);
}

void cuda_matrix_subtract(
    const float* A, const float* B, float* C,
    int rows, int cols,
    cudaStream_t stream
) {
    int block_size = 256;
    int grid_size = (rows * cols + block_size - 1) / block_size;
    
    matrix_subtract_kernel<<<grid_size, block_size, 0, stream>>>(A, B, C, rows, cols);
}

void cuda_matrix_elementwise_multiply(
    const float* A, const float* B, float* C,
    int rows, int cols,
    cudaStream_t stream
) {
    int block_size = 256;
    int grid_size = (rows * cols + block_size - 1) / block_size;
    
    matrix_elementwise_multiply_kernel<<<grid_size, block_size, 0, stream>>>(A, B, C, rows, cols);
}

void cuda_matrix_transpose(
    const float* input, float* output,
    int rows, int cols,
    cudaStream_t stream
) {
    dim3 block_size(TILE_SIZE, TILE_SIZE);
    dim3 grid_size((cols + TILE_SIZE - 1) / TILE_SIZE, (rows + TILE_SIZE - 1) / TILE_SIZE);
    
    matrix_transpose_kernel<<<grid_size, block_size, 0, stream>>>(input, output, rows, cols);
}

void cuda_matrix_scale(
    const float* input, float* output,
    float scale, int rows, int cols,
    cudaStream_t stream
) {
    int block_size = 256;
    int grid_size = (rows * cols + block_size - 1) / block_size;
    
    matrix_scale_kernel<<<grid_size, block_size, 0, stream>>>(input, output, scale, rows, cols);
}

void cuda_matrix_fill(
    float* matrix, float value,
    int rows, int cols,
    cudaStream_t stream
) {
    int block_size = 256;
    int grid_size = (rows * cols + block_size - 1) / block_size;
    
    matrix_fill_kernel<<<grid_size, block_size, 0, stream>>>(matrix, value, rows, cols);
}

void cuda_matrix_copy(
    const float* src, float* dst,
    int rows, int cols,
    cudaStream_t stream
) {
    int block_size = 256;
    int grid_size = (rows * cols + block_size - 1) / block_size;
    
    matrix_copy_kernel<<<grid_size, block_size, 0, stream>>>(src, dst, rows, cols);
}

float cuda_matrix_sum(
    const float* matrix,
    int rows, int cols,
    cudaStream_t stream
) {
    float* d_result;
    cudaMalloc(&d_result, sizeof(float));
    cudaMemset(d_result, 0, sizeof(float));
    
    int block_size = 256;
    int grid_size = min(1024, (rows * cols + block_size - 1) / block_size);
    
    matrix_sum_kernel<<<grid_size, block_size, 0, stream>>>(matrix, d_result, rows, cols);
    
    float result;
    cudaMemcpy(&result, d_result, sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(d_result);
    
    return result;
}

float cuda_matrix_max(
    const float* matrix,
    int rows, int cols,
    cudaStream_t stream
) {
    float* d_result;
    cudaMalloc(&d_result, sizeof(float));
    cudaMemset(d_result, 0xFF800000, sizeof(float)); // -INF
    
    int block_size = 256;
    int grid_size = min(1024, (rows * cols + block_size - 1) / block_size);
    
    matrix_max_kernel<<<grid_size, block_size, 0, stream>>>(matrix, d_result, rows, cols);
    
    float result;
    cudaMemcpy(&result, d_result, sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(d_result);
    
    return result;
}

float cuda_matrix_min(
    const float* matrix,
    int rows, int cols,
    cudaStream_t stream
) {
    float* d_result;
    cudaMalloc(&d_result, sizeof(float));
    cudaMemset(d_result, 0x7F800000, sizeof(float)); // +INF
    
    int block_size = 256;
    int grid_size = min(1024, (rows * cols + block_size - 1) / block_size);
    
    matrix_min_kernel<<<grid_size, block_size, 0, stream>>>(matrix, d_result, rows, cols);
    
    float result;
    cudaMemcpy(&result, d_result, sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(d_result);
    
    return result;
}

float cuda_matrix_mean(
    const float* matrix,
    int rows, int cols,
    cudaStream_t stream
) {
    float sum = cuda_matrix_sum(matrix, rows, cols, stream);
    return sum / (rows * cols);
}

float cuda_matrix_variance(
    const float* matrix,
    int rows, int cols,
    cudaStream_t stream
) {
    float mean = cuda_matrix_mean(matrix, rows, cols, stream);
    
    float* d_result;
    cudaMalloc(&d_result, sizeof(float));
    cudaMemset(d_result, 0, sizeof(float));
    
    int block_size = 256;
    int grid_size = min(1024, (rows * cols + block_size - 1) / block_size);
    
    matrix_variance_kernel<<<grid_size, block_size, 0, stream>>>(matrix, mean, d_result, rows, cols);
    
    float result;
    cudaMemcpy(&result, d_result, sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(d_result);
    
    return result / (rows * cols);
}

} // extern "C"
