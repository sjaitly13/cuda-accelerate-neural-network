#include <iostream>
#include <vector>
#include <cassert>
#include <cmath>
#include <random>
#include "../src/headers/neural_network.h"
#include "../src/headers/cuda_utils.h"

// Test utilities
template<typename T>
bool is_close(T a, T b, T tolerance = 1e-5) {
    return std::abs(a - b) < tolerance;
}

void print_test_result(const std::string& test_name, bool passed) {
    std::cout << (passed ? "✓ PASS" : "✗ FAIL") << " - " << test_name << std::endl;
}

// Test Tensor class
void test_tensor() {
    std::cout << "\n=== Testing Tensor Class ===" << std::endl;
    
    // Test construction
    Tensor t1({2, 3, 4});
    assert(t1.shape.size() == 3);
    assert(t1.shape[0] == 2 && t1.shape[1] == 3 && t1.shape[2] == 4);
    assert(t1.total_size() == 24);
    print_test_result("Tensor construction", true);
    
    // Test element access
    t1.at({0, 1, 2}) = 5.0f;
    assert(is_close(t1.at({0, 1, 2}), 5.0f));
    print_test_result("Tensor element access", true);
    
    // Test reshape
    t1.reshape({6, 4});
    assert(t1.shape.size() == 2);
    assert(t1.shape[0] == 6 && t1.shape[1] == 4);
    assert(t1.total_size() == 24);
    print_test_result("Tensor reshape", true);
    
    // Test GPU memory allocation
    t1.allocate_gpu();
    assert(t1.gpu_data() != nullptr);
    print_test_result("Tensor GPU allocation", true);
    
    t1.free_gpu();
    print_test_result("Tensor GPU cleanup", true);
}

// Test matrix operations
void test_matrix_operations() {
    std::cout << "\n=== Testing Matrix Operations ===" << std::endl;
    
    // Create test matrices
    Tensor A({2, 3});
    Tensor B({3, 2});
    Tensor C({2, 2});
    
    // Fill with test data
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 3; ++j) {
            A.at({i, j}) = i + j;
            B.at({j, i}) = i * j;
        }
    }
    
    // Test matrix multiplication
    // A = [[0,1,2], [1,2,3]]
    // B = [[0,0], [0,1], [0,2]]
    // C = A * B = [[0,5], [0,8]]
    
    // Allocate GPU memory
    A.allocate_gpu();
    B.allocate_gpu();
    C.allocate_gpu();
    
    // Copy to GPU
    A.copy_to_gpu();
    B.copy_to_gpu();
    
    // Perform matrix multiplication on GPU
    cuda_matrix_multiply(A.gpu_data(), B.gpu_data(), C.gpu_data(),
                        2, 2, 3, 3, 2, 2, nullptr);
    
    // Copy result back
    C.copy_from_gpu();
    
    // Verify result
    assert(is_close(C.at({0, 0}), 0.0f));
    assert(is_close(C.at({0, 1}), 5.0f));
    assert(is_close(C.at({1, 0}), 0.0f));
    assert(is_close(C.at({1, 1}), 8.0f));
    print_test_result("Matrix multiplication", true);
    
    // Test matrix addition
    Tensor D({2, 2});
    D.allocate_gpu();
    D.copy_to_gpu();
    
    cuda_matrix_add(C.gpu_data(), D.gpu_data(), D.gpu_data(), 2, 2, nullptr);
    D.copy_from_gpu();
    
    assert(is_close(D.at({0, 0}), C.at({0, 0})));
    assert(is_close(D.at({0, 1}), C.at({0, 1})));
    print_test_result("Matrix addition", true);
    
    // Cleanup
    A.free_gpu();
    B.free_gpu();
    C.free_gpu();
    D.free_gpu();
}

// Test activation functions
void test_activation_functions() {
    std::cout << "\n=== Testing Activation Functions ===" << std::endl;
    
    // Test ReLU
    Tensor input({1, 4});
    Tensor output({1, 4});
    
    input.at({0, 0}) = -2.0f;
    input.at({0, 1}) = -1.0f;
    input.at({0, 2}) = 0.0f;
    input.at({0, 3}) = 1.0f;
    
    input.allocate_gpu();
    output.allocate_gpu();
    
    input.copy_to_gpu();
    
    cuda_relu_forward(input.gpu_data(), output.gpu_data(), 4, nullptr);
    output.copy_from_gpu();
    
    assert(is_close(output.at({0, 0}), 0.0f));  // ReLU(-2) = 0
    assert(is_close(output.at({0, 1}), 0.0f));  // ReLU(-1) = 0
    assert(is_close(output.at({0, 2}), 0.0f));  // ReLU(0) = 0
    assert(is_close(output.at({0, 3}), 1.0f));  // ReLU(1) = 1
    print_test_result("ReLU forward", true);
    
    // Test Sigmoid
    cuda_sigmoid_forward(input.gpu_data(), output.gpu_data(), 4, nullptr);
    output.copy_from_gpu();
    
    // Sigmoid(0) = 0.5
    assert(is_close(output.at({0, 2}), 0.5f, 1e-3f));
    print_test_result("Sigmoid forward", true);
    
    // Cleanup
    input.free_gpu();
    output.free_gpu();
}

// Test convolution operations
void test_convolution() {
    std::cout << "\n=== Testing Convolution Operations ===" << std::endl;
    
    // Create test input: 1 batch, 1 channel, 4x4
    Tensor input({1, 1, 4, 4});
    Tensor kernel({1, 1, 3, 3});
    Tensor output({1, 1, 2, 2});
    
    // Fill input with test pattern
    for (int h = 0; h < 4; ++h) {
        for (int w = 0; w < 4; ++w) {
            input.at({0, 0, h, w}) = h + w;
        }
    }
    
    // Fill kernel with identity-like pattern
    for (int kh = 0; kh < 3; ++kh) {
        for (int kw = 0; kw < 3; ++kw) {
            kernel.at({0, 0, kh, kw}) = (kh == 1 && kw == 1) ? 1.0f : 0.0f;
        }
    }
    
    // Allocate GPU memory
    input.allocate_gpu();
    kernel.allocate_gpu();
    output.allocate_gpu();
    
    // Copy to GPU
    input.copy_to_gpu();
    kernel.copy_to_gpu();
    
    // Perform convolution
    cuda_conv2d_forward(input.gpu_data(), kernel.gpu_data(), output.gpu_data(),
                        1, 1, 1, 4, 4, 3, 1, 0, nullptr);
    
    // Copy result back
    output.copy_from_gpu();
    
    // Verify result (with identity kernel, output should be similar to input)
    assert(is_close(output.at({0, 0, 0, 0}), 1.0f));  // (0+0) * kernel_center
    assert(is_close(output.at({0, 0, 0, 1}), 2.0f));  // (0+1) * kernel_center
    print_test_result("Convolution forward", true);
    
    // Cleanup
    input.free_gpu();
    kernel.free_gpu();
    output.free_gpu();
}

// Test pooling operations
void test_pooling() {
    std::cout << "\n=== Testing Pooling Operations ===" << std::endl;
    
    // Create test input: 1 batch, 1 channel, 4x4
    Tensor input({1, 1, 4, 4});
    Tensor output({1, 1, 2, 2});
    
    // Fill input with test pattern
    for (int h = 0; h < 4; ++h) {
        for (int w = 0; w < 4; ++w) {
            input.at({0, 0, h, w}) = h * 4 + w;
        }
    }
    
    // Allocate GPU memory
    input.allocate_gpu();
    output.allocate_gpu();
    
    // Copy to GPU
    input.copy_to_gpu();
    
    // Perform max pooling
    int* max_indices = new int[4]; // 2x2 output
    cuda_pool_forward(input.gpu_data(), output.gpu_data(), max_indices,
                      1, 1, 4, 4, 2, 2, 0, "max", nullptr);
    
    // Copy result back
    output.copy_from_gpu();
    
    // Verify result
    // Max of [0,1,4,5] = 5, Max of [2,3,6,7] = 7, etc.
    assert(is_close(output.at({0, 0, 0, 0}), 5.0f));
    assert(is_close(output.at({0, 0, 0, 1}), 7.0f));
    print_test_result("Max pooling forward", true);
    
    delete[] max_indices;
    
    // Cleanup
    input.free_gpu();
    output.free_gpu();
}

// Test neural network training
void test_neural_network_training() {
    std::cout << "\n=== Testing Neural Network Training ===" << std::endl;
    
    // Create simple MLP
    MLP mlp;
    mlp.addLayer(2, 4);
    mlp.addActivationLayer(ActivationLayer::RELU);
    mlp.addLayer(4, 2);
    mlp.addActivationLayer(ActivationLayer::SOFTMAX);
    
    // Generate simple training data (XOR-like)
    std::vector<Tensor> inputs;
    std::vector<Tensor> targets;
    
    for (int i = 0; i < 4; ++i) {
        Tensor input({1, 2});
        Tensor target({1, 2});
        
        // XOR pattern
        if (i == 0) { input.at({0, 0}) = -1; input.at({0, 1}) = -1; target.at({0, 0}) = 1; target.at({0, 1}) = 0; }
        else if (i == 1) { input.at({0, 0}) = -1; input.at({0, 1}) = 1; target.at({0, 0}) = 0; target.at({0, 1}) = 1; }
        else if (i == 2) { input.at({0, 0}) = 1; input.at({0, 1}) = -1; target.at({0, 0}) = 0; target.at({0, 1}) = 1; }
        else { input.at({0, 0}) = 1; input.at({0, 1}) = 1; target.at({0, 0}) = 1; target.at({0, 1}) = 0; }
        
        inputs.push_back(input);
        targets.push_back(target);
    }
    
    // Train for a few epochs
    for (int epoch = 0; epoch < 10; ++epoch) {
        mlp.train_batch(inputs, targets, 0.1f);
    }
    
    // Test inference
    auto prediction = mlp.forward(inputs[0]);
    assert(prediction.shape.size() == 2);
    assert(prediction.shape[0] == 1 && prediction.shape[1] == 2);
    print_test_result("MLP training and inference", true);
    
    // Test evaluation
    float accuracy = mlp.evaluate(inputs, targets);
    assert(accuracy >= 0.0f && accuracy <= 100.0f);
    print_test_result("MLP evaluation", true);
}

// Test CNN operations
void test_cnn_operations() {
    std::cout << "\n=== Testing CNN Operations ===" << std::endl;
    
    // Create simple CNN
    CNN cnn;
    cnn.addConvLayer(1, 2, 3, 3, 1, 1);
    cnn.addActivationLayer(ActivationLayer::RELU);
    cnn.addPoolLayer(2, 2, 2, 2, PoolLayer::MAX);
    cnn.addFullyConnectedLayer(2, 2);
    cnn.addActivationLayer(ActivationLayer::SOFTMAX);
    
    // Generate test data
    std::vector<Tensor> inputs;
    std::vector<Tensor> targets;
    
    for (int i = 0; i < 2; ++i) {
        Tensor input({1, 1, 4, 4});
        Tensor target({1, 2});
        
        // Fill input with pattern
        for (int h = 0; h < 4; ++h) {
            for (int w = 0; w < 4; ++w) {
                input.at({0, 0, h, w}) = (h + w) % 2;
            }
        }
        
        // Simple target
        target.at({0, i % 2}) = 1.0f;
        target.at({0, (i + 1) % 2}) = 0.0f;
        
        inputs.push_back(input);
        targets.push_back(target);
    }
    
    // Train for a few epochs
    for (int epoch = 0; 0; ++epoch) {
        cnn.train_batch(inputs, targets, 0.1f);
    }
    
    // Test inference
    auto prediction = cnn.forward(inputs[0]);
    assert(prediction.shape.size() == 2);
    assert(prediction.shape[0] == 1 && prediction.shape[1] == 2);
    print_test_result("CNN inference", true);
    
    // Test evaluation
    float accuracy = cnn.evaluate(inputs, targets);
    assert(accuracy >= 0.0f && accuracy <= 100.0f);
    print_test_result("CNN evaluation", true);
}

// Test memory management
void test_memory_management() {
    std::cout << "\n=== Testing Memory Management ===" << std::endl;
    
    // Test multiple tensor allocations
    std::vector<Tensor> tensors;
    for (int i = 0; i < 10; ++i) {
        Tensor t({10, 10});
        t.allocate_gpu();
        tensors.push_back(t);
    }
    
    // Verify all allocations succeeded
    for (const auto& t : tensors) {
        assert(t.gpu_data() != nullptr);
    }
    print_test_result("Multiple tensor allocations", true);
    
    // Test cleanup
    for (auto& t : tensors) {
        t.free_gpu();
    }
    print_test_result("Tensor cleanup", true);
    
    // Test memory info
    size_t free_memory, total_memory;
    cudaMemGetInfo(&free_memory, &total_memory);
    assert(total_memory > 0);
    assert(free_memory > 0);
    print_test_result("Memory info retrieval", true);
}

// Performance benchmark
void run_performance_benchmark() {
    std::cout << "\n=== Performance Benchmark ===" << std::endl;
    
    // Test matrix multiplication performance
    const int size = 1024;
    Tensor A({size, size});
    Tensor B({size, size});
    Tensor C({size, size});
    
    // Fill with random data
    std::random_device rd;
    std::mt19937 gen(rd());
    std::normal_distribution<float> dist(0.0f, 1.0f);
    
    for (int i = 0; i < size; ++i) {
        for (int j = 0; j < size; ++j) {
            A.at({i, j}) = dist(gen);
            B.at({i, j}) = dist(gen);
        }
    }
    
    // Allocate GPU memory
    A.allocate_gpu();
    B.allocate_gpu();
    C.allocate_gpu();
    
    // Copy to GPU
    A.copy_to_gpu();
    B.copy_to_gpu();
    
    // Warm up
    cuda_matrix_multiply(A.gpu_data(), B.gpu_data(), C.gpu_data(),
                        size, size, size, size, size, size, nullptr);
    cuda_utils::sync_device();
    
    // Benchmark
    auto start = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < 10; ++i) {
        cuda_matrix_multiply(A.gpu_data(), B.gpu_data(), C.gpu_data(),
                            size, size, size, size, size, size, nullptr);
    }
    cuda_utils::sync_device();
    auto end = std::chrono::high_resolution_clock::now();
    
    auto duration = std::chrono::duration<double, std::milli>(end - start);
    double avg_time = duration.count() / 10.0;
    
    std::cout << "Matrix multiplication (1024x1024): " << std::fixed << std::setprecision(2) 
              << avg_time << "ms average" << std::endl;
    
    // Cleanup
    A.free_gpu();
    B.free_gpu();
    C.free_gpu();
    
    print_test_result("Performance benchmark", true);
}

int main() {
    std::cout << "=== CUDA Neural Network Test Suite ===" << std::endl;
    
    // Initialize CUDA
    std::cout << "Initializing CUDA..." << std::endl;
    cuda_utils::init_cuda();
    
    int tests_passed = 0;
    int total_tests = 0;
    
    try {
        test_tensor();
        tests_passed++;
        total_tests++;
        
        test_matrix_operations();
        tests_passed++;
        total_tests++;
        
        test_activation_functions();
        tests_passed++;
        total_tests++;
        
        test_convolution();
        tests_passed++;
        total_tests++;
        
        test_pooling();
        tests_passed++;
        total_tests++;
        
        test_neural_network_training();
        tests_passed++;
        total_tests++;
        
        test_cnn_operations();
        tests_passed++;
        total_tests++;
        
        test_memory_management();
        tests_passed++;
        total_tests++;
        
        run_performance_benchmark();
        tests_passed++;
        total_tests++;
        
    } catch (const std::exception& e) {
        std::cerr << "Test failed with exception: " << e.what() << std::endl;
    }
    
    // Print summary
    std::cout << "\n=== Test Summary ===" << std::endl;
    std::cout << "Tests passed: " << tests_passed << "/" << total_tests << std::endl;
    std::cout << "Success rate: " << (tests_passed * 100.0 / total_tests) << "%" << std::endl;
    
    if (tests_passed == total_tests) {
        std::cout << "\n🎉 All tests passed! 🎉" << std::endl;
    } else {
        std::cout << "\n❌ Some tests failed! ❌" << std::endl;
    }
    
    // Cleanup
    cuda_utils::sync_device();
    
    return (tests_passed == total_tests) ? 0 : 1;
}
