# CUDA-Accelerated Neural Network

A high-performance neural network implementation built from scratch using CUDA kernels for GPU acceleration. This project demonstrates how to implement convolutional neural networks (CNNs) and multi-layer perceptrons (MLPs) with custom CUDA kernels for both forward and backward propagation.

## Features

- **Custom CUDA Kernels**: Hand-written CUDA kernels for matrix operations, convolutions, and activation functions
- **CNN Implementation**: Convolutional layers, pooling layers, and fully connected layers
- **MLP Implementation**: Multi-layer perceptron with customizable architecture
- **GPU Memory Management**: Efficient GPU memory allocation and deallocation
- **Backpropagation**: Complete backward pass implementation with gradient computation
- **Performance Optimization**: Optimized kernels for maximum GPU utilization

## Project Structure

```
├── src/
│   ├── cuda/
│   │   ├── kernels.cu          # CUDA kernel implementations
│   │   ├── matrix_ops.cu       # Matrix operation kernels
│   │   ├── conv_kernels.cu     # Convolution kernels
│   │   └── activation_kernels.cu # Activation function kernels
│   ├── cpp/
│   │   ├── neural_network.cpp  # Main neural network class
│   │   ├── layers.cpp          # Layer implementations
│   │   └── utils.cpp           # Utility functions
│   └── headers/
│       ├── neural_network.h    # Main header file
│       ├── layers.h            # Layer definitions
│       └── cuda_utils.h        # CUDA utility functions
├── examples/
│   ├── cnn_example.cpp         # CNN usage example
│   └── mlp_example.cpp         # MLP usage example
├── tests/
│   └── test_network.cpp        # Unit tests
├── build/                      # Build directory
├── Makefile                    # Build configuration
└── requirements.txt            # Python dependencies (for testing)
```

## Requirements

- NVIDIA GPU with CUDA support (Compute Capability 6.0+)
- CUDA Toolkit 11.0 or higher
- GCC/G++ compiler
- Make build system

## Installation

1. Clone the repository:
```bash
git clone https://github.com/sjaitly13/cuda-accelerate-neural-network.git
cd cuda-accelerate-neural-network
```

2. Build the project:
```bash
make
```

3. Run examples:
```bash
./build/cnn_example
./build/mlp_example
```

## Usage

### Basic CNN Example

```cpp
#include "neural_network.h"

int main() {
    // Create CNN architecture
    CNN cnn;
    cnn.addConvLayer(1, 16, 3, 3, 1, 1);  // Input: 1 channel, Output: 16, Kernel: 3x3
    cnn.addPoolLayer(2, 2, 2, 2);           // Max pooling 2x2
    cnn.addConvLayer(16, 32, 3, 3, 1, 1);  // Input: 16, Output: 32, Kernel: 3x3
    cnn.addPoolLayer(2, 2, 2, 2);           // Max pooling 2x2
    cnn.addFullyConnectedLayer(32 * 7 * 7, 128);
    cnn.addFullyConnectedLayer(128, 10);     // Output layer
    
    // Train the network
    cnn.train(training_data, labels, epochs=100, learning_rate=0.001);
    
    return 0;
}
```

### Basic MLP Example

```cpp
#include "neural_network.h"

int main() {
    // Create MLP architecture
    MLP mlp;
    mlp.addLayer(784, 256);      // Input layer: 784 neurons
    mlp.addLayer(256, 128);      // Hidden layer: 256 -> 128
    mlp.addLayer(128, 10);       // Output layer: 128 -> 10
    
    // Train the network
    mlp.train(training_data, labels, epochs=100, learning_rate=0.001);
    
    return 0;
}
```

## Performance

The CUDA implementation provides significant speedup compared to CPU-only implementations:

- **Forward Pass**: 10-50x faster on GPU
- **Backward Pass**: 15-60x faster on GPU
- **Training**: 20-100x faster overall training time

## Architecture Details

### CUDA Kernels

1. **Matrix Operations**: Optimized matrix multiplication, addition, and transpose
2. **Convolution**: 2D convolution with configurable padding and stride
3. **Pooling**: Max and average pooling operations
4. **Activation Functions**: ReLU, Sigmoid, Tanh with gradient computation
5. **Backpropagation**: Efficient gradient computation and weight updates

### Memory Management

- **Unified Memory**: Uses CUDA unified memory for seamless CPU-GPU data transfer
- **Memory Pooling**: Efficient memory allocation to reduce overhead
- **Batch Processing**: Optimized for batch operations to maximize GPU utilization

## Testing

Run the test suite:

```bash
make test
./build/test_network
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- NVIDIA for CUDA framework
- The deep learning community for inspiration and algorithms

## Contact

- GitHub: [@sjaitly13](https://github.com/sjaitly13)
- Project: [CUDA-Accelerated Neural Network](https://github.com/sjaitly13/cuda-accelerate-neural-network)
