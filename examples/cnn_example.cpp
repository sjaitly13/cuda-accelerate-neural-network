#include <iostream>
#include <vector>
#include <random>
#include <chrono>
#include <iomanip>
#include "../src/headers/neural_network.h"
#include "../src/headers/cuda_utils.h"

// Simple data generation functions
std::vector<Tensor> generate_random_images(int num_images, int channels, int height, int width) {
    std::vector<Tensor> images;
    std::random_device rd;
    std::mt19937 gen(rd());
    std::normal_distribution<float> dist(0.0f, 1.0f);
    
    for (int i = 0; i < num_images; ++i) {
        Tensor img({num_images, channels, height, width});
        for (int c = 0; c < channels; ++c) {
            for (int h = 0; h < height; ++h) {
                for (int w = 0; w < width; ++w) {
                    img.at({i, c, h, w}) = dist(gen);
                }
            }
        }
        images.push_back(img);
    }
    return images;
}

std::vector<Tensor> generate_random_labels(int num_images, int num_classes) {
    std::vector<Tensor> labels;
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_int_distribution<int> dist(0, num_classes - 1);
    
    for (int i = 0; i < num_images; ++i) {
        Tensor label({num_images, num_classes});
        int class_idx = dist(gen);
        for (int c = 0; c < num_classes; ++c) {
            label.at({i, c}) = (c == class_idx) ? 1.0f : 0.0f;
        }
        labels.push_back(label);
    }
    return labels;
}

// Performance measurement
template<typename Func>
double measure_time(Func func) {
    auto start = std::chrono::high_resolution_clock::now();
    func();
    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> duration = end - start;
    return duration.count();
}

// Print training progress
void print_progress(int epoch, int total_epochs, float loss, float accuracy) {
    float progress = (float)epoch / total_epochs * 100.0f;
    std::cout << "\rEpoch " << std::setw(3) << epoch << "/" << total_epochs 
              << " [" << std::setw(6) << std::fixed << std::setprecision(1) << progress << "%]"
              << " Loss: " << std::setw(8) << std::fixed << std::setprecision(4) << loss
              << " Accuracy: " << std::setw(6) << std::fixed << std::setprecision(2) << accuracy << "%"
              << std::flush;
}

int main() {
    std::cout << "=== CUDA-Accelerated CNN Example ===" << std::endl;
    
    // Initialize CUDA
    std::cout << "Initializing CUDA..." << std::endl;
    cuda_utils::init_cuda();
    cuda_utils::print_device_info();
    
    // Training parameters
    const int batch_size = 32;
    const int num_epochs = 50;
    const float learning_rate = 0.001f;
    const int num_classes = 10;
    
    // Generate training data
    std::cout << "Generating training data..." << std::endl;
    auto training_images = generate_random_images(batch_size * 100, 1, 28, 28); // MNIST-like
    auto training_labels = generate_random_labels(batch_size * 100, num_classes);
    
    // Create CNN
    std::cout << "Creating CNN architecture..." << std::endl;
    CNN cnn;
    
    // Add layers
    cnn.addConvLayer(1, 16, 3, 3, 1, 1);      // Conv1: 1->16 channels, 3x3 kernel
    cnn.addActivationLayer(ActivationLayer::RELU);
    cnn.addPoolLayer(2, 2, 2, 2, PoolLayer::MAX); // MaxPool: 2x2, stride 2
    
    cnn.addConvLayer(16, 32, 3, 3, 1, 1);     // Conv2: 16->32 channels, 3x3 kernel
    cnn.addActivationLayer(ActivationLayer::RELU);
    cnn.addPoolLayer(2, 2, 2, 2, PoolLayer::MAX); // MaxPool: 2x2, stride 2
    
    cnn.addConvLayer(32, 64, 3, 3, 1, 1);     // Conv3: 32->64 channels, 3x3 kernel
    cnn.addActivationLayer(ActivationLayer::RELU);
    cnn.addPoolLayer(2, 2, 2, 2, PoolLayer::MAX); // MaxPool: 2x2, stride 2
    
    // Calculate flattened size after convolutions and pooling
    // Input: 28x28 -> Conv1: 26x26 -> Pool1: 13x13 -> Conv2: 11x11 -> Pool2: 5x5 -> Conv3: 3x3 -> Pool3: 1x1
    int flattened_size = 64 * 1 * 1; // 64 channels * 1 * 1 spatial dimensions
    
    cnn.addFullyConnectedLayer(flattened_size, 128); // FC1: flattened -> 128
    cnn.addActivationLayer(ActivationLayer::RELU);
    cnn.addFullyConnectedLayer(128, num_classes);    // FC2: 128 -> num_classes
    cnn.addActivationLayer(ActivationLayer::SOFTMAX);
    
    // Print network architecture
    cnn.print_architecture();
    
    // Training loop
    std::cout << "\nStarting training..." << std::endl;
    std::cout << "Batch size: " << batch_size << ", Epochs: " << num_epochs << std::endl;
    
    std::vector<float> training_losses;
    std::vector<float> training_accuracies;
    
    for (int epoch = 0; epoch < num_epochs; ++epoch) {
        float epoch_loss = 0.0f;
        float epoch_accuracy = 0.0f;
        int num_batches = 0;
        
        // Process batches
        for (size_t i = 0; i < training_images.size(); i += batch_size) {
            if (i + batch_size > training_images.size()) break;
            
            // Extract batch
            std::vector<Tensor> batch_images;
            std::vector<Tensor> batch_labels;
            
            for (int j = 0; j < batch_size; ++j) {
                batch_images.push_back(training_images[i + j]);
                batch_labels.push_back(training_labels[i + j]);
            }
            
            // Train batch
            double batch_time = measure_time([&]() {
                cnn.train_batch(batch_images, batch_labels, learning_rate);
            });
            
            // Compute batch loss and accuracy
            float batch_loss = cnn.evaluate(batch_images, batch_labels);
            float batch_accuracy = nn_utils::accuracy(batch_images, batch_labels);
            
            epoch_loss += batch_loss;
            epoch_accuracy += batch_accuracy;
            num_batches++;
            
            // Print batch progress every 10 batches
            if (num_batches % 10 == 0) {
                std::cout << "\rBatch " << num_batches << " - Loss: " << std::fixed << std::setprecision(4) 
                          << batch_loss << " - Time: " << std::fixed << std::setprecision(2) << batch_time << "ms" << std::flush;
            }
        }
        
        // Average over batches
        epoch_loss /= num_batches;
        epoch_accuracy /= num_batches;
        
        training_losses.push_back(epoch_loss);
        training_accuracies.push_back(epoch_accuracy);
        
        // Print epoch progress
        print_progress(epoch + 1, num_epochs, epoch_loss, epoch_accuracy);
        
        // Print detailed stats every 10 epochs
        if ((epoch + 1) % 10 == 0) {
            std::cout << std::endl;
            std::cout << "Epoch " << (epoch + 1) << " Summary:" << std::endl;
            std::cout << "  Loss: " << std::fixed << std::setprecision(4) << epoch_loss << std::endl;
            std::cout << "  Accuracy: " << std::fixed << std::setprecision(2) << epoch_accuracy << "%" << std::endl;
            std::cout << "  Parameters: " << cnn.get_num_parameters() << std::endl;
        }
    }
    
    std::cout << std::endl << std::endl;
    std::cout << "Training completed!" << std::endl;
    
    // Final evaluation
    std::cout << "\nFinal evaluation..." << std::endl;
    float final_accuracy = cnn.evaluate(training_images, training_labels);
    std::cout << "Final accuracy: " << std::fixed << std::setprecision(2) << final_accuracy << "%" << std::endl;
    
    // Performance comparison
    std::cout << "\nPerformance comparison:" << std::endl;
    std::cout << "Training time: " << std::fixed << std::setprecision(2) 
              << (training_losses.size() > 0 ? training_losses.back() : 0.0f) << " seconds" << std::endl;
    
    // Save model
    std::cout << "\nSaving model..." << std::endl;
    cnn.save_model("cnn_model.bin");
    std::cout << "Model saved to cnn_model.bin" << std::endl;
    
    // Test inference
    std::cout << "\nTesting inference..." << std::endl;
    auto test_image = generate_random_images(1, 1, 28, 28)[0];
    
    double inference_time = measure_time([&]() {
        auto prediction = cnn.forward(test_image);
        // Use prediction to avoid compiler optimization
        volatile float dummy = prediction.at({0, 0});
    });
    
    std::cout << "Inference time: " << std::fixed << std::setprecision(2) << inference_time << "ms" << std::endl;
    
    // Memory usage
    size_t free_memory, total_memory;
    cudaMemGetInfo(&free_memory, &total_memory);
    std::cout << "GPU Memory usage: " << (total_memory - free_memory) / (1024 * 1024) 
              << "MB / " << total_memory / (1024 * 1024) << "MB" << std::endl;
    
    // Cleanup
    std::cout << "\nCleaning up..." << std::endl;
    cuda_utils::sync_device();
    
    std::cout << "\n=== Example completed successfully! ===" << std::endl;
    
    return 0;
}
