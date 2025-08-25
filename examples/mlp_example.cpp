#include <iostream>
#include <vector>
#include <random>
#include <chrono>
#include <iomanip>
#include <cmath>
#include "../src/headers/neural_network.h"
#include "../src/headers/cuda_utils.h"

// Generate synthetic dataset for classification
std::vector<Tensor> generate_xor_data(int num_samples) {
    std::vector<Tensor> data;
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    
    for (int i = 0; i < num_samples; ++i) {
        float x1 = dist(gen);
        float x2 = dist(gen);
        
        // XOR pattern: (x1 > 0 && x2 < 0) || (x1 < 0 && x2 > 0)
        int label = ((x1 > 0 && x2 < 0) || (x1 < 0 && x2 > 0)) ? 1 : 0;
        
        Tensor sample({1, 2}); // 2 input features
        sample.at({0, 0}) = x1;
        sample.at({0, 1}) = x2;
        
        data.push_back(sample);
    }
    return data;
}

std::vector<Tensor> generate_xor_labels(int num_samples) {
    std::vector<Tensor> labels;
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    
    for (int i = 0; i < num_samples; ++i) {
        float x1 = dist(gen);
        float x2 = dist(gen);
        
        int label = ((x1 > 0 && x2 < 0) || (x1 < 0 && x2 > 0)) ? 1 : 0;
        
        Tensor label_tensor({1, 2}); // 2 classes
        label_tensor.at({0, label}) = 1.0f;
        label_tensor.at({0, 1 - label}) = 0.0f;
        
        labels.push_back(label_tensor);
    }
    return labels;
}

// Generate spiral dataset for classification
std::vector<Tensor> generate_spiral_data(int num_samples_per_class, int num_classes) {
    std::vector<Tensor> data;
    std::random_device rd;
    std::mt19937 gen(rd());
    std::normal_distribution<float> noise_dist(0.0f, 0.1f);
    
    for (int class_idx = 0; class_idx < num_classes; ++class_idx) {
        for (int i = 0; i < num_samples_per_class; ++i) {
            float angle = (float)i / num_samples_per_class * 2.0f * M_PI;
            float radius = (float)i / num_samples_per_class + 0.1f;
            
            float x = radius * cos(angle + class_idx * 2.0f * M_PI / num_classes);
            float y = radius * sin(angle + class_idx * 2.0f * M_PI / num_classes);
            
            // Add noise
            x += noise_dist(gen);
            y += noise_dist(gen);
            
            Tensor sample({1, 2}); // 2 input features
            sample.at({0, 0}) = x;
            sample.at({0, 1}) = y;
            
            data.push_back(sample);
        }
    }
    return data;
}

std::vector<Tensor> generate_spiral_labels(int num_samples_per_class, int num_classes) {
    std::vector<Tensor> labels;
    
    for (int class_idx = 0; class_idx < num_classes; ++class_idx) {
        for (int i = 0; i < num_samples_per_class; ++i) {
            Tensor label_tensor({1, num_classes});
            
            // One-hot encoding
            for (int c = 0; c < num_classes; ++c) {
                label_tensor.at({0, c}) = (c == class_idx) ? 1.0f : 0.0f;
            }
            
            labels.push_back(label_tensor);
        }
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

// Visualize decision boundary (simple ASCII art)
void visualize_decision_boundary(const MLP& mlp, const std::vector<Tensor>& data, const std::vector<Tensor>& labels) {
    std::cout << "\nDecision Boundary Visualization:" << std::endl;
    std::cout << "  (X: class 0, O: class 1)" << std::endl;
    
    const int grid_size = 20;
    const float x_min = -2.0f, x_max = 2.0f;
    const float y_min = -2.0f, y_max = 2.0f;
    
    for (int i = 0; i < grid_size; ++i) {
        for (int j = 0; j < grid_size; ++j) {
            float x = x_min + (x_max - x_min) * j / (grid_size - 1);
            float y = y_min + (y_max - y_min) * i / (grid_size - 1);
            
            // Create input tensor
            Tensor input({1, 2});
            input.at({0, 0}) = x;
            input.at({0, 1}) = y;
            
            // Get prediction
            auto prediction = mlp.forward(input);
            int predicted_class = (prediction.at({0, 1}) > prediction.at({0, 0})) ? 1 : 0;
            
            // Find nearest training point
            float min_dist = INFINITY;
            int nearest_class = 0;
            for (size_t k = 0; k < data.size(); ++k) {
                float dx = data[k].at({0, 0}) - x;
                float dy = data[k].at({0, 1}) - y;
                float dist = sqrt(dx*dx + dy*dy);
                if (dist < min_dist) {
                    min_dist = dist;
                    nearest_class = (labels[k].at({0, 1}) > labels[k].at({0, 0})) ? 1 : 0;
                }
            }
            
            // Print decision boundary
            if (predicted_class == 0) {
                std::cout << "X ";
            } else {
                std::cout << "O ";
            }
        }
        std::cout << std::endl;
    }
}

int main() {
    std::cout << "=== CUDA-Accelerated MLP Example ===" << std::endl;
    
    // Initialize CUDA
    std::cout << "Initializing CUDA..." << std::endl;
    cuda_utils::init_cuda();
    cuda_utils::print_device_info();
    
    // Training parameters
    const int batch_size = 32;
    const int num_epochs = 100;
    const float learning_rate = 0.01f;
    const int num_classes = 2;
    
    // Generate training data
    std::cout << "Generating training data..." << std::endl;
    std::cout << "Dataset: XOR classification" << std::endl;
    
    auto training_data = generate_xor_data(batch_size * 50);
    auto training_labels = generate_xor_labels(batch_size * 50);
    
    // Create MLP
    std::cout << "Creating MLP architecture..." << std::endl;
    MLP mlp;
    
    // Add layers
    mlp.addLayer(2, 64);                    // Input: 2 features -> Hidden: 64 neurons
    mlp.addActivationLayer(ActivationLayer::RELU);
    mlp.addDropoutLayer(0.3f);              // Dropout for regularization
    
    mlp.addLayer(64, 32);                   // Hidden: 64 -> 32 neurons
    mlp.addActivationLayer(ActivationLayer::RELU);
    mlp.addDropoutLayer(0.2f);
    
    mlp.addLayer(32, 16);                   // Hidden: 32 -> 16 neurons
    mlp.addActivationLayer(ActivationLayer::RELU);
    mlp.addDropoutLayer(0.1f);
    
    mlp.addLayer(16, num_classes);          // Hidden: 16 -> Output: 2 classes
    mlp.addActivationLayer(ActivationLayer::SOFTMAX);
    
    // Print network architecture
    mlp.print_architecture();
    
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
        for (size_t i = 0; i < training_data.size(); i += batch_size) {
            if (i + batch_size > training_data.size()) break;
            
            // Extract batch
            std::vector<Tensor> batch_data;
            std::vector<Tensor> batch_labels;
            
            for (int j = 0; j < batch_size; ++j) {
                batch_data.push_back(training_data[i + j]);
                batch_labels.push_back(training_labels[i + j]);
            }
            
            // Train batch
            double batch_time = measure_time([&]() {
                mlp.train_batch(batch_data, batch_labels, learning_rate);
            });
            
            // Compute batch loss and accuracy
            float batch_loss = mlp.evaluate(batch_data, batch_labels);
            float batch_accuracy = nn_utils::accuracy(batch_data, batch_labels);
            
            epoch_loss += batch_loss;
            epoch_accuracy += batch_accuracy;
            num_batches++;
            
            // Print batch progress every 5 batches
            if (num_batches % 5 == 0) {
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
        
        // Print detailed stats every 20 epochs
        if ((epoch + 1) % 20 == 0) {
            std::cout << std::endl;
            std::cout << "Epoch " << (epoch + 1) << " Summary:" << std::endl;
            std::cout << "  Loss: " << std::fixed << std::setprecision(4) << epoch_loss << std::endl;
            std::cout << "  Accuracy: " << std::fixed << std::setprecision(2) << epoch_accuracy << "%" << std::endl;
            std::cout << "  Parameters: " << mlp.get_num_parameters() << std::endl;
        }
        
        // Early stopping if accuracy is high enough
        if (epoch_accuracy > 95.0f) {
            std::cout << std::endl << "Early stopping: Accuracy > 95%" << std::endl;
            break;
        }
    }
    
    std::cout << std::endl << std::endl;
    std::cout << "Training completed!" << std::endl;
    
    // Final evaluation
    std::cout << "\nFinal evaluation..." << std::endl;
    float final_accuracy = mlp.evaluate(training_data, training_labels);
    std::cout << "Final accuracy: " << std::fixed << std::setprecision(2) << final_accuracy << "%" << std::endl;
    
    // Test on new data
    std::cout << "\nTesting on new data..." << std::endl;
    auto test_data = generate_xor_data(100);
    auto test_labels = generate_xor_labels(100);
    
    float test_accuracy = mlp.evaluate(test_data, test_labels);
    std::cout << "Test accuracy: " << std::fixed << std::setprecision(2) << test_accuracy << "%" << std::endl;
    
    // Visualize decision boundary
    visualize_decision_boundary(mlp, training_data, training_labels);
    
    // Performance comparison
    std::cout << "\nPerformance comparison:" << std::endl;
    std::cout << "Training time: " << std::fixed << std::setprecision(2) 
              << (training_losses.size() > 0 ? training_losses.back() : 0.0f) << " seconds" << std::endl;
    
    // Save model
    std::cout << "\nSaving model..." << std::endl;
    mlp.save_model("mlp_model.bin");
    std::cout << "Model saved to mlp_model.bin" << std::endl;
    
    // Test inference
    std::cout << "\nTesting inference..." << std::endl;
    auto test_input = generate_xor_data(1)[0];
    
    double inference_time = measure_time([&]() {
        auto prediction = mlp.forward(test_input);
        // Use prediction to avoid compiler optimization
        volatile float dummy = prediction.at({0, 0});
    });
    
    std::cout << "Inference time: " << std::fixed << std::setprecision(2) << inference_time << "ms" << std::endl;
    
    // Memory usage
    size_t free_memory, total_memory;
    cudaMemGetInfo(&free_memory, &total_memory);
    std::cout << "GPU Memory usage: " << (total_memory - free_memory) / (1024 * 1024) 
              << "MB / " << total_memory / (1024 * 1024) << "MB" << std::endl;
    
    // Test with spiral dataset
    std::cout << "\nTesting with spiral dataset..." << std::endl;
    auto spiral_data = generate_spiral_data(100, 3);
    auto spiral_labels = generate_spiral_labels(100, 3);
    
    // Create new MLP for 3-class classification
    MLP spiral_mlp;
    spiral_mlp.addLayer(2, 128);
    spiral_mlp.addActivationLayer(ActivationLayer::RELU);
    spiral_mlp.addLayer(128, 64);
    spiral_mlp.addActivationLayer(ActivationLayer::RELU);
    spiral_mlp.addLayer(64, 3);
    spiral_mlp.addActivationLayer(ActivationLayer::SOFTMAX);
    
    // Quick training
    for (int epoch = 0; epoch < 50; ++epoch) {
        for (size_t i = 0; i < spiral_data.size(); i += batch_size) {
            if (i + batch_size > spiral_data.size()) break;
            
            std::vector<Tensor> batch_data;
            std::vector<Tensor> batch_labels;
            
            for (int j = 0; j < batch_size; ++j) {
                batch_data.push_back(spiral_data[i + j]);
                batch_labels.push_back(spiral_labels[i + j]);
            }
            
            spiral_mlp.train_batch(batch_data, batch_labels, 0.01f);
        }
    }
    
    float spiral_accuracy = spiral_mlp.evaluate(spiral_data, spiral_labels);
    std::cout << "Spiral dataset accuracy: " << std::fixed << std::setprecision(2) << spiral_accuracy << "%" << std::endl;
    
    // Cleanup
    std::cout << "\nCleaning up..." << std::endl;
    cuda_utils::sync_device();
    
    std::cout << "\n=== Example completed successfully! ===" << std::endl;
    
    return 0;
}
