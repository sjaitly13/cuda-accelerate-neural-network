#ifndef NEURAL_NETWORK_H
#define NEURAL_NETWORK_H

#include "layers.h"
#include <vector>
#include <memory>
#include <string>

// Forward declarations
class Optimizer;
class LossFunction;

// Base Neural Network class
class NeuralNetwork {
public:
    NeuralNetwork();
    virtual ~NeuralNetwork();
    
    // Add layers
    virtual void addLayer(std::shared_ptr<Layer> layer) = 0;
    
    // Training methods
    virtual void train(const std::vector<Tensor>& inputs, 
                      const std::vector<Tensor>& targets,
                      int epochs, float learning_rate) = 0;
    
    virtual void train_batch(const std::vector<Tensor>& batch_inputs,
                            const std::vector<Tensor>& batch_targets,
                            float learning_rate) = 0;
    
    // Inference
    virtual Tensor forward(const Tensor& input) = 0;
    virtual std::vector<Tensor> forward_batch(const std::vector<Tensor>& inputs) = 0;
    
    // Evaluation
    virtual float evaluate(const std::vector<Tensor>& inputs, 
                          const std::vector<Tensor>& targets) = 0;
    
    // Save/Load
    virtual void save_model(const std::string& filename) = 0;
    virtual void load_model(const std::string& filename) = 0;
    
    // Get network info
    virtual void print_architecture() const = 0;
    virtual int get_num_parameters() const = 0;
    
protected:
    std::vector<std::shared_ptr<Layer>> layers;
    std::shared_ptr<LossFunction> loss_function;
    std::shared_ptr<Optimizer> optimizer;
    
    // Training state
    bool training;
    float current_loss;
    int current_epoch;
    
    // Helper methods
    void set_training_mode(bool mode);
    void zero_gradients();
    void update_weights(float learning_rate);
};

// Convolutional Neural Network
class CNN : public NeuralNetwork {
public:
    CNN();
    ~CNN() override;
    
    // Add specific layer types
    void addConvLayer(int in_channels, int out_channels, int kernel_size, 
                      int stride = 1, int padding = 0, bool bias = true);
    void addPoolLayer(int kernel_size, int stride = 1, int padding = 0, 
                      PoolLayer::PoolType type = PoolLayer::MAX);
    void addFullyConnectedLayer(int input_size, int output_size, bool bias = true);
    void addActivationLayer(ActivationLayer::ActivationType type);
    void addBatchNormLayer(int num_features, float momentum = 0.1f, float epsilon = 1e-5f);
    
    // Override base methods
    void addLayer(std::shared_ptr<Layer> layer) override;
    void train(const std::vector<Tensor>& inputs, 
               const std::vector<Tensor>& targets,
               int epochs, float learning_rate) override;
    void train_batch(const std::vector<Tensor>& batch_inputs,
                     const std::vector<Tensor>& batch_targets,
                     float learning_rate) override;
    
    Tensor forward(const Tensor& input) override;
    std::vector<Tensor> forward_batch(const std::vector<Tensor>& inputs) override;
    
    float evaluate(const std::vector<Tensor>& inputs, 
                   const std::vector<Tensor>& targets) override;
    
    void save_model(const std::string& filename) override;
    void load_model(const std::string& filename) override;
    
    void print_architecture() const override;
    int get_num_parameters() const override;
    
private:
    // CNN-specific methods
    void validate_input_shape(const Tensor& input) const;
    std::vector<int> calculate_output_shape(const Tensor& input) const;
};

// Multi-Layer Perceptron
class MLP : public NeuralNetwork {
public:
    MLP();
    ~MLP() override;
    
    // Add layers
    void addLayer(int input_size, int output_size, bool bias = true);
    void addActivationLayer(ActivationLayer::ActivationType type);
    void addDropoutLayer(float dropout_rate = 0.5f);
    void addBatchNormLayer(int num_features, float momentum = 0.1f, float epsilon = 1e-5f);
    
    // Override base methods
    void addLayer(std::shared_ptr<Layer> layer) override;
    void train(const std::vector<Tensor>& inputs, 
               const std::vector<Tensor>& targets,
               int epochs, float learning_rate) override;
    void train_batch(const std::vector<Tensor>& batch_inputs,
                     const std::vector<Tensor>& batch_targets,
                     float learning_rate) override;
    
    Tensor forward(const Tensor& input) override;
    std::vector<Tensor> forward_batch(const std::vector<Tensor>& inputs) override;
    
    float evaluate(const std::vector<Tensor>& inputs, 
                   const std::vector<Tensor>& targets) override;
    
    void save_model(const std::string& filename) override;
    void load_model(const std::string& filename) override;
    
    void print_architecture() const override;
    int get_num_parameters() const override;
    
private:
    // MLP-specific methods
    void validate_input_shape(const Tensor& input) const;
    std::vector<int> calculate_output_shape(const Tensor& input) const;
};

// Loss Functions
class LossFunction {
public:
    virtual ~LossFunction() = default;
    virtual float compute_loss(const Tensor& predictions, const Tensor& targets) = 0;
    virtual void compute_gradients(const Tensor& predictions, const Tensor& targets, 
                                  Tensor& gradients) = 0;
    virtual std::string get_name() const = 0;
};

class CrossEntropyLoss : public LossFunction {
public:
    CrossEntropyLoss();
    ~CrossEntropyLoss() override;
    
    float compute_loss(const Tensor& predictions, const Tensor& targets) override;
    void compute_gradients(const Tensor& predictions, const Tensor& targets, 
                          Tensor& gradients) override;
    std::string get_name() const override { return "CrossEntropy"; }
    
private:
    Tensor softmax_output;
};

class MSELoss : public LossFunction {
public:
    MSELoss();
    ~MSELoss() override;
    
    float compute_loss(const Tensor& predictions, const Tensor& targets) override;
    void compute_gradients(const Tensor& predictions, const Tensor& targets, 
                          Tensor& gradients) override;
    std::string get_name() const override { return "MSE"; }
};

// Optimizers
class Optimizer {
public:
    virtual ~Optimizer() = default;
    virtual void update_parameters(const std::vector<Tensor*>& parameters,
                                 const std::vector<Tensor*>& gradients,
                                 float learning_rate) = 0;
    virtual std::string get_name() const = 0;
};

class SGD : public Optimizer {
public:
    SGD(float momentum = 0.0f, float weight_decay = 0.0f);
    ~SGD() override;
    
    void update_parameters(const std::vector<Tensor*>& parameters,
                          const std::vector<Tensor*>& gradients,
                          float learning_rate) override;
    std::string get_name() const override { return "SGD"; }
    
private:
    float momentum, weight_decay;
    std::vector<Tensor> velocities;
    bool velocities_initialized;
};

class Adam : public Optimizer {
public:
    Adam(float beta1 = 0.9f, float beta2 = 0.999f, float epsilon = 1e-8f);
    ~Adam() override;
    
    void update_parameters(const std::vector<Tensor*>& parameters,
                          const std::vector<Tensor*>& gradients,
                          float learning_rate) override;
    std::string get_name() const override { return "Adam"; }
    
private:
    float beta1, beta2, epsilon;
    std::vector<Tensor> m, v; // First and second moment estimates
    int timestep;
    bool moments_initialized;
};

// Utility functions
namespace nn_utils {
    // Data preprocessing
    void normalize_data(std::vector<Tensor>& data, float mean = 0.0f, float std = 1.0f);
    void one_hot_encode(const std::vector<int>& labels, int num_classes, 
                        std::vector<Tensor>& encoded);
    
    // Data augmentation (for CNNs)
    void random_crop(const Tensor& input, Tensor& output, int crop_size);
    void random_flip_horizontal(Tensor& input);
    void random_rotation(Tensor& input, float max_angle);
    
    // Metrics
    float accuracy(const std::vector<Tensor>& predictions, const std::vector<Tensor>& targets);
    float precision(const std::vector<Tensor>& predictions, const std::vector<Tensor>& targets);
    float recall(const std::vector<Tensor>& predictions, const std::vector<Tensor>& targets);
    float f1_score(const std::vector<Tensor>& predictions, const std::vector<Tensor>& targets);
    
    // Visualization
    void save_tensor_as_image(const Tensor& tensor, const std::string& filename);
    void plot_training_history(const std::vector<float>& losses, const std::vector<float>& accuracies);
}

#endif // NEURAL_NETWORK_H
