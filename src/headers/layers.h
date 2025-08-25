#ifndef LAYERS_H
#define LAYERS_H

#include <vector>
#include <memory>
#include <string>
#include "cuda_utils.h"

// Forward declarations
class Tensor;
class Layer;

// Tensor class for managing multi-dimensional data
class Tensor {
public:
    std::vector<int> shape;
    float* data;
    float* grad;
    bool requires_grad;
    
    Tensor(const std::vector<int>& shape, bool requires_grad = true);
    Tensor(const Tensor& other);
    ~Tensor();
    
    void allocate_gpu();
    void free_gpu();
    void copy_to_gpu();
    void copy_from_gpu();
    
    int total_size() const;
    void reshape(const std::vector<int>& new_shape);
    
    // Element access
    float& at(const std::vector<int>& indices);
    const float& at(const std::vector<int>& indices) const;
    
    // GPU data access
    float* gpu_data() const { return gpu_data_ptr; }
    float* gpu_grad() const { return gpu_grad_ptr; }
    
private:
    float* gpu_data_ptr;
    float* gpu_grad_ptr;
    bool gpu_allocated;
};

// Abstract base class for all layers
class Layer {
public:
    virtual ~Layer() = default;
    
    virtual std::string get_type() const = 0;
    virtual void forward(const Tensor& input, Tensor& output) = 0;
    virtual void backward(const Tensor& input, const Tensor& output_grad, 
                         Tensor& input_grad, Tensor& weight_grad) = 0;
    
    virtual void update_weights(float learning_rate) = 0;
    virtual void init_weights() = 0;
    
    // Get layer parameters
    virtual std::vector<Tensor*> get_parameters() = 0;
    virtual std::vector<Tensor*> get_gradients() = 0;
    
protected:
    std::string name;
    bool training;
};

// Convolutional Layer
class ConvLayer : public Layer {
public:
    ConvLayer(int in_channels, int out_channels, int kernel_size, 
              int stride = 1, int padding = 0, bool bias = true);
    ~ConvLayer();
    
    std::string get_type() const override { return "Conv2D"; }
    void forward(const Tensor& input, Tensor& output) override;
    void backward(const Tensor& input, const Tensor& output_grad, 
                  Tensor& input_grad, Tensor& weight_grad) override;
    
    void update_weights(float learning_rate) override;
    void init_weights() override;
    
    std::vector<Tensor*> get_parameters() override;
    std::vector<Tensor*> get_gradients() override;
    
private:
    int in_channels, out_channels, kernel_size, stride, padding;
    bool bias;
    
    Tensor weights;      // [out_channels, in_channels, kernel_size, kernel_size]
    Tensor bias_weights; // [out_channels]
    Tensor weight_grad;  // Same shape as weights
    Tensor bias_grad;    // Same shape as bias_weights
    
    void im2col(const Tensor& input, Tensor& output);
    void col2im(const Tensor& input, Tensor& output);
};

// Pooling Layer
class PoolLayer : public Layer {
public:
    enum PoolType { MAX, AVERAGE };
    
    PoolLayer(int kernel_size, int stride, int padding, PoolType type = MAX);
    ~PoolLayer();
    
    std::string get_type() const override { return "Pool2D"; }
    void forward(const Tensor& input, Tensor& output) override;
    void backward(const Tensor& input, const Tensor& output_grad, 
                  Tensor& input_grad, Tensor& weight_grad) override;
    
    void update_weights(float learning_rate) override {}
    void init_weights() override {}
    
    std::vector<Tensor*> get_parameters() override { return {}; }
    std::vector<Tensor*> get_gradients() override { return {}; }
    
private:
    int kernel_size, stride, padding;
    PoolType type;
    Tensor max_indices; // For max pooling backward pass
};

// Fully Connected Layer
class FCLayer : public Layer {
public:
    FCLayer(int input_size, int output_size, bool bias = true);
    ~FCLayer();
    
    std::string get_type() const override { return "FullyConnected"; }
    void forward(const Tensor& input, Tensor& output) override;
    void backward(const Tensor& input, const Tensor& output_grad, 
                  Tensor& input_grad, Tensor& weight_grad) override;
    
    void update_weights(float learning_rate) override;
    void init_weights() override;
    
    std::vector<Tensor*> get_parameters() override;
    std::vector<Tensor*> get_gradients() override;
    
private:
    int input_size, output_size;
    bool bias;
    
    Tensor weights;      // [output_size, input_size]
    Tensor bias_weights; // [output_size]
    Tensor weight_grad;  // Same shape as weights
    Tensor bias_grad;    // Same shape as bias_weights
};

// Activation Layer
class ActivationLayer : public Layer {
public:
    enum ActivationType { RELU, SIGMOID, TANH, SOFTMAX };
    
    ActivationLayer(ActivationType type);
    ~ActivationLayer();
    
    std::string get_type() const override { return "Activation"; }
    void forward(const Tensor& input, Tensor& output) override;
    void backward(const Tensor& input, const Tensor& output_grad, 
                  Tensor& input_grad, Tensor& weight_grad) override;
    
    void update_weights(float learning_rate) override {}
    void init_weights() override {}
    
    std::vector<Tensor*> get_parameters() override { return {}; }
    std::vector<Tensor*> get_gradients() override { return {}; }
    
private:
    ActivationType type;
    
    void relu_forward(const Tensor& input, Tensor& output);
    void sigmoid_forward(const Tensor& input, Tensor& output);
    void tanh_forward(const Tensor& input, Tensor& output);
    void softmax_forward(const Tensor& input, Tensor& output);
    
    void relu_backward(const Tensor& input, const Tensor& output_grad, Tensor& input_grad);
    void sigmoid_backward(const Tensor& input, const Tensor& output_grad, Tensor& input_grad);
    void tanh_backward(const Tensor& input, const Tensor& output_grad, Tensor& input_grad);
    void softmax_backward(const Tensor& input, const Tensor& output_grad, Tensor& input_grad);
};

// Batch Normalization Layer
class BatchNormLayer : public Layer {
public:
    BatchNormLayer(int num_features, float momentum = 0.1f, float epsilon = 1e-5f);
    ~BatchNormLayer();
    
    std::string get_type() const override { return "BatchNorm"; }
    void forward(const Tensor& input, Tensor& output) override;
    void backward(const Tensor& input, const Tensor& output_grad, 
                  Tensor& input_grad, Tensor& weight_grad) override;
    
    void update_weights(float learning_rate) override;
    void init_weights() override;
    
    std::vector<Tensor*> get_parameters() override;
    std::vector<Tensor*> get_gradients() override;
    
private:
    int num_features;
    float momentum, epsilon;
    
    Tensor gamma;        // Scale parameter
    Tensor beta;         // Shift parameter
    Tensor running_mean; // Running mean
    Tensor running_var;  // Running variance
    
    Tensor gamma_grad;   // Gamma gradients
    Tensor beta_grad;    // Beta gradients
    
    // Intermediate values for backward pass
    Tensor normalized;
    Tensor std_inv;
};

#endif // LAYERS_H
