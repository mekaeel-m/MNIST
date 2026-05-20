#pragma once

#include <memory>
#include <string>
#include <vector>

#include "mnist/layers.hpp"
#include "mnist/optimizer.hpp"
#include "mnist/tensor.hpp"

namespace mnist {

// Sequential model: ordered list of layers, supports forward/backward chaining.
class Sequential {
public:
    void add(std::unique_ptr<Layer> layer) {
        layers_.push_back(std::move(layer));
    }

    Tensor forward(const Tensor& x);
    void   backward(const Tensor& dLoss);

    // Collect all trainable parameters and their gradients.
    void parameters(std::vector<Tensor*>& params, std::vector<Tensor*>& grads);

    // Save/load all parameter tensors as raw float32 binary.
    void save_weights(const std::string& path) const;
    void load_weights(const std::string& path);

    const std::vector<std::unique_ptr<Layer>>& layers() const { return layers_; }

private:
    std::vector<std::unique_ptr<Layer>> layers_;
};

}  // namespace mnist
