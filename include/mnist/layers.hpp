#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "mnist/tensor.hpp"

namespace mnist {

// Common base. Each layer caches whatever it needs from forward to compute
// backward. Tensors flowing through are [batch, features].
class Layer {
public:
    virtual ~Layer() = default;

    // Returns output. Caches input/state for backward.
    virtual Tensor forward(const Tensor& x) = 0;

    // dY: gradient w.r.t. this layer's output. Returns gradient w.r.t. input.
    // Accumulates parameter gradients into the layer's internal grad buffers.
    virtual Tensor backward(const Tensor& dY) = 0;

    // Iterate parameters and their gradients (for the optimizer).
    // Default: no parameters.
    virtual void parameters(std::vector<Tensor*>& /*params*/,
                            std::vector<Tensor*>& /*grads*/) {}
};

// Fully-connected: y = x @ W^T + b
//   W has shape [out_features, in_features]
//   b has shape [1, out_features]
class Linear : public Layer {
public:
    Linear(std::size_t in_features, std::size_t out_features, uint32_t seed = 42);

    Tensor forward(const Tensor& x) override;
    Tensor backward(const Tensor& dY) override;

    void parameters(std::vector<Tensor*>& params,
                    std::vector<Tensor*>& grads) override;

    Tensor& weights() { return W_; }
    Tensor& bias()    { return b_; }

private:
    std::size_t in_, out_;
    Tensor W_, b_;        // parameters
    Tensor dW_, db_;      // gradients
    Tensor x_cache_;      // for backward
};

class ReLU : public Layer {
public:
    Tensor forward(const Tensor& x) override;
    Tensor backward(const Tensor& dY) override;

private:
    Tensor mask_;  // 1.0f where x > 0 else 0.0f
};

// Fused softmax + cross-entropy. forward() returns scalar loss as a [1,1]
// tensor; the labels are passed via set_targets() before forward.
// backward() takes a dummy [1,1] dY (treated as scalar scale, usually 1.0).
class SoftmaxCrossEntropy : public Layer {
public:
    void set_targets(const std::vector<uint8_t>& labels) { labels_ = &labels; }

    // x: [batch, n_classes] logits. Returns [1,1] mean loss.
    Tensor forward(const Tensor& x) override;
    Tensor backward(const Tensor& dY) override;

    // Probabilities cached from the most recent forward().
    const Tensor& probs() const { return probs_; }

private:
    const std::vector<uint8_t>* labels_ = nullptr;
    Tensor probs_;
};

}  // namespace mnist
