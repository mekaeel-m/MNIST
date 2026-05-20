#pragma once

#include <vector>
#include "mnist/tensor.hpp"

namespace mnist {

// SGD with momentum.
//   v_t = momentum * v_{t-1} + grad
//   param -= lr * v_t
class SGD {
public:
    SGD(float lr = 0.01f, float momentum = 0.9f)
        : lr_(lr), momentum_(momentum) {}

    // params and grads must have the same length and stay valid across calls.
    // On the first call, velocity tensors are allocated to match params.
    void step(std::vector<Tensor*>& params, std::vector<Tensor*>& grads);

    void zero_grad(std::vector<Tensor*>& grads);

private:
    float lr_;
    float momentum_;
    std::vector<Tensor> velocities_;
};

}  // namespace mnist
