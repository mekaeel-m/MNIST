#include "mnist/optimizer.hpp"

#include <stdexcept>

namespace mnist {

void SGD::step(std::vector<Tensor*>& params, std::vector<Tensor*>& grads) {
    if (params.size() != grads.size())
        throw std::runtime_error("SGD: params/grads size mismatch");

    if (velocities_.empty()) {
        velocities_.reserve(params.size());
        for (auto* p : params) {
            Tensor v(p->rows(), p->cols());
            v.fill(0.0f);
            velocities_.push_back(std::move(v));
        }
    }

    for (std::size_t i = 0; i < params.size(); ++i) {
        float* p = params[i]->data();
        float* g = grads[i]->data();
        float* v = velocities_[i].data();
        std::size_t n = params[i]->size();
        for (std::size_t j = 0; j < n; ++j) {
            v[j] = momentum_ * v[j] + g[j];
            p[j] -= lr_ * v[j];
        }
    }
}

void SGD::zero_grad(std::vector<Tensor*>& grads) {
    for (auto* g : grads)
        g->fill(0.0f);
}

}  // namespace mnist
