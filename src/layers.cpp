#include "mnist/layers.hpp"
#include "mnist/kernels.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace mnist {

// ---- Linear ---------------------------------------------------------------

Linear::Linear(std::size_t in_features, std::size_t out_features, uint32_t seed)
    : in_(in_features), out_(out_features),
      W_(out_features, in_features),
      b_(1, out_features),
      dW_(out_features, in_features),
      db_(1, out_features) {
    // Portable LCG — avoids pulling in <random>.
    uint32_t state = seed;
    auto lcg = [&]() -> float {
        state = state * 1664525u + 1013904223u;
        float u = static_cast<float>(state) / 4294967296.0f;
        return (u * 2.0f - 1.0f);
    };
    // He uniform: U[-s,s] has variance s²/3; target 2/fan_in → s = sqrt(6/fan_in).
    float scale = std::sqrt(6.0f / static_cast<float>(in_features));
    for (std::size_t i = 0; i < W_.size(); ++i)
        W_.data()[i] = lcg() * scale;
    b_.fill(0.0f);
    dW_.fill(0.0f);
    db_.fill(0.0f);
}

Tensor Linear::forward(const Tensor& x) {
    std::size_t B = x.rows();
    Tensor y(B, out_);
    matmul_nt_avx2(x.data(), W_.data(), y.data(), B, out_, in_);
    for (std::size_t r = 0; r < B; ++r)
        for (std::size_t c = 0; c < out_; ++c)
            y.at(r, c) += b_.data()[c];
    x_cache_ = x.clone();
    return y;
}

Tensor Linear::backward(const Tensor& dY) {
    std::size_t B = dY.rows();
    // matmul_tn interprets dY as [K=B, M=out] and x_cache_ as [K=B, N=in],
    // producing dW [out, in] = dY^T @ x.
    matmul_tn_avx2(dY.data(), x_cache_.data(), dW_.data(), out_, in_, B);

    db_.fill(0.0f);
    for (std::size_t r = 0; r < B; ++r)
        for (std::size_t c = 0; c < out_; ++c)
            db_.data()[c] += dY.at(r, c);

    Tensor dx(B, in_);
    matmul_avx2(dY.data(), W_.data(), dx.data(), B, in_, out_);
    return dx;
}

void Linear::parameters(std::vector<Tensor*>& params,
                        std::vector<Tensor*>& grads) {
    params.push_back(&W_);  grads.push_back(&dW_);
    params.push_back(&b_);  grads.push_back(&db_);
}

// ---- ReLU -----------------------------------------------------------------

Tensor ReLU::forward(const Tensor& x) {
    Tensor y(x.rows(), x.cols());
    mask_ = Tensor(x.rows(), x.cols());
    for (std::size_t i = 0; i < x.size(); ++i) {
        float v = x.data()[i];
        mask_.data()[i] = v > 0.0f ? 1.0f : 0.0f;
        y.data()[i]     = v > 0.0f ? v    : 0.0f;
    }
    return y;
}

Tensor ReLU::backward(const Tensor& dY) {
    Tensor dx(dY.rows(), dY.cols());
    for (std::size_t i = 0; i < dY.size(); ++i)
        dx.data()[i] = dY.data()[i] * mask_.data()[i];
    return dx;
}

// ---- SoftmaxCrossEntropy --------------------------------------------------

Tensor SoftmaxCrossEntropy::forward(const Tensor& x) {
    if (!labels_) throw std::runtime_error("set_targets() not called");
    std::size_t B = x.rows();
    std::size_t C = x.cols();
    probs_ = Tensor(B, C);

    float total_loss = 0.0f;
    for (std::size_t r = 0; r < B; ++r) {
        const float* row = x.data() + r * C;
        float* prow = probs_.data() + r * C;

        // Subtract row max for numerical stability before exp.
        float mx = *std::max_element(row, row + C);
        float sum_exp = 0.0f;
        for (std::size_t c = 0; c < C; ++c) {
            prow[c] = std::exp(row[c] - mx);
            sum_exp += prow[c];
        }
        for (std::size_t c = 0; c < C; ++c)
            prow[c] /= sum_exp;

        uint8_t label = (*labels_)[r];
        total_loss += -std::log(prow[label] + 1e-9f);
    }

    Tensor loss(1, 1);
    loss.data()[0] = total_loss / static_cast<float>(B);
    return loss;
}

// Fused softmax-CE backward: dL/dlogits[b,c] = (p[b,c] - 1{c==label[b]}) / B
Tensor SoftmaxCrossEntropy::backward(const Tensor& dY) {
    float scale = dY.data()[0];
    std::size_t B = probs_.rows();
    std::size_t C = probs_.cols();
    Tensor dx = probs_.clone();
    float inv_B = scale / static_cast<float>(B);
    for (std::size_t r = 0; r < B; ++r) {
        dx.at(r, (*labels_)[r]) -= 1.0f;
        for (std::size_t c = 0; c < C; ++c)
            dx.at(r, c) *= inv_B;
    }
    return dx;
}

}  // namespace mnist
