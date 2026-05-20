#include <gtest/gtest.h>
#include <cmath>
#include <vector>

#include "mnist/layers.hpp"

using mnist::Linear;
using mnist::ReLU;
using mnist::SoftmaxCrossEntropy;
using mnist::Tensor;

// ---- Helper ---------------------------------------------------------------

static Tensor make_tensor(std::size_t R, std::size_t C,
                          std::initializer_list<float> vals) {
    Tensor t(R, C);
    std::size_t i = 0;
    for (float v : vals) t.data()[i++] = v;
    return t;
}

// ---- ReLU -----------------------------------------------------------------

TEST(ReLUTest, ForwardMask) {
    ReLU relu;
    Tensor x = make_tensor(1, 4, {-1, 0, 2, -3});
    Tensor y = relu.forward(x);
    EXPECT_FLOAT_EQ(y.at(0,0), 0.0f);
    EXPECT_FLOAT_EQ(y.at(0,1), 0.0f);
    EXPECT_FLOAT_EQ(y.at(0,2), 2.0f);
    EXPECT_FLOAT_EQ(y.at(0,3), 0.0f);
}

TEST(ReLUTest, BackwardMask) {
    ReLU relu;
    Tensor x = make_tensor(1, 4, {-1, 2, -3, 4});
    relu.forward(x);
    Tensor dY = make_tensor(1, 4, {1,1,1,1});
    Tensor dx = relu.backward(dY);
    EXPECT_FLOAT_EQ(dx.at(0,0), 0.0f);
    EXPECT_FLOAT_EQ(dx.at(0,1), 1.0f);
    EXPECT_FLOAT_EQ(dx.at(0,2), 0.0f);
    EXPECT_FLOAT_EQ(dx.at(0,3), 1.0f);
}

// ---- Linear ---------------------------------------------------------------

TEST(LinearTest, ForwardShape) {
    Linear lin(4, 3, 0);
    Tensor x(2, 4); x.fill(1.0f);
    Tensor y = lin.forward(x);
    EXPECT_EQ(y.rows(), 2u);
    EXPECT_EQ(y.cols(), 3u);
}

TEST(LinearTest, BackwardShape) {
    Linear lin(5, 3, 1);
    Tensor x(2, 5); x.fill(0.5f);
    lin.forward(x);
    Tensor dY(2, 3); dY.fill(1.0f);
    Tensor dx = lin.backward(dY);
    EXPECT_EQ(dx.rows(), 2u);
    EXPECT_EQ(dx.cols(), 5u);
}

// ---- SoftmaxCrossEntropy --------------------------------------------------

TEST(SoftmaxTest, ProbsSumToOne) {
    SoftmaxCrossEntropy sce;
    std::vector<uint8_t> labels = {0};
    sce.set_targets(labels);
    Tensor logits = make_tensor(1, 3, {1.0f, 2.0f, 3.0f});
    sce.forward(logits);
    const Tensor& p = sce.probs();
    float sum = 0.0f;
    for (std::size_t c = 0; c < 3; ++c) sum += p.at(0, c);
    EXPECT_NEAR(sum, 1.0f, 1e-6f);
}

TEST(SoftmaxTest, LossIsNonNegative) {
    SoftmaxCrossEntropy sce;
    std::vector<uint8_t> labels = {2, 0};
    sce.set_targets(labels);
    Tensor logits = make_tensor(2, 4, {0.1f, 0.2f, 0.3f, 0.4f,
                                       0.9f, 0.1f, 0.1f, 0.1f});
    Tensor loss = sce.forward(logits);
    EXPECT_GT(loss.data()[0], 0.0f);
}

TEST(SoftmaxTest, BackwardShape) {
    SoftmaxCrossEntropy sce;
    std::vector<uint8_t> labels = {1, 2};
    sce.set_targets(labels);
    Tensor logits = make_tensor(2, 5, {1,2,3,4,5, 5,4,3,2,1});
    sce.forward(logits);
    Tensor dY = make_tensor(1, 1, {1.0f});
    Tensor dx = sce.backward(dY);
    EXPECT_EQ(dx.rows(), 2u);
    EXPECT_EQ(dx.cols(), 5u);
}

TEST(SoftmaxTest, BackwardRowSumsToZero) {
    SoftmaxCrossEntropy sce;
    std::vector<uint8_t> labels = {1};
    sce.set_targets(labels);
    Tensor logits = make_tensor(1, 4, {1.0f, 2.0f, 3.0f, 0.0f});
    sce.forward(logits);
    Tensor dY = make_tensor(1, 1, {1.0f});
    Tensor dx = sce.backward(dY);
    float row_sum = 0.0f;
    for (std::size_t c = 0; c < 4; ++c) row_sum += dx.at(0, c);
    EXPECT_NEAR(row_sum, 0.0f, 1e-6f);
}
