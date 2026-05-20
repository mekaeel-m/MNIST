#include <gtest/gtest.h>
#include "mnist/tensor.hpp"

using mnist::Tensor;

TEST(TensorTest, DefaultConstruct) {
    Tensor t;
    EXPECT_EQ(t.rows(), 0u);
    EXPECT_EQ(t.cols(), 0u);
    EXPECT_EQ(t.size(), 0u);
}

TEST(TensorTest, SizedConstruct) {
    Tensor t(3, 4);
    EXPECT_EQ(t.rows(), 3u);
    EXPECT_EQ(t.cols(), 4u);
    EXPECT_EQ(t.size(), 12u);
    EXPECT_NE(t.data(), nullptr);
}

TEST(TensorTest, FillAndAt) {
    Tensor t(2, 3);
    t.fill(7.0f);
    for (std::size_t r = 0; r < 2; ++r)
        for (std::size_t c = 0; c < 3; ++c)
            EXPECT_FLOAT_EQ(t.at(r, c), 7.0f);
}

TEST(TensorTest, Clone) {
    Tensor a(2, 2);
    a.fill(3.0f);
    Tensor b = a.clone();
    EXPECT_FLOAT_EQ(b.at(0, 0), 3.0f);
    b.at(0, 0) = 99.0f;
    EXPECT_FLOAT_EQ(a.at(0, 0), 3.0f);  // original unchanged
}

TEST(TensorTest, MoveSemantics) {
    Tensor a(4, 4);
    a.fill(1.0f);
    Tensor b = std::move(a);
    EXPECT_EQ(b.rows(), 4u);
    EXPECT_FLOAT_EQ(b.at(0, 0), 1.0f);
}
