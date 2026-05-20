#include <gtest/gtest.h>
#include <fstream>
#include "mnist/data.hpp"

// Assumes the MNIST data files are in ../../data relative to the build tree.
// Tests are skipped gracefully if files are missing.

static bool files_exist() {
    auto try_open = [](const char* p) {
        std::ifstream f(p, std::ios::binary);
        return f.good();
    };
    return try_open("../data/train-images-idx3-ubyte") &&
           try_open("../data/train-labels-idx1-ubyte");
}

TEST(DataTest, LoadTrainShape) {
    if (!files_exist()) GTEST_SKIP() << "MNIST data files not found";
    auto ds = mnist::load_mnist("../data/train-images-idx3-ubyte",
                                "../data/train-labels-idx1-ubyte");
    EXPECT_EQ(ds.images.rows(), 60000u);
    EXPECT_EQ(ds.images.cols(), 784u);
    EXPECT_EQ(ds.labels.size(), 60000u);
}

TEST(DataTest, PixelRange) {
    if (!files_exist()) GTEST_SKIP() << "MNIST data files not found";
    auto ds = mnist::load_mnist("../data/train-images-idx3-ubyte",
                                "../data/train-labels-idx1-ubyte");
    for (std::size_t i = 0; i < ds.images.size(); ++i) {
        float v = ds.images.data()[i];
        ASSERT_GE(v, 0.0f);
        ASSERT_LE(v, 1.0f);
    }
}

TEST(DataTest, LabelRange) {
    if (!files_exist()) GTEST_SKIP() << "MNIST data files not found";
    auto ds = mnist::load_mnist("../data/train-images-idx3-ubyte",
                                "../data/train-labels-idx1-ubyte");
    for (auto lbl : ds.labels) ASSERT_LT(lbl, 10u);
}
