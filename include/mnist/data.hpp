#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "mnist/tensor.hpp"

namespace mnist {

// Loaded MNIST split: images flattened into rows of an [N, 784] tensor in
// [0, 1] float32, plus labels as integers 0..9.
struct MnistDataset {
    Tensor images;             // shape [n, 784]
    std::vector<uint8_t> labels;  // size n, values 0..9
};

// Load images + labels from raw IDX files.
// idx_images_path:  "data/train-images-idx3-ubyte" or t10k variant
// idx_labels_path:  "data/train-labels-idx1-ubyte" or t10k variant
// Throws std::runtime_error on file/format errors.
MnistDataset load_mnist(const std::string& idx_images_path,
                        const std::string& idx_labels_path);

}  // namespace mnist
