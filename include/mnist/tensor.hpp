#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>

namespace mnist {

// 2D row-major tensor of float32. Owns its storage via unique_ptr.
// Move-only: copies must be explicit via clone().
class Tensor {
public:
    Tensor() = default;

    Tensor(std::size_t rows, std::size_t cols)
        : rows_(rows), cols_(cols),
          data_(std::make_unique<float[]>(rows * cols)) {}

    // Move-only.
    Tensor(const Tensor&) = delete;
    Tensor& operator=(const Tensor&) = delete;
    Tensor(Tensor&&) noexcept = default;
    Tensor& operator=(Tensor&&) noexcept = default;

    std::size_t rows() const { return rows_; }
    std::size_t cols() const { return cols_; }
    std::size_t size() const { return rows_ * cols_; }

    float* data() { return data_.get(); }
    const float* data() const { return data_.get(); }

    float& at(std::size_t r, std::size_t c) {
        return data_[r * cols_ + c];
    }
    float at(std::size_t r, std::size_t c) const {
        return data_[r * cols_ + c];
    }

    // Explicit deep copy.
    Tensor clone() const {
        Tensor out(rows_, cols_);
        for (std::size_t i = 0; i < size(); ++i) out.data_[i] = data_[i];
        return out;
    }

    // Fill with a constant.
    void fill(float v) {
        for (std::size_t i = 0; i < size(); ++i) data_[i] = v;
    }

private:
    std::size_t rows_ = 0;
    std::size_t cols_ = 0;
    std::unique_ptr<float[]> data_;
};

}  // namespace mnist
