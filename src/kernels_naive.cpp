#include "mnist/kernels.hpp"

#include <cstddef>

namespace mnist {

void matmul_naive(const float* A, const float* B, float* C,
                  std::size_t M, std::size_t N, std::size_t K) {
    for (std::size_t m = 0; m < M; ++m)
        for (std::size_t n = 0; n < N; ++n)
            C[m * N + n] = 0.0f;

    for (std::size_t m = 0; m < M; ++m) {
        for (std::size_t k = 0; k < K; ++k) {
            float a = A[m * K + k];
            for (std::size_t n = 0; n < N; ++n)
                C[m * N + n] += a * B[k * N + n];
        }
    }
}

void matmul_nt_naive(const float* A, const float* B, float* C,
                     std::size_t M, std::size_t N, std::size_t K) {
    for (std::size_t m = 0; m < M; ++m) {
        for (std::size_t n = 0; n < N; ++n) {
            float sum = 0.0f;
            for (std::size_t k = 0; k < K; ++k)
                sum += A[m * K + k] * B[n * K + k];
            C[m * N + n] = sum;
        }
    }
}

void matmul_tn_naive(const float* A, const float* B, float* C,
                     std::size_t M, std::size_t N, std::size_t K) {
    for (std::size_t i = 0; i < M * N; ++i) C[i] = 0.0f;

    for (std::size_t k = 0; k < K; ++k) {
        for (std::size_t m = 0; m < M; ++m) {
            float a = A[k * M + m];
            for (std::size_t n = 0; n < N; ++n)
                C[m * N + n] += a * B[k * N + n];
        }
    }
}

}  // namespace mnist
