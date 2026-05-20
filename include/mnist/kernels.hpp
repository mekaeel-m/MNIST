#pragma once

#include <cstddef>

namespace mnist {

// C[M, N] = A[M, K] * B[K, N]   (row-major). Caller pre-zeroes C if desired;
// these kernels overwrite C.
void matmul_naive(const float* A, const float* B, float* C,
                  std::size_t M, std::size_t N, std::size_t K);

// AVX2 path. On non-AVX2 builds this falls back to the naive impl.
void matmul_avx2(const float* A, const float* B, float* C,
                 std::size_t M, std::size_t N, std::size_t K);

// C[M, N] = A[M, K] * B^T[K, N]  where B is stored [N, K] row-major.
// Used by Linear::forward: y = x @ W^T  with W shaped [out, in].
void matmul_nt_naive(const float* A, const float* B, float* C,
                     std::size_t M, std::size_t N, std::size_t K);

void matmul_nt_avx2(const float* A, const float* B, float* C,
                    std::size_t M, std::size_t N, std::size_t K);

// C[M, N] = A^T * B   where A is stored [K, M] row-major and B is [K, N].
// C[m, n] = sum_k A[k, m] * B[k, n]
// Used in Linear::backward to compute dW[out, in] = dY^T @ x without
// materializing the transpose: dY is stored [B, out] = [K, M], x is [B, in] = [K, N].
void matmul_tn_naive(const float* A, const float* B, float* C,
                     std::size_t M, std::size_t N, std::size_t K);

void matmul_tn_avx2(const float* A, const float* B, float* C,
                    std::size_t M, std::size_t N, std::size_t K);

}  // namespace mnist
