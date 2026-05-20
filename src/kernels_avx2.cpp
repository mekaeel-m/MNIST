#include "mnist/kernels.hpp"

#include <cstddef>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>

namespace mnist {

namespace {

// Horizontal sum of 8-wide AVX float register.
inline float hsum(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s  = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehl_ps(s, s);
    s = _mm_add_ps(s, sh);
    sh = _mm_shuffle_ps(s, s, 1);
    return _mm_cvtss_f32(_mm_add_ss(s, sh));
}

}  // namespace

void matmul_avx2(const float* A, const float* B, float* C,
                 std::size_t M, std::size_t N, std::size_t K) {
    for (std::size_t m = 0; m < M; ++m)
        for (std::size_t n = 0; n < N; ++n)
            C[m * N + n] = 0.0f;

    for (std::size_t m = 0; m < M; ++m) {
        for (std::size_t k = 0; k < K; ++k) {
            __m256 a = _mm256_set1_ps(A[m * K + k]);
            std::size_t n = 0;
            for (; n + 8 <= N; n += 8) {
                __m256 c = _mm256_loadu_ps(&C[m * N + n]);
                __m256 b = _mm256_loadu_ps(&B[k * N + n]);
                c = _mm256_fmadd_ps(a, b, c);
                _mm256_storeu_ps(&C[m * N + n], c);
            }
            for (; n < N; ++n)
                C[m * N + n] += A[m * K + k] * B[k * N + n];
        }
    }
}

void matmul_nt_avx2(const float* A, const float* B, float* C,
                    std::size_t M, std::size_t N, std::size_t K) {
    for (std::size_t m = 0; m < M; ++m) {
        for (std::size_t n = 0; n < N; ++n) {
            __m256 acc = _mm256_setzero_ps();
            std::size_t k = 0;
            for (; k + 8 <= K; k += 8) {
                __m256 a = _mm256_loadu_ps(&A[m * K + k]);
                __m256 b = _mm256_loadu_ps(&B[n * K + k]);
                acc = _mm256_fmadd_ps(a, b, acc);
            }
            float sum = hsum(acc);
            for (; k < K; ++k)
                sum += A[m * K + k] * B[n * K + k];
            C[m * N + n] = sum;
        }
    }
}

void matmul_tn_avx2(const float* A, const float* B, float* C,
                    std::size_t M, std::size_t N, std::size_t K) {
    for (std::size_t i = 0; i < M * N; ++i) C[i] = 0.0f;

    for (std::size_t k = 0; k < K; ++k) {
        for (std::size_t m = 0; m < M; ++m) {
            __m256 a = _mm256_set1_ps(A[k * M + m]);
            std::size_t n = 0;
            for (; n + 8 <= N; n += 8) {
                __m256 c = _mm256_loadu_ps(&C[m * N + n]);
                __m256 b = _mm256_loadu_ps(&B[k * N + n]);
                c = _mm256_fmadd_ps(a, b, c);
                _mm256_storeu_ps(&C[m * N + n], c);
            }
            for (; n < N; ++n)
                C[m * N + n] += A[k * M + m] * B[k * N + n];
        }
    }
}

}  // namespace mnist

#else
// Fall back to naive when AVX2/FMA are not available at compile time.
#include "mnist/kernels.hpp"

namespace mnist {

void matmul_avx2(const float* A, const float* B, float* C,
                 std::size_t M, std::size_t N, std::size_t K) {
    matmul_naive(A, B, C, M, N, K);
}

void matmul_nt_avx2(const float* A, const float* B, float* C,
                    std::size_t M, std::size_t N, std::size_t K) {
    matmul_nt_naive(A, B, C, M, N, K);
}

void matmul_tn_avx2(const float* A, const float* B, float* C,
                    std::size_t M, std::size_t N, std::size_t K) {
    matmul_tn_naive(A, B, C, M, N, K);
}

}  // namespace mnist
#endif
