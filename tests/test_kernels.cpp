#include <gtest/gtest.h>
#include <cmath>
#include <vector>

#include "mnist/kernels.hpp"

static void fill_seq(float* p, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) p[i] = static_cast<float>(i + 1);
}

TEST(KernelsTest, NaiveMatmulIdentity) {
    // A = I (3x3), B = arbitrary (3x2) → C should equal B.
    float A[9] = {1,0,0, 0,1,0, 0,0,1};
    float B[6] = {1,2, 3,4, 5,6};
    float C[6] = {};
    mnist::matmul_naive(A, B, C, 3, 2, 3);
    for (int i = 0; i < 6; ++i) EXPECT_FLOAT_EQ(C[i], B[i]);
}

TEST(KernelsTest, NaiveMatmul2x2) {
    // [1,2;3,4] @ [5,6;7,8] = [19,22;43,50]
    float A[4] = {1,2, 3,4};
    float B[4] = {5,6, 7,8};
    float C[4] = {};
    mnist::matmul_naive(A, B, C, 2, 2, 2);
    EXPECT_FLOAT_EQ(C[0], 19); EXPECT_FLOAT_EQ(C[1], 22);
    EXPECT_FLOAT_EQ(C[2], 43); EXPECT_FLOAT_EQ(C[3], 50);
}

TEST(KernelsTest, NaiveMatmulNT) {
    // A [2,3], B [2,3] → C = A @ B^T [2,2]
    // C[0,0] = dot(A[0,:], B[0,:]) = 1*1+2*2+3*3 = 14
    // C[0,1] = dot(A[0,:], B[1,:]) = 1*4+2*5+3*6 = 32
    float A[6] = {1,2,3, 4,5,6};
    float B[6] = {1,2,3, 4,5,6};
    float C[4] = {};
    mnist::matmul_nt_naive(A, B, C, 2, 2, 3);
    EXPECT_FLOAT_EQ(C[0], 14); EXPECT_FLOAT_EQ(C[1], 32);
    EXPECT_FLOAT_EQ(C[2], 32); EXPECT_FLOAT_EQ(C[3], 77);
}

TEST(KernelsTest, AVX2MatchesNaive) {
    const std::size_t M = 16, N = 32, K = 24;
    std::vector<float> A(M * K), B(K * N), C_ref(M * N, 0), C_avx(M * N, 0);
    fill_seq(A.data(), M * K);
    fill_seq(B.data(), K * N);
    mnist::matmul_naive(A.data(), B.data(), C_ref.data(), M, N, K);
    mnist::matmul_avx2 (A.data(), B.data(), C_avx.data(), M, N, K);
    for (std::size_t i = 0; i < M * N; ++i)
        EXPECT_NEAR(C_avx[i], C_ref[i], std::abs(C_ref[i]) * 1e-4f + 1e-4f);
}

TEST(KernelsTest, AVX2NTMatchesNaive) {
    const std::size_t M = 16, N = 32, K = 24;
    std::vector<float> A(M * K), B(N * K), C_ref(M * N), C_avx(M * N);
    fill_seq(A.data(), M * K);
    fill_seq(B.data(), N * K);
    mnist::matmul_nt_naive(A.data(), B.data(), C_ref.data(), M, N, K);
    mnist::matmul_nt_avx2 (A.data(), B.data(), C_avx.data(), M, N, K);
    for (std::size_t i = 0; i < M * N; ++i)
        EXPECT_NEAR(C_avx[i], C_ref[i], std::abs(C_ref[i]) * 1e-4f + 1e-4f);
}

TEST(KernelsTest, NaiveMatmulTN) {
    // A^T @ B with A stored [K, M] = [3, 2], B stored [K, N] = [3, 2].
    // A^T @ B: C[m, n] = sum_k A[k, m] * B[k, n]
    // A = [[1,2],[3,4],[5,6]] (K=3, M=2)
    // B = [[1,2],[3,4],[5,6]] (K=3, N=2)
    // C[0,0] = 1*1 + 3*3 + 5*5 = 35
    // C[0,1] = 1*2 + 3*4 + 5*6 = 44
    // C[1,0] = 2*1 + 4*3 + 6*5 = 44
    // C[1,1] = 2*2 + 4*4 + 6*6 = 56
    float A[6] = {1,2, 3,4, 5,6};
    float B[6] = {1,2, 3,4, 5,6};
    float C[4] = {};
    mnist::matmul_tn_naive(A, B, C, 2, 2, 3);
    EXPECT_FLOAT_EQ(C[0], 35); EXPECT_FLOAT_EQ(C[1], 44);
    EXPECT_FLOAT_EQ(C[2], 44); EXPECT_FLOAT_EQ(C[3], 56);
}

TEST(KernelsTest, AVX2TNMatchesNaive) {
    const std::size_t M = 16, N = 32, K = 24;
    std::vector<float> A(K * M), B(K * N), C_ref(M * N), C_avx(M * N);
    fill_seq(A.data(), K * M);
    fill_seq(B.data(), K * N);
    mnist::matmul_tn_naive(A.data(), B.data(), C_ref.data(), M, N, K);
    mnist::matmul_tn_avx2 (A.data(), B.data(), C_avx.data(), M, N, K);
    for (std::size_t i = 0; i < M * N; ++i)
        EXPECT_NEAR(C_avx[i], C_ref[i], std::abs(C_ref[i]) * 1e-4f + 1e-4f);
}
