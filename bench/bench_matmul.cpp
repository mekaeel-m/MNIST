#include <chrono>
#include <cstdio>
#include <vector>

#include "mnist/kernels.hpp"

using KernelFn = void (*)(const float*, const float*, float*,
                          std::size_t, std::size_t, std::size_t);

static double bench(KernelFn fn,
                    const float* A, const float* B, float* C,
                    std::size_t M, std::size_t N, std::size_t K,
                    int reps) {
    // One warm-up call so caches & branch predictors are primed.
    fn(A, B, C, M, N, K);
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; ++i) fn(A, B, C, M, N, K);
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count() / reps;
}

// GFLOPS for an [M,K]*[K,N] matmul = 2*M*N*K FLOPs / time_in_seconds.
static double gflops(std::size_t M, std::size_t N, std::size_t K, double ms) {
    double flops = 2.0 * double(M) * double(N) * double(K);
    return flops / (ms * 1e6);
}

static void run_pair(const char* label,
                     std::size_t M, std::size_t N, std::size_t K,
                     int reps,
                     KernelFn naive_fn, KernelFn avx2_fn,
                     std::size_t b_rows, std::size_t b_cols) {
    std::vector<float> A(M * K, 0.5f);
    std::vector<float> B(b_rows * b_cols, 0.3f);
    std::vector<float> C(M * N, 0.0f);

    double t_naive = bench(naive_fn, A.data(), B.data(), C.data(), M, N, K, reps);
    double t_avx2  = bench(avx2_fn,  A.data(), B.data(), C.data(), M, N, K, reps);

    std::printf("%-12s M=%4zu N=%4zu K=%4zu  |  naive %7.3f ms (%5.2f GF/s)  |  avx2 %7.3f ms (%5.2f GF/s)  |  %.2fx\n",
                label, M, N, K,
                t_naive, gflops(M, N, K, t_naive),
                t_avx2,  gflops(M, N, K, t_avx2),
                t_naive / t_avx2);
}

int main() {
    std::printf("Matmul micro-bench. Each line is one shape; 2 calls per row (naive vs avx2).\n");
    std::printf("Shapes track the Linear layers in our MLP: batch=64 forward + the\n");
    std::printf("training-time eval (batch=10000) full-test-set forward.\n\n");

    // ---- Standard matmul C = A @ B  ------------------------------------------
    // B layout: [K, N] row-major. Inner loop is contiguous over N — autovec friendly.
    std::printf("== matmul (B is [K,N]) ==\n");
    run_pair("layer1-fwd",  64,  256,  784, 200, mnist::matmul_naive, mnist::matmul_avx2,  784, 256);
    run_pair("layer2-fwd",  64,  128,  256, 400, mnist::matmul_naive, mnist::matmul_avx2,  256, 128);
    run_pair("layer3-fwd",  64,   10,  128, 800, mnist::matmul_naive, mnist::matmul_avx2,  128,  10);
    run_pair("eval-l1",  10000,  256,  784,  10, mnist::matmul_naive, mnist::matmul_avx2,  784, 256);

    // ---- NT matmul C = A @ B^T  (B stored [N, K])  --------------------------
    // This is the shape Linear::forward actually uses, since W is stored [out, in].
    std::printf("\n== matmul_nt (B is [N,K], i.e. y = x @ W^T with W stored [out,in]) ==\n");
    run_pair("layer1-fwd",  64,  256,  784, 200, mnist::matmul_nt_naive, mnist::matmul_nt_avx2,  256, 784);
    run_pair("layer2-fwd",  64,  128,  256, 400, mnist::matmul_nt_naive, mnist::matmul_nt_avx2,  128, 256);
    run_pair("layer3-fwd",  64,   10,  128, 800, mnist::matmul_nt_naive, mnist::matmul_nt_avx2,   10, 128);
    run_pair("eval-l1",  10000,  256,  784,  10, mnist::matmul_nt_naive, mnist::matmul_nt_avx2,  256, 784);

    return 0;
}
