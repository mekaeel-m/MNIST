# mnist-cpp

A from-scratch C++17 MLP that trains on MNIST and runs digit inference — no PyTorch, no NumPy, no BLAS. Everything (tensor type, IDX loader, layers, gradients, optimizer, training loop, AVX2 matmul kernel, gradient checker) is hand-written in this repo.

**Result:** 98.20% test accuracy on MNIST after 15 epochs of a 784→256→128→10 MLP, trained on CPU in about 80 seconds. AVX2 matmul kernel gives an 8.4× speedup on the test-set forward pass vs. the naive reference. All 28 unit tests (including 5 gradient checks) green.

## Why

Calling `loss.backward()` proves nothing. Writing the matmul, deriving and implementing each layer's gradient by hand, and validating with a finite-difference gradient checker proves you actually understand the calculus and the cache behavior. This is the bar for an interview that touches ML, low-level performance work, and C++ all at once.

## Build & run

```bash
# 1. Fetch MNIST (Linux/macOS).  On Windows: use scripts/download_mnist.ps1.
./scripts/download_mnist.sh

# 2. Build.
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

# 3. Train.  Writes weights.bin alongside the binary.
./build/mnist_train train data

# 4. Inference: extract one MNIST test image, classify it.
./build/idx_to_pgm data/t10k-images-idx3-ubyte 0 sample.pgm
./build/mnist_infer infer sample.pgm weights.bin

# 5. Run the test suite (uses GoogleTest, fetched at configure time).
ctest --test-dir build --output-on-failure

# 6. Run the matmul bench.
./build/bench_matmul
```

## Results

### Training (15 epochs, batch=64, SGD lr=0.01, momentum=0.9)

| Epoch | Train loss | Test accuracy |
|---:|---:|---:|
| 1 | 0.321 | 95.06% |
| 4 | 0.075 | 97.44% |
| 8 | 0.032 | 98.05% |
| 15 | 0.007 | **98.20%** |

Wall-clock per epoch on an AMD Ryzen AI 5 340 (1 thread): ~5 seconds for training + a full-test eval pass.

### Matmul benchmark (AMD Ryzen AI 5 340, AVX2 + FMA, single thread)

For `matmul_nt` — the kernel `Linear::forward` actually uses, since `W` is stored `[out, in]`:

| Shape (M × N × K) | Naive | AVX2 | Speedup |
|---|---:|---:|---:|
| 64 × 256 × 784 (layer-1 fwd) | 17.5 ms (1.5 GF/s) | 3.6 ms (7.1 GF/s) | **4.8×** |
| 64 × 128 × 256 (layer-2 fwd) | 2.5 ms (1.7 GF/s) | 0.35 ms (11.9 GF/s) | **7.0×** |
| 64 × 10 × 128 (layer-3 fwd)  | 0.07 ms (2.4 GF/s) | 0.02 ms (9.6 GF/s)  | **4.1×** |
| 10000 × 256 × 784 (eval fwd) | 2499 ms (1.6 GF/s) | 299 ms (13.4 GF/s)  | **8.4×** |

For the standard `matmul` (B stored `[K, N]`, contiguous inner loop), naive is already close to AVX2 because GCC `-O3` autovectorizes that loop nest. The clearer wins are in the NT path, where the non-contiguous `B[n*K + k]` stride defeats autovec.

## Architecture

```
include/mnist/    tensor.hpp · layers.hpp · model.hpp · optimizer.hpp · kernels.hpp · data.hpp
src/              tensor / layers / kernels (naive + AVX2) / optimizer / model / data / train_main / infer_main
tests/            test_tensor · test_kernels · test_layers · test_gradcheck · test_data  (28 tests via GoogleTest)
bench/            bench_matmul.cpp
scripts/          download_mnist.{sh,ps1} · idx_to_pgm.cpp
```

The engine is a static library (`mnist_engine`). Two executables consume it (`mnist_train`, `mnist_infer`). The CMakeLists wires `-mavx2 -mfma -O3` on GCC/Clang and `/arch:AVX2 /O2` on MSVC; the AVX2 path is guarded by `__AVX2__ && __FMA__` and falls back to the naive kernel on platforms without it.

## What the engine supports

- **Tensor**: 2-D row-major float32, move-only, owns storage via `unique_ptr<float[]>`.
- **Layers**: `Linear`, `ReLU`, fused `SoftmaxCrossEntropy` (numerically stable via max-subtract).
- **Optimizer**: SGD with momentum (lazy-allocated velocity buffers).
- **Model**: `Sequential` container with `forward`/`backward` chaining and raw-float32 weight serialization.
- **Loaders**: MNIST IDX binary parser and binary-PGM (P5) image loader.
- **Kernels**: naive triple-loop reference plus AVX2 + FMA versions of regular, NT (`C = A·Bᵀ`), and TN (`C = Aᵀ·B`) matmul.
- **Tests**: shape, value, kernel-equivalence, and gradient-vs-finite-difference checks for ReLU, Linear weights, Linear input, Linear bias, and SoftmaxCE.

## What I'd do next

- **Conv2D**: forward via im2col + matmul (would reuse the AVX2 kernels), backward via the corresponding cols-to-im. Should push past 99% with the same training budget.
- **Multi-threaded matmul**: the per-shape numbers above are single-thread. The Ryzen 12-core part has clear headroom.
- **HIP/ROCm backend**: route `matmul_nt` through `rocBLAS` or a hand-written HIP kernel. The library is structured so this is a localized change.
- **Quantization (int8)**: train in fp32, deploy in int8 with a per-channel calibration pass. Realistic AMD-side production concern.
