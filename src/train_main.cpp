#include <algorithm>
#include <chrono>
#include <cstdio>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

#include "mnist/data.hpp"
#include "mnist/layers.hpp"
#include "mnist/model.hpp"
#include "mnist/optimizer.hpp"
#include "mnist/tensor.hpp"

using namespace mnist;

static int argmax(const float* row, std::size_t n) {
    return static_cast<int>(std::max_element(row, row + n) - row);
}

static float eval_accuracy(Sequential& model, const MnistDataset& ds) {
    const std::size_t n = ds.images.rows();
    const std::size_t C = 10;
    int correct = 0;
    // Run full dataset in one forward pass to reuse the model graph.
    Tensor logits = model.forward(ds.images);
    for (std::size_t i = 0; i < n; ++i) {
        int pred = argmax(logits.data() + i * C, C);
        if (pred == static_cast<int>(ds.labels[i])) ++correct;
    }
    return static_cast<float>(correct) / static_cast<float>(n);
}

int main(int argc, char** argv) {
    try {
        const char* data_dir   = (argc > 2) ? argv[2] : "data";
        const char* weight_out = (argc > 3) ? argv[3] : "weights.bin";

        char img_path[512], lbl_path[512];
        std::snprintf(img_path, sizeof(img_path),
                      "%s/train-images-idx3-ubyte", data_dir);
        std::snprintf(lbl_path, sizeof(lbl_path),
                      "%s/train-labels-idx1-ubyte", data_dir);
        auto train = load_mnist(img_path, lbl_path);

        std::snprintf(img_path, sizeof(img_path),
                      "%s/t10k-images-idx3-ubyte", data_dir);
        std::snprintf(lbl_path, sizeof(lbl_path),
                      "%s/t10k-labels-idx1-ubyte", data_dir);
        auto test = load_mnist(img_path, lbl_path);

        std::printf("Loaded %zu train / %zu test images\n",
                    train.images.rows(), test.images.rows());

        // --- Build MLP: 784 → 256 → ReLU → 128 → ReLU → 10 ---
        Sequential model;
        model.add(std::make_unique<Linear>(784, 256, 1));
        model.add(std::make_unique<ReLU>());
        model.add(std::make_unique<Linear>(256, 128, 2));
        model.add(std::make_unique<ReLU>());
        model.add(std::make_unique<Linear>(128, 10, 3));

        // The loss layer is separate: it needs label targets per batch.
        SoftmaxCrossEntropy loss_layer;

        SGD optimizer(0.01f, 0.9f);

        std::vector<Tensor*> params, grads;
        model.parameters(params, grads);

        const std::size_t N     = train.images.rows();
        const std::size_t batch = 64;
        const int         epochs = 15;

        std::vector<std::size_t> idx(N);
        std::iota(idx.begin(), idx.end(), 0);
        std::mt19937 rng(42);

        for (int ep = 0; ep < epochs; ++ep) {
            auto t0 = std::chrono::steady_clock::now();
            std::shuffle(idx.begin(), idx.end(), rng);

            float total_loss = 0.0f;
            std::size_t n_batches = 0;

            for (std::size_t start = 0; start + batch <= N; start += batch) {
                // Assemble mini-batch tensor [batch, 784].
                Tensor xb(batch, 784);
                std::vector<uint8_t> yb(batch);
                for (std::size_t i = 0; i < batch; ++i) {
                    std::size_t src = idx[start + i];
                    yb[i] = train.labels[src];
                    const float* src_row = train.images.data() + src * 784;
                    float*       dst_row = xb.data() + i * 784;
                    std::copy(src_row, src_row + 784, dst_row);
                }

                optimizer.zero_grad(grads);

                Tensor logits = model.forward(xb);
                loss_layer.set_targets(yb);
                Tensor loss   = loss_layer.forward(logits);
                total_loss   += loss.data()[0];
                ++n_batches;

                Tensor dLoss(1, 1);
                dLoss.data()[0] = 1.0f;
                Tensor dLogits = loss_layer.backward(dLoss);
                model.backward(dLogits);

                optimizer.step(params, grads);
            }

            auto t1 = std::chrono::steady_clock::now();
            double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

            float test_acc = eval_accuracy(model, test);
            std::printf("epoch %2d | loss %.4f | test acc %.2f%% | %.0f ms\n",
                        ep + 1,
                        total_loss / static_cast<float>(n_batches),
                        test_acc * 100.0f,
                        ms);
        }

        model.save_weights(weight_out);
        std::printf("Weights saved to %s\n", weight_out);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
