#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "mnist/layers.hpp"
#include "mnist/model.hpp"
#include "mnist/tensor.hpp"

using namespace mnist;

// Load a binary PGM (P5) file as a float32 tensor [1, W*H] normalized [0,1].
// Expects exactly 28x28 pixels.
static Tensor load_pgm(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open: " + path);

    std::string magic;
    in >> magic;
    if (magic != "P5") throw std::runtime_error("not a binary PGM (P5): " + path);

    // Skip whitespace / comments.
    while (in.peek() == '#') {
        std::string line;
        std::getline(in, line);
    }

    int W, H, maxval;
    in >> W >> H >> maxval;
    in.get();  // consume single whitespace after maxval

    if (W != 28 || H != 28)
        throw std::runtime_error("expected 28x28 PGM, got " +
                                 std::to_string(W) + "x" + std::to_string(H));

    std::vector<uint8_t> raw(static_cast<std::size_t>(W * H));
    in.read(reinterpret_cast<char*>(raw.data()),
            static_cast<std::streamsize>(raw.size()));
    if (!in) throw std::runtime_error("short read: " + path);

    Tensor t(1, static_cast<std::size_t>(W * H));
    for (std::size_t i = 0; i < raw.size(); ++i)
        t.data()[i] = static_cast<float>(raw[i]) / static_cast<float>(maxval);
    return t;
}

int main(int argc, char** argv) {
    try {
        if (argc < 3) {
            std::fprintf(stderr,
                         "Usage: mnist infer <image.pgm> [weights.bin]\n");
            return 1;
        }
        const char* pgm_path    = argv[2];
        const char* weight_path = (argc > 3) ? argv[3] : "weights.bin";

        // Build the same architecture as train_main.
        Sequential model;
        model.add(std::make_unique<Linear>(784, 256, 1));
        model.add(std::make_unique<ReLU>());
        model.add(std::make_unique<Linear>(256, 128, 2));
        model.add(std::make_unique<ReLU>());
        model.add(std::make_unique<Linear>(128, 10, 3));

        model.load_weights(weight_path);

        Tensor image  = load_pgm(pgm_path);
        Tensor logits = model.forward(image);

        // Compute softmax for display.
        const float* lg = logits.data();
        float mx = *std::max_element(lg, lg + 10);
        std::array<float, 10> probs;
        float sum = 0.0f;
        for (int i = 0; i < 10; ++i) { probs[i] = std::exp(lg[i] - mx); sum += probs[i]; }
        for (int i = 0; i < 10; ++i) probs[i] /= sum;

        // Sort by probability descending.
        std::array<int, 10> order{0,1,2,3,4,5,6,7,8,9};
        std::sort(order.begin(), order.end(),
                  [&](int a, int b){ return probs[a] > probs[b]; });

        std::printf("Top-3 predictions for %s:\n", pgm_path);
        for (int k = 0; k < 3; ++k)
            std::printf("  #%d  digit %d  (%.1f%%)\n",
                        k + 1, order[k], probs[order[k]] * 100.0f);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
