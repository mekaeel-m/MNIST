#include "mnist/model.hpp"

#include <fstream>
#include <stdexcept>

namespace mnist {

Tensor Sequential::forward(const Tensor& x) {
    Tensor out = x.clone();
    for (auto& layer : layers_)
        out = layer->forward(out);
    return out;
}

void Sequential::backward(const Tensor& dLoss) {
    Tensor grad = dLoss.clone();
    for (auto it = layers_.rbegin(); it != layers_.rend(); ++it)
        grad = (*it)->backward(grad);
}

void Sequential::parameters(std::vector<Tensor*>& params,
                            std::vector<Tensor*>& grads) {
    for (auto& layer : layers_)
        layer->parameters(params, grads);
}

void Sequential::save_weights(const std::string& path) const {
    std::vector<Tensor*> params, grads;
    for (auto& layer : layers_) {
        const_cast<Layer*>(layer.get())->parameters(params, grads);
    }
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot open for writing: " + path);
    for (auto* p : params) {
        uint64_t rows = p->rows(), cols = p->cols();
        out.write(reinterpret_cast<const char*>(&rows), sizeof(rows));
        out.write(reinterpret_cast<const char*>(&cols), sizeof(cols));
        out.write(reinterpret_cast<const char*>(p->data()),
                  static_cast<std::streamsize>(p->size() * sizeof(float)));
    }
}

void Sequential::load_weights(const std::string& path) {
    std::vector<Tensor*> params, grads;
    parameters(params, grads);
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open weights: " + path);
    for (auto* p : params) {
        uint64_t rows, cols;
        in.read(reinterpret_cast<char*>(&rows), sizeof(rows));
        in.read(reinterpret_cast<char*>(&cols), sizeof(cols));
        if (!in || rows != p->rows() || cols != p->cols())
            throw std::runtime_error("weights shape mismatch in " + path);
        in.read(reinterpret_cast<char*>(p->data()),
                static_cast<std::streamsize>(p->size() * sizeof(float)));
        if (!in) throw std::runtime_error("short read in " + path);
    }
}

}  // namespace mnist
