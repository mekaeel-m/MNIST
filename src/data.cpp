#include "mnist/data.hpp"

#include <cstdint>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace mnist {

namespace {

// Read a 4-byte big-endian unsigned int from the stream.
uint32_t read_be_u32(std::ifstream& in) {
    uint8_t bytes[4];
    in.read(reinterpret_cast<char*>(bytes), 4);
    if (!in) throw std::runtime_error("unexpected EOF reading u32");
    return (uint32_t(bytes[0]) << 24) |
           (uint32_t(bytes[1]) << 16) |
           (uint32_t(bytes[2]) <<  8) |
           (uint32_t(bytes[3]));
}

void open_or_throw(std::ifstream& in, const std::string& path) {
    in.open(path, std::ios::binary);
    if (!in) {
        std::ostringstream msg;
        msg << "could not open file: " << path;
        throw std::runtime_error(msg.str());
    }
}

}  // namespace

MnistDataset load_mnist(const std::string& idx_images_path,
                        const std::string& idx_labels_path) {
    std::ifstream img_in, lbl_in;
    open_or_throw(img_in, idx_images_path);
    open_or_throw(lbl_in, idx_labels_path);

    // ---- Image header ----
    const uint32_t img_magic = read_be_u32(img_in);
    if (img_magic != 0x00000803) {
        throw std::runtime_error("bad image magic in " + idx_images_path);
    }
    const uint32_t n_images = read_be_u32(img_in);
    const uint32_t rows = read_be_u32(img_in);
    const uint32_t cols = read_be_u32(img_in);
    if (rows != 28 || cols != 28) {
        throw std::runtime_error("expected 28x28 images");
    }

    // ---- Label header ----
    const uint32_t lbl_magic = read_be_u32(lbl_in);
    if (lbl_magic != 0x00000801) {
        throw std::runtime_error("bad label magic in " + idx_labels_path);
    }
    const uint32_t n_labels = read_be_u32(lbl_in);
    if (n_labels != n_images) {
        throw std::runtime_error("image/label count mismatch");
    }

    // ---- Read pixel bytes in bulk, normalize to [0, 1] ----
    const std::size_t pixels_per_image = std::size_t(rows) * cols;  // 784
    Tensor images(n_images, pixels_per_image);

    std::vector<uint8_t> raw(std::size_t(n_images) * pixels_per_image);
    img_in.read(reinterpret_cast<char*>(raw.data()),
                static_cast<std::streamsize>(raw.size()));
    if (!img_in) throw std::runtime_error("short read on image data");

    float* dst = images.data();
    for (std::size_t i = 0; i < raw.size(); ++i) {
        dst[i] = static_cast<float>(raw[i]) / 255.0f;
    }

    // ---- Read labels ----
    std::vector<uint8_t> labels(n_labels);
    lbl_in.read(reinterpret_cast<char*>(labels.data()),
                static_cast<std::streamsize>(labels.size()));
    if (!lbl_in) throw std::runtime_error("short read on label data");

    return MnistDataset{std::move(images), std::move(labels)};
}

}  // namespace mnist
