// One-off utility: dump the i-th image of an IDX file as a binary PGM (P5).
// Usage:  idx_to_pgm <idx-images-file> <index> <out.pgm>
// Built as part of the project so we can produce a known-label sample for
// the mnist_infer smoke test without depending on Python/imagemagick.

#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

static uint32_t read_be_u32(std::ifstream& in) {
    uint8_t b[4];
    in.read(reinterpret_cast<char*>(b), 4);
    return (uint32_t(b[0]) << 24) | (uint32_t(b[1]) << 16) |
           (uint32_t(b[2]) <<  8) |  uint32_t(b[3]);
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "Usage: %s <idx-images> <index> <out.pgm>\n", argv[0]);
        return 1;
    }
    const char* idx_path = argv[1];
    int         index    = std::atoi(argv[2]);
    const char* out_path = argv[3];

    std::ifstream in(idx_path, std::ios::binary);
    if (!in) { std::fprintf(stderr, "cannot open %s\n", idx_path); return 1; }

    if (read_be_u32(in) != 0x00000803u) {
        std::fprintf(stderr, "not an IDX images file\n"); return 1;
    }
    uint32_t n    = read_be_u32(in);
    uint32_t rows = read_be_u32(in);
    uint32_t cols = read_be_u32(in);
    if (index < 0 || uint32_t(index) >= n) {
        std::fprintf(stderr, "index %d out of [0, %u)\n", index, n);
        return 1;
    }

    in.seekg(static_cast<std::streamoff>(index) * rows * cols, std::ios::cur);
    std::vector<uint8_t> pixels(rows * cols);
    in.read(reinterpret_cast<char*>(pixels.data()),
            static_cast<std::streamsize>(pixels.size()));

    std::ofstream out(out_path, std::ios::binary);
    if (!out) { std::fprintf(stderr, "cannot open %s\n", out_path); return 1; }
    out << "P5\n" << cols << " " << rows << "\n255\n";
    out.write(reinterpret_cast<const char*>(pixels.data()),
              static_cast<std::streamsize>(pixels.size()));
    std::printf("Wrote %ux%u PGM to %s (image %d of %u)\n",
                cols, rows, out_path, index, n);
    return 0;
}
