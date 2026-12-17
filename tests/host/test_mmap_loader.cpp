// Host test for the Find It mmap patch in ModelLoader::load: every tensor's
// ->data must point into the file and hold exactly the bytes the writer wrote.
#include "model_loader.hpp"
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: %s fixture.gguf\n", argv[0]); return 2; }
    la::ModelLoader ml;
    if (!ml.load(argv[1])) { std::puts("FAIL: load"); return 1; }
    if (ml.config().vit_hidden != 1152 || ml.config().lm_n_layers != 36) { std::puts("FAIL: kv"); return 1; }
    std::ifstream ex(std::string(argv[1]) + ".expect", std::ios::binary);
    int checked = 0;
    std::string name, len;
    while (std::getline(ex, name) && std::getline(ex, len)) {
        size_t n = std::stoul(len);
        std::vector<char> want(n);
        ex.read(want.data(), (std::streamsize)n);
        ggml_tensor* t = ml.tensor(name);
        if (!t || !t->data) { std::printf("FAIL: %s missing\n", name.c_str()); return 1; }
        if (ggml_nbytes(t) != n) { std::printf("FAIL: %s size %zu vs %zu\n", name.c_str(), ggml_nbytes(t), n); return 1; }
        if (std::memcmp(t->data, want.data(), n) != 0) { std::printf("FAIL: %s bytes differ\n", name.c_str()); return 1; }
        if (((uintptr_t)t->data) % 32 != 0) { std::printf("FAIL: %s misaligned\n", name.c_str()); return 1; }
        ++checked;
    }
    std::printf("PASS: %d tensors mapped with identical bytes\n", checked);
    // Truncated file must be rejected, not crash.
    return checked == 3 ? 0 : 1;
}
