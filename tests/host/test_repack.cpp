// Host test for the Find It repack path in ModelLoader: the 4-bit LM weights are
// moved into ggml's CPU_REPACK buffer, only those, and a matmul through them gives
// the same numbers as through the plain mmap'd weights.
// Needs a build where ggml has a Q4_K repack kernel (AVX2 here, NEON+i8mm on phones):
//   cmake -S tests/host -B b -DFINDIT_HOST_NATIVE=ON
#include "model_loader.hpp"
#include "la_gguf_keys.h"
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static int fails = 0;
#define CHECK(c, ...) do { if (c) { std::printf("PASS: "); std::printf(__VA_ARGS__); std::printf("\n"); } \
                           else { std::printf("FAIL: "); std::printf(__VA_ARGS__); std::printf("\n"); ++fails; } } while (0)

static const int K = 512, N_Q = 64, N_OUT = 40, N_OTHER = 32;

static void add_q4k(gguf_context* g, ggml_context* c, const char* name, int k, int n, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.f, 0.5f);
    std::vector<float> w((size_t)k * n);
    for (auto& v : w) v = nd(rng);
    ggml_tensor* t = ggml_new_tensor_2d(c, GGML_TYPE_Q4_K, k, n);
    ggml_set_name(t, name);
    ggml_quantize_chunk(GGML_TYPE_Q4_K, w.data(), t->data, 0, n, k, nullptr);
    gguf_add_tensor(g, t);
}

static void write_fixture(const char* path) {
    ggml_init_params ip{ 64u << 20, nullptr, false };
    ggml_context* c = ggml_init(ip);
    gguf_context* g = gguf_init_empty();
    gguf_set_val_u32(g, LA_KV_VIT_HIDDEN, 1152);
    gguf_set_val_u32(g, LA_KV_VIT_N_LAYERS, 27);
    std::mt19937 rng(42);
    add_q4k(g, c, "lm.blk.0.attn_q.weight", K, N_Q, rng);     // repack
    add_q4k(g, c, "lm.output.weight", K, N_OUT, rng);         // repack
    add_q4k(g, c, "mtp.something.weight", K, N_OTHER, rng);   // not an LM matmul weight: leave alone
    {   // vision weights: wqkv (row 512) converts to q8_0 with LA_VIT_Q8; fc1 (row 4304-like, %32 != 0) never
        std::normal_distribution<float> nd(0.f, 0.05f);
        ggml_tensor* q = ggml_new_tensor_2d(c, GGML_TYPE_F32, K, 96);
        ggml_set_name(q, "vit.blk.0.wqkv.weight");
        for (int64_t i = 0; i < K * 96; ++i) ((float*)q->data)[i] = nd(rng);
        gguf_add_tensor(g, q);
        ggml_tensor* f = ggml_new_tensor_2d(c, GGML_TYPE_F32, 4304, 8);
        ggml_set_name(f, "vit.blk.0.fc1.weight");
        for (int64_t i = 0; i < 4304 * 8; ++i) ((float*)f->data)[i] = nd(rng);
        gguf_add_tensor(g, f);
    }
    ggml_tensor* b = ggml_new_tensor_1d(c, GGML_TYPE_F32, N_Q); // f32: leave alone
    ggml_set_name(b, "lm.blk.0.attn_q.bias");
    for (int i = 0; i < N_Q; ++i) ((float*)b->data)[i] = 0.01f * i;
    gguf_add_tensor(g, b);
    gguf_write_to_file(g, path, false);
    gguf_free(g); ggml_free(c);
}

static std::vector<float> matmul(ggml_tensor* W, const std::vector<float>& x, int ncols) {
    ggml_backend_t be = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(be, 4);
    ggml_init_params ip{ ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true };
    ggml_context* c = ggml_init(ip);
    ggml_tensor* xt = ggml_new_tensor_2d(c, GGML_TYPE_F32, W->ne[0], ncols);
    ggml_tensor* y = ggml_mul_mat(c, W, xt);
    ggml_cgraph* gf = ggml_new_graph(c);
    ggml_build_forward_expand(gf, y);
    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
    ggml_gallocr_alloc_graph(ga, gf);
    ggml_backend_tensor_set(xt, x.data(), 0, ggml_nbytes(xt));
    ggml_backend_graph_compute(be, gf);
    std::vector<float> out((size_t)W->ne[1] * ncols);
    ggml_backend_tensor_get(y, out.data(), 0, ggml_nbytes(y));
    ggml_gallocr_free(ga); ggml_free(c); ggml_backend_free(be);
    return out;
}

static const char* buft_name(const ggml_tensor* t) {
    return t->buffer ? ggml_backend_buft_name(ggml_backend_buffer_get_type(t->buffer)) : "(mmap)";
}

int main(int argc, char** argv) {
    const char* path = argc > 1 ? argv[1] : "repack_fixture.gguf";
    write_fixture(path);

    setenv("LA_NO_REPACK", "1", 1);
    la::ModelLoader plain;
    CHECK(plain.load(path), "plain load");
    unsetenv("LA_NO_REPACK");
    la::ModelLoader rep;
    CHECK(rep.load(path), "repack load");

    CHECK(rep.repacked_tensors() == 2, "exactly the 2 LM matmul weights repacked (got %d)", rep.repacked_tensors());
    CHECK(std::strcmp(buft_name(rep.tensor("lm.blk.0.attn_q.weight")), "CPU_REPACK") == 0,
          "attn_q lives in %s", buft_name(rep.tensor("lm.blk.0.attn_q.weight")));
    CHECK(std::strcmp(buft_name(rep.tensor("lm.output.weight")), "CPU_REPACK") == 0, "lm.output repacked");
    CHECK(rep.tensor("mtp.something.weight")->buffer == nullptr, "non-LM 4-bit tensor left in the mmap");
    CHECK(rep.tensor("lm.blk.0.attn_q.bias")->buffer == nullptr &&
          std::memcmp(rep.tensor("lm.blk.0.attn_q.bias")->data, plain.tensor("lm.blk.0.attn_q.bias")->data, N_Q * 4) == 0,
          "f32 bias untouched");
    CHECK(plain.repacked_tensors() == 0 && plain.tensor("lm.output.weight")->buffer == nullptr, "LA_NO_REPACK keeps mmap");

    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (const char* name : { "lm.blk.0.attn_q.weight", "lm.output.weight" }) {
        for (int ncols : { 1, 3, 6, 16, 37 }) {   // 1 = decode (gemv); 6 = hybrid block; others = prefill (gemm + tail)
            std::vector<float> x((size_t)K * ncols);
            for (auto& v : x) v = nd(rng);
            auto a = matmul(plain.tensor(name), x, ncols);
            auto b = matmul(rep.tensor(name), x, ncols);
            double maxd = 0, maxv = 0;
            for (size_t i = 0; i < a.size(); ++i) { maxd = std::max(maxd, (double)std::fabs(a[i] - b[i])); maxv = std::max(maxv, (double)std::fabs(a[i])); }
            CHECK(maxd <= 1e-4 * maxv + 1e-5, "%s x %d cols: max diff %.2e (max |y| %.1f)", name, ncols, maxd, maxv);
        }
    }
    // ---- 8-bit vision (opt-in) ----
    CHECK(rep.tensor("vit.blk.0.wqkv.weight")->type == GGML_TYPE_F32, "vision weights stay f32 by default");
    setenv("LA_VIT_Q8", "1", 1);
    la::ModelLoader q8;
    CHECK(q8.load(path), "load with LA_VIT_Q8");
    unsetenv("LA_VIT_Q8");
    ggml_tensor* wq = q8.tensor("vit.blk.0.wqkv.weight");
    CHECK(wq->type == GGML_TYPE_Q8_0 && wq->buffer, "wqkv converted to q8_0 (%s)", buft_name(wq));
    CHECK(q8.tensor("vit.blk.0.fc1.weight")->type == GGML_TYPE_F32, "fc1 (row not a multiple of 32) stays f32");
    for (int ncols : { 1, 7, 64 }) {
        std::vector<float> x((size_t)K * ncols);
        for (auto& v : x) v = nd(rng);
        auto a = matmul(plain.tensor("vit.blk.0.wqkv.weight"), x, ncols);
        auto b = matmul(wq, x, ncols);
        double num = 0, den = 0;
        for (size_t i = 0; i < a.size(); ++i) { num += (a[i] - b[i]) * (a[i] - b[i]); den += a[i] * a[i]; }
        double rel = std::sqrt(num / den);
        CHECK(rel < 0.01, "q8_0 vision matmul x %d cols: relative error %.4f vs f32", ncols, rel);
    }
    std::printf(fails ? "SOME FAILED\n" : "ALL PASSED\n");
    return fails ? 1 : 0;
}
