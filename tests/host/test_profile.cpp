// Host test for the Find It per-op profiler in Backend::compute: with profiling on
// and the engine in the vision stage, a graph is run node by node and its ops show
// up in stats_json()["prof"]["2"]; with it off, nothing is recorded. Results match.
#include "backend.hpp"
#include "la_control.hpp"
#include "ggml.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static int fails = 0;
#define CHECK(c, ...) do { if (c) { std::printf("PASS: "); } else { std::printf("FAIL: "); ++fails; } std::printf(__VA_ARGS__); std::printf("\n"); } while (0)

static bool run(la::Backend& be, std::vector<float>& out) {
    static std::vector<float> a(64 * 32), b(64 * 16);
    for (size_t i = 0; i < a.size(); ++i) a[i] = std::sin(0.1f * i);
    for (size_t i = 0; i < b.size(); ++i) b[i] = std::cos(0.07f * i);
    la::GraphInputPool pool;
    return be.compute([&](ggml_context* ctx) -> ggml_tensor* {
        const int64_t an[2] = {64, 32}, bn[2] = {64, 16};
        ggml_tensor* A = be.add_graph_input_nd(ctx, pool, a.data(), an, 2);
        ggml_tensor* B = be.add_graph_input_nd(ctx, pool, b.data(), bn, 2);
        ggml_tensor* s = ggml_mul_mat(ctx, A, B);            // [32,16]
        s = ggml_soft_max(ctx, s);
        return ggml_cont(ctx, ggml_transpose(ctx, s));
    }, out);
}

int main() {
    la::Backend be;
    std::vector<float> plain, prof;

    la::control_reset();
    la::profile_enable(false);
    la::control_set_stage(la::STAGE_VISION);
    CHECK(run(be, plain), "normal run");
    std::string st = la::stats_json();
    CHECK(st.find("\"prof\":{}") != std::string::npos, "nothing recorded when profiling is off");

    la::control_reset();
    la::profile_enable(true);
    la::control_set_stage(la::STAGE_VISION);
    CHECK(run(be, prof), "profiled run");
    st = la::stats_json();
    std::printf("  %s\n", st.c_str() + st.find("\"prof\""));
    CHECK(st.find("\"prof\":{\"2\":[") != std::string::npos, "ops recorded under the vision stage");
    CHECK(st.find("\"MUL_MAT f32\"") != std::string::npos, "matmul keyed by weight type");
    CHECK(st.find("\"SOFT_MAX\"") != std::string::npos, "softmax recorded");
    CHECK(st.find("\"MUL_MAT f32\",") != std::string::npos && st.find(",6.554e-05,1]") != std::string::npos, "matmul FLOPs counted (2*64*32*16 = 65536 = 6.554e-05 GFLOP)");

    la::control_reset();
    la::control_set_stage(la::STAGE_DECODE);
    std::vector<float> dec;
    CHECK(run(be, dec), "decode-stage run");
    CHECK(la::stats_json().find("\"prof\":{}") != std::string::npos, "decode passes are not profiled");
    la::profile_enable(false);

    bool same = plain.size() == prof.size() && std::memcmp(plain.data(), prof.data(), plain.size() * 4) == 0;
    CHECK(same, "node-by-node result identical to the normal run");
    std::printf(fails ? "SOME FAILED\n" : "ALL PASSED\n");
    return fails ? 1 : 0;
}
