// Host smoke test for the C API the app calls.
//   capi_smoke                       -> control/no-model checks only
//   capi_smoke model.gguf photo.jpg "keys</c>wallet" [mode] [max_side]
//                                    -> full run through la_capi_locate_rgb, like the phone,
//                                       printing live partial boxes, then a cancel test
#include "la_capi.h"
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

extern "C" unsigned char* stbi_load(const char*, int*, int*, int*, int);   // from image_io.cpp
extern "C" void stbi_image_free(void*);

static int fails = 0;
#define CHECK(c, msg) do { if (c) std::printf("PASS: %s\n", msg); else { std::printf("FAIL: %s\n", msg); ++fails; } } while (0)

static std::vector<unsigned char> box_resize(const unsigned char* src, int w, int h, int nw, int nh) {
    std::vector<unsigned char> out((size_t)nw * nh * 3);
    for (int y = 0; y < nh; ++y) for (int x = 0; x < nw; ++x) {
        int sx = (int)((x + 0.5) * w / nw), sy = (int)((y + 0.5) * h / nh);
        std::memcpy(&out[((size_t)y * nw + x) * 3], &src[((size_t)sy * w + sx) * 3], 3);
    }
    return out;
}

int main(int argc, char** argv) {
    // Control functions work without a model.
    la_capi_control_reset();
    CHECK(la_capi_stage() == 0 && la_capi_aborted() == 0, "reset -> idle, not aborted");
    la_capi_request_abort();
    CHECK(la_capi_aborted() == 1, "request_abort sets the flag");
    la_capi_control_reset();
    CHECK(la_capi_partial_json(nullptr) == nullptr, "partial_json(NULL) is safe");
    CHECK(la_capi_load("/nonexistent.gguf", 1) == nullptr, "missing model -> NULL");
    {
        char* st = la_capi_stats_json();
        CHECK(st && std::strncmp(st, "{\"ms\":{\"pre\":0,", 15) == 0 && st[std::strlen(st) - 1] == '}', "stats JSON after reset");
        if (st) { std::printf("  %s\n", st); la_capi_free_string(st); }
    }
    if (argc < 4) { std::printf(fails ? "SOME FAILED\n" : "ALL PASSED (no model given)\n"); return fails ? 1 : 0; }

    int mode = argc > 4 ? std::atoi(argv[4]) : 1;
    int max_side = argc > 5 ? std::atoi(argv[5]) : 640;
    la_ctx* ctx = la_capi_load(argv[1], (int)std::thread::hardware_concurrency());
    CHECK(ctx != nullptr, "model loads");
    if (!ctx) return 1;

    int w, h, c;
    unsigned char* px = stbi_load(argv[2], &w, &h, &c, 3);
    if (!px) { std::printf("FAIL: image\n"); return 1; }
    double s = std::min(1.0, (double)max_side / std::max(w, h));
    int nw = std::max(1, (int)std::lround(w * s)), nh = std::max(1, (int)std::lround(h * s));
    auto rgb = box_resize(px, w, h, nw, nh);
    stbi_image_free(px);
    std::string prompt = std::string("Locate all the instances that matches the following description: ") + argv[3] + ".";

    la_capi_control_reset();
    std::atomic<bool> done{false};
    std::thread poll([&] {
        int last_stage = -1; size_t last_len = 0;
        while (!done) {
            int st = la_capi_stage();
            if (st != last_stage) { std::printf("  stage %d\n", st); last_stage = st; }
            char* p = la_capi_partial_json(ctx);
            if (p) { if (std::strlen(p) != last_len) { std::printf("  partial %s\n", p); last_len = std::strlen(p); } la_capi_free_string(p); }
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
        }
    });
    auto t0 = std::chrono::steady_clock::now();
    char* js = la_capi_locate_rgb(ctx, rgb.data(), nw, nh, prompt.c_str(), mode);
    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    done = true; poll.join();
    CHECK(js != nullptr, "locate_rgb returns JSON");
    std::printf("  %dx%d mode=%d %.1fs -> %s\n", nw, nh, mode, secs, js ? js : la_capi_last_error(ctx));
    if (js) la_capi_free_string(js);
    if (char* st = la_capi_stats_json()) { std::printf("  stats %s\n", st); la_capi_free_string(st); }

    // Cancel mid-run: must return promptly with aborted set.
    la_capi_control_reset();
    std::thread killer([] { std::this_thread::sleep_for(std::chrono::milliseconds(1500)); la_capi_request_abort(); });
    t0 = std::chrono::steady_clock::now();
    js = la_capi_locate_rgb(ctx, rgb.data(), nw, nh, prompt.c_str(), mode);
    double csecs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    killer.join();
    CHECK(la_capi_aborted() == 1 && csecs < secs, "cancel stops the run early");
    std::printf("  cancelled after %.1fs\n", csecs);
    if (js) la_capi_free_string(js);
    la_capi_free(ctx);
    std::printf(fails ? "SOME FAILED\n" : "ALL PASSED\n");
    return fails ? 1 : 0;
}
