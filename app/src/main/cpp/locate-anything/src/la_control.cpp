#include "la_control.hpp"
#include <atomic>
#include <chrono>
#include <cstdio>
#include <mutex>

namespace la {

static std::atomic<bool> g_abort{false};
static std::atomic<int>  g_stage{STAGE_IDLE};
static std::mutex        g_mu;
static std::vector<int32_t> g_ids;
static int g_w = 0, g_h = 0;
static bool g_have = false;

static double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}
static std::atomic<double> g_stage_t[8];
static std::atomic<long>   g_stat[STAT_COUNT];
static double g_load_ms = 0, g_repack_ms = 0, g_repacked_mb = 0;
static int    g_repacked = 0;

void control_reset() {
    g_abort.store(false);
    g_stage.store(STAGE_IDLE);
    for (auto& t : g_stage_t) t.store(0);
    for (auto& v : g_stat) v.store(0);
    std::lock_guard<std::mutex> lk(g_mu);
    g_ids.clear(); g_w = g_h = 0; g_have = false;
}
void control_request_abort() { g_abort.store(true); }
bool control_aborted() { return g_abort.load(std::memory_order_relaxed); }
void control_set_stage(int s) {
    if (s >= 0 && s < 8 && g_stage_t[s].load() == 0) g_stage_t[s].store(now_ms());
    g_stage.store(s);
}
int  control_stage() { return g_stage.load(); }

void partial_begin(int img_w, int img_h) {
    std::lock_guard<std::mutex> lk(g_mu);
    g_ids.clear(); g_w = img_w; g_h = img_h; g_have = true;
}
void partial_set(const int32_t* ids, size_t n) {
    std::lock_guard<std::mutex> lk(g_mu);
    if (!g_have) return;
    g_ids.assign(ids, ids + n);
}
bool partial_get(std::vector<int32_t>& ids, int& img_w, int& img_h) {
    std::lock_guard<std::mutex> lk(g_mu);
    if (!g_have) return false;
    ids = g_ids; img_w = g_w; img_h = g_h;
    return true;
}

void stat_set(int k, long v) { if (k >= 0 && k < STAT_COUNT) g_stat[k].store(v); }
void stat_add(int k, long v) { if (k >= 0 && k < STAT_COUNT) g_stat[k].fetch_add(v); }
void load_stats_set(double load_ms, double repack_ms, int n, double mb) {
    g_load_ms = load_ms; g_repack_ms = repack_ms; g_repacked = n; g_repacked_mb = mb;
}

std::string stats_json() {
    double t[8];
    for (int i = 0; i < 8; ++i) t[i] = g_stage_t[i].load();
    auto span = [&](int a, int b) -> double { return (t[a] > 0 && t[b] >= t[a]) ? t[b] - t[a] : 0.0; };
    char buf[640];
    std::snprintf(buf, sizeof buf,
        "{\"ms\":{\"pre\":%.0f,\"vision\":%.0f,\"project\":%.0f,\"prefill\":%.0f,\"decode\":%.0f},"
        "\"patches\":%ld,\"imgTokens\":%ld,\"promptTokens\":%ld,\"genTokens\":%ld,\"steps\":%ld,"
        "\"maxNew\":%ld,\"mode\":%ld,"
        "\"load\":{\"ms\":%.0f,\"repackMs\":%.0f,\"repacked\":%d,\"repackedMB\":%.0f}}",
        span(STAGE_PREPROCESS, STAGE_VISION), span(STAGE_VISION, STAGE_PROJECT),
        span(STAGE_PROJECT, STAGE_PREFILL), span(STAGE_PREFILL, STAGE_DECODE), span(STAGE_DECODE, STAGE_DONE),
        g_stat[STAT_PATCHES].load(), g_stat[STAT_IMG_TOKENS].load(), g_stat[STAT_PROMPT_TOKENS].load(),
        g_stat[STAT_GEN_TOKENS].load(), g_stat[STAT_STEPS].load(), g_stat[STAT_MAX_NEW].load(),
        g_stat[STAT_MODE].load(), g_load_ms, g_repack_ms, g_repacked, g_repacked_mb);
    return buf;
}

bool control_abort_cb(void*) { return g_abort.load(std::memory_order_relaxed); }

}  // namespace la
