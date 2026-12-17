#include "la_control.hpp"
#include <atomic>
#include <mutex>

namespace la {

static std::atomic<bool> g_abort{false};
static std::atomic<int>  g_stage{STAGE_IDLE};
static std::mutex        g_mu;
static std::vector<int32_t> g_ids;
static int g_w = 0, g_h = 0;
static bool g_have = false;

void control_reset() {
    g_abort.store(false);
    g_stage.store(STAGE_IDLE);
    std::lock_guard<std::mutex> lk(g_mu);
    g_ids.clear(); g_w = g_h = 0; g_have = false;
}
void control_request_abort() { g_abort.store(true); }
bool control_aborted() { return g_abort.load(std::memory_order_relaxed); }
void control_set_stage(int s) { g_stage.store(s); }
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

bool control_abort_cb(void*) { return g_abort.load(std::memory_order_relaxed); }

}  // namespace la
