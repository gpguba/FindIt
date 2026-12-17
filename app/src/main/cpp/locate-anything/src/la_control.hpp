#pragma once
// Find It addition: process-wide run control shared by the engine and the app.
//  - abort:   set from any thread; ggml's CPU abort callback and the engine's
//             stage checks read it, so a running locate() stops within one graph node.
//  - stage:   what the engine is doing now, polled by the UI.
//  - partial: the tokens generated so far, so the UI can draw boxes as they appear.
#include <cstdint>
#include <string>
#include <vector>

namespace la {

enum Stage : int {
    STAGE_IDLE = 0,
    STAGE_PREPROCESS = 1,   // resize + patchify
    STAGE_VISION = 2,       // MoonViT encoder
    STAGE_PROJECT = 3,      // vision -> LM projector
    STAGE_PREFILL = 4,      // LM reads the prompt + image tokens
    STAGE_DECODE = 5,       // LM writes boxes
    STAGE_DONE = 6,
};

void control_reset();               // clear abort, stage=IDLE, empty partial
void control_request_abort();
bool control_aborted();
void control_set_stage(int s);
int  control_stage();

// Partial output. The engine records the image size once, then replaces the
// token list after every decode step.
void partial_begin(int img_w, int img_h);
void partial_set(const int32_t* ids, size_t n);
// Copies the current partial tokens + image size. Returns false if none.
bool partial_get(std::vector<int32_t>& ids, int& img_w, int& img_h);

// Find It: per-run statistics (where the time went), reset by control_reset().
// Stage durations come from the control_set_stage() timestamps.
enum StatKey : int {
    STAT_PATCHES = 0,      // ViT patch grid gh*gw
    STAT_IMG_TOKENS,       // LM image tokens after the 2x2 merge
    STAT_PROMPT_TOKENS,    // full prompt incl. image tokens
    STAT_GEN_TOKENS,       // tokens the LM produced
    STAT_STEPS,            // LM forward passes during decode
    STAT_MAX_NEW,          // decode length cap
    STAT_MODE,             // 0 hybrid, 1 exact, 2 fast
    STAT_COUNT
};
void stat_set(int key, long v);
void stat_add(int key, long v);
// Model-load facts that persist across runs (not cleared by control_reset).
void load_stats_set(double load_ms, double repack_ms, int repacked_tensors, double repacked_mb);
// JSON: {"ms":{"pre","vision","project","prefill","decode"},"patches",...,"load":{...}}
std::string stats_json();

// Find It: optional per-op profiling of the vision / project / prefill graphs.
// When on, Backend::compute runs those graphs one node at a time and records
// time and FLOPs per op kind ("MUL_MAT f32", "SOFT_MAX", ...) per stage.
void profile_enable(bool on);
bool profile_enabled();
void profile_add(int stage, const char* key, double ms, double flops);
void load_stats_set_vit_q8(int tensors, double mb);

// ggml_abort_callback-compatible.
bool control_abort_cb(void* data);

}  // namespace la
