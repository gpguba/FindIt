#pragma once
// Find It addition: process-wide run control shared by the engine and the app.
//  - abort:   set from any thread; ggml's CPU abort callback and the engine's
//             stage checks read it, so a running locate() stops within one graph node.
//  - stage:   what the engine is doing now, polled by the UI.
//  - partial: the tokens generated so far, so the UI can draw boxes as they appear.
#include <cstdint>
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

// ggml_abort_callback-compatible.
bool control_abort_cb(void* data);

}  // namespace la
