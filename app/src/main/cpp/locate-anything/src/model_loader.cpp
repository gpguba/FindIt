#include "model_loader.hpp"
#include "common.hpp"
#include "la_gguf_keys.h"
#include "backend.hpp"

#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "la_control.hpp"

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <regex>
#include <thread>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace la {

// Weights read directly on the host via ->data (NOT graph nodes): they produce
// host-computed graph INPUTS and so must stay in CPU/host-accessible memory.
//   - "lm.tok_embd.weight": host row-gather in LMForward::embed_tokens_host.
//   - "vit.pos_emb.weight": host bicubic in VitEncoder::build_patch_pos.
static bool is_host_read_tensor(const std::string& name) {
    return name == "lm.tok_embd.weight" || name == "vit.pos_emb.weight";
}

static uint32_t kv_u32(gguf_context* g, const char* k, uint32_t d=0){
    int64_t id = gguf_find_key(g,k); return id<0 ? d : gguf_get_val_u32(g,id);
}
static float kv_f32(gguf_context* g, const char* k, float d=0){
    int64_t id = gguf_find_key(g,k); return id<0 ? d : gguf_get_val_f32(g,id);
}
static std::vector<int32_t> kv_i32_arr(gguf_context* g, const char* k){
    std::vector<int32_t> out; int64_t id = gguf_find_key(g,k);
    if (id>=0 && gguf_get_arr_type(g,id)==GGUF_TYPE_INT32){
        size_t n = gguf_get_arr_n(g,id);
        const int32_t* a = (const int32_t*)gguf_get_arr_data(g,id);
        out.assign(a, a+n);
    }
    return out;
}

bool ModelLoader::load(const std::string& path){
    load_stats_set(0, 0, 0, 0);     // Find It: per-load facts start fresh
    load_stats_set_vit_q8(0, 0);
    // Find It: metadata only (no_alloc=true); tensor bytes come from an mmap below.
    gguf_init_params p{ /*no_alloc=*/true, /*ctx=*/&ctx_ };
    gguf_ = gguf_init_from_file(path.c_str(), p);
    if (!gguf_) { LA_LOG("gguf_init_from_file failed: %s", path.c_str()); return false; }

    {
        int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) { LA_LOG("open failed: %s", path.c_str()); return false; }
        struct stat st{};
        if (::fstat(fd, &st) != 0 || st.st_size <= 0) { ::close(fd); LA_LOG("fstat failed"); return false; }
        map_size_ = (size_t)st.st_size;
        void* m = ::mmap(nullptr, map_size_, PROT_READ, MAP_SHARED, fd, 0);
        ::close(fd);   // the mapping keeps the file alive
        if (m == MAP_FAILED) { map_ = nullptr; map_size_ = 0; LA_LOG("mmap failed: %s", path.c_str()); return false; }
        map_ = m;
        // Start reading the whole file into the page cache in the background, so
        // the first search doesn't stall on page faults.
        ::madvise(map_, map_size_, MADV_WILLNEED);
        const size_t data_off = gguf_get_data_offset(gguf_);
        const int64_t n = gguf_get_n_tensors(gguf_);
        for (int64_t i = 0; i < n; ++i) {
            const char* nm = gguf_get_tensor_name(gguf_, i);
            ggml_tensor* t = ggml_get_tensor(ctx_, nm);
            if (!t) continue;
            const size_t off = data_off + gguf_get_tensor_offset(gguf_, i);
            const size_t nb  = ggml_nbytes(t);
            if (off + nb > map_size_) {
                LA_LOG("tensor %s runs past the end of the file (truncated download?)", nm);
                return false;
            }
            t->data = (char*)map_ + off;
        }
    }
    cfg_.vit_hidden       = kv_u32(gguf_, LA_KV_VIT_HIDDEN);
    cfg_.vit_n_layers     = kv_u32(gguf_, LA_KV_VIT_N_LAYERS);
    cfg_.vit_n_heads      = kv_u32(gguf_, LA_KV_VIT_N_HEADS);
    cfg_.vit_head_dim     = kv_u32(gguf_, LA_KV_VIT_HEAD_DIM);
    cfg_.vit_intermediate = kv_u32(gguf_, LA_KV_VIT_INTERMEDIATE);
    cfg_.vit_patch        = kv_u32(gguf_, LA_KV_VIT_PATCH);
    cfg_.vit_pos_emb_hw   = kv_u32(gguf_, LA_KV_VIT_POS_EMB_HW);
    cfg_.vit_merge        = kv_i32_arr(gguf_, LA_KV_VIT_MERGE);
    cfg_.vit_rope_theta   = kv_f32(gguf_, LA_KV_VIT_ROPE_THETA, 10000.f);
    cfg_.lm_hidden       = kv_u32(gguf_, LA_KV_LM_HIDDEN);
    cfg_.lm_n_layers     = kv_u32(gguf_, LA_KV_LM_N_LAYERS);
    cfg_.lm_n_heads      = kv_u32(gguf_, LA_KV_LM_N_HEADS);
    cfg_.lm_n_kv_heads   = kv_u32(gguf_, LA_KV_LM_N_KV_HEADS);
    cfg_.lm_head_dim     = kv_u32(gguf_, LA_KV_LM_HEAD_DIM);
    cfg_.lm_intermediate = kv_u32(gguf_, LA_KV_LM_INTERMEDIATE);
    cfg_.lm_vocab        = kv_u32(gguf_, LA_KV_LM_VOCAB);
    cfg_.lm_rope_theta   = kv_f32(gguf_, LA_KV_LM_ROPE_THETA, 1.0e6f);
    cfg_.lm_rms_eps      = kv_f32(gguf_, LA_KV_LM_RMS_EPS, 1.0e-6f);
    cfg_.image_token_id  = kv_u32(gguf_, LA_KV_TOK_IMAGE, 151665);
    const int64_t nt = gguf_get_n_tensors(gguf_);
    for (int64_t i=0;i<nt;++i){
        const char* nm = gguf_get_tensor_name(gguf_, i);
        ggml_tensor* t = ggml_get_tensor(ctx_, nm);
        if (t) tensors_[nm] = t;
    }
    if (!std::getenv("LA_NO_REPACK")) repack_for_cpu();
    if (std::getenv("LA_VIT_Q8")) quantize_vit_q8();
    return cfg_.vit_hidden>0 && cfg_.vit_n_layers>0;
}

// ---- Find It: repack the 4-bit LM weights for this CPU ----
// ggml has faster matmul kernels for Q4_K (8x8 tiles using ARM int8 matrix
// multiply / AVX2), but only for weights that live in its CPU_REPACK buffer,
// which re-lays them out on upload. The mmap'd tensors above don't qualify, so
// copy just the LM matmul weights (~1.7 GB for the q4_k model) into one. Same
// quantised values, so the same results; costs that much RAM and a few seconds.
// These weights are only ever used as ggml_mul_mat src0 (qwen2.cpp, lm.cpp),
// which is the one op the repacked layout supports.
static ggml_backend_buffer_type_t find_repack_buft() {
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!dev) return nullptr;
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    auto get = (ggml_backend_dev_get_extra_bufts_t)
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_get_extra_bufts");
    if (!get) return nullptr;
    for (ggml_backend_buffer_type_t* b = get(dev); b && *b; ++b)
        if (std::strcmp(ggml_backend_buft_name(*b), "CPU_REPACK") == 0) return *b;
    return nullptr;
}

static bool repackable(const std::string& name, const ggml_tensor* t) {
    static const std::regex re(
        "^lm\\.blk\\.[0-9]+\\.(attn_q|attn_k|attn_v|attn_o|ffn_gate|ffn_up|ffn_down)\\.weight$");
    if (!(name == "lm.output.weight" || std::regex_match(name, re))) return false;
    if (t->type != GGML_TYPE_Q4_K || ggml_n_dims(t) != 2 || t->ne[1] % 8 != 0) return false;
    // Mirrors ggml_repack_get_optimal_repack_type() for Q4_K.
    return ggml_cpu_has_avx2() || (ggml_cpu_has_neon() && (ggml_cpu_has_matmul_int8() || ggml_cpu_has_dotprod()));
}

void ModelLoader::repack_for_cpu() {
    auto t0 = std::chrono::steady_clock::now();
    ggml_cpu_init();   // CPU feature flags must be known before choosing kernels
    ggml_backend_buffer_type_t buft = find_repack_buft();
    if (!buft) { LA_LOG("repack: no CPU_REPACK buffer type"); return; }

    std::vector<std::string> names;
    for (auto& kv : tensors_) if (repackable(kv.first, kv.second)) names.push_back(kv.first);
    if (names.empty()) { LA_LOG("repack: nothing to repack (model type not supported)"); return; }

    ggml_init_params ip{ ggml_tensor_overhead() * (names.size() + 1), nullptr, /*no_alloc=*/true };
    repack_ctx_ = ggml_init(ip);
    if (!repack_ctx_) return;
    std::vector<ggml_tensor*> src, dst;
    for (auto& n : names) {
        ggml_tensor* s = tensors_[n];
        ggml_tensor* d = ggml_dup_tensor(repack_ctx_, s);
        ggml_set_name(d, n.c_str());
        src.push_back(s); dst.push_back(d);
    }
    repack_buf_ = ggml_backend_alloc_ctx_tensors_from_buft(repack_ctx_, buft);
    if (!repack_buf_) {
        LA_LOG("repack: couldn't allocate memory; using the weights as they are");
        ggml_free(repack_ctx_); repack_ctx_ = nullptr; return;
    }
    ggml_backend_buffer_set_usage(repack_buf_, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    for (ggml_tensor* d : dst) {
        if (!d->extra) {   // ggml found no kernel for it after all: back out entirely
            LA_LOG("repack: no kernel for %s; using the weights as they are", d->name);
            ggml_backend_buffer_free(repack_buf_); repack_buf_ = nullptr;
            ggml_free(repack_ctx_); repack_ctx_ = nullptr; return;
        }
    }
    // Repack in parallel: tensors are independent.
    std::atomic<size_t> next{0};
    auto work = [&] {
        for (size_t i; (i = next.fetch_add(1)) < dst.size(); )
            ggml_backend_tensor_set(dst[i], src[i]->data, 0, ggml_nbytes(src[i]));
    };
    unsigned nth = std::max(1u, std::min(8u, std::thread::hardware_concurrency()));
    std::vector<std::thread> pool;
    for (unsigned k = 1; k < nth; ++k) pool.emplace_back(work);
    work();
    for (auto& th : pool) th.join();

    double mb = 0;
    for (size_t i = 0; i < dst.size(); ++i) {
        tensors_[names[i]] = dst[i];
        mb += ggml_nbytes(dst[i]) / 1048576.0;
        // The mmap'd copy is no longer read; let the kernel drop those pages.
        uintptr_t a = (uintptr_t)src[i]->data, e = a + ggml_nbytes(src[i]);
        uintptr_t pg = (uintptr_t)sysconf(_SC_PAGESIZE);
        uintptr_t a2 = (a + pg - 1) & ~(pg - 1), e2 = e & ~(pg - 1);
        if (e2 > a2) ::madvise((void*)a2, e2 - a2, MADV_DONTNEED);
    }
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    repacked_ = (int)dst.size();
    LA_LOG("repack: %d tensors, %.0f MB in %.0f ms", repacked_, mb, ms);
    load_stats_set(0, ms, repacked_, mb);
}

ggml_tensor* ModelLoader::tensor(const std::string& name) const {
    auto it = tensors_.find(name);
    return it==tensors_.end() ? nullptr : it->second;
}

bool ModelLoader::kv_str_array(const std::string& key, std::vector<std::string>& out) const {
    if (!gguf_) return false;
    int64_t id = gguf_find_key(gguf_, key.c_str());
    if (id < 0 || gguf_get_kv_type(gguf_, id) != GGUF_TYPE_ARRAY ||
        gguf_get_arr_type(gguf_, id) != GGUF_TYPE_STRING) return false;
    size_t n = gguf_get_arr_n(gguf_, id);
    out.resize(n);
    for (size_t i = 0; i < n; ++i) out[i] = gguf_get_arr_str(gguf_, id, i);
    return true;
}

bool ModelLoader::kv_i32_array(const std::string& key, std::vector<int32_t>& out) const {
    if (!gguf_) return false;
    int64_t id = gguf_find_key(gguf_, key.c_str());
    if (id < 0 || gguf_get_kv_type(gguf_, id) != GGUF_TYPE_ARRAY ||
        gguf_get_arr_type(gguf_, id) != GGUF_TYPE_INT32) return false;
    size_t n = gguf_get_arr_n(gguf_, id);
    const int32_t* a = (const int32_t*)gguf_get_arr_data(gguf_, id);
    out.assign(a, a+n);
    return true;
}

bool ModelLoader::offload_weights(Backend& be){
    // CPU backend: no-op. Graphs keep referencing the gguf host tensors in ctx_
    // directly (zero-copy; the CPU path is byte-identical to before this change).
    if (!be.is_offloading()) return true;
    if (device_ctx_) return true;                       // idempotent
    ggml_backend_t backend = be.handle();
    if (!backend || !ctx_){ LA_LOG("offload_weights: null backend/ctx"); return false; }

    // Mirror every gguf tensor EXCEPT the two host-read tensors into a no_alloc
    // device context, allocate it on the backend, upload the bytes, and repoint
    // tensors_[name] at the device tensor. The host-read tensors stay pointing at
    // the original ctx_ (host) tensors so embed_tokens_host / build_patch_pos can
    // keep reading ->data on the host. ctx_ remains alive as the host source.
    const size_t n = tensors_.size();
    ggml_init_params dp{};
    dp.mem_size  = ggml_tensor_overhead() * (n + 8);
    dp.no_alloc  = true;
    device_ctx_ = ggml_init(dp);
    if (!device_ctx_){ LA_LOG("offload_weights: device ctx init failed"); return false; }

    std::vector<std::pair<ggml_tensor*, const void*>> ups; ups.reserve(n);
    std::unordered_map<std::string, ggml_tensor*> newmap; newmap.reserve(n);
    size_t n_dev = 0;
    for (auto& kv : tensors_) {
        if (is_host_read_tensor(kv.first)) {
            newmap.emplace(kv.first, kv.second);        // keep host tensor as-is
            continue;
        }
        ggml_tensor* s = kv.second;
        ggml_tensor* d = ggml_new_tensor(device_ctx_, s->type, GGML_MAX_DIMS, s->ne);
        ggml_set_name(d, kv.first.c_str());
        newmap.emplace(kv.first, d);
        ups.emplace_back(d, s->data);                   // host source bytes in ctx_
        ++n_dev;
    }
    gpu_buf_ = ggml_backend_alloc_ctx_tensors(device_ctx_, backend);
    if (!gpu_buf_){ LA_LOG("offload_weights: alloc_ctx_tensors failed"); return false; }
    for (auto& pr : ups)
        ggml_backend_tensor_set(pr.first, pr.second, 0, ggml_nbytes(pr.first));
    tensors_.swap(newmap);   // graphs now reference the device-resident weights
    LA_LOG("offload_weights: %zu weights -> %s (2 host-read tensors kept on CPU)",
           n_dev, be.device_name().c_str());
    return true;
}

ModelLoader::~ModelLoader(){
    // Free the device buffer + its metadata ctx BEFORE the host ctx_ (which holds
    // the host-read tensors and the source bytes the device weights were copied from).
    if (gpu_buf_)    ggml_backend_buffer_free(gpu_buf_);
    if (device_ctx_) ggml_free(device_ctx_);
    if (gguf_) gguf_free(gguf_);
    if (ctx_)  ggml_free(ctx_);
    if (q8_buf_) ggml_backend_buffer_free(q8_buf_);
    if (q8_ctx_) ggml_free(q8_ctx_);
    if (repack_buf_) ggml_backend_buffer_free(repack_buf_);
    if (repack_ctx_) ggml_free(repack_ctx_);
    if (map_)  ::munmap(map_, map_size_);
}

// ---- Find It (experimental, opt-in): 8-bit vision encoder ----
// Every LocateAnything GGUF keeps the vision tower in f32. This converts the
// vision matmul weights that can be (row length divisible by 32: wqkv, wo, fc0,
// and the projector) to Q8_0 at load, so they run on the int8 kernels (repacked
// for i8mm where ggml has a kernel). fc1 (rows of 4304) stays f32. Changes the
// numbers slightly, so the app offers it as a setting to compare.
static bool vit_q8_candidate(const std::string& name, const ggml_tensor* t) {
    static const std::regex re("^vit\\.blk\\.[0-9]+\\.(wqkv|wo|fc0)\\.weight$");
    if (!(std::regex_match(name, re) || name == "proj.1.weight" || name == "proj.3.weight")) return false;
    return t->type == GGML_TYPE_F32 && ggml_n_dims(t) == 2 && t->ne[0] % 32 == 0 && t->ne[1] % 4 == 0;
}

static ggml_backend_buffer_t alloc_weights(ggml_context* ctx, ggml_backend_buffer_type_t buft,
                                           const std::vector<ggml_tensor*>& ts) {
    ggml_backend_buffer_t b = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    if (!b) return nullptr;
    if (std::strcmp(ggml_backend_buft_name(buft), "CPU_REPACK") == 0)
        for (ggml_tensor* t : ts) if (!t->extra) { ggml_backend_buffer_free(b); return nullptr; }
    ggml_backend_buffer_set_usage(b, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    return b;
}

void ModelLoader::quantize_vit_q8() {
    auto t0 = std::chrono::steady_clock::now();
    ggml_cpu_init();
    std::vector<std::string> names;
    for (auto& kv : tensors_) if (vit_q8_candidate(kv.first, kv.second)) names.push_back(kv.first);
    if (names.empty()) return;
    ggml_init_params ip{ ggml_tensor_overhead() * (names.size() + 1), nullptr, true };
    q8_ctx_ = ggml_init(ip);
    if (!q8_ctx_) return;
    std::vector<ggml_tensor*> src, dst;
    for (auto& n : names) {
        ggml_tensor* s = tensors_[n];
        ggml_tensor* d = ggml_new_tensor(q8_ctx_, GGML_TYPE_Q8_0, 2, s->ne);
        ggml_set_name(d, n.c_str());
        src.push_back(s); dst.push_back(d);
    }
    // Prefer the repacked (i8mm) layout; fall back to a plain CPU buffer.
    ggml_backend_buffer_type_t rb = find_repack_buft();
    if (rb) q8_buf_ = alloc_weights(q8_ctx_, rb, dst);
    if (!q8_buf_) {
        for (ggml_tensor* d : dst) { d->buffer = nullptr; d->data = nullptr; d->extra = nullptr; }
        q8_buf_ = alloc_weights(q8_ctx_, ggml_backend_cpu_buffer_type(), dst);
    }
    if (!q8_buf_) { LA_LOG("vit q8: allocation failed"); ggml_free(q8_ctx_); q8_ctx_ = nullptr; return; }

    std::atomic<size_t> next{0};
    auto work = [&] {
        std::vector<uint8_t> tmp;
        for (size_t i; (i = next.fetch_add(1)) < dst.size(); ) {
            const int64_t k = src[i]->ne[0], rows = src[i]->ne[1];
            tmp.resize(ggml_row_size(GGML_TYPE_Q8_0, k) * rows);
            ggml_quantize_chunk(GGML_TYPE_Q8_0, (const float*)src[i]->data, tmp.data(), 0, rows, k, nullptr);
            ggml_backend_tensor_set(dst[i], tmp.data(), 0, tmp.size());
        }
    };
    unsigned nth = std::max(1u, std::min(8u, std::thread::hardware_concurrency()));
    std::vector<std::thread> pool;
    for (unsigned k = 1; k < nth; ++k) pool.emplace_back(work);
    work();
    for (auto& th : pool) th.join();

    double mb = 0;
    for (size_t i = 0; i < dst.size(); ++i) { tensors_[names[i]] = dst[i]; mb += ggml_nbytes(dst[i]) / 1048576.0; }
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    LA_LOG("vit q8: %zu tensors, %.0f MB (%s) in %.0f ms", dst.size(), mb,
           ggml_backend_buft_name(ggml_backend_buffer_get_type(q8_buf_)), ms);
    load_stats_set_vit_q8((int)dst.size(), mb);
}

}  // namespace la
