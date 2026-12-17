// JNI bridge between Find It's Java side and locate-anything.cpp's C API.
#include <jni.h>
#include <android/log.h>
#include <sys/stat.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <chrono>

#include "la_capi.h"
#include "ggml.h"

#define TAG "findit"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, TAG, __VA_ARGS__)

static std::string g_load_error;
static double g_load_ms = 0;
static int g_threads = 0;

static std::string jstr(JNIEnv* env, jstring s) {
    if (!s) return "";
    const char* c = env->GetStringUTFChars(s, nullptr);
    std::string out = c ? c : "";
    if (c) env->ReleaseStringUTFChars(s, c);
    return out;
}

// NewStringUTF wants "modified UTF-8" and chokes on 4-byte sequences (emoji),
// which a label can contain because it echoes the user's prompt. Go through
// new String(bytes, UTF_8) instead.
static jstring utf8_to_java(JNIEnv* env, const std::string& s) {
    jbyteArray arr = env->NewByteArray((jsize)s.size());
    env->SetByteArrayRegion(arr, 0, (jsize)s.size(), (const jbyte*)s.data());
    jclass strCls = env->FindClass("java/lang/String");
    jmethodID ctor = env->GetMethodID(strCls, "<init>", "([BLjava/lang/String;)V");
    jstring enc = env->NewStringUTF("UTF-8");
    jstring out = (jstring)env->NewObject(strCls, ctor, arr, enc);
    env->DeleteLocalRef(arr); env->DeleteLocalRef(enc); env->DeleteLocalRef(strCls);
    return out;
}

static void ggml_to_logcat(enum ggml_log_level level, const char* text, void*) {
    int prio = level >= GGML_LOG_LEVEL_ERROR ? ANDROID_LOG_ERROR
             : level >= GGML_LOG_LEVEL_WARN  ? ANDROID_LOG_WARN : ANDROID_LOG_DEBUG;
    __android_log_print(prio, "ggml", "%s", text);
}

extern "C" {

JNIEXPORT jlong JNICALL
Java_com_gerf_findit_Native_load(JNIEnv* env, jclass, jstring jpath, jint threads, jboolean repack, jboolean vitq8) {
    static bool log_set = false;
    if (!log_set) { ggml_log_set(ggml_to_logcat, nullptr); log_set = true; }
    g_load_error.clear();
    std::string path = jstr(env, jpath);

    struct stat st{};
    if (stat(path.c_str(), &st) != 0) { g_load_error = "Model file not found."; return 0; }
    FILE* f = std::fopen(path.c_str(), "rb");
    char magic[4] = {0, 0, 0, 0};
    if (f) { size_t n = std::fread(magic, 1, 4, f); std::fclose(f); if (n != 4) magic[0] = 0; }
    if (std::memcmp(magic, "GGUF", 4) != 0) {
        g_load_error = "That file isn't a GGUF model (or the download is incomplete).";
        return 0;
    }

    if (repack) unsetenv("LA_NO_REPACK"); else setenv("LA_NO_REPACK", "1", 1);
    if (vitq8) setenv("LA_VIT_Q8", "1", 1); else unsetenv("LA_VIT_Q8");
    auto t0 = std::chrono::steady_clock::now();
    la_ctx* ctx = la_capi_load(path.c_str(), threads);
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    if (!ctx) {
        g_load_error = "The model file couldn't be opened. It may be truncated or the wrong model; try downloading it again.";
        return 0;
    }
    g_load_ms = (double)ms;
    g_threads = (int)threads;
    LOGI("model loaded in %lld ms, %d threads", (long long)ms, (int)threads);
    return (jlong)(intptr_t)ctx;
}

JNIEXPORT jstring JNICALL
Java_com_gerf_findit_Native_loadError(JNIEnv* env, jclass) {
    return utf8_to_java(env, g_load_error);
}

JNIEXPORT void JNICALL
Java_com_gerf_findit_Native_free(JNIEnv*, jclass, jlong h) {
    la_capi_free((la_ctx*)(intptr_t)h);
}

// argb: Android Bitmap pixels (0xAARRGGBB). Returns
// {"detections":[...],"ms":N,"cancelled":bool[,"error":"..."]}; boxes in pixels of w x h.
JNIEXPORT jstring JNICALL
Java_com_gerf_findit_Native_locate(JNIEnv* env, jclass, jlong h, jintArray jargb,
                                   jint w, jint hgt, jbyteArray jprompt, jint mode) {
    la_ctx* ctx = (la_ctx*)(intptr_t)h;
    if (!ctx || !jargb || w <= 0 || hgt <= 0)
        return env->NewStringUTF("{\"detections\":[],\"ms\":0,\"cancelled\":false,\"error\":\"bad input\"}");

    std::vector<unsigned char> rgb((size_t)w * hgt * 3);
    {
        jint* px = env->GetIntArrayElements(jargb, nullptr);
        const size_t n = (size_t)w * hgt;
        for (size_t i = 0; i < n; ++i) {
            uint32_t p = (uint32_t)px[i];
            rgb[i * 3 + 0] = (p >> 16) & 0xFF;
            rgb[i * 3 + 1] = (p >> 8) & 0xFF;
            rgb[i * 3 + 2] = p & 0xFF;
        }
        env->ReleaseIntArrayElements(jargb, px, JNI_ABORT);
    }
    // Prompt arrives as real UTF-8 bytes (GetStringUTFChars would give modified UTF-8).
    std::string prompt;
    if (jprompt) {
        jsize n = env->GetArrayLength(jprompt);
        prompt.resize((size_t)n);
        env->GetByteArrayRegion(jprompt, 0, n, (jbyte*)prompt.data());
    }

    // Note: the app calls controlReset() before starting the worker thread, so a
    // Cancel tapped in the first few milliseconds isn't lost.
    auto t0 = std::chrono::steady_clock::now();
    char* js = la_capi_locate_rgb(ctx, rgb.data(), w, hgt, prompt.c_str(), mode);
    long long ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    bool cancelled = la_capi_aborted() != 0;

    std::string body;
    std::string err;
    if (cancelled) {
        // Keep whatever boxes were finished before the stop.
        char* p = la_capi_partial_json(ctx);
        body = p ? p : "{\"detections\":[]}";
        if (p) la_capi_free_string(p);
        if (js) la_capi_free_string(js);
    } else if (js) {
        body = js;
        la_capi_free_string(js);
    } else {
        body = "{\"detections\":[]}";
        err = la_capi_last_error(ctx);
        if (err.empty()) err = "inference failed";
    }
    // body is {"detections":[...]} -> splice extra fields before the final '}'.
    if (!body.empty() && body.back() == '}') body.pop_back();
    char tail[160];
    std::snprintf(tail, sizeof tail, ",\"ms\":%lld,\"cancelled\":%s,\"loadMs\":%.0f,\"threads\":%d",
                  ms, cancelled ? "true" : "false", g_load_ms, g_threads);
    body += tail;
    if (char* st = la_capi_stats_json()) { body += ",\"stats\":"; body += st; la_capi_free_string(st); }
    if (!err.empty()) {
        body += ",\"error\":\"";
        for (char c : err) { if (c == '"' || c == '\\') body += '\\'; if ((unsigned char)c >= 0x20) body += c; }
        body += "\"";
    }
    body += "}";
    return utf8_to_java(env, body);
}

JNIEXPORT void JNICALL
Java_com_gerf_findit_Native_setProfile(JNIEnv*, jclass, jboolean on) { la_capi_set_profile(on ? 1 : 0); }

JNIEXPORT void JNICALL
Java_com_gerf_findit_Native_controlReset(JNIEnv*, jclass) { la_capi_control_reset(); }

JNIEXPORT void JNICALL
Java_com_gerf_findit_Native_abort(JNIEnv*, jclass) { la_capi_request_abort(); }

JNIEXPORT jint JNICALL
Java_com_gerf_findit_Native_stage(JNIEnv*, jclass) { return la_capi_stage(); }

JNIEXPORT jstring JNICALL
Java_com_gerf_findit_Native_partial(JNIEnv* env, jclass, jlong h) {
    char* p = la_capi_partial_json((la_ctx*)(intptr_t)h);
    std::string body = p ? p : "{\"detections\":[]}";
    if (p) la_capi_free_string(p);
    return utf8_to_java(env, body);
}

}  // extern "C"
