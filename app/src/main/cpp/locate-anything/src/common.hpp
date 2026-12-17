#pragma once
#include <cstdio>
// LA_LOG is a preprocessor macro (file-scope, not namespaced).
// Find It: on Android stderr goes nowhere, so log to logcat instead.
#ifdef __ANDROID__
#include <android/log.h>
#define LA_LOG(...) __android_log_print(ANDROID_LOG_INFO, "locate-anything", __VA_ARGS__)
#else
#define LA_LOG(...) do { std::fprintf(stderr, "[la] " __VA_ARGS__); std::fprintf(stderr, "\n"); } while (0)
#endif
