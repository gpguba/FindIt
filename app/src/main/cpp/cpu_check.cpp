// Built WITHOUT the ARMv8.6 flags used for ggml, in its own tiny library, so the
// app can ask "can this CPU run the model?" before loading libfindit.so at all.
#include <jni.h>
#include <sys/auxv.h>
#include <cstdio>

#ifndef HWCAP_FPHP
#define HWCAP_FPHP    (1 << 9)
#endif
#ifndef HWCAP_ASIMDHP
#define HWCAP_ASIMDHP (1 << 10)
#endif
#ifndef HWCAP_ASIMDDP
#define HWCAP_ASIMDDP (1 << 20)
#endif
#ifndef HWCAP2_I8MM
#define HWCAP2_I8MM   (1 << 13)
#endif
#ifndef HWCAP2_BF16
#define HWCAP2_BF16   (1 << 14)
#endif

extern "C" JNIEXPORT jstring JNICALL
Java_com_gerf_findit_CpuCheck_features(JNIEnv* env, jclass) {
#if defined(__aarch64__)
    unsigned long hw = getauxval(AT_HWCAP), hw2 = getauxval(AT_HWCAP2);
    bool dot  = hw & HWCAP_ASIMDDP;
    bool fp16 = (hw & HWCAP_FPHP) && (hw & HWCAP_ASIMDHP);
    bool i8mm = hw2 & HWCAP2_I8MM;
    bool bf16 = hw2 & HWCAP2_BF16;
#else
    bool dot = false, fp16 = false, i8mm = false, bf16 = false;
#endif
    char buf[160];
    std::snprintf(buf, sizeof buf,
        "{\"ok\":%s,\"dotprod\":%s,\"fp16\":%s,\"i8mm\":%s,\"bf16\":%s}",
        (dot && fp16 && i8mm && bf16) ? "true" : "false",
        dot ? "true" : "false", fp16 ? "true" : "false",
        i8mm ? "true" : "false", bf16 ? "true" : "false");
    return env->NewStringUTF(buf);
}
