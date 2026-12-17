// Live mode: camera YUV_420_888 frame -> YOLOE input tensor in one pass.
// Rotates to upright, letterboxes into ow x oh (grey 114 padding), converts
// to RGB 0..1, CHW float. Nearest-neighbour sampling: the analysis stream is
// requested at 640x480, which after rotation is exactly the 480x640 model input.
#include <jni.h>
#include <cstdint>
#include <cmath>
#include <algorithm>

static inline float clamp255(float v) { return v < 0 ? 0 : (v > 255 ? 255 : v); }

extern "C" JNIEXPORT void JNICALL
Java_com_gerf_findit_LiveFrames_yuvToTensor(JNIEnv* env, jclass,
        jobject yBuf, jobject uBuf, jobject vBuf,
        jint w, jint h, jint yRow, jint uvRow, jint uvPix, jint rotation,
        jfloatArray jout, jint ow, jint oh, jfloatArray jlb) {
    auto* Y = static_cast<const uint8_t*>(env->GetDirectBufferAddress(yBuf));
    auto* U = static_cast<const uint8_t*>(env->GetDirectBufferAddress(uBuf));
    auto* V = static_cast<const uint8_t*>(env->GetDirectBufferAddress(vBuf));
    if (!Y || !U || !V) return;
    const bool swap = rotation == 90 || rotation == 270;
    const int rw = swap ? h : w, rh = swap ? w : h;               // upright frame size
    const float s = std::min((float) ow / rw, (float) oh / rh);
    const int nw = (int) (rw * s + 0.5f), nh = (int) (rh * s + 0.5f);
    const int px = (ow - nw) / 2, py = (oh - nh) / 2;
    const int plane = ow * oh;

    float* out = static_cast<float*>(env->GetPrimitiveArrayCritical(jout, nullptr));
    if (!out) return;
    const float pad = 114.f / 255.f;
    for (int i = 0; i < 3 * plane; i++) out[i] = pad;
    const float inv = 1.f / s, k = 1.f / 255.f;
    for (int y = 0; y < nh; y++) {
        int ry = (int) ((y + 0.5f) * inv); if (ry >= rh) ry = rh - 1;
        for (int x = 0; x < nw; x++) {
            int rx = (int) ((x + 0.5f) * inv); if (rx >= rw) rx = rw - 1;
            int sx, sy;                                               // sensor coordinates
            switch (rotation) {
                case 90:  sx = ry;          sy = h - 1 - rx; break;
                case 180: sx = w - 1 - rx;  sy = h - 1 - ry; break;
                case 270: sx = w - 1 - ry;  sy = rx;         break;
                default:  sx = rx;          sy = ry;         break;
            }
            const float yy = Y[sy * yRow + sx];
            const int ci = (sy >> 1) * uvRow + (sx >> 1) * uvPix;
            const float u = U[ci] - 128.f, v = V[ci] - 128.f;
            const int o = (py + y) * ow + px + x;
            out[o] = clamp255(yy + 1.402f * v) * k;
            out[plane + o] = clamp255(yy - 0.344136f * u - 0.714136f * v) * k;
            out[2 * plane + o] = clamp255(yy + 1.772f * u) * k;
        }
    }
    env->ReleasePrimitiveArrayCritical(jout, out, 0);

    float lb[5] = {s, (float) px, (float) py, (float) rw, (float) rh};
    env->SetFloatArrayRegion(jlb, 0, 5, lb);
}
