package com.gerf.findit;

import java.nio.ByteBuffer;

/** Native camera-frame conversion (libfindit_cpu, baseline ARM, see cpp/yuv.cpp). */
final class LiveFrames {
    static { System.loadLibrary("findit_cpu"); }

    /**
     * YUV_420_888 planes -> CHW float RGB 0..1, rotated clockwise by `rotation` and
     * letterboxed into ow x oh. lb receives {scale, padX, padY, uprightW, uprightH}.
     */
    static native void yuvToTensor(ByteBuffer y, ByteBuffer u, ByteBuffer v, int w, int h,
                                   int yRow, int uvRow, int uvPix, int rotation,
                                   float[] out, int ow, int oh, float[] lb);

    private LiveFrames() { }
}
