package com.gerf.findit;

/** JNI entry points into libfindit.so (locate-anything.cpp). Load only after CpuCheck says ok. */
final class Native {
    private static boolean loaded = false;

    static synchronized void ensureLoaded() {
        if (!loaded) { System.loadLibrary("findit"); loaded = true; }
    }

    static synchronized boolean isLoadedSafe() { return loaded; }

    /** Returns a context handle, or 0 (see loadError()). Maps the model file; with repack the
     *  4-bit LM weights are also copied into ggml's faster CPU layout (~1.7 GB RAM, a few seconds).
     *  vitQ8 (experimental) converts most vision-encoder weights to 8-bit. */
    static native long load(String path, int threads, boolean repack, boolean vitQ8);
    /** Per-op timing of the vision / reading graphs on the next searches (slower). */
    static native void setProfile(boolean on);
    static native String loadError();
    static native void free(long ctx);

    /** argb = Bitmap pixels; prompt = UTF-8 bytes; mode 0 hybrid, 1 exact (AR), 2 fast.
     *  Returns {"detections":[{"label","box":[x1,y1,x2,y2]}],"ms","cancelled"[,"error"]} in pixels of w x h. */
    static native String locate(long ctx, int[] argb, int w, int h, byte[] prompt, int mode);

    static native void controlReset();
    static native void abort();
    /** 0 idle, 1 preprocess, 2 vision, 3 project, 4 prefill, 5 decode, 6 done. */
    static native int stage();
    /** Boxes finished so far in the running search, same format as locate(). */
    static native String partial(long ctx);

    private Native() { }
}
