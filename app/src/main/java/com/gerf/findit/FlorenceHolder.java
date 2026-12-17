package com.gerf.findit;

import android.content.Context;

import com.gerf.findit.core.ByteBpeTokenizer;
import com.gerf.findit.core.Florence;

import java.io.File;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;

import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtSession;

/** Florence-2 sessions, loaded on first use and kept while the app lives. */
final class FlorenceHolder {
    private static Florence florence;
    private static OrtSession[] sessions;
    private static int loadedThreads;
    static volatile boolean usedOnce = false;
    static String lastError = "";

    static synchronized Florence peek() { return florence; }

    static synchronized Florence get(Context c, int threads) {
        if (florence != null && threads == loadedThreads) return florence;
        release();
        try {
            OrtEnvironment env = OrtEnvironment.getEnvironment();
            OrtSession.SessionOptions so = new OrtSession.SessionOptions();
            so.setIntraOpNumThreads(threads);
            so.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT);
            File d = Bundles.dir(c, Bundles.FLORENCE);
            String[] names = {"vision_encoder_quantized.onnx", "embed_tokens_quantized.onnx",
                    "encoder_model_quantized.onnx", "decoder_model_merged_quantized.onnx"};
            sessions = new OrtSession[4];
            for (int i = 0; i < 4; i++) {
                long t0 = System.currentTimeMillis();
                sessions[i] = env.createSession(new File(d, names[i]).getPath(), so);
                android.util.Log.i(SelfTest.TAG, "Florence-2 " + names[i] + " loaded in " + (System.currentTimeMillis() - t0) + " ms");
            }
            String tj = new String(Files.readAllBytes(new File(d, "tokenizer.json").toPath()), StandardCharsets.UTF_8);
            florence = new Florence(env, sessions[0], sessions[1], sessions[2], sessions[3], new ByteBpeTokenizer(tj));
            loadedThreads = threads;
            usedOnce = false;
            lastError = "";
            return florence;
        } catch (Throwable t) {
            android.util.Log.e(SelfTest.TAG, "Florence-2 load failed", t);
            lastError = "loading the model: " + SelfTest.describe(t);
            release();
            return null;
        }
    }

    static synchronized void release() {
        florence = null;
        if (sessions != null) for (OrtSession s : sessions) if (s != null) try { s.close(); } catch (Exception ignored) { }
        sessions = null;
    }

    private FlorenceHolder() { }
}
