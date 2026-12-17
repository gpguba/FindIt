package com.gerf.findit;

import android.content.Context;

import com.gerf.findit.core.ClipTokenizer;
import com.gerf.findit.core.YoloeLive;

import java.io.File;
import java.io.InputStream;
import java.util.HashMap;
import java.util.Map;

import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtSession;

/** Process-wide Live-mode models, loaded once and kept while the app lives. */
final class LiveEngine {
    private static YoloeLive yoloe;
    private static String loadedDetector;
    private static OrtSession textSession, detSession;
    static String lastError = "";

    static synchronized YoloeLive get(Context c, boolean small) {
        Bundles.Bundle b = small && Bundles.ready(c, Bundles.LIVE_S) ? Bundles.LIVE_S : Bundles.LIVE;
        String detName = b == Bundles.LIVE_S ? "yoloe-26s-det.onnx" : "yoloe-26n-det.onnx";
        if (yoloe != null && detName.equals(loadedDetector)) return yoloe;
        try {
            OrtEnvironment env = OrtEnvironment.getEnvironment();
            int threads = Math.max(2, Math.min(6, Runtime.getRuntime().availableProcessors() / 2 + 1));
            if (textSession == null) {
                OrtSession.SessionOptions so = new OrtSession.SessionOptions();
                so.setIntraOpNumThreads(threads);
                so.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT);
                textSession = env.createSession(Bundles.file(c, Bundles.LIVE, "mobileclip2-text-int8.onnx").getPath(), so);
            }
            if (detSession != null) { detSession.close(); detSession = null; }
            OrtSession.SessionOptions so = new OrtSession.SessionOptions();
            so.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT);
            try {
                Map<String, String> x = new HashMap<>();
                x.put("intra_op_num_threads", String.valueOf(threads));
                so.addXnnpack(x);
                so.setIntraOpNumThreads(1);
            } catch (Exception e) {
                so.setIntraOpNumThreads(threads);
            }
            File det = new File(Bundles.dir(c, b), detName);
            detSession = env.createSession(det.getPath(), so);
            ClipTokenizer tok;
            // Gzipped vocab, named .bin because the Android build unpacks .gz assets.
            try (InputStream in = c.getAssets().open("clip_bpe_vocab.bin")) { tok = new ClipTokenizer(in); }
            if (yoloe != null) yoloe.close();
            yoloe = new YoloeLive(env, textSession, detSession, tok);
            android.util.Log.i(SelfTest.TAG, "Live models loaded: " + detName + ", " + threads + " threads");
            loadedDetector = detName;
            lastError = "";
            return yoloe;
        } catch (Throwable t) {
            android.util.Log.e(SelfTest.TAG, "Live model load failed", t);
            lastError = "Couldn't load the Live models: " + SelfTest.describe(t);
            yoloe = null; loadedDetector = null;
            return null;
        }
    }

    private LiveEngine() { }
}
