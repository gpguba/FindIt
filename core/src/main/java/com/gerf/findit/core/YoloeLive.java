package com.gerf.findit.core;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;

import java.nio.FloatBuffer;
import java.nio.LongBuffer;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Live-mode detector: YOLOE-26 (exported detection-only by tools/export_live.py)
 * plus the MobileCLIP2 text encoder, so any typed object name can be searched for.
 *
 *   setPrompts(["keys", "wallet"])  -> runs the text encoder once (tens of ms)
 *   detect(argb, w, h)              -> one camera frame, boxes in frame pixels
 *
 * The detector input is a portrait 480x640 letterbox; the text slots are fixed at
 * 16 and unused slots are ignored when reading scores.
 */
public final class YoloeLive implements AutoCloseable {
    public static final int H = 640, W = 480, MAXC = 16, DIM = 512;

    private final OrtEnvironment env;
    private final OrtSession text, det;
    private final ClipTokenizer tok;
    private final float[] txt = new float[MAXC * DIM];
    private final float[] chw = new float[3 * W * H];
    private List<String> labels = Collections.emptyList();
    private OnnxTensor txtTensor;

    public float conf = 0.25f, nmsIou = 0.7f;
    public int maxDet = 100;
    /** Timings of the last calls, ms. */
    public double lastPrepMs, lastRunMs, lastPostMs, lastTextMs;

    public YoloeLive(OrtEnvironment env, OrtSession text, OrtSession det, ClipTokenizer tok) {
        this.env = env; this.text = text; this.det = det; this.tok = tok;
    }

    public List<String> labels() { return labels; }

    /** Encodes prompts with the text encoder: raw (L2-normalised) MobileCLIP2 features, [n][512]. */
    public float[][] embed(List<String> prompts) throws OrtException {
        final int n = prompts.size();
        long[] ids = new long[n * ClipTokenizer.CONTEXT];
        for (int i = 0; i < n; i++) System.arraycopy(tok.tokenize(prompts.get(i)), 0, ids, i * ClipTokenizer.CONTEXT, ClipTokenizer.CONTEXT);
        float[][] out = new float[n][DIM];
        try (OnnxTensor t = OnnxTensor.createTensor(env, LongBuffer.wrap(ids), new long[]{n, ClipTokenizer.CONTEXT});
             OrtSession.Result r = text.run(Collections.singletonMap(text.getInputNames().iterator().next(), t))) {
            FloatBuffer fb = ((OnnxTensor) r.get(0)).getFloatBuffer();
            for (int i = 0; i < n; i++) fb.get(out[i]);
        }
        return out;
    }

    /** Sets what to look for (at most 16 names; blanks dropped). */
    public void setPrompts(List<String> prompts) throws OrtException {
        List<String> clean = new ArrayList<>();
        for (String p : prompts) {
            String s = p.trim();
            if (!s.isEmpty() && !clean.contains(s) && clean.size() < MAXC) clean.add(s);
        }
        long t0 = System.nanoTime();
        java.util.Arrays.fill(txt, 0f);
        if (!clean.isEmpty()) {
            float[][] e = embed(clean);
            for (int i = 0; i < e.length; i++) System.arraycopy(e[i], 0, txt, i * DIM, DIM);
        }
        if (txtTensor != null) txtTensor.close();
        txtTensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(txt), new long[]{1, MAXC, DIM});
        labels = Collections.unmodifiableList(clean);
        lastTextMs = (System.nanoTime() - t0) / 1e6;
    }

    /** One frame of ARGB pixels -> detections in frame pixels. */
    public List<Det> detect(int[] argb, int iw, int ih) throws OrtException {
        long t0 = System.nanoTime();
        ImageOps.Letterbox lb = ImageOps.letterbox(argb, iw, ih, W, H, chw);
        lastPrepMs = (System.nanoTime() - t0) / 1e6;
        return detectPrepared(chw, lb);
    }

    /** Input already letterboxed into a [3][640][480] 0..1 tensor (e.g. by native camera code). */
    public List<Det> detectPrepared(float[] input, ImageOps.Letterbox lb) throws OrtException {
        if (labels.isEmpty() || txtTensor == null) return Collections.emptyList();
        long t1 = System.nanoTime();
        float[] out;
        int anchors;
        try (OnnxTensor img = OnnxTensor.createTensor(env, FloatBuffer.wrap(input), new long[]{1, 3, H, W})) {
            Map<String, OnnxTensor> in = new HashMap<>();
            in.put("images", img);
            in.put("txt", txtTensor);
            try (OrtSession.Result r = det.run(in)) {
                OnnxTensor o = (OnnxTensor) r.get(0);
                long[] shape = o.getInfo().getShape();     // [1, A, 4+16]
                anchors = (int) shape[1];
                FloatBuffer fb = o.getFloatBuffer();
                out = new float[fb.remaining()];
                fb.get(out);
            }
        }
        long t2 = System.nanoTime();
        lastRunMs = (t2 - t1) / 1e6;
        List<Det> dets = postprocess(out, anchors, 4 + MAXC, labels, conf, nmsIou, maxDet, lb);
        lastPostMs = (System.nanoTime() - t2) / 1e6;
        return dets;
    }

    /** Same rules as tools/export_live.py postprocess(): best class per anchor, threshold, class-wise NMS. */
    static List<Det> postprocess(float[] out, int anchors, int stride, List<String> labels,
                                 float conf, float nmsIou, int maxDet, ImageOps.Letterbox lb) {
        final int n = labels.size();
        int[] idx = new int[anchors];
        float[] best = new float[anchors];
        int[] cls = new int[anchors];
        int m = 0;
        for (int a = 0; a < anchors; a++) {
            final int o = a * stride + 4;
            int c = 0;
            float s = out[o];
            for (int k = 1; k < n; k++) if (out[o + k] > s) { s = out[o + k]; c = k; }
            if (s >= conf) { idx[m] = a; best[a] = s; cls[a] = c; m++; }
        }
        Integer[] order = new Integer[m];
        for (int i = 0; i < m; i++) order[i] = idx[i];
        java.util.Arrays.sort(order, (x, y) -> Float.compare(best[y], best[x]));   // stable
        List<Det> dets = new ArrayList<>();
        for (int i = 0; i < m && i < 300; i++) {
            final int a = order[i], o = a * stride;
            float x1 = (out[o] - lb.padX) / lb.scale, y1 = (out[o + 1] - lb.padY) / lb.scale;
            float x2 = (out[o + 2] - lb.padX) / lb.scale, y2 = (out[o + 3] - lb.padY) / lb.scale;
            x1 = clamp(x1, lb.srcW); x2 = clamp(x2, lb.srcW); y1 = clamp(y1, lb.srcH); y2 = clamp(y2, lb.srcH);
            float[] b = {x1, y1, x2, y2};
            boolean dup = false;
            for (Det d : dets) if (d.cls == cls[a] && ImageOps.iou(d.box(), b) > nmsIou) { dup = true; break; }
            if (dup) continue;
            dets.add(new Det(labels.get(cls[a]), cls[a], best[a], x1, y1, x2, y2));
            if (dets.size() >= maxDet) break;
        }
        return dets;
    }

    private static float clamp(float v, int max) { return v < 0 ? 0 : (v > max ? max : v); }

    @Override public void close() {
        if (txtTensor != null) txtTensor.close();
    }
}
