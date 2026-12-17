package com.gerf.findit.core;

import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtSession;
import org.json.JSONArray;
import org.json.JSONObject;
import org.junit.Test;

import java.io.FileInputStream;
import java.io.InputStream;
import java.util.Arrays;
import java.util.List;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;

public class YoloeTest {
    @Test public void sameBoxesAsPythonAndGroundTruth() throws Exception {
        JSONObject ref = new JSONObject(TestFiles.text("live/live-reference.json"));
        int[] wh = new int[2];
        int[] argb;
        try (InputStream in = new FileInputStream(TestFiles.need("live/coco-cats.rgb"))) { argb = ImageOps.readRawRgb(in, wh); }
        ClipTokenizer tok;
        try (InputStream in = getClass().getResourceAsStream("/clip_bpe_vocab.txt.gz")) { tok = new ClipTokenizer(in); }
        OrtEnvironment env = OrtEnvironment.getEnvironment();
        OrtSession.SessionOptions so = new OrtSession.SessionOptions();
        try (OrtSession text = env.createSession(TestFiles.need("live/mobileclip2-text-int8.onnx").getPath(), so)) {
            // Text encoder: int8 ONNX vs the fp32 TorchScript reference.
            YoloeLive probe = new YoloeLive(env, text, null, tok);
            JSONObject fp = ref.getJSONObject("embedFp32");
            float[][] e = probe.embed(Arrays.asList("cat", "remote"));
            for (int i = 0; i < 2; i++) {
                JSONArray r = fp.getJSONArray(i == 0 ? "cat" : "remote");
                double dot = 0, na = 0, nb = 0;
                for (int k = 0; k < r.length(); k++) { double a = e[i][k], b = r.getDouble(k); dot += a * b; na += a * a; nb += b * b; }
                double cos = dot / Math.sqrt(na * nb);
                System.out.printf("text embedding %d cos vs fp32 TorchScript %.4f%n", i, cos);
                assertTrue(cos > 0.98);
            }
            JSONObject models = ref.getJSONObject("models");
            for (String name : models.keySet()) {
                JSONObject m = models.getJSONObject(name);
                try (OrtSession det = env.createSession(TestFiles.need("live/" + name).getPath(), so);
                     YoloeLive y = new YoloeLive(env, text, det, tok)) {
                    JSONArray p = m.getJSONArray("prompts");
                    y.setPrompts(Arrays.asList(p.getString(0), p.getString(1)));
                    List<Det> got = y.detect(argb, wh[0], wh[1]);
                    for (int i = 0; i < 3; i++) y.detect(argb, wh[0], wh[1]);   // warm timings
                    System.out.printf("%s: %d boxes, prep %.1f ms, run %.1f ms, post %.1f ms, text %.1f ms%n",
                            name, got.size(), y.lastPrepMs, y.lastRunMs, y.lastPostMs, y.lastTextMs);
                    for (Det d : got) System.out.println("  " + d);
                    JSONArray want = m.getJSONArray("dets");
                    assertEquals(name + " box count vs Python", want.length(), got.size());
                    for (int i = 0; i < want.length(); i++) {
                        JSONObject w = want.getJSONObject(i);
                        JSONArray b = w.getJSONArray("box");
                        float[] wb = {(float) b.getDouble(0), (float) b.getDouble(1), (float) b.getDouble(2), (float) b.getDouble(3)};
                        float bestIou = 0;
                        for (Det d : got) if (d.label.equals(w.getString("label"))) bestIou = Math.max(bestIou, ImageOps.iou(wb, d.box()));
                        assertTrue(name + " matches Python box " + i + " (IoU " + bestIou + ")", bestIou > 0.95f);
                    }
                    int cats = 0, remotes = 0;
                    for (int g = 0; g < TestFiles.GT.length; g++) {
                        float bestIou = 0;
                        for (Det d : got) if (d.label.equals(TestFiles.GT_LABELS[g])) bestIou = Math.max(bestIou, ImageOps.iou(TestFiles.GT[g], d.box()));
                        System.out.printf("  GT %s %d best IoU %.2f%n", TestFiles.GT_LABELS[g], g, bestIou);
                        if (bestIou > 0.6f) { if (g < 2) cats++; else remotes++; }
                    }
                    assertEquals(name + " finds both cats", 2, cats);
                    assertTrue(name + " finds a remote", remotes >= 1);
                }
            }
        }
    }
}
