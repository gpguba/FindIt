package com.gerf.findit.core;

import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtSession;
import org.json.JSONArray;
import org.json.JSONObject;
import org.junit.BeforeClass;
import org.junit.Test;

import java.io.FileInputStream;
import java.io.InputStream;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertTrue;

public class FlorenceTest {
    static Florence f;
    static ByteBpeTokenizer tok;
    static String variant;

    @BeforeClass public static void load() throws Exception {
        variant = System.getenv().getOrDefault("FLORENCE_VARIANT", "quantized");
        String dir = "florence/";
        tok = new ByteBpeTokenizer(TestFiles.text(dir + "tokenizer.json"));
        OrtEnvironment env = OrtEnvironment.getEnvironment();
        OrtSession.SessionOptions so = new OrtSession.SessionOptions();
        so.setIntraOpNumThreads(Runtime.getRuntime().availableProcessors());
        f = new Florence(env,
                env.createSession(TestFiles.need(dir + "vision_encoder_" + variant + ".onnx").getPath(), so),
                env.createSession(TestFiles.need(dir + "embed_tokens_" + variant + ".onnx").getPath(), so),
                env.createSession(TestFiles.need(dir + "encoder_model_" + variant + ".onnx").getPath(), so),
                env.createSession(TestFiles.need(dir + "decoder_model_merged_" + variant + ".onnx").getPath(), so),
                tok);
        System.out.println(f.describe());
        JSONObject pre = new JSONObject(TestFiles.text(dir + "preprocessor_config.json"));
        System.out.println("preprocessor_config: " + pre);
        JSONArray mean = pre.getJSONArray("image_mean"), std = pre.getJSONArray("image_std");
        for (int i = 0; i < 3; i++) {
            assertTrue(Math.abs(mean.getDouble(i) - Florence.MEAN[i]) < 1e-3);
            assertTrue(Math.abs(std.getDouble(i) - Florence.STD[i]) < 1e-3);
        }
    }

    @Test public void tokenizerMatchesHuggingFace() throws Exception {
        JSONArray cases = new JSONArray(TestFiles.text("florence-reference.json"));
        for (int i = 0; i < cases.length(); i++) {
            JSONObject c = cases.getJSONObject(i);
            JSONArray want = c.getJSONArray("ids");
            long[] exp = new long[want.length()];
            for (int k = 0; k < exp.length; k++) exp[k] = want.getLong(k);
            assertArrayEquals("ids for '" + c.getString("text") + "'", exp, tok.encode(c.getString("text")));
            List<Integer> ids = new ArrayList<>();
            for (long v : exp) ids.add((int) v);
            assertTrue("round trip " + c.getString("text"), tok.decode(ids).equals(c.getString("text")));
        }
        System.out.println("Florence tokenizer: " + cases.length() + " prompts identical to tokenizers");
    }

    private static int[] cats(int[] wh) throws Exception {
        try (InputStream in = new FileInputStream(TestFiles.need("live/coco-cats.rgb"))) { return ImageOps.readRawRgb(in, wh); }
    }

    private static Florence.Result run(int[] argb, int[] wh, Florence.Task task, String text) throws Exception {
        List<Integer> partials = new ArrayList<>();
        Florence.Result r = f.run(argb, wh[0], wh[1], task, text, new Florence.Listener() {
            public void onStage(int s) { }
            public void onPartial(List<Det> soFar) { partials.add(soFar.size()); }
            public boolean cancelled() { return false; }
        });
        System.out.printf(Locale.US, "%s [%s] '%s': %s%n  pre %.0f vision %.0f embed %.0f encoder %.0f decode %.0f ms; %d prompt, %d generated tokens, %d steps; partial counts %s%n",
                variant, task, text, r.text, r.msPre, r.msVision, r.msEmbed, r.msEncoder, r.msDecode,
                r.promptTokens, r.genTokens, r.steps, partials);
        for (Det d : r.dets) System.out.println("  " + d);
        return r;
    }

    @Test public void phraseGroundingFindsCatsAndRemotes() throws Exception {
        int[] wh = new int[2];
        int[] argb = cats(wh);
        Florence.Result r = run(argb, wh, Florence.Task.PHRASE_GROUNDING, "cat, remote");
        for (int g = 0; g < TestFiles.GT.length; g++) {
            float best = 0;
            for (Det d : r.dets) if (d.label.toLowerCase(Locale.ROOT).contains(TestFiles.GT_LABELS[g])) best = Math.max(best, ImageOps.iou(TestFiles.GT[g], d.box()));
            System.out.printf("  GT %s %d best IoU %.2f%n", TestFiles.GT_LABELS[g], g, best);
            if (g < 2) assertTrue("finds cat " + g, best > 0.6f);   // cats are big; remotes logged only
        }
    }

    @Test public void objectDetectionNamesTheCats() throws Exception {
        int[] wh = new int[2];
        Florence.Result r = run(cats(wh), wh, Florence.Task.OBJECTS, "");
        boolean cat = false;
        for (Det d : r.dets) cat |= d.label.toLowerCase(Locale.ROOT).contains("cat");
        assertTrue("OD output mentions a cat: " + r.text, cat);
    }

    @Test public void ocrReadsText() throws Exception {
        int[] wh = new int[2];
        int[] argb;
        try (InputStream in = new FileInputStream(TestFiles.need("text-sign.rgb"))) { argb = ImageOps.readRawRgb(in, wh); }
        Florence.Result r = run(argb, wh, Florence.Task.OCR_REGIONS, "");
        String all = r.text.toUpperCase(Locale.ROOT);
        assertTrue("OCR read FIND IT: " + r.text, all.contains("FIND IT"));
        assertTrue("OCR gave regions", !r.dets.isEmpty());
    }
}
