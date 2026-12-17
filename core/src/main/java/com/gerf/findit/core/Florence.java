package com.gerf.findit.core;

import ai.onnxruntime.NodeInfo;
import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OnnxValue;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;
import ai.onnxruntime.TensorInfo;

import java.nio.FloatBuffer;
import java.nio.LongBuffer;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Microsoft Florence-2 (base) on ONNX Runtime, using the onnx-community export:
 * vision_encoder, embed_tokens, encoder_model and decoder_model_merged.
 *
 * Flow (mirrors transformers.js's Florence2ForConditionalGeneration):
 *   image 768x768 -> vision_encoder -> image features [1,577,768]
 *   prompt ids -> embed_tokens; encoder(cat(image, text))
 *   greedy decoding with the merged decoder and its KV cache,
 *   decoder start </s>, forced <s> first, stop at </s>, no repeated 3-grams.
 * Output text like "car<loc_12><loc_40><loc_80><loc_95>" is parsed into boxes;
 * location bins are thousandths of the image ((bin + 0.5) / 1000).
 */
public final class Florence implements AutoCloseable {
    public static final int SIZE = 768;
    public static final float[] MEAN = {0.485f, 0.456f, 0.406f};
    public static final float[] STD = {0.229f, 0.224f, 0.225f};

    public enum Task {
        /** Boxes for the phrases in a caption: "keys, wallet". */
        PHRASE_GROUNDING("Locate the phrases in the caption: %s", 4),
        /** Everything it can name. */
        OBJECTS("Locate the objects with category name in the image.", 4),
        /** One thing, described. */
        OPEN_VOCAB("Locate %s in the image.", 4),
        /** All text with quadrilateral regions. */
        OCR_REGIONS("What is the text in the image, with regions?", 8);

        final String prompt;
        final int locsPerBox;
        Task(String prompt, int locsPerBox) { this.prompt = prompt; this.locsPerBox = locsPerBox; }
        public String prompt(String text) { return prompt.contains("%s") ? String.format(Locale.ROOT, prompt, text) : prompt; }
    }

    public interface Listener {
        /** 1 preprocess, 2 vision, 4 encoder, 5 decoding (same numbers as the LocateAnything engine). */
        void onStage(int stage);
        void onPartial(List<Det> soFar);
        boolean cancelled();
    }

    public static final class Result {
        public List<Det> dets = new ArrayList<>();
        public String text = "";
        public double msPre, msVision, msEmbed, msEncoder, msDecode;
        public int promptTokens, genTokens, steps;
        public boolean cancelled;
    }

    private final OrtEnvironment env;
    private final OrtSession vision, embed, encoder, decoder;
    private final ByteBpeTokenizer tok;
    private final int heads, headDim;
    private final List<String> pastNames = new ArrayList<>();
    private final boolean decoderTakesEmbeds;
    public int maxNewTokens = 1024;

    public Florence(OrtEnvironment env, OrtSession vision, OrtSession embed, OrtSession encoder,
                    OrtSession decoder, ByteBpeTokenizer tok) throws OrtException {
        this.env = env; this.vision = vision; this.embed = embed; this.encoder = encoder; this.decoder = decoder; this.tok = tok;
        int h = 12, d = 64;
        for (Map.Entry<String, NodeInfo> e : decoder.getInputInfo().entrySet()) {
            if (e.getKey().startsWith("past_key_values.")) {
                pastNames.add(e.getKey());
                long[] shape = ((TensorInfo) e.getValue().getInfo()).getShape();   // [batch, heads, seq, dim]
                if (shape.length == 4 && shape[1] > 0) h = (int) shape[1];
                if (shape.length == 4 && shape[3] > 0) d = (int) shape[3];
            }
        }
        heads = h; headDim = d;
        decoderTakesEmbeds = decoder.getInputNames().contains("inputs_embeds");
    }

    /** Input and output names of the four models, for logs and tests. */
    public String describe() throws OrtException {
        return "vision " + vision.getInputNames() + "->" + vision.getOutputNames()
                + "\nembed " + embed.getInputNames() + "->" + embed.getOutputNames()
                + "\nencoder " + encoder.getInputNames() + "->" + encoder.getOutputNames()
                + "\ndecoder " + decoder.getInputNames().size() + " inputs (" + pastNames.size() + " past, heads " + heads
                + ", dim " + headDim + ", embeds " + decoderTakesEmbeds + ") -> " + decoder.getOutputNames().size() + " outputs";
    }

    private float[] embedIds(long[] ids) throws OrtException {
        try (OnnxTensor t = OnnxTensor.createTensor(env, LongBuffer.wrap(ids), new long[]{1, ids.length});
             OrtSession.Result r = embed.run(Collections.singletonMap(embed.getInputNames().iterator().next(), t))) {
            return floats((OnnxTensor) r.get(0));
        }
    }

    private static float[] floats(OnnxTensor t) {
        FloatBuffer fb = t.getFloatBuffer();
        float[] a = new float[fb.remaining()];
        fb.get(a);
        return a;
    }

    public Result run(int[] argb, int iw, int ih, Task task, String text, Listener l) throws OrtException {
        Result res = new Result();
        long t0 = System.nanoTime();
        if (l != null) l.onStage(1);
        float[] px = new float[3 * SIZE * SIZE];
        ImageOps.stretchNormalized(argb, iw, ih, SIZE, SIZE, MEAN, STD, px);
        long t1 = System.nanoTime();
        res.msPre = (t1 - t0) / 1e6;

        if (l != null) l.onStage(2);
        float[] img;
        long[] imgShape;
        try (OnnxTensor t = OnnxTensor.createTensor(env, FloatBuffer.wrap(px), new long[]{1, 3, SIZE, SIZE});
             OrtSession.Result r = vision.run(Collections.singletonMap(vision.getInputNames().iterator().next(), t))) {
            OnnxTensor o = (OnnxTensor) r.get(0);
            imgShape = o.getInfo().getShape();          // [1, 577, 768]
            img = floats(o);
        }
        long t2 = System.nanoTime();
        res.msVision = (t2 - t1) / 1e6;
        if (l != null && l.cancelled()) { res.cancelled = true; return res; }

        if (l != null) l.onStage(4);
        long[] promptIds = tok.encode(task.prompt(text));
        res.promptTokens = promptIds.length;
        float[] txt = embedIds(promptIds);
        final int hidden = (int) imgShape[2], nImg = (int) imgShape[1], seq = nImg + promptIds.length;
        float[] all = new float[seq * hidden];
        System.arraycopy(img, 0, all, 0, img.length);
        System.arraycopy(txt, 0, all, img.length, txt.length);
        long[] mask = new long[seq];
        java.util.Arrays.fill(mask, 1);
        long t3 = System.nanoTime();
        res.msEmbed = (t3 - t2) / 1e6;

        float[] encOut;
        try (OnnxTensor e = OnnxTensor.createTensor(env, FloatBuffer.wrap(all), new long[]{1, seq, hidden});
             OnnxTensor m = OnnxTensor.createTensor(env, LongBuffer.wrap(mask), new long[]{1, seq})) {
            Map<String, OnnxTensor> in = new HashMap<>();
            in.put("inputs_embeds", e);
            in.put("attention_mask", m);
            try (OrtSession.Result r = encoder.run(in)) { encOut = floats((OnnxTensor) r.get(0)); }
        }
        long t4 = System.nanoTime();
        res.msEncoder = (t4 - t3) / 1e6;
        if (l != null && l.cancelled()) { res.cancelled = true; return res; }

        if (l != null) l.onStage(5);
        List<Integer> seqIds = new ArrayList<>();
        seqIds.add(tok.eos);                        // decoder_start_token_id = </s>
        List<Integer> gen = new ArrayList<>();
        OnnxTensor encHidden = OnnxTensor.createTensor(env, FloatBuffer.wrap(encOut), new long[]{1, seq, hidden});
        OnnxTensor encMask = OnnxTensor.createTensor(env, LongBuffer.wrap(mask), new long[]{1, seq});
        OrtSession.Result first = null, prev = null;
        Map<String, OnnxTensor> empties = new HashMap<>();
        int lastBoxCount = 0;
        try {
            for (int step = 0; step < maxNewTokens; step++) {
                if (l != null && l.cancelled()) { res.cancelled = true; break; }
                final int last = seqIds.get(seqIds.size() - 1);
                Map<String, OnnxTensor> in = new HashMap<>();
                List<OnnxTensor> temps = new ArrayList<>();
                OnnxTensor tokIn;
                if (decoderTakesEmbeds) {
                    tokIn = OnnxTensor.createTensor(env, FloatBuffer.wrap(embedIds(new long[]{last})), new long[]{1, 1, hidden});
                    in.put("inputs_embeds", tokIn);
                } else {
                    tokIn = OnnxTensor.createTensor(env, LongBuffer.wrap(new long[]{last}), new long[]{1, 1});
                    in.put("input_ids", tokIn);
                }
                temps.add(tokIn);
                in.put("encoder_hidden_states", encHidden);
                in.put("encoder_attention_mask", encMask);
                for (String name : pastNames) {
                    OnnxTensor v = null;
                    if (step > 0) {
                        String present = name.replace("past_key_values.", "present.");
                        OrtSession.Result src = name.contains(".encoder.") ? first : prev;
                        v = (OnnxTensor) src.get(present).orElse(null);
                    }
                    if (v == null) {
                        v = empties.get(name);
                        if (v == null) {
                            v = OnnxTensor.createTensor(env, FloatBuffer.allocate(0), new long[]{1, heads, 0, headDim});
                            empties.put(name, v);
                        }
                    }
                    in.put(name, v);
                }
                if (decoder.getInputNames().contains("use_cache_branch")) {
                    OnnxTensor b = OnnxTensor.createTensor(env, new boolean[]{step > 0});
                    in.put("use_cache_branch", b);
                    temps.add(b);
                }
                OrtSession.Result r = decoder.run(in);
                for (OnnxTensor t : temps) t.close();
                res.steps++;
                float[] logits = floats((OnnxTensor) r.get("logits").orElse(r.get(0)));
                final int vocab = logits.length;   // [1,1,V]
                int next;
                if (step == 0) {
                    next = tok.bos;                 // forced_bos_token_id
                } else {
                    banRepeatedTrigrams(seqIds, logits, vocab);
                    next = 0;
                    for (int i = 1; i < vocab; i++) if (logits[i] > logits[next]) next = i;
                }
                if (step == 0) first = r;
                else { if (prev != null && prev != first) prev.close(); }
                prev = r;
                seqIds.add(next);
                if (next == tok.eos) break;
                gen.add(next);
                if (l != null) {
                    String tokText = tok.token(next);
                    if (tokText != null && tokText.startsWith("<loc_")) {
                        List<Det> sofar = parse(tok.decode(gen), task, iw, ih);
                        if (sofar.size() != lastBoxCount) { lastBoxCount = sofar.size(); l.onPartial(sofar); }
                    }
                }
            }
        } finally {
            if (prev != null && prev != first) prev.close();
            if (first != null) first.close();
            for (OnnxTensor t : empties.values()) t.close();
            encHidden.close();
            encMask.close();
        }
        res.genTokens = gen.size();
        res.text = tok.decode(gen);
        res.dets = parse(res.text, task, iw, ih);
        res.msDecode = (System.nanoTime() - t4) / 1e6;
        return res;
    }

    /** HF no_repeat_ngram_size=3: forbid a token that would complete a 3-gram already in the sequence. */
    static void banRepeatedTrigrams(List<Integer> ids, float[] logits, int vocab) {
        final int n = ids.size();
        if (n < 2) return;
        final int a = ids.get(n - 2), b = ids.get(n - 1);
        for (int i = 0; i + 2 < n; i++) {
            if (ids.get(i) == a && ids.get(i + 1) == b) {
                int banned = ids.get(i + 2);
                if (banned >= 0 && banned < vocab) logits[banned] = Float.NEGATIVE_INFINITY;
            }
        }
    }

    private static final Pattern LOC = Pattern.compile("<loc_(\\d+)>");

    /**
     * "label<loc_a><loc_b><loc_c><loc_d>[<loc_...> x4]label2<loc_...>" -> boxes in image pixels.
     * For OCR each region is 8 locs (a quadrilateral) and its bounding box is used.
     */
    public static List<Det> parse(String text, Task task, int iw, int ih) {
        List<Det> out = new ArrayList<>();
        Matcher m = LOC.matcher(text);
        String label = "";
        int pos = 0;
        List<Integer> locs = new ArrayList<>();
        Set<String> seen = new HashSet<>();
        while (m.find()) {
            String between = text.substring(pos, m.start());
            if (!between.isEmpty()) {
                if (!between.trim().isEmpty()) label = cleanLabel(between);
                locs.clear();
            }
            locs.add(Integer.parseInt(m.group(1)));
            pos = m.end();
            if (locs.size() == task.locsPerBox) {
                float x1 = Float.MAX_VALUE, y1 = Float.MAX_VALUE, x2 = -1, y2 = -1;
                for (int i = 0; i < locs.size(); i += 2) {
                    float x = (locs.get(i) + 0.5f) / 1000f * iw, y = (locs.get(i + 1) + 0.5f) / 1000f * ih;
                    x1 = Math.min(x1, x); x2 = Math.max(x2, x); y1 = Math.min(y1, y); y2 = Math.max(y2, y);
                }
                String key = label + "|" + locs;
                if (seen.add(key) && x2 > x1 && y2 > y1) out.add(new Det(label, -1, 1f, x1, y1, x2, y2));
                locs.clear();
            }
        }
        return out;
    }

    static String cleanLabel(String s) {
        String t = s.replace("<s>", "").replace("</s>", "").replace("<pad>", "").trim();
        return t;
    }

    @Override public void close() { }
}
