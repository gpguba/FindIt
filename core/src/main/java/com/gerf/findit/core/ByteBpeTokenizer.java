package com.gerf.findit.core;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.ByteArrayOutputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Byte-level BPE (GPT-2 / RoBERTa / BART style) read from a Hugging Face
 * tokenizer.json, as used by Florence-2. Encodes plain prompts as
 * <s> ... </s>; decodes keeping added tokens such as <loc_123>.
 */
public final class ByteBpeTokenizer {
    private static final String W = ByteLevel.WS;
    private static final Pattern GPT2 = Pattern.compile(
            "'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^" + W + "\\p{L}\\p{N}]+|[" + W + "]+(?![^" + W + "])|[" + W + "]+");

    private final Map<String, Integer> vocab = new HashMap<>();
    private final Map<String, Integer> ranks = new HashMap<>();
    private final Map<Integer, String> idToToken = new HashMap<>();
    private final Set<Integer> special = new HashSet<>();
    private final Set<Integer> addedIds = new HashSet<>();
    private final char[] byteToChar = ByteLevel.byteToChar();
    private final int[] charToByte = new int[512];
    private final Map<String, List<Integer>> cache = new HashMap<>();
    private final boolean addPrefixSpace;
    public final int bos, eos, pad;

    public ByteBpeTokenizer(String tokenizerJson) {
        JSONObject root = new JSONObject(tokenizerJson);
        JSONObject model = root.getJSONObject("model");
        JSONObject v = model.getJSONObject("vocab");
        // keys(), not keySet(): Android's org.json only has keySet() as a hidden API.
        for (java.util.Iterator<String> it = v.keys(); it.hasNext(); ) {
            String k = it.next(); int id = v.getInt(k); vocab.put(k, id); idToToken.put(id, k);
        }
        JSONArray merges = model.getJSONArray("merges");
        for (int i = 0; i < merges.length(); i++) {
            Object m = merges.get(i);
            String key = m instanceof JSONArray ? ((JSONArray) m).getString(0) + " " + ((JSONArray) m).getString(1) : (String) m;
            ranks.put(key, i);
        }
        JSONArray added = root.optJSONArray("added_tokens");
        if (added != null) for (int i = 0; i < added.length(); i++) {
            JSONObject a = added.getJSONObject(i);
            int id = a.getInt("id");
            String c = a.getString("content");
            idToToken.put(id, c);
            vocab.put(c, id);
            addedIds.add(id);
            if (a.optBoolean("special", false)) special.add(id);
        }
        boolean prefix = false;
        JSONObject pre = root.optJSONObject("pre_tokenizer");
        if (pre != null) {
            if (pre.has("add_prefix_space")) prefix = pre.optBoolean("add_prefix_space", false);
            JSONArray seq = pre.optJSONArray("pretokenizers");
            if (seq != null) for (int i = 0; i < seq.length(); i++)
                if (seq.getJSONObject(i).has("add_prefix_space")) prefix = seq.getJSONObject(i).optBoolean("add_prefix_space", false);
        }
        addPrefixSpace = prefix;
        java.util.Arrays.fill(charToByte, -1);
        for (int b = 0; b < 256; b++) charToByte[byteToChar[b]] = b;
        bos = idOr("<s>", 0); eos = idOr("</s>", 2); pad = idOr("<pad>", 1);
    }

    private int idOr(String t, int d) { Integer i = vocab.get(t); return i == null ? d : i; }

    public Integer id(String token) { return vocab.get(token); }
    public String token(int id) { return idToToken.get(id); }
    public boolean isSpecial(int id) { return special.contains(id) || id == bos || id == eos || id == pad; }
    public int vocabSize() { int m = 0; for (int k : idToToken.keySet()) m = Math.max(m, k); return m + 1; }

    private List<Integer> bpe(String word) {
        List<Integer> hit = cache.get(word);
        if (hit != null) return hit;
        List<String> parts = new ArrayList<>();
        for (int i = 0; i < word.length(); i++) parts.add(String.valueOf(word.charAt(i)));
        while (parts.size() > 1) {
            int best = Integer.MAX_VALUE, at = -1;
            for (int i = 0; i < parts.size() - 1; i++) {
                Integer r = ranks.get(parts.get(i) + " " + parts.get(i + 1));
                if (r != null && r < best) { best = r; at = i; }
            }
            if (at < 0) break;
            String a = parts.get(at), b = parts.get(at + 1);
            List<String> next = new ArrayList<>(parts.size());
            for (int i = 0; i < parts.size(); ) {
                if (i < parts.size() - 1 && parts.get(i).equals(a) && parts.get(i + 1).equals(b)) { next.add(a + b); i += 2; }
                else { next.add(parts.get(i)); i++; }
            }
            parts = next;
        }
        List<Integer> ids = new ArrayList<>(parts.size());
        for (String p : parts) { Integer id = vocab.get(p); if (id != null) ids.add(id); }
        cache.put(word, ids);
        return ids;
    }

    /** <s> + BPE(text) + </s>. */
    public long[] encode(String text) {
        List<Integer> ids = new ArrayList<>();
        ids.add(bos);
        Matcher m = GPT2.matcher(addPrefixSpace && !text.startsWith(" ") ? " " + text : text);
        while (m.find()) {
            byte[] bytes = m.group().getBytes(StandardCharsets.UTF_8);
            StringBuilder sb = new StringBuilder(bytes.length);
            for (byte b : bytes) sb.append(byteToChar[b & 255]);
            ids.addAll(bpe(sb.toString()));
        }
        ids.add(eos);
        long[] out = new long[ids.size()];
        for (int i = 0; i < out.length; i++) out[i] = ids.get(i);
        return out;
    }

    /** Decodes ids, dropping <s>, </s>, <pad>; added tokens (e.g. <loc_5>) appear verbatim. */
    public String decode(List<Integer> ids) {
        StringBuilder out = new StringBuilder();
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        for (int id : ids) {
            if (id == bos || id == eos || id == pad) continue;
            String t = idToToken.get(id);
            if (t == null) continue;
            if (addedIds.contains(id)) {
                out.append(new String(bytes.toByteArray(), StandardCharsets.UTF_8));
                bytes.reset();
                out.append(t);
            } else {
                for (int i = 0; i < t.length(); i++) {
                    char c = t.charAt(i);
                    int b = c < charToByte.length ? charToByte[c] : -1;
                    if (b >= 0) bytes.write(b);
                }
            }
        }
        out.append(new String(bytes.toByteArray(), StandardCharsets.UTF_8));
        return out.toString();
    }

    public boolean isAdded(int id) { return addedIds.contains(id); }
}
