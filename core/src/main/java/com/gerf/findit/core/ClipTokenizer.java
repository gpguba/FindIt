package com.gerf.findit.core;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.text.Normalizer;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.zip.GZIPInputStream;

/**
 * OpenAI CLIP's BPE tokenizer (clip/simple_tokenizer.py), which MobileCLIP2's text
 * encoder uses: lower-cased byte-level BPE with an end-of-word marker, wrapped in
 * start/end tokens and padded to 77. ftfy's text repair is reduced to NFC plus
 * straightening curly quotes, which is all it changes for typed prompts.
 */
public final class ClipTokenizer {
    public static final int SOT = 49406, EOT = 49407, CONTEXT = 77;

    private static final Pattern PAT = Pattern.compile(
            "<\\|startoftext\\|>|<\\|endoftext\\|>|'s|'t|'re|'ve|'m|'ll|'d|[\\p{L}]+|[\\p{N}]|[^\\s\\p{L}\\p{N}]+",
            Pattern.CASE_INSENSITIVE | Pattern.UNICODE_CASE | Pattern.UNICODE_CHARACTER_CLASS);
    private static final Pattern WS = Pattern.compile("\\s+", Pattern.UNICODE_CHARACTER_CLASS);

    private final Map<String, Integer> encoder = new HashMap<>();
    private final Map<String, Integer> ranks = new HashMap<>();
    private final char[] byteEncoder = ByteLevel.byteToChar();
    private final Map<String, String> cache = new HashMap<>();

    /** vocab: the gzipped bpe_simple_vocab_16e6.txt shipped with CLIP. */
    public ClipTokenizer(InputStream gzVocab) throws IOException {
        List<String> lines = new ArrayList<>();
        try (BufferedReader r = new BufferedReader(new InputStreamReader(new GZIPInputStream(gzVocab), StandardCharsets.UTF_8))) {
            for (String l; (l = r.readLine()) != null; ) lines.add(l);
        }
        final int nMerges = 49152 - 256 - 2;                  // merges[1 : 49152-256-2+1]
        List<String> vocab = new ArrayList<>(49408);
        final char[] order = ByteLevel.vocabOrder();   // bytes_to_unicode().values() order
        for (char c : order) vocab.add(String.valueOf(c));
        for (char c : order) vocab.add(c + "</w>");
        for (int i = 1; i <= nMerges; i++) {
            String[] p = lines.get(i).split(" ");
            ranks.put(p[0] + " " + p[1], i - 1);
            vocab.add(p[0] + p[1]);
        }
        vocab.add("<|startoftext|>");
        vocab.add("<|endoftext|>");
        for (int i = 0; i < vocab.size(); i++) encoder.put(vocab.get(i), i);
        cache.put("<|startoftext|>", "<|startoftext|>");
        cache.put("<|endoftext|>", "<|endoftext|>");
    }

    static String clean(String text) {
        String t = Normalizer.normalize(text, Normalizer.Form.NFC)
                .replace('\u2018', '\'').replace('\u2019', '\'').replace('\u201C', '"').replace('\u201D', '"')
                .replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", "\"").replace("&#39;", "'");
        t = WS.matcher(t.trim()).replaceAll(" ").trim();
        return t.toLowerCase(Locale.ROOT);
    }

    private String bpe(String token) {
        String hit = cache.get(token);
        if (hit != null) return hit;
        List<String> word = new ArrayList<>();
        final int n = token.length();
        for (int i = 0; i < n; i++) word.add(i == n - 1 ? token.charAt(i) + "</w>" : String.valueOf(token.charAt(i)));
        if (word.size() == 1) { String r = token + "</w>"; cache.put(token, r); return r; }
        while (true) {
            int best = Integer.MAX_VALUE, at = -1;
            for (int i = 0; i < word.size() - 1; i++) {
                Integer r = ranks.get(word.get(i) + " " + word.get(i + 1));
                if (r != null && r < best) { best = r; at = i; }
            }
            if (at < 0) break;
            final String a = word.get(at), b = word.get(at + 1);
            List<String> next = new ArrayList<>(word.size());
            for (int i = 0; i < word.size(); ) {
                if (i < word.size() - 1 && word.get(i).equals(a) && word.get(i + 1).equals(b)) { next.add(a + b); i += 2; }
                else { next.add(word.get(i)); i++; }
            }
            word = next;
            if (word.size() == 1) break;
        }
        String r = String.join(" ", word);
        cache.put(token, r);
        return r;
    }

    public List<Integer> encode(String text) {
        List<Integer> out = new ArrayList<>();
        Matcher m = PAT.matcher(clean(text));
        while (m.find()) {
            byte[] bytes = m.group().getBytes(StandardCharsets.UTF_8);
            StringBuilder sb = new StringBuilder(bytes.length);
            for (byte b : bytes) sb.append(byteEncoder[b & 255]);
            for (String piece : bpe(sb.toString()).split(" ")) {
                Integer id = encoder.get(piece);
                if (id != null) out.add(id);
            }
        }
        return out;
    }

    /** [SOT, ..., EOT] padded with zeros to 77 (truncated with EOT last if longer). */
    public long[] tokenize(String text) {
        List<Integer> ids = encode(text);
        long[] out = new long[CONTEXT];
        out[0] = SOT;
        int n = Math.min(ids.size(), CONTEXT - 2);
        for (int i = 0; i < n; i++) out[1 + i] = ids.get(i);
        out[1 + n] = EOT;
        return out;
    }
}
