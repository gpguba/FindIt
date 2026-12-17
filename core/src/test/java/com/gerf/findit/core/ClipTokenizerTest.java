package com.gerf.findit.core;

import org.json.JSONArray;
import org.json.JSONObject;
import org.junit.Test;

import java.io.InputStream;

import static org.junit.Assert.assertArrayEquals;

public class ClipTokenizerTest {
    /** Matches OpenAI CLIP's tokenize() on the prompts tools/export_live.py recorded. */
    @Test public void matchesPythonClip() throws Exception {
        JSONObject ref = new JSONObject(TestFiles.text("live/live-reference.json"));
        ClipTokenizer t;
        try (InputStream in = getClass().getResourceAsStream("/clip_bpe_vocab.txt.gz")) { t = new ClipTokenizer(in); }
        JSONArray cases = ref.getJSONArray("tokenizer");
        for (int i = 0; i < cases.length(); i++) {
            JSONObject c = cases.getJSONObject(i);
            JSONArray want = c.getJSONArray("ids");
            long[] got = t.tokenize(c.getString("text"));
            long[] exp = new long[ClipTokenizer.CONTEXT];
            for (int k = 0; k < want.length(); k++) exp[k] = want.getLong(k);
            assertArrayEquals("tokens for '" + c.getString("text") + "'", exp, got);
        }
        System.out.println("CLIP tokenizer: " + cases.length() + " prompts identical to Python");
    }
}
