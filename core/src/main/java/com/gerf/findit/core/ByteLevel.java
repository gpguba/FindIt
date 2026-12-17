package com.gerf.findit.core;

/** GPT-2 / CLIP bytes_to_unicode(): a reversible map from bytes to printable characters. */
final class ByteLevel {
    private ByteLevel() { }

    static char[] byteToChar() {
        char[] map = new char[256];
        boolean[] direct = new boolean[256];
        for (int b = '!'; b <= '~'; b++) direct[b] = true;
        for (int b = 0xA1; b <= 0xAC; b++) direct[b] = true;
        for (int b = 0xAE; b <= 0xFF; b++) direct[b] = true;
        int n = 0;
        // bytes_to_unicode lists the direct bytes first, then the rest mapped to 256+n.
        for (int b = 0; b < 256; b++) if (direct[b]) map[b] = (char) b;
        for (int b = 0; b < 256; b++) if (!direct[b]) map[b] = (char) (256 + n++);
        return map;
    }

    /** byteEncoder order used by CLIP's vocab list: values in the order bytes_to_unicode builds them. */
    static char[] vocabOrder() {
        char[] map = byteToChar();
        char[] out = new char[256];
        int k = 0;
        for (int b = 0; b < 256; b++) if (isDirect(b)) out[k++] = map[b];
        for (int b = 0; b < 256; b++) if (!isDirect(b)) out[k++] = map[b];
        return out;
    }

    static boolean isDirect(int b) {
        return (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
    }
}
