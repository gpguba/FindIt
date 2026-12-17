package com.gerf.findit.core;

/**
 * Pixel helpers shared by the pipelines. Inputs are Android-style ARGB ints
 * (0xAARRGGBB), row-major. The bilinear resize uses pixel-centre mapping and is
 * mirrored exactly by tools/export_live.py, so Java and Python feed the models
 * the same numbers.
 */
public final class ImageOps {
    private ImageOps() { }

    /** Where a letterboxed image sits inside the model input. */
    public static final class Letterbox {
        public final float scale;
        public final int padX, padY, srcW, srcH;
        Letterbox(float scale, int padX, int padY, int srcW, int srcH) {
            this.scale = scale; this.padX = padX; this.padY = padY; this.srcW = srcW; this.srcH = srcH;
        }
        public static Letterbox of(float scale, int padX, int padY, int srcW, int srcH) {
            return new Letterbox(scale, padX, padY, srcW, srcH);
        }
    }

    /**
     * Resizes argb (iw x ih) to (ow x oh) with bilinear filtering and writes it into a
     * CHW float plane set at offset (ox, oy) of a (cw x ch) canvas: out[c][y][x] = f(v),
     * where v is 0..255 and f is (v / 255 - mean[c]) / std[c].
     */
    static void resizeInto(int[] argb, int iw, int ih, int ow, int oh,
                           float[] out, int cw, int ch, int ox, int oy,
                           float[] mean, float[] std) {
        final float sx = (float) iw / ow, sy = (float) ih / oh;
        final int[] x0 = new int[ow], x1 = new int[ow];
        final float[] wx = new float[ow];
        for (int x = 0; x < ow; x++) {
            float fx = (x + 0.5f) * sx - 0.5f;
            if (fx < 0) fx = 0;
            if (fx > iw - 1) fx = iw - 1;
            x0[x] = (int) Math.floor(fx);
            x1[x] = Math.min(x0[x] + 1, iw - 1);
            wx[x] = fx - x0[x];
        }
        final int plane = cw * ch;
        final float inv255 = 1f / 255f;
        for (int y = 0; y < oh; y++) {
            float fy = (y + 0.5f) * sy - 0.5f;
            if (fy < 0) fy = 0;
            if (fy > ih - 1) fy = ih - 1;
            final int y0 = (int) Math.floor(fy), y1 = Math.min(y0 + 1, ih - 1);
            final float wy = fy - y0;
            final int r0 = y0 * iw, r1 = y1 * iw;
            final int dst = (oy + y) * cw + ox;
            for (int x = 0; x < ow; x++) {
                final int a = argb[r0 + x0[x]], b = argb[r0 + x1[x]];
                final int c = argb[r1 + x0[x]], d = argb[r1 + x1[x]];
                final float w = wx[x], iw1 = 1 - w, ih1 = 1 - wy;
                for (int k = 0; k < 3; k++) {
                    final int sh = 16 - 8 * k;   // R, G, B
                    final float top = ((a >> sh) & 255) * iw1 + ((b >> sh) & 255) * w;
                    final float bot = ((c >> sh) & 255) * iw1 + ((d >> sh) & 255) * w;
                    final float v = top * ih1 + bot * wy;
                    out[k * plane + dst + x] = (v * inv255 - mean[k]) / std[k];
                }
            }
        }
    }

    private static final float[] ZERO = {0, 0, 0}, ONE = {1, 1, 1};

    /**
     * Letterboxes argb into a (w x h) CHW float tensor with values 0..1 and grey
     * (114) padding, keeping the aspect ratio. Returns where the image landed.
     */
    public static Letterbox letterbox(int[] argb, int iw, int ih, int w, int h, float[] out) {
        final float s = Math.min((float) w / iw, (float) h / ih);
        final int nw = (int) (iw * s + 0.5f), nh = (int) (ih * s + 0.5f);
        final int px = (w - nw) / 2, py = (h - nh) / 2;
        java.util.Arrays.fill(out, 0, 3 * w * h, 114f / 255f);
        resizeInto(argb, iw, ih, nw, nh, out, w, h, px, py, ZERO, ONE);
        return new Letterbox(s, px, py, iw, ih);
    }

    /** Stretches argb to (w x h) (no aspect kept) as normalised CHW floats. */
    public static void stretchNormalized(int[] argb, int iw, int ih, int w, int h,
                                         float[] mean, float[] std, float[] out) {
        resizeInto(argb, iw, ih, w, h, out, w, h, 0, 0, mean, std);
    }

    /** Raw test image: 4-byte big-endian width, height, then RGB bytes. */
    public static int[] readRawRgb(java.io.InputStream in, int[] wh) throws java.io.IOException {
        java.io.DataInputStream d = new java.io.DataInputStream(new java.io.BufferedInputStream(in));
        final int w = d.readInt(), h = d.readInt();
        final byte[] rgb = new byte[w * h * 3];
        d.readFully(rgb);
        final int[] argb = new int[w * h];
        for (int i = 0; i < w * h; i++) {
            argb[i] = 0xFF000000 | ((rgb[3 * i] & 255) << 16) | ((rgb[3 * i + 1] & 255) << 8) | (rgb[3 * i + 2] & 255);
        }
        wh[0] = w; wh[1] = h;
        return argb;
    }

    public static float iou(float[] a, float[] b) {
        final float x1 = Math.max(a[0], b[0]), y1 = Math.max(a[1], b[1]);
        final float x2 = Math.min(a[2], b[2]), y2 = Math.min(a[3], b[3]);
        final float i = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
        final float u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i;
        return u > 0 ? i / u : 0;
    }
}
