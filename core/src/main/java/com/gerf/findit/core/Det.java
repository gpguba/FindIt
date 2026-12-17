package com.gerf.findit.core;

/** One found thing: label, confidence and a box in source-image pixels. */
public final class Det {
    public final String label;
    public final int cls;
    public final float score;
    public final float x1, y1, x2, y2;

    public Det(String label, int cls, float score, float x1, float y1, float x2, float y2) {
        this.label = label; this.cls = cls; this.score = score;
        this.x1 = x1; this.y1 = y1; this.x2 = x2; this.y2 = y2;
    }

    public float[] box() { return new float[]{x1, y1, x2, y2}; }

    @Override public String toString() {
        return String.format(java.util.Locale.US, "%s %.2f [%.0f %.0f %.0f %.0f]", label, score, x1, y1, x2, y2);
    }
}
