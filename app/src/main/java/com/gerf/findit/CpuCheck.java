package com.gerf.findit;

import org.json.JSONObject;

/** Asks a tiny baseline library whether this CPU has what the model kernels need. */
final class CpuCheck {
    private static JSONObject cached;

    private static native String features();

    static synchronized JSONObject get() {
        if (cached != null) return cached;
        try {
            System.loadLibrary("findit_cpu");
            cached = new JSONObject(features());
        } catch (Throwable t) {
            cached = new JSONObject();
            try { cached.put("ok", false); cached.put("error", String.valueOf(t.getMessage())); } catch (Exception ignored) { }
        }
        return cached;
    }

    static boolean ok() { return get().optBoolean("ok", false); }

    private CpuCheck() { }
}
