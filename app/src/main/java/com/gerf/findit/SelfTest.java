package com.gerf.findit;

import android.app.Activity;
import android.content.Context;
import android.content.Intent;
import android.provider.Settings;
import android.util.Log;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;

/**
 * End-to-end self-test for the emulator job (.github/workflows/emulator.yml).
 * Runs only when the app is launched over ADB with the "findit.selftest" extra and USB
 * debugging is on. The scripts are APK assets; only the test photo comes from outside
 * (Android/data/com.gerf.findit/files/selftest.jpg), and it's only ever decoded as an image.
 */
final class SelfTest {
    static final String TAG = "FindIt";
    static volatile boolean active = false;
    static boolean started = false;

    static boolean requested(Activity a) {
        Intent i = a.getIntent();
        if (i == null || !i.getBooleanExtra("findit.selftest", false)) return false;
        boolean adb = Settings.Global.getInt(a.getContentResolver(), Settings.Global.ADB_ENABLED, 0) == 1;
        Log.i(TAG, "self-test requested, adb " + adb);
        return adb;
    }

    static File photo(Context c) { return new File(c.getExternalFilesDir(null), "selftest.jpg"); }

    static String asset(Context c, String name) {
        try (InputStream in = c.getAssets().open(name)) {
            ByteArrayOutputStream out = new ByteArrayOutputStream();
            byte[] b = new byte[8192];
            for (int n; (n = in.read(b)) > 0; ) out.write(b, 0, n);
            return out.toString(StandardCharsets.UTF_8.name());
        } catch (Exception e) {
            Log.e(TAG, "self-test asset " + name, e);
            return "";
        }
    }

    /** "ExceptionClass: message (File.java:123)", for error messages people can report. */
    static String describe(Throwable t) {
        Throwable root = t;
        while (root.getCause() != null && root.getCause() != root) root = root.getCause();
        StringBuilder s = new StringBuilder(root.getClass().getSimpleName());
        if (root.getMessage() != null) s.append(": ").append(root.getMessage());
        for (StackTraceElement e : root.getStackTrace()) {
            if (e.getClassName().startsWith("com.gerf.findit")) {
                s.append(" (").append(e.getFileName()).append(':').append(e.getLineNumber()).append(')');
                break;
            }
        }
        return s.toString();
    }

    private SelfTest() { }
}
