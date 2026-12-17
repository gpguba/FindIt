package com.gerf.findit;

import android.app.DownloadManager;
import android.content.Context;
import android.content.SharedPreferences;
import android.database.Cursor;
import android.net.Uri;
import android.os.StatFs;

import org.json.JSONException;
import org.json.JSONObject;

import java.io.File;

/**
 * Multi-file model downloads (DownloadManager, so they survive leaving the app).
 * Each file goes to "<name>.part" and is renamed once the whole bundle is done.
 */
final class Bundles {
    static final class Item {
        final String url, name;
        final long approx;
        Item(String url, String name, long approx) { this.url = url; this.name = name; this.approx = approx; }
    }

    static final class Bundle {
        final String id, title, dir;
        final Item[] items;
        Bundle(String id, String title, String dir, Item... items) { this.id = id; this.title = title; this.dir = dir; this.items = items; }
        long approxBytes() { long t = 0; for (Item i : items) t += i.approx; return t; }
    }

    private static final String HF = "https://huggingface.co/onnx-community/Florence-2-base-ft/resolve/main/";
    private static final String GH = "https://github.com/gpguba/FindIt/releases/download/live-models-v1/";

    /** Florence-2 base, 8-bit ONNX (MIT licence, onnx-community export). */
    static final Bundle FLORENCE = new Bundle("florence", "Florence-2", "florence-2-base",
            new Item(HF + "onnx/vision_encoder_quantized.onnx", "vision_encoder_quantized.onnx", 93_700_000L),
            new Item(HF + "onnx/embed_tokens_quantized.onnx", "embed_tokens_quantized.onnx", 39_400_000L),
            new Item(HF + "onnx/encoder_model_quantized.onnx", "encoder_model_quantized.onnx", 43_700_000L),
            new Item(HF + "onnx/decoder_model_merged_quantized.onnx", "decoder_model_merged_quantized.onnx", 98_200_000L),
            new Item(HF + "tokenizer.json", "tokenizer.json", 2_300_000L));

    /** Live mode: YOLOE-26 nano + MobileCLIP2 text encoder (built by .github/workflows/models.yml). */
    static final Bundle LIVE = new Bundle("live", "Live mode", "live",
            new Item(GH + "yoloe-26n-det.onnx", "yoloe-26n-det.onnx", 16_600_000L),
            new Item(GH + "mobileclip2-text-int8.onnx", "mobileclip2-text-int8.onnx", 64_100_000L));

    /** Optional larger Live detector. */
    static final Bundle LIVE_S = new Bundle("live_s", "Live mode (Small)", "live",
            new Item(GH + "yoloe-26s-det.onnx", "yoloe-26s-det.onnx", 45_200_000L));

    static final Bundle[] ALL = {FLORENCE, LIVE, LIVE_S};

    private static SharedPreferences prefs(Context c) { return c.getSharedPreferences("findit_bundles", Context.MODE_PRIVATE); }

    static File dir(Context c, Bundle b) {
        File d = new File(new File(c.getExternalFilesDir(null), "models"), b.dir);
        //noinspection ResultOfMethodCallIgnored
        d.mkdirs();
        return d;
    }

    static File file(Context c, Bundle b, String name) { return new File(dir(c, b), name); }

    static boolean ready(Context c, Bundle b) {
        for (Item i : b.items) if (!file(c, b, i.name).isFile()) return false;
        return true;
    }

    static boolean downloading(Context c, Bundle b) { return prefs(c).contains(b.id); }

    /** Starts downloading whatever is missing. Returns an error message or null. */
    static String start(Context c, Bundle b, boolean mobileData) {
        if (downloading(c, b) || ready(c, b)) return null;
        long need = 0;
        for (Item i : b.items) if (!file(c, b, i.name).isFile()) need += i.approx;
        long free = new StatFs(dir(c, b).getAbsolutePath()).getAvailableBytes();
        if (free < need + 100_000_000L) return "Not enough free space for " + b.title + " (" + mb(need) + " needed).";
        DownloadManager dm = (DownloadManager) c.getSystemService(Context.DOWNLOAD_SERVICE);
        StringBuilder ids = new StringBuilder();
        try {
            for (Item i : b.items) {
                if (file(c, b, i.name).isFile()) continue;
                File part = file(c, b, i.name + ".part");
                //noinspection ResultOfMethodCallIgnored
                part.delete();
                DownloadManager.Request r = new DownloadManager.Request(Uri.parse(i.url));
                r.setTitle("Find It: " + b.title);
                r.setDescription(i.name);
                r.setNotificationVisibility(DownloadManager.Request.VISIBILITY_VISIBLE);
                r.setDestinationUri(Uri.fromFile(part));
                r.setAllowedOverMetered(mobileData);
                r.setAllowedOverRoaming(false);
                long id = dm.enqueue(r);
                if (ids.length() > 0) ids.append(',');
                ids.append(id).append(':').append(i.name);
            }
        } catch (Exception e) {
            return "Couldn't start the download: " + e.getMessage();
        }
        prefs(c).edit().putString(b.id, ids.toString()).apply();
        return null;
    }

    static void cancel(Context c, Bundle b) {
        String s = prefs(c).getString(b.id, null);
        if (s != null) {
            DownloadManager dm = (DownloadManager) c.getSystemService(Context.DOWNLOAD_SERVICE);
            for (String e : s.split(",")) {
                if (e.isEmpty()) continue;
                try { dm.remove(Long.parseLong(e.split(":")[0])); } catch (Exception ignored) { }
            }
        }
        for (Item i : b.items) //noinspection ResultOfMethodCallIgnored
            file(c, b, i.name + ".part").delete();
        prefs(c).edit().remove(b.id).apply();
    }

    static void delete(Context c, Bundle b) {
        cancel(c, b);
        for (Item i : b.items) //noinspection ResultOfMethodCallIgnored
            file(c, b, i.name).delete();
    }

    /**
     * {state: none|downloading|ready|failed, done, total, reason, title}. Finishes the bundle
     * (renames the .part files) once every file has arrived.
     */
    static JSONObject status(Context c, Bundle b) {
        JSONObject o = new JSONObject();
        try {
            o.put("title", b.title);
            o.put("approx", b.approxBytes());
            if (ready(c, b)) { o.put("state", "ready"); return o; }
            String s = prefs(c).getString(b.id, null);
            if (s == null) { o.put("state", "none"); return o; }
            DownloadManager dm = (DownloadManager) c.getSystemService(Context.DOWNLOAD_SERVICE);
            long done = 0, total = 0;
            boolean all = true, failed = false;
            String reason = "";
            for (String e : s.split(",")) {
                if (e.isEmpty()) continue;
                String[] p = e.split(":", 2);
                long id = Long.parseLong(p[0]);
                long approx = 0;
                for (Item i : b.items) if (i.name.equals(p[1])) approx = i.approx;
                try (Cursor q = dm.query(new DownloadManager.Query().setFilterById(id))) {
                    if (q == null || !q.moveToFirst()) { failed = true; reason = "download disappeared"; continue; }
                    int st = q.getInt(q.getColumnIndexOrThrow(DownloadManager.COLUMN_STATUS));
                    long d = q.getLong(q.getColumnIndexOrThrow(DownloadManager.COLUMN_BYTES_DOWNLOADED_SO_FAR));
                    long t = q.getLong(q.getColumnIndexOrThrow(DownloadManager.COLUMN_TOTAL_SIZE_BYTES));
                    done += Math.max(0, d);
                    total += t > 0 ? t : approx;
                    if (st != DownloadManager.STATUS_SUCCESSFUL) all = false;
                    if (st == DownloadManager.STATUS_FAILED) { failed = true; reason = "error " + q.getInt(q.getColumnIndexOrThrow(DownloadManager.COLUMN_REASON)); }
                    if (st == DownloadManager.STATUS_PAUSED) {
                        int r = q.getInt(q.getColumnIndexOrThrow(DownloadManager.COLUMN_REASON));
                        reason = r == DownloadManager.PAUSED_QUEUED_FOR_WIFI ? "Waiting for Wi-Fi"
                                : r == DownloadManager.PAUSED_WAITING_FOR_NETWORK ? "Waiting for a connection" : "Paused";
                    }
                }
            }
            if (failed) {
                cancel(c, b);
                o.put("state", "failed");
                o.put("reason", reason);
                return o;
            }
            if (all) {
                boolean ok = true;
                for (Item i : b.items) {
                    File part = file(c, b, i.name + ".part"), dst = file(c, b, i.name);
                    if (part.isFile() && !part.renameTo(dst)) ok = false;
                }
                prefs(c).edit().remove(b.id).apply();
                o.put("state", ok && ready(c, b) ? "ready" : "failed");
                if (!ok) o.put("reason", "couldn't save the files");
                return o;
            }
            o.put("state", "downloading");
            o.put("done", done);
            o.put("total", total);
            o.put("reason", reason);
        } catch (JSONException ignored) { }
        return o;
    }

    static String mb(long b) { return b >= 1e9 ? String.format(java.util.Locale.US, "%.1f GB", b / 1e9) : (b / 1_000_000) + " MB"; }

    private Bundles() { }
}
