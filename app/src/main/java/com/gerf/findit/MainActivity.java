package com.gerf.findit;

import android.app.Activity;
import android.app.ActivityManager;
import android.app.DownloadManager;
import android.content.ClipData;
import android.content.Context;
import android.content.Intent;
import android.content.SharedPreferences;
import android.database.Cursor;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Matrix;
import android.media.ExifInterface;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.os.StatFs;
import android.os.VibrationEffect;
import android.os.Vibrator;
import android.provider.MediaStore;
import android.provider.OpenableColumns;
import android.util.Base64;
import android.view.View;
import android.view.Window;
import android.view.WindowManager;
import android.webkit.JavascriptInterface;
import android.webkit.WebResourceRequest;
import android.webkit.WebResourceResponse;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.Toast;

import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

import java.io.ByteArrayInputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.ScheduledExecutorService;
import java.util.concurrent.ScheduledFuture;
import java.util.concurrent.TimeUnit;

/**
 * Find It: the UI lives in assets/index.html. This activity serves it, hands it
 * photos, downloads the model, and runs locate-anything.cpp on a worker thread.
 */
public class MainActivity extends Activity {
    private static final String HOST = "appassets.androidplatform.net";
    private static final String START_URL = "https://" + HOST + "/index.html";
    private static final int BG = 0xFF0B0F14;
    private static final int REQ_GALLERY = 11, REQ_CAMERA = 12, REQ_IMPORT = 13, REQ_CAMERA_PERM = 14;
    private static final String HF = "https://huggingface.co/mudler/locate-anything.cpp-gguf/resolve/main/";

    /** Model variants published by the locate-anything.cpp author. Sizes are approximate. */
    private static final String[][] VARIANTS = {
            // id, file, bytes (approx), note
            {"q4_k", "locate-anything-q4_k.gguf", "4720000000", "Smallest and fastest"},
            {"q5_k", "locate-anything-q5_k.gguf", "5100000000", "Slightly sharper boxes"},
            {"q6_k", "locate-anything-q6_k.gguf", "5510000000", "Same boxes as the full model"},
            {"q8_0", "locate-anything-q8_0.gguf", "6260000000", "Same boxes, largest"},
    };

    private WebView web;
    private final Handler ui = new Handler(Looper.getMainLooper());
    private boolean pageReady = false;
    private SharedPreferences prefs;

    // Engine (process-wide: survives activity recreation).
    private static final ExecutorService worker = Executors.newSingleThreadExecutor();
    private static final ExecutorService io = Executors.newSingleThreadExecutor();
    private static final ScheduledExecutorService poller = Executors.newSingleThreadScheduledExecutor();
    private static long ctx = 0;
    private static String ctxPath = null;
    private static int ctxThreads = 0;
    private static boolean ctxRepack = true;
    private static boolean ctxVitQ8 = false;
    private static int searchesSinceLoad = 0;
    private static volatile boolean running = false;
    private static volatile boolean warming = false;

    // Current photo (already rotated upright, longest side <= PHOTO_MAX).
    private static final int PHOTO_MAX = 1600;
    private static Bitmap photo;
    private static int photoVersion = 0;

    private volatile boolean importing = false;
    private volatile long importDone = 0, importTotal = 0;
    private Uri pendingShared = null;

    private final Runnable downloadTick = new Runnable() {
        @Override public void run() {
            pushDownload();
            boolean bundles = false;
            for (Bundles.Bundle b : Bundles.ALL) bundles |= Bundles.downloading(MainActivity.this, b);
            if (bundles) pushState();
            if (prefs.getLong("dl_id", -1) >= 0 || bundles) ui.postDelayed(this, 1000);
        }
    };

    private String engine() { return prefs.getString("engine", "la"); }

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        prefs = getSharedPreferences("findit", MODE_PRIVATE);
        Window w = getWindow();
        w.setStatusBarColor(BG);
        w.setNavigationBarColor(BG);

        web = new WebView(this);
        web.setBackgroundColor(BG);
        web.setOverScrollMode(View.OVER_SCROLL_NEVER);
        WebSettings s = web.getSettings();
        s.setJavaScriptEnabled(true);
        s.setDomStorageEnabled(true);
        s.setAllowFileAccess(false);
        s.setAllowContentAccess(false);
        web.addJavascriptInterface(new Bridge(), "FIAndroid");
        web.setWebChromeClient(new android.webkit.WebChromeClient() {
            @Override public boolean onConsoleMessage(android.webkit.ConsoleMessage m) {
                android.util.Log.println(m.messageLevel() == android.webkit.ConsoleMessage.MessageLevel.ERROR
                        ? android.util.Log.ERROR : android.util.Log.INFO, "FindItJS",
                        m.message() + " (" + m.sourceId() + ":" + m.lineNumber() + ")");
                return true;
            }
        });
        if (SelfTest.requested(this)) SelfTest.active = true;
        web.setWebViewClient(new WebViewClient() {
            @Override
            public WebResourceResponse shouldInterceptRequest(WebView view, WebResourceRequest req) {
                Uri u = req.getUrl();
                if (!HOST.equals(u.getHost())) return empty();   // nothing loads from the internet
                String path = u.getPath();
                if (path == null || path.equals("/") || path.isEmpty()) path = "/index.html";
                try {
                    if (path.equals("/photo.jpg")) {
                        File f = new File(getFilesDir(), "photo.jpg");
                        if (!f.exists()) return empty();
                        WebResourceResponse r = new WebResourceResponse("image/jpeg", null, new FileInputStream(f));
                        java.util.Map<String, String> h = new java.util.HashMap<>();
                        h.put("Cache-Control", "no-store");
                        r.setResponseHeaders(h);
                        return r;
                    }
                    InputStream in = getAssets().open(path.substring(1));
                    return new WebResourceResponse(mimeOf(path), "utf-8", in);
                } catch (IOException e) {
                    return empty();
                }
            }

            @Override
            public boolean shouldOverrideUrlLoading(WebView view, WebResourceRequest req) {
                return true;   // never navigate away
            }

            @Override
            public void onPageFinished(WebView view, String url) {
                pageReady = true;
                pushState();
                if (photo != null) pushPhoto();
                ui.removeCallbacks(downloadTick); ui.post(downloadTick);
                if (pendingShared != null) { Uri u = pendingShared; pendingShared = null; loadPhoto(u); }
                warmUp();
                if (SelfTest.active && !SelfTest.started) {
                    SelfTest.started = true;
                    if (SelfTest.photo(MainActivity.this).isFile()) loadPhoto(Uri.fromFile(SelfTest.photo(MainActivity.this)));
                    ui.postDelayed(() -> web.evaluateJavascript(SelfTest.asset(MainActivity.this, "selftest-main.js"), null), 2000);
                }
            }
        });
        setContentView(web);
        handleIntent(getIntent());
        web.loadUrl(START_URL);
    }

    private static WebResourceResponse empty() {
        return new WebResourceResponse("text/plain", "utf-8", new ByteArrayInputStream(new byte[0]));
    }

    private static String mimeOf(String path) {
        if (path.endsWith(".html")) return "text/html";
        if (path.endsWith(".js")) return "application/javascript";
        if (path.endsWith(".css")) return "text/css";
        if (path.endsWith(".png")) return "image/png";
        if (path.endsWith(".svg")) return "image/svg+xml";
        return "application/octet-stream";
    }

    @Override
    protected void onResume() {
        super.onResume();
        if (pageReady) {
            checkDownloadFinished();
            pushState();
            ui.removeCallbacks(downloadTick); ui.post(downloadTick);
        }
    }

    @Override
    protected void onPause() {
        super.onPause();
        ui.removeCallbacks(downloadTick);
    }

    @Override
    protected void onNewIntent(Intent intent) {
        super.onNewIntent(intent);
        setIntent(intent);
        handleIntent(intent);
    }

    @Override
    public void onBackPressed() {
        if (!pageReady) { super.onBackPressed(); return; }
        web.evaluateJavascript("(window.FIUI && FIUI.back()) ? 'y' : 'n'", value -> {
            if (value == null || !value.contains("y")) MainActivity.super.onBackPressed();
        });
    }

    /** A photo shared to Find It from the gallery or camera app. */
    private void handleIntent(Intent i) {
        if (i == null || !Intent.ACTION_SEND.equals(i.getAction())) return;
        Uri u = i.getParcelableExtra(Intent.EXTRA_STREAM);
        if (u == null && i.getClipData() != null && i.getClipData().getItemCount() > 0)
            u = i.getClipData().getItemAt(0).getUri();
        if (u == null) return;
        if (pageReady) loadPhoto(u); else pendingShared = u;
    }

    private void js(final String code) {
        if (!pageReady) return;
        ui.post(() -> web.evaluateJavascript(code, null));
    }

    private static String q(String s) { return JSONObject.quote(s == null ? "" : s); }

    /* ================= state ================= */

    private File modelDir() {
        File d = new File(getExternalFilesDir(null), "models");
        //noinspection ResultOfMethodCallIgnored
        d.mkdirs();
        return d;
    }

    private File activeModel() {
        String name = prefs.getString("model", null);
        if (name != null) {
            File f = new File(modelDir(), name);
            if (f.isFile() && f.length() > 100_000_000L) return f;
        }
        // Fall back to any complete model on disk.
        File[] fs = modelDir().listFiles();
        if (fs != null) for (File f : fs) {
            if (f.getName().endsWith(".gguf") && f.length() > 100_000_000L) {
                prefs.edit().putString("model", f.getName()).apply();
                return f;
            }
        }
        return null;
    }

    private int autoThreads() {
        // Count the "big" cores: max frequency within 70% of the fastest core.
        int n = Runtime.getRuntime().availableProcessors();
        long[] f = new long[n];
        long top = 0;
        for (int i = 0; i < n; i++) {
            f[i] = readLong("/sys/devices/system/cpu/cpu" + i + "/cpufreq/cpuinfo_max_freq");
            top = Math.max(top, f[i]);
        }
        if (top <= 0) return Math.max(1, Math.min(n, 4));
        int big = 0;
        for (long v : f) if (v >= top * 7 / 10) big++;
        return Math.max(2, big);
    }

    private static long readLong(String path) {
        try (FileInputStream in = new FileInputStream(path)) {
            byte[] b = new byte[32];
            int r = in.read(b);
            return r > 0 ? Long.parseLong(new String(b, 0, r).trim()) : 0;
        } catch (Exception e) { return 0; }
    }

    private int threads() {
        int t = prefs.getInt("threads", 0);
        return t > 0 ? t : autoThreads();
    }

    private JSONObject state() {
        JSONObject o = new JSONObject();
        try {
            o.put("cpu", CpuCheck.get());
            ActivityManager am = (ActivityManager) getSystemService(Context.ACTIVITY_SERVICE);
            ActivityManager.MemoryInfo mi = new ActivityManager.MemoryInfo();
            am.getMemoryInfo(mi);
            o.put("ramGB", Math.round(mi.totalMem / 1e8) / 10.0);
            o.put("cores", Runtime.getRuntime().availableProcessors());
            o.put("autoThreads", autoThreads());
            o.put("threads", prefs.getInt("threads", 0));
            o.put("repack", prefs.getBoolean("repack", true));
            o.put("vitq8", prefs.getBoolean("vitq8", false));
            o.put("profile", prefs.getBoolean("profile", false));
            StatFs sf = new StatFs(modelDir().getAbsolutePath());
            o.put("freeBytes", sf.getAvailableBytes());
            File m = activeModel();
            o.put("model", m == null ? JSONObject.NULL : m.getName());
            o.put("modelBytes", m == null ? 0 : m.length());
            JSONArray onDisk = new JSONArray();
            File[] fs = modelDir().listFiles();
            if (fs != null) for (File f : fs) {
                if (!f.getName().endsWith(".gguf")) continue;
                JSONObject e = new JSONObject();
                e.put("name", f.getName());
                e.put("bytes", f.length());
                onDisk.put(e);
            }
            o.put("onDisk", onDisk);
            JSONArray vs = new JSONArray();
            for (String[] v : VARIANTS) {
                JSONObject e = new JSONObject();
                e.put("id", v[0]); e.put("file", v[1]); e.put("bytes", Long.parseLong(v[2])); e.put("note", v[3]);
                vs.put(e);
            }
            o.put("variants", vs);
            o.put("downloading", prefs.getLong("dl_id", -1) >= 0);
            o.put("importing", importing);
            o.put("running", running);
            o.put("ready", ctx != 0);
            o.put("warming", warming);
            o.put("hasPhoto", photo != null);
            o.put("engine", engine());
            JSONObject bs = new JSONObject();
            bs.put("florence", Bundles.status(this, Bundles.FLORENCE));
            bs.put("live", Bundles.status(this, Bundles.LIVE));
            o.put("bundles", bs);
        } catch (JSONException ignored) { }
        return o;
    }

    private void pushState() {
        js("window.FIUI && FIUI.onState(" + state() + ")");
    }

    /* ================= model download / import ================= */

    private void startDownload(String id, boolean mobileData) {
        String[] v = null;
        for (String[] x : VARIANTS) if (x[0].equals(id)) v = x;
        if (v == null) return;
        long need = Long.parseLong(v[2]) + 300_000_000L;
        long free = new StatFs(modelDir().getAbsolutePath()).getAvailableBytes();
        if (free < need) {
            js("FIUI.onError(" + q("Not enough free space: this model needs about "
                    + gb(need) + " and the phone has " + gb(free) + " free.") + ")");
            return;
        }
        File part = new File(modelDir(), v[1] + ".part");
        //noinspection ResultOfMethodCallIgnored
        part.delete();
        DownloadManager dm = (DownloadManager) getSystemService(DOWNLOAD_SERVICE);
        DownloadManager.Request r = new DownloadManager.Request(Uri.parse(HF + v[1]));
        r.setTitle("Find It model (" + v[0] + ")");
        r.setDescription("One-time download, " + gb(Long.parseLong(v[2])));
        r.setNotificationVisibility(DownloadManager.Request.VISIBILITY_VISIBLE);
        r.setDestinationUri(Uri.fromFile(part));
        r.setAllowedOverMetered(mobileData);
        r.setAllowedOverRoaming(false);
        long dl;
        try {
            dl = dm.enqueue(r);
        } catch (Exception e) {
            js("FIUI.onError(" + q("Couldn't start the download: " + e.getMessage()) + ")");
            return;
        }
        prefs.edit().putLong("dl_id", dl).putString("dl_file", v[1]).apply();
        ui.removeCallbacks(downloadTick);
        ui.post(downloadTick);
        pushState();
    }

    private static String gb(long b) { return String.format(java.util.Locale.US, "%.1f GB", b / 1e9); }

    private void cancelDownload() {
        long id = prefs.getLong("dl_id", -1);
        if (id >= 0) {
            DownloadManager dm = (DownloadManager) getSystemService(DOWNLOAD_SERVICE);
            dm.remove(id);   // also deletes the partial file
        }
        String f = prefs.getString("dl_file", null);
        if (f != null) //noinspection ResultOfMethodCallIgnored
            new File(modelDir(), f + ".part").delete();
        prefs.edit().remove("dl_id").remove("dl_file").apply();
        pushState();
    }

    /** Reports progress; finishes the download (rename .part) once it succeeds. */
    private void pushDownload() {
        long id = prefs.getLong("dl_id", -1);
        if (id < 0) return;
        DownloadManager dm = (DownloadManager) getSystemService(DOWNLOAD_SERVICE);
        JSONObject o = new JSONObject();
        try (Cursor c = dm.query(new DownloadManager.Query().setFilterById(id))) {
            if (c == null || !c.moveToFirst()) {
                prefs.edit().remove("dl_id").apply();
                js("FIUI.onError(" + q("The download disappeared. Please start it again.") + ")");
                pushState();
                return;
            }
            int status = c.getInt(c.getColumnIndexOrThrow(DownloadManager.COLUMN_STATUS));
            long done = c.getLong(c.getColumnIndexOrThrow(DownloadManager.COLUMN_BYTES_DOWNLOADED_SO_FAR));
            long total = c.getLong(c.getColumnIndexOrThrow(DownloadManager.COLUMN_TOTAL_SIZE_BYTES));
            int reason = c.getInt(c.getColumnIndexOrThrow(DownloadManager.COLUMN_REASON));
            o.put("done", done);
            o.put("total", total);
            o.put("status", statusName(status));
            o.put("reason", reasonText(status, reason));
            if (status == DownloadManager.STATUS_SUCCESSFUL) {
                finishDownload();
                return;
            }
            if (status == DownloadManager.STATUS_FAILED) {
                dm.remove(id);
                prefs.edit().remove("dl_id").apply();
                js("FIUI.onError(" + q("Download failed (" + reasonText(status, reason) + "). Tap Download to try again.") + ")");
                pushState();
                return;
            }
        } catch (Exception e) {
            return;
        }
        js("window.FIUI && FIUI.onDownload(" + o + ")");
    }

    private void checkDownloadFinished() {
        if (prefs.getLong("dl_id", -1) >= 0) pushDownload();
    }

    private void finishDownload() {
        String name = prefs.getString("dl_file", null);
        prefs.edit().remove("dl_id").apply();
        if (name == null) return;
        File part = new File(modelDir(), name + ".part");
        File dst = new File(modelDir(), name);
        if (!part.renameTo(dst)) {
            js("FIUI.onError(" + q("Download finished but the file couldn't be saved. Please try again.") + ")");
            pushState();
            return;
        }
        prefs.edit().putString("model", name).remove("dl_file").apply();
        js("FIUI.toast(" + q("Model downloaded") + ")");
        pushState();
        warmUp();
    }

    private static String statusName(int s) {
        switch (s) {
            case DownloadManager.STATUS_PENDING: return "pending";
            case DownloadManager.STATUS_RUNNING: return "running";
            case DownloadManager.STATUS_PAUSED: return "paused";
            case DownloadManager.STATUS_SUCCESSFUL: return "done";
            default: return "failed";
        }
    }

    private static String reasonText(int status, int r) {
        if (status == DownloadManager.STATUS_PAUSED) {
            switch (r) {
                case DownloadManager.PAUSED_QUEUED_FOR_WIFI: return "Waiting for Wi-Fi";
                case DownloadManager.PAUSED_WAITING_FOR_NETWORK: return "Waiting for a connection";
                case DownloadManager.PAUSED_WAITING_TO_RETRY: return "Retrying soon";
                default: return "Paused";
            }
        }
        if (status == DownloadManager.STATUS_FAILED) {
            switch (r) {
                case DownloadManager.ERROR_INSUFFICIENT_SPACE: return "not enough space";
                case DownloadManager.ERROR_HTTP_DATA_ERROR: return "network error";
                case DownloadManager.ERROR_CANNOT_RESUME: return "couldn't resume";
                default: return "error " + r;
            }
        }
        return "";
    }

    private void importModel(Uri uri) {
        importing = true;
        pushState();
        io.execute(() -> {
            String name = "imported.gguf";
            long total = 0;
            try (Cursor c = getContentResolver().query(uri, null, null, null, null)) {
                if (c != null && c.moveToFirst()) {
                    int ni = c.getColumnIndex(OpenableColumns.DISPLAY_NAME), si = c.getColumnIndex(OpenableColumns.SIZE);
                    if (ni >= 0 && c.getString(ni) != null) name = c.getString(ni);
                    if (si >= 0) total = c.getLong(si);
                }
            } catch (Exception ignored) { }
            name = name.replaceAll("[^A-Za-z0-9._-]", "_");
            if (!name.endsWith(".gguf")) name = name + ".gguf";
            File part = new File(modelDir(), name + ".part");
            File dst = new File(modelDir(), name);
            String err = null;
            importDone = 0; importTotal = total;
            try (InputStream in = getContentResolver().openInputStream(uri);
                 OutputStream out = new FileOutputStream(part)) {
                if (in == null) throw new IOException("can't open file");
                byte[] buf = new byte[1 << 20];
                int r, first = 0;
                long lastPush = 0;
                while ((r = in.read(buf)) > 0) {
                    if (first == 0) {
                        if (r < 4 || buf[0] != 'G' || buf[1] != 'G' || buf[2] != 'U' || buf[3] != 'F')
                            throw new IOException("That isn't a GGUF model file.");
                        first = 1;
                    }
                    out.write(buf, 0, r);
                    importDone += r;
                    long now = System.currentTimeMillis();
                    if (now - lastPush > 500) {
                        lastPush = now;
                        js("window.FIUI && FIUI.onImport(" + importDone + "," + importTotal + ")");
                    }
                }
            } catch (IOException e) {
                err = e.getMessage();
            }
            if (err == null && !part.renameTo(dst)) err = "couldn't save the file";
            if (err != null) {
                //noinspection ResultOfMethodCallIgnored
                part.delete();
                js("FIUI.onError(" + q("Import failed: " + err) + ")");
            } else {
                prefs.edit().putString("model", name).apply();
                js("FIUI.toast(" + q("Model imported") + ")");
            }
            importing = false;
            pushState();
            if (err == null) warmUp();
        });
    }

    private void deleteModel(String name) {
        if (running) return;
        worker.execute(() -> {
            File f = new File(modelDir(), name.replaceAll("[^A-Za-z0-9._-]", "_"));
            if (ctx != 0 && f.getAbsolutePath().equals(ctxPath)) {
                Native.free(ctx);
                ctx = 0; ctxPath = null;
            }
            //noinspection ResultOfMethodCallIgnored
            f.delete();
            if (name.equals(prefs.getString("model", null))) prefs.edit().remove("model").apply();
            pushState();
        });
    }

    /* ================= engine ================= */

    /** Loads (maps) the model on the worker thread. Returns null or an error message. */
    private String ensureEngine() {
        if (!CpuCheck.ok()) return "This phone's processor is missing instructions the model needs (ARMv8.6: dot product, int8 matrix multiply, fp16, bf16).";
        File m = activeModel();
        if (m == null) return "No model yet. Download one first.";
        int t = threads();
        boolean rp = prefs.getBoolean("repack", true);
        boolean q8 = prefs.getBoolean("vitq8", false);
        if (ctx != 0 && m.getAbsolutePath().equals(ctxPath) && t == ctxThreads && rp == ctxRepack && q8 == ctxVitQ8) return null;
        Native.ensureLoaded();
        if (ctx != 0) { Native.free(ctx); ctx = 0; ctxPath = null; }
        long h = Native.load(m.getAbsolutePath(), t, rp, q8);
        if (h == 0) return Native.loadError();
        ctx = h; ctxPath = m.getAbsolutePath(); ctxThreads = t; ctxRepack = rp; ctxVitQ8 = q8;
        searchesSinceLoad = 0;
        return null;
    }

    private void warmUp() {
        if (!"la".equals(engine())) return;
        if (ctx != 0 || activeModel() == null || !CpuCheck.ok() || warming) return;
        warming = true;
        pushState();
        worker.execute(() -> {
            String err = ensureEngine();
            warming = false;
            if (err != null) js("FIUI.onError(" + q(err) + ")");
            pushState();
        });
    }

    private volatile boolean rewarmQueued = false;

    /** Settings that change how the model is loaded: reload now, in the background. */
    private void rewarm() {
        if (running || activeModel() == null || !CpuCheck.ok() || rewarmQueued) return;
        rewarmQueued = true;
        warming = true;
        pushState();
        worker.execute(() -> {
            rewarmQueued = false;
            String err = ensureEngine();
            warming = false;
            if (err != null) js("FIUI.onError(" + q(err) + ")");
            pushState();
        });
    }

    private void find(final String prompt, final int decode, final int detail, final String mode, final String text) {
        if (running) return;
        if ("florence".equals(engine())) { findFlorence(mode, text); return; }
        final Bitmap src = photo;
        if (src == null) { js("FIUI.onError(" + q("Pick a photo first.") + ")"); return; }
        running = true;
        cancelRequested = false;
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        pushState();
        // Reset BEFORE queueing, so a Cancel tapped straight away still counts.
        if (ctx != 0) Native.controlReset();
        if (warming || ctx == 0) js("FIUI.onStage(-1)");   // queued behind model preparation
        final boolean[] cancelledEarly = {false};
        worker.execute(() -> {
            long t0 = System.currentTimeMillis();
            String err = null;
            JSONObject result = null;
            ScheduledFuture<?> tick = null;
            try {
                if (ctx == 0) {
                    js("FIUI.onStage(-1)");     // loading the model
                    err = ensureEngine();
                    if (err == null) Native.controlReset();
                }
                if (err == null && cancelRequested) { cancelledEarly[0] = true; }
                if (err == null && !cancelledEarly[0]) {
                    int side = detail <= 0 ? 640 : detail;
                    Bitmap in = scaleTo(src, side);
                    final int w = in.getWidth(), h = in.getHeight();
                    int[] px = new int[w * h];
                    in.getPixels(px, 0, w, 0, 0, w, h);
                    if (in != src) in.recycle();
                    final long c = ctx;
                    final boolean prof = prefs.getBoolean("profile", false);
                    Native.setProfile(prof);
                    final int thermal0 = thermal();
                    final boolean firstAfterLoad = searchesSinceLoad == 0;
                    searchesSinceLoad++;
                    tick = poller.scheduleWithFixedDelay(new Runnable() {
                        int lastStage = -2; String lastPartial = "";
                        @Override public void run() {
                            int st = Native.stage();
                            if (st != lastStage) { lastStage = st; js("FIUI.onStage(" + st + ")"); }
                            if (st == 5) {
                                String p = Native.partial(c);
                                if (!p.equals(lastPartial)) {
                                    lastPartial = p;
                                    try { js("FIUI.onPartial(" + normalise(new JSONObject(p), w, h) + ")"); }
                                    catch (JSONException ignored) { }
                                }
                            }
                        }
                    }, 0, 250, TimeUnit.MILLISECONDS);
                    String out = Native.locate(c, px, w, h, prompt.getBytes(StandardCharsets.UTF_8), decode);
                    result = normalise(new JSONObject(out), w, h);
                    result.put("inputW", w);
                    result.put("inputH", h);
                    JSONArray th = new JSONArray();
                    th.put(thermal0); th.put(thermal());
                    result.put("thermal", th);
                    result.put("firstAfterLoad", firstAfterLoad);
                    result.put("profiled", prof);
                }
            } catch (Throwable e) {
                err = "Something went wrong: " + e.getMessage();
            } finally {
                if (tick != null) tick.cancel(false);
            }
            running = false;
            cancelRequested = false;
            ui.post(() -> getWindow().clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON));
            if (err != null) {
                js("FIUI.onError(" + q(err) + ")");
            } else if (cancelledEarly[0]) {
                js("FIUI.onResult({\"detections\":[],\"cancelled\":true,\"ms\":0})");
            } else if (result != null) {
                try { result.put("totalMs", System.currentTimeMillis() - t0); } catch (JSONException ignored) { }
                js("FIUI.onResult(" + result + ")");
                buzz();
            }
            pushState();
        });
    }

    private static volatile boolean cancelRequested = false;

    /** Photo search with Florence-2 (ONNX Runtime, core/Florence.java). */
    private void findFlorence(final String mode, final String text) {
        final Bitmap src = photo;
        if (src == null) { js("FIUI.onError(" + q("Pick a photo first.") + ")"); return; }
        if (!Bundles.ready(this, Bundles.FLORENCE)) { js("FIUI.onError(" + q("Download Florence-2 first (Settings).") + ")"); return; }
        running = true;
        cancelRequested = false;
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        pushState();
        worker.execute(() -> {
            long t0 = System.currentTimeMillis();
            String err = null;
            JSONObject result = null;
            try {
                com.gerf.findit.core.Florence fl = FlorenceHolder.peek();
                if (fl == null) js("FIUI.onStage(-1)");
                fl = FlorenceHolder.get(this, threads());
                if (fl == null) throw new RuntimeException(FlorenceHolder.lastError);
                final int w = src.getWidth(), h = src.getHeight();
                int[] px = new int[w * h];
                src.getPixels(px, 0, w, 0, 0, w, h);
                com.gerf.findit.core.Florence.Task task;
                switch (mode == null ? "objects" : mode) {
                    case "one": task = com.gerf.findit.core.Florence.Task.OPEN_VOCAB; break;
                    case "text": case "alltext": task = com.gerf.findit.core.Florence.Task.OCR_REGIONS; break;
                    default: task = com.gerf.findit.core.Florence.Task.PHRASE_GROUNDING; break;
                }
                final boolean firstAfterLoad = !FlorenceHolder.usedOnce;
                FlorenceHolder.usedOnce = true;
                final int thermal0 = thermal();
                com.gerf.findit.core.Florence.Result r = fl.run(px, w, h, task, text == null ? "" : text,
                        new com.gerf.findit.core.Florence.Listener() {
                            @Override public void onStage(int st) { js("FIUI.onStage(" + st + ")"); }
                            @Override public void onPartial(java.util.List<com.gerf.findit.core.Det> soFar) {
                                js("FIUI.onPartial(" + detsJson(filterDets(soFar, mode, text), w, h) + ")");
                            }
                            @Override public boolean cancelled() { return cancelRequested; }
                        });
                result = new JSONObject();
                result.put("detections", detsJson(filterDets(r.dets, mode, text), w, h).getJSONArray("detections"));
                result.put("ms", Math.round(r.msPre + r.msVision + r.msEmbed + r.msEncoder + r.msDecode));
                result.put("cancelled", r.cancelled);
                result.put("inputW", com.gerf.findit.core.Florence.SIZE);
                result.put("inputH", com.gerf.findit.core.Florence.SIZE);
                result.put("threads", threads());
                result.put("engine", "Florence-2 base, 8-bit");
                result.put("rawText", r.text);
                JSONObject st = new JSONObject();
                JSONObject ms = new JSONObject();
                ms.put("pre", Math.round(r.msPre)); ms.put("vision", Math.round(r.msVision));
                ms.put("project", Math.round(r.msEmbed)); ms.put("prefill", Math.round(r.msEncoder));
                ms.put("decode", Math.round(r.msDecode));
                st.put("ms", ms);
                st.put("patches", 577); st.put("imgTokens", 577);
                st.put("promptTokens", 577 + r.promptTokens); st.put("genTokens", r.genTokens);
                st.put("steps", r.steps); st.put("maxNew", fl.maxNewTokens); st.put("mode", 3);
                st.put("load", new JSONObject());
                result.put("stats", st);
                JSONArray th = new JSONArray();
                th.put(thermal0); th.put(thermal());
                result.put("thermal", th);
                result.put("firstAfterLoad", firstAfterLoad);
            } catch (Throwable e) {
                android.util.Log.e(SelfTest.TAG, "Florence-2 search failed", e);
                err = "Florence-2 failed: " + SelfTest.describe(e);
            }
            running = false;
            cancelRequested = false;
            ui.post(() -> getWindow().clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON));
            if (err != null) js("FIUI.onError(" + q(err) + ")");
            else if (result != null) {
                try { result.put("totalMs", System.currentTimeMillis() - t0); } catch (JSONException ignored) { }
                js("FIUI.onResult(" + result + ")");
                buzz();
            }
            pushState();
        });
    }

    /** "One thing" keeps the first box; "Text" keeps regions containing the typed words. */
    private static java.util.List<com.gerf.findit.core.Det> filterDets(java.util.List<com.gerf.findit.core.Det> in, String mode, String text) {
        if ("one".equals(mode)) return in.isEmpty() ? in : in.subList(0, 1);
        if ("text".equals(mode) && text != null && !text.trim().isEmpty()) {
            String want = text.toLowerCase(java.util.Locale.ROOT).replaceAll("\\s+", "");
            java.util.List<com.gerf.findit.core.Det> out = new java.util.ArrayList<>();
            for (com.gerf.findit.core.Det d : in)
                if (d.label.toLowerCase(java.util.Locale.ROOT).replaceAll("\\s+", "").contains(want)) out.add(d);
            return out;
        }
        return in;
    }

    private static JSONObject detsJson(java.util.List<com.gerf.findit.core.Det> dets, int w, int h) {
        JSONObject o = new JSONObject();
        JSONArray arr = new JSONArray();
        try {
            for (com.gerf.findit.core.Det d : dets) {
                JSONObject e = new JSONObject();
                e.put("label", d.label);
                JSONArray b = new JSONArray();
                b.put(clamp(d.x1 / w)); b.put(clamp(d.y1 / h)); b.put(clamp(d.x2 / w)); b.put(clamp(d.y2 / h));
                e.put("box", b);
                arr.put(e);
            }
            o.put("detections", arr);
        } catch (JSONException ignored) { }
        return o;
    }

    private void cancelFind() {
        if (!running) return;
        cancelRequested = true;
        if (Native.isLoadedSafe()) Native.abort();
    }

    /** Boxes in model-input pixels -> 0..1 of the photo, clamped. */
    private static JSONObject normalise(JSONObject o, int w, int h) throws JSONException {
        JSONArray in = o.optJSONArray("detections");
        JSONArray out = new JSONArray();
        if (in != null) for (int i = 0; i < in.length(); i++) {
            JSONObject d = in.getJSONObject(i);
            JSONArray b = d.getJSONArray("box");
            JSONObject e = new JSONObject();
            e.put("label", d.optString("label", ""));
            JSONArray nb = new JSONArray();
            nb.put(clamp(b.getDouble(0) / w)); nb.put(clamp(b.getDouble(1) / h));
            nb.put(clamp(b.getDouble(2) / w)); nb.put(clamp(b.getDouble(3) / h));
            e.put("box", nb);
            out.put(e);
        }
        o.put("detections", out);
        return o;
    }

    private static double clamp(double v) { return Math.max(0, Math.min(1, v)); }

    private static Bitmap scaleTo(Bitmap b, int maxSide) {
        int w = b.getWidth(), h = b.getHeight();
        float s = Math.min(1f, (float) maxSide / Math.max(w, h));
        if (s >= 1f) return b;
        return Bitmap.createScaledBitmap(b, Math.max(1, Math.round(w * s)), Math.max(1, Math.round(h * s)), true);
    }

    /** PowerManager thermal status: 0 none, 1 light, 2 moderate, 3 severe, 4+ critical. -1 unknown. */
    private int thermal() {
        try {
            if (Build.VERSION.SDK_INT >= 29) {
                android.os.PowerManager pm = (android.os.PowerManager) getSystemService(POWER_SERVICE);
                if (pm != null) return pm.getCurrentThermalStatus();
            }
        } catch (Exception ignored) { }
        return -1;
    }

    private void buzz() {
        try {
            Vibrator v = (Vibrator) getSystemService(VIBRATOR_SERVICE);
            if (v != null) v.vibrate(VibrationEffect.createOneShot(40, VibrationEffect.DEFAULT_AMPLITUDE));
        } catch (Exception ignored) { }
    }

    /* ================= photos ================= */

    private void pickPhoto() {
        Intent i;
        if (Build.VERSION.SDK_INT >= 33) {
            i = new Intent(MediaStore.ACTION_PICK_IMAGES);
        } else {
            i = new Intent(Intent.ACTION_GET_CONTENT);
            i.setType("image/*");
            i.addCategory(Intent.CATEGORY_OPENABLE);
        }
        try { startActivityForResult(i, REQ_GALLERY); }
        catch (Exception e) { toast("No photo picker found"); }
    }

    private void takePhoto() {
        // The manifest declares CAMERA (for Live mode), and then Android requires it
        // to be granted even for the system camera app.
        if (checkSelfPermission(android.Manifest.permission.CAMERA) != android.content.pm.PackageManager.PERMISSION_GRANTED) {
            requestPermissions(new String[]{android.Manifest.permission.CAMERA}, REQ_CAMERA_PERM);
            return;
        }
        File f = new File(FileShare.dir(this), "camera.jpg");
        //noinspection ResultOfMethodCallIgnored
        f.delete();
        Uri out = FileShare.uriFor("camera.jpg");
        Intent i = new Intent(MediaStore.ACTION_IMAGE_CAPTURE);
        i.putExtra(MediaStore.EXTRA_OUTPUT, out);
        i.setClipData(ClipData.newRawUri("photo", out));
        i.addFlags(Intent.FLAG_GRANT_WRITE_URI_PERMISSION | Intent.FLAG_GRANT_READ_URI_PERMISSION);
        try { startActivityForResult(i, REQ_CAMERA); }
        catch (Exception e) { toast("No camera app found"); }
    }

    @Override
    public void onRequestPermissionsResult(int req, String[] perms, int[] res) {
        if (req == REQ_CAMERA_PERM) {
            if (res.length > 0 && res[0] == android.content.pm.PackageManager.PERMISSION_GRANTED) takePhoto();
            else toast("Camera permission is needed to take a photo");
        }
    }

    @Override
    protected void onActivityResult(int req, int res, Intent data) {
        super.onActivityResult(req, res, data);
        if (res != RESULT_OK) return;
        if (req == REQ_GALLERY && data != null && data.getData() != null) loadPhoto(data.getData());
        else if (req == REQ_CAMERA) loadPhoto(Uri.fromFile(new File(FileShare.dir(this), "camera.jpg")));
        else if (req == REQ_IMPORT && data != null && data.getData() != null) importModel(data.getData());
    }

    private void loadPhoto(final Uri uri) {
        if (running) { toast("Wait for the current search to finish"); return; }
        js("FIUI.onPhotoLoading()");
        io.execute(() -> {
            try {
                Bitmap b = decodeUpright(uri, PHOTO_MAX);
                if (b == null) throw new IOException("unreadable image");
                try (FileOutputStream out = new FileOutputStream(new File(getFilesDir(), "photo.jpg"))) {
                    b.compress(Bitmap.CompressFormat.JPEG, 92, out);
                }
                Bitmap old = photo;
                photo = b;
                photoVersion++;
                if (old != null && old != b) old.recycle();
                pushPhoto();
                pushState();
            } catch (Exception e) {
                android.util.Log.e(SelfTest.TAG, "photo " + uri, e);
                js("FIUI.onError(" + q("Couldn't open that photo.") + ")");
            }
        });
    }

    private void pushPhoto() {
        Bitmap b = photo;
        if (b == null) return;
        js("FIUI.onPhoto({\"url\":\"/photo.jpg?v=" + photoVersion + "\",\"w\":" + b.getWidth() + ",\"h\":" + b.getHeight() + "})");
    }

    private InputStream open(Uri u) throws IOException {
        if ("file".equals(u.getScheme())) return new FileInputStream(u.getPath());
        InputStream in = getContentResolver().openInputStream(u);
        if (in == null) throw new IOException("can't open");
        return in;
    }

    /** Decodes with subsampling, applies EXIF rotation, and scales so the long side is <= max. */
    private Bitmap decodeUpright(Uri uri, int max) throws IOException {
        BitmapFactory.Options o = new BitmapFactory.Options();
        o.inJustDecodeBounds = true;
        try (InputStream in = open(uri)) { BitmapFactory.decodeStream(in, null, o); }
        if (o.outWidth <= 0 || o.outHeight <= 0) return null;
        int sample = 1;
        while (Math.max(o.outWidth, o.outHeight) / (sample * 2) >= max) sample *= 2;
        BitmapFactory.Options d = new BitmapFactory.Options();
        d.inSampleSize = sample;
        d.inPreferredConfig = Bitmap.Config.ARGB_8888;
        Bitmap b;
        try (InputStream in = open(uri)) { b = BitmapFactory.decodeStream(in, null, d); }
        if (b == null) return null;
        int orient = ExifInterface.ORIENTATION_NORMAL;
        try (InputStream in = open(uri)) {
            orient = new ExifInterface(in).getAttributeInt(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL);
        } catch (Exception ignored) { }
        Matrix m = new Matrix();
        switch (orient) {
            case ExifInterface.ORIENTATION_ROTATE_90: m.postRotate(90); break;
            case ExifInterface.ORIENTATION_ROTATE_180: m.postRotate(180); break;
            case ExifInterface.ORIENTATION_ROTATE_270: m.postRotate(270); break;
            case ExifInterface.ORIENTATION_FLIP_HORIZONTAL: m.postScale(-1, 1); break;
            case ExifInterface.ORIENTATION_FLIP_VERTICAL: m.postScale(1, -1); break;
            case ExifInterface.ORIENTATION_TRANSPOSE: m.postRotate(90); m.postScale(-1, 1); break;
            case ExifInterface.ORIENTATION_TRANSVERSE: m.postRotate(270); m.postScale(-1, 1); break;
            default: break;
        }
        float s = Math.min(1f, (float) max / Math.max(b.getWidth(), b.getHeight()));
        if (s < 1f) m.postScale(s, s);
        if (m.isIdentity()) return b;
        Bitmap r = Bitmap.createBitmap(b, 0, 0, b.getWidth(), b.getHeight(), m, true);
        if (r != b) b.recycle();
        return r;
    }

    /* ================= sharing ================= */

    private void shareImage(String base64) {
        io.execute(() -> {
            try {
                byte[] jpg = Base64.decode(base64, Base64.DEFAULT);
                File f = new File(FileShare.dir(this), "findit-result.jpg");
                try (FileOutputStream out = new FileOutputStream(f)) { out.write(jpg); }
                Uri u = FileShare.uriFor("findit-result.jpg");
                Intent i = new Intent(Intent.ACTION_SEND);
                i.setType("image/jpeg");
                i.putExtra(Intent.EXTRA_STREAM, u);
                i.setClipData(ClipData.newRawUri("result", u));
                i.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
                ui.post(() -> startActivity(Intent.createChooser(i, "Share result")));
            } catch (Exception e) {
                js("FIUI.onError(" + q("Couldn't share the image.") + ")");
            }
        });
    }

    private void toast(String s) { ui.post(() -> Toast.makeText(this, s, Toast.LENGTH_SHORT).show()); }

    /* ================= bridge ================= */

    private class Bridge {
        @JavascriptInterface public String state() { return MainActivity.this.state().toString(); }
        @JavascriptInterface public void download(String id, boolean mobileData) { ui.post(() -> startDownload(id, mobileData)); }
        @JavascriptInterface public void cancelDownload() { ui.post(MainActivity.this::cancelDownload); }
        @JavascriptInterface public void importModel() {
            ui.post(() -> {
                Intent i = new Intent(Intent.ACTION_OPEN_DOCUMENT);
                i.addCategory(Intent.CATEGORY_OPENABLE);
                i.setType("*/*");
                try { startActivityForResult(i, REQ_IMPORT); } catch (Exception e) { toast("No file picker found"); }
            });
        }
        @JavascriptInterface public void deleteModel(String name) { MainActivity.this.deleteModel(name); }
        @JavascriptInterface public void useModel(String name) {
            if (running) return;
            prefs.edit().putString("model", name).apply();
            pushState();
            warmUp();
        }
        @JavascriptInterface public void pickPhoto() { ui.post(MainActivity.this::pickPhoto); }
        @JavascriptInterface public void takePhoto() { ui.post(MainActivity.this::takePhoto); }
        @JavascriptInterface public void find(String prompt, int decode, int detail, String mode, String text) {
            ui.post(() -> MainActivity.this.find(prompt, decode, detail, mode, text));
        }
        @JavascriptInterface public void setEngine(String e) {
            prefs.edit().putString("engine", "florence".equals(e) ? "florence" : "la").apply();
            pushState();
            warmUp();
        }
        @JavascriptInterface public void bundle(String id, String action, boolean mobileData) {
            Bundles.Bundle b = "florence".equals(id) ? Bundles.FLORENCE : "live".equals(id) ? Bundles.LIVE : null;
            if (b == null) return;
            ui.post(() -> {
                if ("start".equals(action)) {
                    String err = Bundles.start(MainActivity.this, b, mobileData);
                    if (err != null) js("FIUI.onError(" + q(err) + ")");
                } else if ("cancel".equals(action)) {
                    Bundles.cancel(MainActivity.this, b);
                } else if ("delete".equals(action) && !running) {
                    if (b == Bundles.FLORENCE) FlorenceHolder.release();
                    Bundles.delete(MainActivity.this, b);
                }
                pushState();
                ui.removeCallbacks(downloadTick); ui.post(downloadTick);
            });
        }
        @JavascriptInterface public void openLive() {
            ui.post(() -> startActivity(new Intent(MainActivity.this, LiveActivity.class)));
        }
        @JavascriptInterface public void cancel() { cancelFind(); }
        @JavascriptInterface public void share(String base64) { shareImage(base64); }
        @JavascriptInterface public void setThreads(int n) {
            prefs.edit().putInt("threads", Math.max(0, Math.min(16, n))).apply();
            pushState();
            ui.post(MainActivity.this::rewarm);
        }
        @JavascriptInterface public void setRepack(boolean on) {
            prefs.edit().putBoolean("repack", on).apply();
            pushState();
            ui.post(MainActivity.this::rewarm);
        }
        @JavascriptInterface public void setVitQ8(boolean on) {
            prefs.edit().putBoolean("vitq8", on).apply();
            pushState();
            ui.post(MainActivity.this::rewarm);
        }
        @JavascriptInterface public void setProfile(boolean on) {
            prefs.edit().putBoolean("profile", on).apply();
            pushState();
        }
        @JavascriptInterface public void haptic() { buzz(); }
        @JavascriptInterface public void openLink(String which) {
            String url;
            switch (which) {
                case "license": url = "https://huggingface.co/nvidia/LocateAnything-3B"; break;
                case "engine": url = "https://github.com/mudler/locate-anything.cpp"; break;
                case "app": url = "https://github.com/gpguba/FindIt"; break;
                default: return;
            }
            ui.post(() -> {
                try { startActivity(new Intent(Intent.ACTION_VIEW, Uri.parse(url))); } catch (Exception ignored) { }
            });
        }
    }
}
