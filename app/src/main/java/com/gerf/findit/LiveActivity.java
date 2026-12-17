package com.gerf.findit;

import android.Manifest;
import android.app.Activity;
import android.content.Context;
import android.content.SharedPreferences;
import android.content.pm.PackageManager;
import android.graphics.ImageFormat;
import android.graphics.Matrix;
import android.graphics.RectF;
import android.graphics.SurfaceTexture;
import android.hardware.camera2.CameraAccessException;
import android.hardware.camera2.CameraCaptureSession;
import android.hardware.camera2.CameraCharacteristics;
import android.hardware.camera2.CameraDevice;
import android.hardware.camera2.CameraManager;
import android.hardware.camera2.CaptureRequest;
import android.hardware.camera2.params.StreamConfigurationMap;
import android.media.Image;
import android.media.ImageReader;
import android.net.Uri;
import android.os.Bundle;
import android.os.Handler;
import android.os.HandlerThread;
import android.os.Looper;
import android.util.Size;
import android.view.Surface;
import android.view.TextureView;
import android.view.View;
import android.view.WindowManager;
import android.webkit.JavascriptInterface;
import android.webkit.WebResourceRequest;
import android.webkit.WebResourceResponse;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.FrameLayout;

import com.gerf.findit.core.Det;
import com.gerf.findit.core.ImageOps;
import com.gerf.findit.core.YoloeLive;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;

/**
 * Live mode: back camera preview (TextureView) with a transparent WebView on top
 * (assets/live.html) that holds the controls and draws the boxes. Frames are
 * analysed at 640x480 by YOLOE-26 on a background thread, newest frame only.
 */
public class LiveActivity extends Activity {
    private static final String HOST = "appassets.androidplatform.net";
    private static final int REQ_CAMERA = 21;

    private TextureView preview;
    private WebView web;
    private final Handler ui = new Handler(Looper.getMainLooper());
    private HandlerThread camThread, aiThread;
    private Handler camHandler, aiHandler;
    private CameraDevice camera;
    private CameraCaptureSession session;
    private ImageReader reader;
    private Size previewSize, analysisSize;
    private int sensorOrientation = 90;
    private boolean pageReady = false, torch = false, hasFlash = false;
    private boolean askedPermission = false, opening = false;
    private volatile boolean paused = false, busy = false;
    private volatile List<String> prompts = Collections.emptyList();
    private volatile boolean promptsDirty = false;
    private volatile float conf = 0.25f;
    private SharedPreferences prefs;
    private YoloeLive yoloe;
    private float[] tensor;
    private final float[] lb = new float[5];
    private long lastFrameNs = 0, frames = 0;
    private double fps = 0;

    private boolean wasReady, wasSmallReady;

    private final Runnable downloadTick = new Runnable() {
        @Override public void run() {
            pushState();
            boolean ready = modelsReady(), smallReady = Bundles.ready(LiveActivity.this, Bundles.LIVE_S);
            if (ready && !wasReady && camera == null) startIfReady();
            if (smallReady && !wasSmallReady && prefs.getBoolean("live_small", false) && aiHandler != null) {
                aiHandler.post(() -> { yoloe = LiveEngine.get(LiveActivity.this, true); promptsDirty = true; pushState(); });
            }
            wasReady = ready; wasSmallReady = smallReady;
            if (Bundles.downloading(LiveActivity.this, Bundles.LIVE) || Bundles.downloading(LiveActivity.this, Bundles.LIVE_S))
                ui.postDelayed(this, 1000);
        }
    };

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        prefs = getSharedPreferences("findit", MODE_PRIVATE);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        getWindow().setStatusBarColor(0xFF000000);
        getWindow().setNavigationBarColor(0xFF000000);
        FrameLayout root = new FrameLayout(this);
        root.setBackgroundColor(0xFF000000);
        preview = new TextureView(this);
        root.addView(preview, new FrameLayout.LayoutParams(-1, -1));
        web = new WebView(this);
        web.setBackgroundColor(0x00000000);
        web.getSettings().setJavaScriptEnabled(true);
        web.getSettings().setDomStorageEnabled(true);
        web.getSettings().setAllowFileAccess(false);
        web.getSettings().setAllowContentAccess(false);
        web.addJavascriptInterface(new Bridge(), "FILive");
        web.setWebChromeClient(new android.webkit.WebChromeClient() {
            @Override public boolean onConsoleMessage(android.webkit.ConsoleMessage m) {
                android.util.Log.println(m.messageLevel() == android.webkit.ConsoleMessage.MessageLevel.ERROR
                        ? android.util.Log.ERROR : android.util.Log.INFO, "FindItJS",
                        m.message() + " (" + m.sourceId() + ":" + m.lineNumber() + ")");
                return true;
            }
        });

        web.setWebViewClient(new WebViewClient() {
            @Override public WebResourceResponse shouldInterceptRequest(WebView v, WebResourceRequest r) {
                Uri u = r.getUrl();
                if (!HOST.equals(u.getHost())) return new WebResourceResponse("text/plain", "utf-8", new ByteArrayInputStream(new byte[0]));
                try {
                    String path = u.getPath() == null ? "/live.html" : u.getPath();
                    InputStream in = getAssets().open(path.substring(1));
                    return new WebResourceResponse(path.endsWith(".html") ? "text/html" : "application/octet-stream", "utf-8", in);
                } catch (IOException e) {
                    return new WebResourceResponse("text/plain", "utf-8", new ByteArrayInputStream(new byte[0]));
                }
            }
            @Override public boolean shouldOverrideUrlLoading(WebView v, WebResourceRequest r) { return true; }
            @Override public void onPageFinished(WebView v, String url) {
                pageReady = true;
                wasReady = modelsReady();
                wasSmallReady = Bundles.ready(LiveActivity.this, Bundles.LIVE_S);
                pushState();
                pushLayout();
                if (Bundles.downloading(LiveActivity.this, Bundles.LIVE)) ui.post(downloadTick);
                if (SelfTest.active) ui.postDelayed(() -> web.evaluateJavascript(SelfTest.asset(LiveActivity.this, "selftest-live.js"), null), 1500);
            }
        });
        root.addView(web, new FrameLayout.LayoutParams(-1, -1));
        setContentView(root);
        web.loadUrl("https://" + HOST + "/live.html");
        preview.addOnLayoutChangeListener((v, l, t, r, b, ol, ot, or, ob) -> { configureTransform(); pushLayout(); });
    }

    @Override protected void onResume() {
        super.onResume();
        camThread = new HandlerThread("camera"); camThread.start(); camHandler = new Handler(camThread.getLooper());
        aiThread = new HandlerThread("live-ai"); aiThread.start(); aiHandler = new Handler(aiThread.getLooper());
        startIfReady();
    }

    @Override protected void onPause() {
        closeCamera();
        if (camThread != null) { camThread.quitSafely(); camThread = null; }
        if (aiThread != null) { aiThread.quitSafely(); aiThread = null; }
        ui.removeCallbacks(downloadTick);
        super.onPause();
    }

    @Override public void onBackPressed() { finish(); }

    private void js(String code) {
        if (!pageReady) return;
        ui.post(() -> web.evaluateJavascript(code, null));
    }

    private boolean modelsReady() { return Bundles.ready(this, Bundles.LIVE); }

    private void pushState() {
        try {
            JSONObject o = new JSONObject();
            o.put("ready", modelsReady());
            o.put("live", Bundles.status(this, Bundles.LIVE));
            o.put("liveS", Bundles.status(this, Bundles.LIVE_S));
            o.put("small", prefs.getBoolean("live_small", false));
            o.put("camera", checkSelfPermission(Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED);
            o.put("error", LiveEngine.lastError);
            o.put("torch", torch);
            o.put("hasFlash", hasFlash);
            js("window.Live && Live.onState(" + o + ")");
        } catch (Exception ignored) { }
    }

    /** Where the upright camera image sits in the view (centre-crop), in CSS pixels. */
    private void pushLayout() {
        if (analysisSize == null || preview.getWidth() == 0) return;
        int rot = frameRotation();
        float fw = (rot % 180 == 0) ? analysisSize.getWidth() : analysisSize.getHeight();
        float fh = (rot % 180 == 0) ? analysisSize.getHeight() : analysisSize.getWidth();
        float vw = preview.getWidth(), vh = preview.getHeight();
        float s = Math.max(vw / fw, vh / fh);
        float d = getResources().getDisplayMetrics().density;
        float w = fw * s, h = fh * s;
        js(String.format(java.util.Locale.US, "window.Live && Live.onLayout(%.1f,%.1f,%.1f,%.1f)",
                (vw - w) / 2 / d, (vh - h) / 2 / d, w / d, h / d));
    }

    private int displayRotationDegrees() {
        int r = getWindowManager().getDefaultDisplay().getRotation();
        return r == Surface.ROTATION_90 ? 90 : r == Surface.ROTATION_180 ? 180 : r == Surface.ROTATION_270 ? 270 : 0;
    }

    /** Clockwise rotation that makes a back-camera frame upright on screen. */
    private int frameRotation() { return (sensorOrientation - displayRotationDegrees() + 360) % 360; }

    private void startIfReady() { startIfReady(false); }

    /** userAsked: the "Allow camera" button; otherwise only ask once per visit (no re-prompt loop). */
    private void startIfReady(boolean userAsked) {
        if (!modelsReady()) { pushState(); return; }
        if (checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            if (userAsked || !askedPermission) {
                askedPermission = true;
                requestPermissions(new String[]{Manifest.permission.CAMERA}, REQ_CAMERA);
            } else {
                pushState();
            }
            return;
        }
        if (camera != null || opening) return;
        aiHandler.post(() -> {
            yoloe = LiveEngine.get(this, prefs.getBoolean("live_small", false));
            pushState();
            if (yoloe != null) {
                yoloe.conf = conf;
                promptsDirty = true;
                ui.post(this::openCameraWhenReady);
            }
        });
    }

    @Override
    public void onRequestPermissionsResult(int req, String[] perms, int[] res) {
        if (req == REQ_CAMERA) {
            if (res.length > 0 && res[0] == PackageManager.PERMISSION_GRANTED) startIfReady();
            else pushState();
        }
    }

    private void openCameraWhenReady() {
        if (preview.isAvailable()) { openCamera(); return; }
        preview.setSurfaceTextureListener(new TextureView.SurfaceTextureListener() {
            @Override public void onSurfaceTextureAvailable(SurfaceTexture s, int w, int h) { openCamera(); }
            @Override public void onSurfaceTextureSizeChanged(SurfaceTexture s, int w, int h) { configureTransform(); pushLayout(); }
            @Override public boolean onSurfaceTextureDestroyed(SurfaceTexture s) { return true; }
            @Override public void onSurfaceTextureUpdated(SurfaceTexture s) { }
        });
    }

    private static boolean is43(Size s) { return s.getWidth() * 3 == s.getHeight() * 4; }

    private void openCamera() {
        if (camera != null || opening || camHandler == null) return;
        opening = true;
        CameraManager cm = (CameraManager) getSystemService(Context.CAMERA_SERVICE);
        try {
            String id = null;
            for (String c : cm.getCameraIdList()) {
                Integer f = cm.getCameraCharacteristics(c).get(CameraCharacteristics.LENS_FACING);
                if (f != null && f == CameraCharacteristics.LENS_FACING_BACK) { id = c; break; }
            }
            if (id == null) { opening = false; js("Live.onError('No back camera found')"); return; }
            CameraCharacteristics ch = cm.getCameraCharacteristics(id);
            Integer so = ch.get(CameraCharacteristics.SENSOR_ORIENTATION);
            sensorOrientation = so == null ? 90 : so;
            Boolean fl = ch.get(CameraCharacteristics.FLASH_INFO_AVAILABLE);
            hasFlash = fl != null && fl;
            StreamConfigurationMap map = ch.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP);
            if (map == null) { opening = false; return; }
            Size best = null, analysis = null;
            for (Size s : map.getOutputSizes(SurfaceTexture.class))
                if (is43(s) && s.getWidth() <= 1920 && (best == null || s.getWidth() > best.getWidth())) best = s;
            for (Size s : map.getOutputSizes(ImageFormat.YUV_420_888))
                if (is43(s) && s.getWidth() >= 640 && (analysis == null || s.getWidth() < analysis.getWidth())) analysis = s;
            previewSize = best != null ? best : new Size(1280, 960);
            analysisSize = analysis != null ? analysis : new Size(640, 480);
            tensor = new float[3 * YoloeLive.W * YoloeLive.H];
            reader = ImageReader.newInstance(analysisSize.getWidth(), analysisSize.getHeight(), ImageFormat.YUV_420_888, 3);
            reader.setOnImageAvailableListener(this::onFrame, camHandler);
            //noinspection MissingPermission
            cm.openCamera(id, new CameraDevice.StateCallback() {
                @Override public void onOpened(CameraDevice d) { opening = false; camera = d; startSession(); }
                @Override public void onDisconnected(CameraDevice d) { opening = false; d.close(); camera = null; }
                @Override public void onError(CameraDevice d, int e) {
                    android.util.Log.e(SelfTest.TAG, "camera error " + e);
                    opening = false; d.close(); camera = null; js("Live.onError('Camera error " + e + "')");
                }
            }, camHandler);
            ui.post(() -> { configureTransform(); pushLayout(); pushState(); });
        } catch (CameraAccessException | SecurityException e) {
            android.util.Log.e(SelfTest.TAG, "open camera", e);
            opening = false;
            js("Live.onError(" + JSONObject.quote("Can't open the camera: " + e.getMessage()) + ")");
        }
    }

    private CaptureRequest.Builder request;

    private void startSession() {
        try {
            SurfaceTexture st = preview.getSurfaceTexture();
            if (st == null) return;
            st.setDefaultBufferSize(previewSize.getWidth(), previewSize.getHeight());
            Surface view = new Surface(st);
            request = camera.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW);
            request.addTarget(view);
            request.addTarget(reader.getSurface());
            request.set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_VIDEO);
            //noinspection deprecation
            camera.createCaptureSession(Arrays.asList(view, reader.getSurface()), new CameraCaptureSession.StateCallback() {
                @Override public void onConfigured(CameraCaptureSession s) {
                    session = s;
                    applyRequest();
                }
                @Override public void onConfigureFailed(CameraCaptureSession s) {
                    android.util.Log.e(SelfTest.TAG, "camera session configure failed " + previewSize + " + " + analysisSize);
                    js("Live.onError('Camera setup failed')");
                }
            }, camHandler);
        } catch (CameraAccessException | RuntimeException e) {
            android.util.Log.e(SelfTest.TAG, "camera session", e);
            js("Live.onError(" + JSONObject.quote("Camera setup failed: " + SelfTest.describe(e)) + ")");
        }
    }

    private void applyRequest() {
        if (session == null || request == null) return;
        try {
            request.set(CaptureRequest.FLASH_MODE, torch ? CaptureRequest.FLASH_MODE_TORCH : CaptureRequest.FLASH_MODE_OFF);
            session.setRepeatingRequest(request.build(), null, camHandler);
        } catch (CameraAccessException | IllegalStateException ignored) { }
    }

    private void closeCamera() {
        try { if (session != null) session.close(); } catch (Exception ignored) { }
        session = null;
        if (camera != null) { camera.close(); camera = null; }
        opening = false;
        if (reader != null) { reader.close(); reader = null; }
    }

    /** Centre-crop the preview to fill the view (Camera2Basic's transform, cropping instead of stretching). */
    private void configureTransform() {
        if (previewSize == null || preview.getWidth() == 0) return;
        final int vw = preview.getWidth(), vh = preview.getHeight();
        final int rot = getWindowManager().getDefaultDisplay().getRotation();
        Matrix m = new Matrix();
        RectF view = new RectF(0, 0, vw, vh);
        float cx = view.centerX(), cy = view.centerY();
        if (rot == Surface.ROTATION_90 || rot == Surface.ROTATION_270) {
            RectF buf = new RectF(0, 0, previewSize.getHeight(), previewSize.getWidth());
            buf.offset(cx - buf.centerX(), cy - buf.centerY());
            m.setRectToRect(view, buf, Matrix.ScaleToFit.FILL);
            float s = Math.max((float) vh / previewSize.getHeight(), (float) vw / previewSize.getWidth());
            m.postScale(s, s, cx, cy);
            m.postRotate(90 * (rot - 2), cx, cy);
        } else {
            // Content arrives upright but stretched to the view; crop to the camera's aspect.
            float aspect = (float) previewSize.getHeight() / previewSize.getWidth();   // portrait w/h
            float va = (float) vw / vh;
            float sx = 1, sy = 1;
            if (va < aspect) sx = aspect / va; else sy = va / aspect;
            m.setScale(sx, sy, cx, cy);
            if (rot == Surface.ROTATION_180) m.postRotate(180, cx, cy);
        }
        preview.setTransform(m);
    }

    /**
     * Camera thread: take the newest frame, convert it to the model's input and release it
     * straight away, so the camera never waits on the model. Frames that arrive while the
     * model is busy are dropped.
     */
    private void onFrame(ImageReader r) {
        Image img = r.acquireLatestImage();
        if (img == null) return;
        try {
            final YoloeLive y = yoloe;
            final Handler ai = aiHandler;
            if (paused || busy || y == null || ai == null) return;
            if (y.labels().isEmpty() && !promptsDirty) return;
            busy = true;
            long t0 = System.nanoTime();
            Image.Plane[] p = img.getPlanes();
            LiveFrames.yuvToTensor(p[0].getBuffer(), p[1].getBuffer(), p[2].getBuffer(), img.getWidth(), img.getHeight(),
                    p[0].getRowStride(), p[1].getRowStride(), p[1].getPixelStride(), frameRotation(),
                    tensor, YoloeLive.W, YoloeLive.H, lb);
            final double convMs = (System.nanoTime() - t0) / 1e6;
            img.close();
            img = null;
            if (!ai.post(() -> detect(y, convMs))) busy = false;
        } catch (Throwable t) {
            busy = false;
            android.util.Log.e(SelfTest.TAG, "live frame", t);
            js("Live.onError(" + JSONObject.quote("Camera frame failed: " + SelfTest.describe(t)) + ")");
        } finally {
            if (img != null) img.close();
        }
    }

    /** Model thread: one converted frame (tensor + lb, owned by this thread while busy). */
    private void detect(YoloeLive y, double convMs) {
        try {
            List<Det> dets;
            synchronized (y) {   // the self-test photo check shares the model
                // A frame queued before a Nano/Small switch: its model is closed now. Skip it.
                if (y != yoloe) return;
                if (promptsDirty) {
                    promptsDirty = false;
                    y.setPrompts(prompts);
                    js("Live.onPrompts(" + new JSONArray(y.labels()) + "," + String.format(java.util.Locale.US, "%.0f", y.lastTextMs) + ")");
                }
                y.conf = conf;
                if (y.labels().isEmpty()) return;
                ImageOps.Letterbox box = ImageOps.Letterbox.of(lb[0], (int) lb[1], (int) lb[2], (int) lb[3], (int) lb[4]);
                dets = y.detectPrepared(tensor, box);
            }
            long now = System.nanoTime();
            if (lastFrameNs > 0) {
                double inst = 1e9 / (now - lastFrameNs);
                fps = fps == 0 ? inst : fps * 0.85 + inst * 0.15;
            }
            lastFrameNs = now;
            if (++frames % 30 == 1) android.util.Log.i(SelfTest.TAG, String.format(java.util.Locale.US,
                    "live frame %d: %dx%d rot %d, %d boxes, conv %.1f ms, run %.1f ms, %.1f fps",
                    frames, analysisSize.getWidth(), analysisSize.getHeight(), frameRotation(), dets.size(), convMs, y.lastRunMs, fps));
            JSONArray out = new JSONArray();
            for (Det d : dets) {
                JSONObject o = new JSONObject();
                o.put("l", d.label);
                o.put("s", Math.round(d.score * 100) / 100.0);
                o.put("b", new JSONArray(new double[]{d.x1 / lb[3], d.y1 / lb[4], d.x2 / lb[3], d.y2 / lb[4]}));
                out.put(o);
            }
            js(String.format(java.util.Locale.US, "Live.onFrame(%s,%.1f,%.1f,%.1f,%.1f)", out, fps, convMs, y.lastRunMs, y.lastPostMs));
        } catch (Throwable t) {
            android.util.Log.e(SelfTest.TAG, "live detect", t);
            js("Live.onError(" + JSONObject.quote("Detection failed: " + SelfTest.describe(t)) + ")");
        } finally {
            busy = false;
        }
    }

    private class Bridge {
        @JavascriptInterface public void setPrompts(String text) {
            List<String> list = new ArrayList<>();
            for (String s : text.split("[,;\\n]")) if (!s.trim().isEmpty()) list.add(s.trim());
            prompts = list;
            promptsDirty = true;
            prefs.edit().putString("live_prompts", text).apply();
        }
        @JavascriptInterface public String savedPrompts() { return prefs.getString("live_prompts", "person, car"); }
        @JavascriptInterface public void setConf(float c) { conf = Math.max(0.05f, Math.min(0.95f, c)); }
        @JavascriptInterface public void setPaused(boolean p) { paused = p; }
        @JavascriptInterface public void setTorch(boolean on) { torch = on; ui.post(LiveActivity.this::applyRequest); }
        @JavascriptInterface public void setSmall(boolean on) {
            prefs.edit().putBoolean("live_small", on).apply();
            if (on && !Bundles.ready(LiveActivity.this, Bundles.LIVE_S)) {
                String err = Bundles.start(LiveActivity.this, Bundles.LIVE_S, true);
                if (err != null) js("Live.onError(" + JSONObject.quote(err) + ")");
                ui.post(downloadTick);
                return;
            }
            if (aiHandler != null) aiHandler.post(() -> {
                yoloe = LiveEngine.get(LiveActivity.this, on);
                promptsDirty = true;
                pushState();
            });
        }
        @JavascriptInterface public void download(boolean mobileData) {
            String err = Bundles.start(LiveActivity.this, Bundles.LIVE, mobileData);
            if (err != null) js("Live.onError(" + JSONObject.quote(err) + ")");
            ui.post(downloadTick);
        }
        @JavascriptInterface public void cancelDownload() { Bundles.cancel(LiveActivity.this, Bundles.LIVE); pushState(); }
        @JavascriptInterface public void start() { ui.post(() -> startIfReady(true)); }
        @JavascriptInterface public void close() { ui.post(LiveActivity.this::finish); }
        @JavascriptInterface public String state() { return "{}"; }
        /** Self-test only: Live models on the self-test photo, same code as camera frames but from ARGB. */
        @JavascriptInterface public String selfTestPhoto(String promptText) {
            if (!SelfTest.active) return "";
            try {
                android.graphics.Bitmap b = android.graphics.BitmapFactory.decodeFile(SelfTest.photo(LiveActivity.this).getPath());
                if (b == null) return "{\"error\":\"no photo\"}";
                int w = b.getWidth(), h = b.getHeight();
                int[] px = new int[w * h];
                b.getPixels(px, 0, w, 0, 0, w, h);
                YoloeLive y = LiveEngine.get(LiveActivity.this, false);
                if (y == null) return new JSONObject().put("error", LiveEngine.lastError).toString();
                List<String> ps = new ArrayList<>();
                for (String s : promptText.split(",")) if (!s.trim().isEmpty()) ps.add(s.trim());
                synchronized (y) {
                    y.setPrompts(ps);
                    List<Det> dets = y.detect(px, w, h);
                    JSONArray out = new JSONArray();
                    for (Det d : dets) out.put(new JSONObject().put("l", d.label).put("s", Math.round(d.score * 100) / 100.0)
                            .put("b", new JSONArray(new double[]{d.x1, d.y1, d.x2, d.y2})));
                    promptsDirty = true;   // camera frames go back to the page's prompts
                    return new JSONObject().put("w", w).put("h", h).put("dets", out)
                            .put("runMs", y.lastRunMs).put("textMs", y.lastTextMs).toString();
                }
            } catch (Throwable t) {
                android.util.Log.e(SelfTest.TAG, "self-test photo", t);
                return "{\"error\":" + JSONObject.quote(SelfTest.describe(t)) + "}";
            }
        }
    }
}
