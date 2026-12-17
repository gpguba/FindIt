# Find It

Type what you're looking for and Find It draws a box round it in your photo: "keys, wallet",
"the blue mug on the shelf", "the word EXIT". It runs NVIDIA's
[LocateAnything-3B](https://huggingface.co/nvidia/LocateAnything-3B) on the phone through
[locate-anything.cpp](https://github.com/mudler/locate-anything.cpp), so photos never leave it.

Two lighter engines sit alongside it:

- **Live** (the camera button): boxes on the camera feed as you move, from any typed name.
  YOLOE-26 plus the MobileCLIP2 text encoder through ONNX Runtime. ~81 MB download (Nano),
  +45 MB for the more accurate Small.
- **Florence-2** (Settings → Photo engine): Microsoft's Florence-2 base, 8-bit, 0.28 GB.
  Seconds per photo instead of tens of seconds, and good at reading text, but it follows long
  descriptions less well than LocateAnything.

## Download

Latest APK: https://github.com/gpguba/FindIt/releases/latest/download/FindIt.apk

Every push to `main` builds a new APK with GitHub Actions and publishes it as a release.

## What it needs

- A 64-bit **ARMv8.6** phone (dot product, int8 matrix multiply, fp16, bf16), which means
  roughly 2022+ flagships. The app checks this on first run.
- **8 GB+ RAM** (12 GB is comfortable) and **~5 GB** free storage.
- A one-time model download from Hugging Face (`mudler/locate-anything.cpp-gguf`):
  q4_k 4.7 GB (default), q5_k 5.1 GB, q6_k 5.5 GB, q8_0 6.3 GB. Or import a `.gguf` you
  already have.

Speed: on the author's 16-core desktop the q4_k model takes ~4.3 s per 448 px image. A phone
is several times slower, so expect tens of seconds; boxes appear live as they're found.

## Using it

**Live**: tap the camera button in the header, type things to look for ("keys, wallet, red
mug"; up to 16), point the phone. Chips show how many of each are in view; the slider sets how
sure it has to be. Nano is fast; Small finds smaller things. Prompts are remembered.

**Photos**:

1. Take or pick a photo (or share one to Find It from the gallery).
2. Choose a mode: **Objects** (comma-separated list), **One thing** (a description, best match),
   **Text** (find specific words), **All text**.
3. Tap **Find**. Tap a result to zoom to it; **Share** sends the photo with boxes drawn on.

Under each result, **Where the time went** splits the search into looking (vision
encoder), reading (language model over the prompt and image tokens) and writing boxes,
with token and pass counts.

Settings: **Detail** 448 / 640 / 896 px (smaller is faster), **Decoding** Parallel (default:
a whole box per pass, with early stop; on a 17-car photo 35 passes vs 99 for Exact) or Exact, **Threads** (auto = the
phone's big cores), **Fast 4-bit kernels** (repacks the language-model weights for the
CPU's int8 matrix instructions; same results, ~1.7 GB more RAM; q4_k model only),
**8-bit vision** (experimental: most vision-encoder weights converted to 8-bit at load),
**Detailed timing** (times every op in the looking/reading steps and lists the biggest, with
GFLOP/s). Each result also notes the phone's thermal state, since a hot phone throttles.

## Licences

App code and the locate-anything.cpp port: MIT. Find It downloads model weights on the phone;
the APK bundles none.

- LocateAnything-3B: NVIDIA, **non-commercial use only**.
- Florence-2 base: Microsoft, MIT (8-bit ONNX export from `onnx-community/Florence-2-base-ft`).
- YOLOE-26: Ultralytics, **AGPL-3.0**. The exported ONNX files and the script that makes them
  (`tools/export_live.py`) are public in this repo.
- MobileCLIP2-B text encoder: Apple, **Apple Machine Learning Research Model License
  (research, non-commercial)**. The int8 ONNX in the `live-models-v1` release is a modified
  derivative; `MobileCLIP2-LICENSE.txt` there says what changed.
- CLIP tokenizer vocabulary (`clip_bpe_vocab.bin`, gzipped): OpenAI CLIP, MIT.

## Layout

- `app/src/main/assets/index.html`: the whole UI, one self-contained page. Opened in a desktop
  browser it runs against a simulated phone (preview bar at the top).
- `app/src/main/java/.../MainActivity.java`: serves the page, photos (EXIF-rotated), model
  download (DownloadManager) and import, runs inference on a worker thread.
- `app/src/main/cpp/`: JNI bridge, CPU check, CMake build; `locate-anything/` is the vendored
  engine (changes in `FINDIT_CHANGES.md`), `ggml/` a submodule. ggml is built for
  `armv8.6-a+dotprod+i8mm+fp16`, CPU only.
- `tests/host/`: desktop build of the same native code; mmap loader and C API tests. With a
  model on a PC: `capi_smoke model.gguf photo.jpg "keys</c>wallet" 1 640` runs the exact
  phone code path, including cancel.
- `app/src/main/assets/live.html`: Live overlay (prompts, boxes, stats) drawn over the camera.
  Also opens in a desktop browser with simulated detections.
- `app/src/main/java/.../LiveActivity.java`: Camera2 preview and 640x480 analysis frames,
  newest-frame-only; `cpp/yuv.cpp` turns YUV into the rotated, letterboxed model input.
- `app/src/main/java/.../Bundles.java`: downloads for the Florence-2 and Live model sets.
- `core/`: plain-Java pipelines shared by the app and desktop tests: `YoloeLive` (text
  embeddings, detection, NMS), `Florence` (encoder/decoder loop with KV cache, `<loc>` parsing),
  CLIP and byte-level BPE tokenizers.
- `tools/export_live.py` + `.github/workflows/models.yml`: export YOLOE-26 and the text encoder
  to ONNX, check them against Ultralytics and the original weights, publish `live-models-v1`.
- `core/src/test`: run with `FINDIT_MODELS=<dir> gradle :core:test`; CI runs them on every
  build against the released models (same boxes as Python, tokenizers identical, Florence
  finds the cats and reads text).
- `tests/test-ui.py`: UI flow in headless Chromium (needs Playwright).
