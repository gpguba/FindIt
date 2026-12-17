# Find It

Type what you're looking for and Find It draws a box round it in your photo: "keys, wallet",
"the blue mug on the shelf", "the word EXIT". It runs NVIDIA's
[LocateAnything-3B](https://huggingface.co/nvidia/LocateAnything-3B) on the phone through
[locate-anything.cpp](https://github.com/mudler/locate-anything.cpp), so photos never leave it.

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

App code and the locate-anything.cpp port: MIT. The **model weights are NVIDIA's, for
non-commercial use only**; Find It downloads them, it doesn't bundle them.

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
- `tests/test-ui.py`: UI flow in headless Chromium (needs Playwright).
