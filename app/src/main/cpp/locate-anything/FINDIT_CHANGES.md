# Vendored locate-anything.cpp

Source: https://github.com/mudler/locate-anything.cpp at commit `77376ab` (MIT, see `LICENSE`),
with ggml at `7142aa6` (git submodule in `../ggml`).

Left out: `cli.*`, `quantize.*`, `visualize.*` (CLI-only).

Changes for running on a phone:

- **mmap weights** (`model_loader.*`): tensors point into a read-only mapping of the GGUF
  instead of a ~5 GB malloc copy, so the kernel can page them instead of killing the app.
  A truncated file is rejected with a log line instead of reading past the end.
- **Cancel / stage / live boxes** (new `la_control.*`, hooks in `backend.cpp`, `engine.cpp`,
  `lm.cpp`): a ggml CPU abort callback, a stage counter the UI polls, and the tokens decoded
  so far so boxes can be drawn as they appear.
- **Raw RGB input** (`engine.*`, `la_capi.*`): `la_capi_locate_rgb` takes pixels the app has
  already decoded and resized, plus `la_capi_control_reset/request_abort/aborted/stage/partial_json`.
- **Logging** (`common.hpp`): `LA_LOG` goes to logcat on Android.

Host tests for these are in `tests/host/`.
