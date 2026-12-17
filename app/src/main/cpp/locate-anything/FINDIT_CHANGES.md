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
- **Repacked 4-bit weights** (`model_loader.*`, `repack_for_cpu`): the Q4_K language-model
  matmul weights (`lm.blk.*` attention/MLP and `lm.output`) are copied into ggml's
  `CPU_REPACK` buffer, which re-lays them out for the int8 matrix-multiply kernels
  (NEON+i8mm on phones, AVX2 on PCs). Same quantised values; ~1.7 GB more RAM.
  `LA_NO_REPACK=1` turns it off. Only those tensors are moved, because they are only ever
  used as `ggml_mul_mat` src0, the one op the repacked layout supports.
- **Prefetch** (`model_loader.cpp`): `madvise(MADV_WILLNEED)` on the mapping right after load.
- **8-bit vision, opt-in** (`model_loader.*`, `quantize_vit_q8`, `LA_VIT_Q8=1`): vision
  `wqkv`/`wo`/`fc0` and projector weights converted f32 → Q8_0 at load (repacked for i8mm
  when available). `fc1` (rows of 4304, not a multiple of 32) stays f32. Changes results
  slightly (~0.8% per matmul in the host test), hence opt-in.
- **Per-op profiling, opt-in** (`backend.cpp` `compute_profiled`, `la_capi_set_profile`):
  vision/project/prefill graphs run node by node, timed per op kind with FLOPs.
- **Per-run stats** (`la_control.*`): stage durations and token counts, `la_capi_stats_json()`.
- **Logging** (`common.hpp`): `LA_LOG` goes to logcat on Android.

Build: ggml with llamafile (tinyBLAS) on for the f32 vision-encoder matmuls; every
LocateAnything GGUF keeps the vision tower in f32 (only the LM is quantised). ggml itself
disables llamafile on i8mm builds, so `../cmake/patch_ggml.cmake` patches `ggml-cpu.c` at
configure time to keep it for f32 weights only (quantised weights still use ggml's i8mm
kernels).

Host tests for these are in `tests/host/` (`test_repack` needs `-DFINDIT_HOST_NATIVE=ON`).
