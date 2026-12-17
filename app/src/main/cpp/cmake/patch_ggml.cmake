# Find It: one small source patch to ggml, applied at configure time (idempotent).
#
# ggml-cpu.c turns llamafile's tinyBLAS off entirely when built with ARM i8mm,
# because ggml's own int8 kernels beat it for quantised weights. But
# LocateAnything's vision encoder ships as f32, which has no int8 path, so on
# phones it falls back to the plain f32 dot loop. Keep tinyBLAS for f32 weights
# only; quantised weights still go to ggml's i8mm kernels exactly as before.
set(_f "${CMAKE_CURRENT_LIST_DIR}/../ggml/src/ggml-cpu/ggml-cpu.c")
file(READ "${_f}" _src)
string(FIND "${_src}" "FINDIT_LLAMAFILE_OK" _done)
if(_done EQUAL -1)
    set(_a "#if defined(__ARM_FEATURE_SVE) || defined(__ARM_FEATURE_MATMUL_INT8)\n#undef GGML_USE_LLAMAFILE\n#endif\n")
    set(_a2 "#if defined(__ARM_FEATURE_SVE)\n#undef GGML_USE_LLAMAFILE\n#endif\n/* Find It: with i8mm keep llamafile, but only for f32 weights (see app cmake/patch_ggml.cmake) */\n#if defined(__ARM_FEATURE_MATMUL_INT8)\n#define FINDIT_LLAMAFILE_OK(t) ((t) == GGML_TYPE_F32)\n#else\n#define FINDIT_LLAMAFILE_OK(t) (1)\n#endif\n")
    set(_b "    if (src1_cont) {\n        for (int64_t i13 = 0; i13 < ne13; i13++)")
    set(_b2 "    if (src1_cont && FINDIT_LLAMAFILE_OK(src0->type)) {\n        for (int64_t i13 = 0; i13 < ne13; i13++)")
    set(_c "    if (src1->type != vec_dot_type) {\n        const void* wdata")
    set(_c2 "    if (src1->type != vec_dot_type && FINDIT_LLAMAFILE_OK(src0->type)) {\n        const void* wdata")
    foreach(_p a b c)
        string(FIND "${_src}" "${_${_p}}" _pos)
        if(_pos EQUAL -1)
            message(FATAL_ERROR "patch_ggml: pattern '${_p}' not found in ggml-cpu.c; ggml changed, update the patch")
        endif()
        string(REPLACE "${_${_p}}" "${_${_p}2}" _src "${_src}")
    endforeach()
    file(WRITE "${_f}" "${_src}")
    message(STATUS "patch_ggml: llamafile kept for f32 weights on i8mm builds")
else()
    message(STATUS "patch_ggml: already applied")
endif()
