cmake_minimum_required(VERSION 3.18)
project(findit LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_C_STANDARD 11)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE OR CMAKE_BUILD_TYPE STREQUAL "Debug")
    # The model is unusably slow without optimisation, even in debug APKs.
    set(CMAKE_BUILD_TYPE Release)
endif()

# ---- ggml: static, CPU only, tuned for ARMv8.6 phones (dotprod + i8mm + fp16) ----
set(GGML_BUILD_TESTS    OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(BUILD_SHARED_LIBS   OFF CACHE BOOL "" FORCE)
option(FINDIT_HOST_NATIVE "host test builds: tune ggml for this machine" OFF)
if(FINDIT_HOST_NATIVE AND NOT ANDROID)
    set(GGML_NATIVE ON CACHE BOOL "" FORCE)
else()
    set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
endif()
set(GGML_OPENMP         OFF CACHE BOOL "" FORCE)   # ggml's own thread pool; no libomp.so to ship
# llamafile's tinyBLAS: much faster f32 matmuls. The vision encoder ships as f32 in
# every LocateAnything GGUF. ggml disables it on i8mm builds; cmake/patch_ggml.cmake
# keeps it for f32 weights only.
set(GGML_LLAMAFILE      ON  CACHE BOOL "" FORCE)
set(GGML_CPU_REPACK     ON  CACHE BOOL "" FORCE)
set(GGML_CUDA   OFF CACHE BOOL "" FORCE)
set(GGML_METAL  OFF CACHE BOOL "" FORCE)
set(GGML_VULKAN OFF CACHE BOOL "" FORCE)
set(GGML_CANN   OFF CACHE BOOL "" FORCE)
if(ANDROID_ABI STREQUAL "arm64-v8a" OR CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
    set(GGML_CPU_ARM_ARCH "armv8.6-a+dotprod+i8mm+fp16" CACHE STRING "" FORCE)
endif()
include(cmake/patch_ggml.cmake)
add_subdirectory(ggml EXCLUDE_FROM_ALL)

# ---- locate-anything.cpp (vendored, see locate-anything/FINDIT_CHANGES.md) ----
set(LA_DIR ${CMAKE_CURRENT_SOURCE_DIR}/locate-anything)
set(LA_SOURCES
    ${LA_DIR}/src/model_loader.cpp
    ${LA_DIR}/src/tokenizer.cpp
    ${LA_DIR}/src/prompt.cpp
    ${LA_DIR}/src/backend.cpp
    ${LA_DIR}/src/vit_rope.cpp
    ${LA_DIR}/src/vit_posemb.cpp
    ${LA_DIR}/src/vit_encoder.cpp
    ${LA_DIR}/src/projector.cpp
    ${LA_DIR}/src/lm.cpp
    ${LA_DIR}/src/qwen2.cpp
    ${LA_DIR}/src/boxes.cpp
    ${LA_DIR}/src/mtp.cpp
    ${LA_DIR}/src/image_io.cpp
    ${LA_DIR}/src/pil_resize.cpp
    ${LA_DIR}/src/engine.cpp
    ${LA_DIR}/src/la_capi.cpp
    ${LA_DIR}/src/la_control.cpp
)
add_library(locate_anything STATIC ${LA_SOURCES})
target_include_directories(locate_anything
    PUBLIC  ${LA_DIR}/include
    PRIVATE ${LA_DIR}/src ${LA_DIR}/third_party ${LA_DIR}/third_party/stb)
target_link_libraries(locate_anything PUBLIC ggml)
target_compile_options(locate_anything PRIVATE -O3)

if(ANDROID)
    find_library(log-lib log)
    target_link_libraries(locate_anything PUBLIC ${log-lib})
    # Tiny CPU-feature probe, compiled for baseline armv8-a (see cpu_check.cpp).
    add_library(findit_cpu SHARED cpu_check.cpp yuv.cpp)
    target_compile_options(findit_cpu PRIVATE -O3)
    add_library(findit SHARED findit_jni.cpp)
    target_link_libraries(findit PRIVATE locate_anything ggml ${log-lib})
    # Keep the .so small: drop unused sections and hide everything but JNI entry points.
    target_link_options(findit PRIVATE -Wl,--gc-sections -Wl,--exclude-libs,ALL)
    # 16 KB page-size devices (Android 15+).
    target_link_options(findit     PRIVATE -Wl,-z,max-page-size=16384)
    target_link_options(findit_cpu PRIVATE -Wl,-z,max-page-size=16384)
endif()
