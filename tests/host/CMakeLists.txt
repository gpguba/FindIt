# Host (desktop) build of the same native code the app uses, for tests.
cmake_minimum_required(VERSION 3.18)
project(findit_host_tests LANGUAGES C CXX)
add_subdirectory(../../app/src/main/cpp findit)
add_executable(test_mmap_loader test_mmap_loader.cpp)
target_include_directories(test_mmap_loader PRIVATE ../../app/src/main/cpp/locate-anything/src)
target_link_libraries(test_mmap_loader PRIVATE locate_anything)
add_executable(capi_smoke capi_smoke.cpp)
target_link_libraries(capi_smoke PRIVATE locate_anything)
