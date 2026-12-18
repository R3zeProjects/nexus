# Nexus optimization module for llama.cpp (fork "nexus-rewrite")
#
# Works standalone (cmake -S nexus -B build) and as a subdirectory of llama.cpp.

if (CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    cmake_minimum_required(VERSION 3.14)
    project(nexus C)
    set(NEXUS_STANDALONE ON)
else()
    set(NEXUS_STANDALONE OFF)
endif()

set(NEXUS_SOURCES
    src/nexus.c
    src/nexus-offload.c
    src/nexus-gpu-detect.c
    src/nexus-integration.c
    src/nexus-kv-cache.c
)

add_library(nexus-objects OBJECT ${NEXUS_SOURCES})
target_include_directories(nexus-objects PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
set_target_properties(nexus-objects PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON POSITION_INDEPENDENT_CODE ON)

if (NOT WIN32)
    target_link_libraries(nexus-objects PUBLIC m)
endif()

add_library(nexus STATIC)
target_link_libraries(nexus PUBLIC nexus-objects)

if (WIN32)
    target_compile_definitions(nexus-objects PRIVATE _CRT_SECURE_NO_WARNINGS)
endif()

if (NOT MSVC)
    target_compile_options(nexus-objects PRIVATE -Wall -Wextra)
endif()

# Optional CUDA detection path (uses cudart only when ggml is built with CUDA)
if (GGML_CUDA)
    find_package(CUDAToolkit)
    if (CUDAToolkit_FOUND)
        target_compile_definitions(nexus-objects PRIVATE GGML_CUDA)
        target_link_libraries(nexus-objects PUBLIC CUDA::cudart)
    endif()
endif()

# Tests
option(NEXUS_BUILD_TESTS "Build nexus tests" ON)
if (NEXUS_BUILD_TESTS)
    if (NEXUS_STANDALONE)
        enable_testing()
    endif()
    add_executable(test-nexus-offload tests/test-offload.c)
    target_link_libraries(test-nexus-offload PRIVATE nexus)
    add_test(NAME nexus-offload COMMAND test-nexus-offload)
    add_executable(test-nexus-qwen-tail tests/test-qwen-tail.c)
    target_link_libraries(test-nexus-qwen-tail PRIVATE nexus)
    add_test(NAME nexus-qwen-tail COMMAND test-nexus-qwen-tail)
    add_executable(test-nexus-kv-cache tests/test-kv-cache.c)
    target_link_libraries(test-nexus-kv-cache PRIVATE nexus)
    add_test(NAME nexus-kv-cache COMMAND test-nexus-kv-cache)
endif()

option(NEXUS_TITAN_C "Build the optional static Titan CPU C API alongside nexus" OFF)
if (NEXUS_TITAN_C OR (NEXUS_TITAN_CPU AND NOT NEXUS_TITAN_GPU))
    add_subdirectory(titan)
endif()
