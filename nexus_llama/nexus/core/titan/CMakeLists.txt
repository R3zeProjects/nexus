# This target is explicit, never a fallback or replacement for nexus-engine.
# The static link resolves four private CPU objects before their stock archives.
if(CMAKE_VERSION VERSION_LESS 3.20 OR NOT CMAKE_SYSTEM_NAME STREQUAL "Linux"
   OR NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$"
   OR NOT CMAKE_CXX_COMPILER_ID STREQUAL "GNU" OR CMAKE_CXX_COMPILER_VERSION VERSION_LESS 13
   OR NOT CMAKE_C_COMPILER_ID STREQUAL "GNU" OR CMAKE_CROSSCOMPILING
   OR NOT CMAKE_BUILD_TYPE STREQUAL "Release" OR CMAKE_CONFIGURATION_TYPES)
  message(FATAL_ERROR "NEXUS_TITAN_CPU requires CMake >= 3.20, Linux x86_64, GCC >= 13 and single-config Release")
endif()
if(BUILD_SHARED_LIBS OR LLAMA_USE_SYSTEM_GGML OR GGML_BACKEND_DL OR GGML_CPU_ALL_VARIANTS
   OR NOT TARGET ggml-cpu OR NOT TARGET ggml-base OR NOT GGML_AVAILABLE_BACKENDS STREQUAL "ggml-cpu"
   OR NOT GGML_OPENMP OR NOT GGML_SSE42 OR GGML_NATIVE OR GGML_BMI2 OR GGML_AVX OR GGML_AVX2
   OR GGML_AVX512 OR GGML_AVX512_VBMI OR GGML_AVX512_VNNI OR GGML_AVX512_BF16 OR GGML_AVX_VNNI
   OR GGML_FMA OR GGML_F16C OR GGML_LTO OR LLAMA_LTO OR CMAKE_INTERPROCEDURAL_OPTIMIZATION)
  message(FATAL_ERROR "NEXUS_TITAN_CPU requires static in-tree CPU-only SSE4.2 (OpenMP, no LTO); use start.py build --isa sse42 --titan-cpu")
endif()
get_target_property(titan_cpu_defs ggml-cpu COMPILE_DEFINITIONS)
if(NOT "GGML_USE_OPENMP" IN_LIST titan_cpu_defs OR NOT "GGML_SSE42" IN_LIST titan_cpu_defs)
  message(FATAL_ERROR "NEXUS_TITAN_CPU requires effective CPU OpenMP and SSE4.2 support")
endif()

find_package(Threads REQUIRED)
include(modules.cmake)
set(titan_root "${PROJECT_SOURCE_DIR}")
set(titan_here "${CMAKE_CURRENT_SOURCE_DIR}")
function(titan_unit name source)
  add_library(${name} OBJECT "${titan_root}/${source}")
  target_compile_features(${name} PRIVATE cxx_std_23)
  target_compile_definitions(${name} PRIVATE NEXUS_TITAN_CPU_HOST=1)
  target_include_directories(${name} PRIVATE "${titan_here}/bridge")
endfunction()

titan_unit(titan-model src/llama-model.cpp)
titan_unit(titan-batch src/llama-batch.cpp)
foreach(unit IN ITEMS titan-model titan-batch)
  target_include_directories(${unit} PRIVATE "${titan_root}/src" "${PROJECT_BINARY_DIR}/src"
    "${titan_root}/nexus/include")
  target_link_libraries(${unit} PRIVATE llama ggml)
endforeach()
target_link_libraries(titan-model PRIVATE next_layers)
target_link_libraries(titan-batch PRIVATE next_batch)

titan_unit(titan-pages ggml/src/ggml-backend.cpp)
target_compile_definitions(titan-pages PRIVATE "$<TARGET_PROPERTY:ggml-base,COMPILE_DEFINITIONS>")
target_include_directories(titan-pages PRIVATE "${titan_root}/ggml/src" "${PROJECT_BINARY_DIR}/ggml/src")
target_link_libraries(titan-pages PRIVATE next_pages ggml)

titan_unit(titan-graph ggml/src/ggml-cpu/ops.cpp)
target_compile_definitions(titan-graph PRIVATE "$<TARGET_PROPERTY:ggml-cpu,COMPILE_DEFINITIONS>")
target_compile_options(titan-graph PRIVATE "$<TARGET_PROPERTY:ggml-cpu,COMPILE_OPTIONS>" -fno-fast-math)
target_include_directories(titan-graph PRIVATE "$<TARGET_PROPERTY:ggml-cpu,INCLUDE_DIRECTORIES>")
target_link_libraries(titan-graph PRIVATE next_transport)

add_executable(nexus-engine-titan host/main.cpp
  $<TARGET_OBJECTS:titan-model> $<TARGET_OBJECTS:titan-batch>
  $<TARGET_OBJECTS:titan-pages> $<TARGET_OBJECTS:titan-graph>)
target_compile_features(nexus-engine-titan PRIVATE cxx_std_23)
target_include_directories(nexus-engine-titan PRIVATE host bridge
  "${titan_root}/vendor/hash/xxhash" "${titan_root}/src" "${titan_root}/ggml/include")
target_link_libraries(nexus-engine-titan PRIVATE
  next_session next_wire next_flow next_transport next_batch next_layers next_pages
  next_guard next_admission next_ledger next_manifest next_routing next_execution
  next_source next_context next_views next_text next_state next_decode
  llama ggml vendor::nlohmann Threads::Threads)

if(NEXUS_BUILD_TESTS)
  # This is local build evidence only, not a file to ship with the worker.
  target_link_options(nexus-engine-titan PRIVATE
    "-Wl,-Map=${CMAKE_CURRENT_BINARY_DIR}/nexus-engine-titan.map")
  add_test(NAME titan-cpu-devices COMMAND nexus-engine-titan --list-devices)
  set_tests_properties(titan-cpu-devices PROPERTIES TIMEOUT 20 PASS_REGULAR_EXPRESSION "CPU")
  include("${titan_root}/nexus/titan/tests/placement.cmake")
endif()
