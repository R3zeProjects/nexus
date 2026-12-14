# This target is explicit, never a fallback or replacement for nexus-engine.
# The static link resolves four private CPU objects before their stock archives.
set(titan_linux_gnu FALSE)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux"
   AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 13
   AND CMAKE_C_COMPILER_ID STREQUAL "GNU")
  set(titan_linux_gnu TRUE)
endif()
set(titan_windows_msvc FALSE)
if(WIN32 AND MSVC
   AND CMAKE_CXX_COMPILER_ID STREQUAL "MSVC" AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 19.38
   AND CMAKE_C_COMPILER_ID STREQUAL "MSVC")
  set(titan_windows_msvc TRUE)
endif()
if(CMAKE_VERSION VERSION_LESS 3.20
   OR NOT (titan_linux_gnu OR titan_windows_msvc)
   OR NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$"
   OR CMAKE_CROSSCOMPILING
   OR NOT CMAKE_BUILD_TYPE STREQUAL "Release" OR CMAKE_CONFIGURATION_TYPES)
  message(FATAL_ERROR "NEXUS_TITAN_CPU requires CMake >= 3.20, x86_64 Linux (GCC >= 13) or Windows (MSVC >= 19.38) and single-config Release")
endif()
option(NEXUS_TITAN_GPU "Allow optional GPU backend (Vulkan/CUDA) in nexus-engine-titan" OFF)
set(titan_backends_ok FALSE)
if(NEXUS_TITAN_GPU)
  if(GGML_VULKAN OR GGML_CUDA)
    set(titan_backends_ok TRUE)
  endif()
elseif(GGML_AVAILABLE_BACKENDS STREQUAL "ggml-cpu")
  set(titan_backends_ok TRUE)
endif()
if(BUILD_SHARED_LIBS OR LLAMA_USE_SYSTEM_GGML OR GGML_BACKEND_DL OR GGML_CPU_ALL_VARIANTS
   OR NOT TARGET ggml-cpu OR NOT TARGET ggml-base OR NOT titan_backends_ok
   OR NOT GGML_OPENMP OR GGML_NATIVE OR GGML_LTO OR LLAMA_LTO
   OR CMAKE_INTERPROCEDURAL_OPTIMIZATION OR CMAKE_INTERPROCEDURAL_OPTIMIZATION_RELEASE)
  message(FATAL_ERROR "NEXUS_TITAN_CPU requires a static in-tree CPU profile with OpenMP, no native flags or LTO (pass NEXUS_TITAN_GPU=ON for Vulkan/CUDA)")
endif()
include(isa.cmake)

find_package(Threads REQUIRED)
include(modules.cmake)
set(titan_root "${PROJECT_SOURCE_DIR}")
set(titan_here "${CMAKE_CURRENT_SOURCE_DIR}")
function(titan_unit name source)
  add_library(${name} OBJECT "${titan_root}/${source}")
  target_compile_features(${name} PRIVATE cxx_std_23)
  target_compile_definitions(${name} PRIVATE NEXUS_TITAN_CPU_HOST=1)
  target_include_directories(${name} PRIVATE "${titan_here}/bridge")
  if(MSVC)
    target_compile_options(${name} PRIVATE /utf-8 /bigobj /fp:precise)
    target_compile_definitions(${name} PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
  endif()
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
if(MSVC)
  target_compile_options(titan-graph PRIVATE "$<TARGET_PROPERTY:ggml-cpu,COMPILE_OPTIONS>" /fp:precise)
else()
  target_compile_options(titan-graph PRIVATE "$<TARGET_PROPERTY:ggml-cpu,COMPILE_OPTIONS>" -fno-fast-math)
endif()
target_include_directories(titan-graph PRIVATE "$<TARGET_PROPERTY:ggml-cpu,INCLUDE_DIRECTORIES>")
target_link_libraries(titan-graph PRIVATE next_transport)

add_executable(nexus-engine-titan host/main.cpp
  $<TARGET_OBJECTS:titan-model> $<TARGET_OBJECTS:titan-batch>
  $<TARGET_OBJECTS:titan-pages> $<TARGET_OBJECTS:titan-graph>)
target_compile_features(nexus-engine-titan PRIVATE cxx_std_23)
if(MSVC)
  target_compile_options(nexus-engine-titan PRIVATE /utf-8 /bigobj /fp:precise)
  target_compile_definitions(nexus-engine-titan PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
  target_link_libraries(nexus-engine-titan PRIVATE psapi)
endif()
target_include_directories(nexus-engine-titan PRIVATE host bridge
  "${titan_root}/vendor/hash/xxhash" "${titan_root}/src" "${titan_root}/ggml/include")
target_link_libraries(nexus-engine-titan PRIVATE
  next_session next_wire next_flow next_transport next_batch next_layers next_pages
  next_guard next_admission next_ledger next_manifest next_routing next_execution
  next_source next_context next_views next_text next_state next_decode
  llama ggml vendor::nlohmann Threads::Threads)

if(NEXUS_BUILD_TESTS)
  # This is local build evidence only, not a file to ship with the worker.
  if(MSVC)
    target_link_options(nexus-engine-titan PRIVATE
      "/MAP:${CMAKE_CURRENT_BINARY_DIR}/nexus-engine-titan.map")
  else()
    target_link_options(nexus-engine-titan PRIVATE
      "-Wl,-Map=${CMAKE_CURRENT_BINARY_DIR}/nexus-engine-titan.map")
  endif()
  add_test(NAME titan-cpu-devices COMMAND nexus-engine-titan --list-devices)
  set_tests_properties(titan-cpu-devices PROPERTIES TIMEOUT 20 PASS_REGULAR_EXPRESSION "CPU")
  add_executable(test-titan-isa tests/isa.cpp)
  target_compile_features(test-titan-isa PRIVATE cxx_std_23)
  target_compile_definitions(test-titan-isa PRIVATE "$<TARGET_PROPERTY:ggml-cpu,COMPILE_DEFINITIONS>")
  if(MSVC)
    target_compile_options(test-titan-isa PRIVATE "$<TARGET_PROPERTY:ggml-cpu,COMPILE_OPTIONS>" /utf-8 /fp:precise)
  else()
    target_compile_options(test-titan-isa PRIVATE "$<TARGET_PROPERTY:ggml-cpu,COMPILE_OPTIONS>" -fno-fast-math)
  endif()
  target_link_libraries(test-titan-isa PRIVATE ggml)
  add_test(NAME titan-cpu-isa COMMAND test-titan-isa "${NEXUS_TITAN_ISA}")
  set_tests_properties(titan-cpu-isa PROPERTIES TIMEOUT 20)
  if(TARGET nexus-titan)
    include("${titan_root}/nexus/titan/tests/placement.cmake")
  endif()
endif()
