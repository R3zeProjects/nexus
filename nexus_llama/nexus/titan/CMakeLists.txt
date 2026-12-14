# Companion static archive, never a global override of nexus or llama.
if(CMAKE_VERSION VERSION_LESS 3.20 OR NOT CMAKE_SYSTEM_NAME STREQUAL "Linux"
   OR NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$"
   OR NOT CMAKE_C_COMPILER_ID STREQUAL "GNU" OR CMAKE_CROSSCOMPILING
   OR GGML_CUDA OR GGML_VULKAN OR GGML_BACKEND_DL)
    message(FATAL_ERROR "NEXUS_TITAN_C requires Linux x86_64, GNU C11 and a CPU-only build")
endif()

function(titan_c_target target)
    set_target_properties(${target} PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON C_EXTENSIONS OFF)
    target_include_directories(${target} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../include")
    target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic -Wshadow -Wconversion
        -Wsign-conversion -Werror -fno-fast-math)
endfunction()

set(titan_c_sources placement.c suffix.c context.c binding.c profile.c)
add_library(titan-c-control OBJECT ${titan_c_sources})
titan_c_target(titan-c-control)
# The stock libllama.a contains all ten offload functions in one member.
# Keep the same extraction boundary, so resolving suffixes cannot pull in a
# second copy of the other placement symbols from a later archive.
set_target_properties(titan-c-control PROPERTIES POSITION_INDEPENDENT_CODE ON
    UNITY_BUILD ON UNITY_BUILD_MODE GROUP)
set_source_files_properties(placement.c suffix.c PROPERTIES UNITY_GROUP ledger)

# Keep the separate cache ABI available. Its original codec is deliberately
# not counted as a replacement in this change.
add_library(nexus-titan STATIC $<TARGET_OBJECTS:titan-c-control> ../src/nexus-kv-cache.c)
set_target_properties(nexus-titan PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON POSITION_INDEPENDENT_CODE ON)
target_include_directories(nexus-titan PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/../include")
target_link_libraries(nexus-titan PUBLIC m)

if(NOT NEXUS_BUILD_TESTS)
    return()
endif()
find_package(Threads REQUIRED)

# Same client object, separate links. No C++ runtime required.
add_library(titan-c-caller OBJECT tests/consumer.c)
titan_c_target(titan-c-caller)
add_executable(titan-c-layout tests/layout.c)
titan_c_target(titan-c-layout)
foreach(api IN ITEMS nexus nexus-titan)
    add_executable(titan-c-using-${api} $<TARGET_OBJECTS:titan-c-caller>)
    target_link_libraries(titan-c-using-${api} PRIVATE ${api})
    add_test(NAME titan-c-using-${api} COMMAND titan-c-using-${api})
endforeach()

foreach(example IN ITEMS offload qwen-tail kv-cache)
    add_executable(titan-c-${example} "../tests/test-${example}.c")
    target_link_libraries(titan-c-${example} PRIVATE nexus-titan)
    add_test(NAME titan-c-${example} COMMAND titan-c-${example})
endforeach()

add_executable(titan-c-failure tests/failure.c ${titan_c_sources})
target_compile_definitions(titan-c-failure PRIVATE NEXUS_TITAN_ALLOC_TEST)
target_link_libraries(titan-c-failure PRIVATE m)
foreach(example IN ITEMS bounds concurrency)
    add_executable(titan-c-${example} "tests/${example}.c")
    target_link_libraries(titan-c-${example} PRIVATE nexus-titan Threads::Threads)
endforeach()
foreach(example IN ITEMS failure bounds concurrency)
    titan_c_target(titan-c-${example})
    add_test(NAME titan-c-${example} COMMAND titan-c-${example})
    set_tests_properties(titan-c-${example} PROPERTIES TIMEOUT 30)
endforeach()
add_test(NAME titan-c-contract COMMAND "${CMAKE_COMMAND}"
    "-DNM=${CMAKE_NM}" "-DSTOCK=$<TARGET_FILE:nexus>" "-DCANDIDATE=$<TARGET_FILE:nexus-titan>"
    "-DOLD_RUN=$<TARGET_FILE:titan-c-using-nexus>" "-DNEW_RUN=$<TARGET_FILE:titan-c-using-nexus-titan>"
    "-DLAYOUT=$<TARGET_FILE:titan-c-layout>" -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/contract.cmake")
set_tests_properties(titan-c-contract PROPERTIES TIMEOUT 30)
