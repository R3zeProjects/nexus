# Companion static archive, never a global override of nexus or llama.
set(titan_c_linux_gnu FALSE)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_C_COMPILER_ID STREQUAL "GNU")
    set(titan_c_linux_gnu TRUE)
endif()
set(titan_c_windows_msvc FALSE)
if(WIN32 AND MSVC AND CMAKE_C_COMPILER_ID STREQUAL "MSVC")
    set(titan_c_windows_msvc TRUE)
endif()
if(CMAKE_VERSION VERSION_LESS 3.20
   OR NOT (titan_c_linux_gnu OR titan_c_windows_msvc)
   OR NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$"
   OR CMAKE_CROSSCOMPILING
   OR GGML_CUDA OR GGML_VULKAN OR GGML_BACKEND_DL)
    message(FATAL_ERROR "NEXUS_TITAN_C requires x86_64 Linux (GNU C11) or Windows (MSVC C11) and a CPU-only build")
endif()

function(titan_c_target target)
    set_target_properties(${target} PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON C_EXTENSIONS OFF)
    target_include_directories(${target} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../include")
    if(MSVC)
        target_compile_options(${target} PRIVATE /utf-8 /W4 /WX /fp:precise)
        target_compile_definitions(${target} PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic -Wshadow -Wconversion
            -Wsign-conversion -Werror -fno-fast-math)
    endif()
endfunction()

set(titan_c_sources placement.c suffix.c context.c binding.c profile.c)
add_library(titan-c-control OBJECT ${titan_c_sources} cache.c)
titan_c_target(titan-c-control)
# The stock libllama.a contains all ten offload functions in one member.
# Keep the same extraction boundary, so resolving suffixes cannot pull in a
# second copy of the other placement symbols from a later archive.
set_target_properties(titan-c-control PROPERTIES POSITION_INDEPENDENT_CODE ON
    UNITY_BUILD ON UNITY_BUILD_MODE GROUP)
set_source_files_properties(placement.c suffix.c PROPERTIES UNITY_GROUP ledger)

# The alternate archive has no stock C members. The stock nexus archive and
# the model runtime's internal KV implementation remain independent.
add_library(nexus-titan STATIC $<TARGET_OBJECTS:titan-c-control>)
set_target_properties(nexus-titan PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON POSITION_INDEPENDENT_CODE ON)
target_include_directories(nexus-titan PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/../include")
if(NOT WIN32)
    target_link_libraries(nexus-titan PUBLIC m)
endif()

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
if(NOT WIN32)
    target_link_libraries(titan-c-failure PRIVATE m)
endif()
foreach(example IN ITEMS bounds concurrency)
    add_executable(titan-c-${example} "tests/${example}.c")
    target_link_libraries(titan-c-${example} PRIVATE nexus-titan Threads::Threads)
endforeach()
foreach(example IN ITEMS failure bounds concurrency)
    titan_c_target(titan-c-${example})
    add_test(NAME titan-c-${example} COMMAND titan-c-${example})
    set_tests_properties(titan-c-${example} PROPERTIES TIMEOUT 30)
endforeach()
if(MSVC)
    find_program(TITAN_DUMPBIN dumpbin REQUIRED)
    find_program(TITAN_LIBTOOL lib REQUIRED)
    add_test(NAME titan-c-contract COMMAND "${CMAKE_COMMAND}"
        "-DMSVC_HOST=1" "-DDUMPBIN=${TITAN_DUMPBIN}"
        "-DSTOCK=$<TARGET_FILE:nexus>" "-DCANDIDATE=$<TARGET_FILE:nexus-titan>"
        "-DOLD_RUN=$<TARGET_FILE:titan-c-using-nexus>" "-DNEW_RUN=$<TARGET_FILE:titan-c-using-nexus-titan>"
        "-DLAYOUT=$<TARGET_FILE:titan-c-layout>" -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/contract.cmake")
else()
    add_test(NAME titan-c-contract COMMAND "${CMAKE_COMMAND}"
        "-DNM=${CMAKE_NM}" "-DSTOCK=$<TARGET_FILE:nexus>" "-DCANDIDATE=$<TARGET_FILE:nexus-titan>"
        "-DOLD_RUN=$<TARGET_FILE:titan-c-using-nexus>" "-DNEW_RUN=$<TARGET_FILE:titan-c-using-nexus-titan>"
        "-DLAYOUT=$<TARGET_FILE:titan-c-layout>" -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/contract.cmake")
endif()
set_tests_properties(titan-c-contract PROPERTIES TIMEOUT 30)

# Positive clients link unchanged to either provider. Tests of new failure
# contracts run only with the alternate implementation.
foreach(client IN ITEMS surface oracle)
    add_library(titan-cache-${client}-caller OBJECT tests/cache-${client}.c)
    titan_c_target(titan-cache-${client}-caller)
    foreach(provider IN ITEMS nexus nexus-titan)
        set(probe "titan-cache-${client}-${provider}")
        add_executable(${probe} $<TARGET_OBJECTS:titan-cache-${client}-caller>)
        target_link_libraries(${probe} PRIVATE ${provider})
        if(client STREQUAL "surface")
            if(MSVC)
                target_link_options(${probe} PRIVATE "/MAP:${CMAKE_CURRENT_BINARY_DIR}/${probe}.map")
            else()
                target_link_options(${probe} PRIVATE "-Wl,-Map=${CMAKE_CURRENT_BINARY_DIR}/${probe}.map")
            endif()
        endif()
        add_test(NAME ${probe} COMMAND ${probe})
        set_tests_properties(${probe} PROPERTIES TIMEOUT 30)
    endforeach()
endforeach()

add_executable(titan-cache-failure tests/cache-failure.c cache.c)
target_compile_definitions(titan-cache-failure PRIVATE NEXUS_TITAN_ALLOC_TEST)
if(NOT WIN32)
    target_link_libraries(titan-cache-failure PRIVATE m)
endif()
foreach(example IN ITEMS threads limits)
    add_executable(titan-cache-${example} "tests/cache-${example}.c")
    target_link_libraries(titan-cache-${example} PRIVATE nexus-titan Threads::Threads)
endforeach()
foreach(example IN ITEMS failure threads limits)
    titan_c_target(titan-cache-${example})
    add_test(NAME titan-cache-${example} COMMAND titan-cache-${example})
    set_tests_properties(titan-cache-${example} PROPERTIES TIMEOUT 30)
endforeach()
if(MSVC)
    add_test(NAME titan-cache-contract COMMAND "${CMAKE_COMMAND}"
        "-DMSVC_HOST=1" "-DLIBTOOL=${TITAN_LIBTOOL}" "-DMAPS=${CMAKE_CURRENT_BINARY_DIR}"
        "-DSTOCK=$<TARGET_FILE:nexus>" "-DCANDIDATE=$<TARGET_FILE:nexus-titan>"
        "-DOLD_RUN=$<TARGET_FILE:titan-cache-surface-nexus>"
        "-DNEW_RUN=$<TARGET_FILE:titan-cache-surface-nexus-titan>"
        "-DOLD_ORACLE=$<TARGET_FILE:titan-cache-oracle-nexus>"
        "-DNEW_ORACLE=$<TARGET_FILE:titan-cache-oracle-nexus-titan>"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/cache-contract.cmake")
else()
    add_test(NAME titan-cache-contract COMMAND "${CMAKE_COMMAND}"
        "-DAR=${CMAKE_AR}" "-DMAPS=${CMAKE_CURRENT_BINARY_DIR}"
        "-DSTOCK=$<TARGET_FILE:nexus>" "-DCANDIDATE=$<TARGET_FILE:nexus-titan>"
        "-DOLD_RUN=$<TARGET_FILE:titan-cache-surface-nexus>"
        "-DNEW_RUN=$<TARGET_FILE:titan-cache-surface-nexus-titan>"
        "-DOLD_ORACLE=$<TARGET_FILE:titan-cache-oracle-nexus>"
        "-DNEW_ORACLE=$<TARGET_FILE:titan-cache-oracle-nexus-titan>"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/cache-contract.cmake")
endif()
set_tests_properties(titan-cache-contract PROPERTIES TIMEOUT 30)
