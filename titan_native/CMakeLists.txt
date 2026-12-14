cmake_minimum_required(VERSION 3.21)

# Reject overrides before project() probes the compiler and links its own test image.
# Check again afterwards so defaults, cached toolchains and environment cannot
# silently change the admitted S0 configuration.
function(titan_check_profile)
    if(BUILD_SHARED_LIBS OR CMAKE_INTERPROCEDURAL_OPTIMIZATION OR CMAKE_INTERPROCEDURAL_OPTIMIZATION_RELEASE
       OR CMAKE_INTERPROCEDURAL_OPTIMIZATION_DEBUG OR CMAKE_CXX_FLAGS OR CMAKE_EXE_LINKER_FLAGS
       OR CMAKE_CXX_COMPILER_LAUNCHER OR CMAKE_TOOLCHAIN_FILE OR CMAKE_CXX_LINKER_LAUNCHER
       OR CMAKE_EXE_LINKER_FLAGS_RELEASE OR CMAKE_EXE_LINKER_FLAGS_DEBUG OR CMAKE_STATIC_LINKER_FLAGS
       OR CMAKE_STATIC_LINKER_FLAGS_DEBUG OR CMAKE_STATIC_LINKER_FLAGS_RELEASE
       OR (DEFINED CMAKE_CXX_FLAGS_RELEASE AND NOT CMAKE_CXX_FLAGS_RELEASE STREQUAL "-O3 -DNDEBUG")
       OR (DEFINED CMAKE_CXX_FLAGS_DEBUG AND NOT CMAKE_CXX_FLAGS_DEBUG STREQUAL "-g"))
        message(FATAL_ERROR "External compiler and linker overrides are unsupported by the S0 profile")
    endif()
    foreach(external IN ITEMS CPATH C_INCLUDE_PATH CPLUS_INCLUDE_PATH LIBRARY_PATH LD_PRELOAD
                              LD_LIBRARY_PATH LD_AUDIT CXXFLAGS LDFLAGS CMAKE_TOOLCHAIN_FILE)
        if(NOT "$ENV{${external}}" STREQUAL "")
            message(FATAL_ERROR "External dependency override: ${external}")
        endif()
    endforeach()
endfunction()
titan_check_profile()
project(TitanNative LANGUAGES CXX)
titan_check_profile()

if(NOT PROJECT_IS_TOP_LEVEL OR CMAKE_SOURCE_DIR STREQUAL CMAKE_BINARY_DIR)
    message(FATAL_ERROR "S0 requires its own, out-of-source build tree")
endif()
if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR CMAKE_CROSSCOMPILING
   OR NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$"
   OR NOT CMAKE_CXX_COMPILER_ID STREQUAL "GNU" OR CMAKE_CXX_COMPILER_VERSION VERSION_LESS 13
   OR CMAKE_CONFIGURATION_TYPES OR NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
    message(FATAL_ERROR "S0 is admitted only on native Linux x86-64 with single-config GCC 13+")
endif()

option(BUILD_TESTING "Build unit and process tests (requires Python 3.10+ only for tests)" ON)
option(TITAN_SANITIZE "Instrument a local Debug verification build" OFF)
if(TITAN_SANITIZE)
    if(NOT CMAKE_BUILD_TYPE STREQUAL "Debug" OR NOT BUILD_TESTING)
        message(FATAL_ERROR "TITAN_SANITIZE requires Debug and tests")
    endif()
    add_compile_options(-O1 -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -fno-pie)
    add_link_options(-fsanitize=address,undefined -no-pie)
elseif(NOT CMAKE_BUILD_TYPE STREQUAL "Release")
    message(FATAL_ERROR "Use -DCMAKE_BUILD_TYPE=Release for a normal S0 build")
endif()

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(NEXUS_BUILD_TESTS "${BUILD_TESTING}")
if(BUILD_TESTING)
    enable_testing()
endif()
include(modules.cmake)

add_library(titan_catalog STATIC src/catalog.cpp src/catalog_source.cpp src/catalog_layout.cpp)
target_link_libraries(titan_catalog PUBLIC next_source)
next_target(titan_catalog)

add_library(titan_weights STATIC src/weights.cpp src/weights_scan.cpp)
target_link_libraries(titan_weights PUBLIC titan_catalog next_ledger)
next_target(titan_weights)

add_library(titan_control STATIC app/frame.cpp app/control.cpp app/catalog_service.cpp app/weights_service.cpp)
target_include_directories(titan_control PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(titan_control PUBLIC next_wire next_session titan_weights)
next_target(titan_control)
add_executable(nexus-titan app/main.cpp)
target_link_libraries(nexus-titan PRIVATE titan_control)
next_target(nexus-titan)
if(NOT TITAN_SANITIZE)
    install(TARGETS nexus-titan RUNTIME DESTINATION bin)
    install(FILES LICENSE COMMERCIAL-LICENSE.md DESTINATION share/licenses/nexus-titan)
endif()

if(BUILD_TESTING)
    find_package(Python3 3.10 REQUIRED COMPONENTS Interpreter)
    add_executable(test_control tests/control/unit.cpp)
    target_link_libraries(test_control PRIVATE titan_control)
    next_target(test_control)
    foreach(id RANGE 1 6)
        add_test(NAME S0.C0${id} COMMAND test_control ${id})
        set_tests_properties(S0.C0${id} PROPERTIES LABELS S0 TIMEOUT 20)
    endforeach()
    foreach(part IN ITEMS arguments frames capacity live pipe)
        add_test(NAME S0.process.${part}
            COMMAND "${Python3_EXECUTABLE}" -I -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/control/process.py"
                    "$<TARGET_FILE:nexus-titan>" "${part}")
        set_tests_properties(S0.process.${part} PROPERTIES LABELS S0 TIMEOUT 90)
    endforeach()
    add_executable(test_catalog tests/catalog/unit.cpp)
    target_link_libraries(test_catalog PRIVATE titan_catalog Threads::Threads)
    next_target(test_catalog)
    foreach(id RANGE 1 15)
        if(id LESS 10)
            set(group "G0${id}")
        else()
            set(group "G${id}")
        endif()
        add_test(NAME S1.${group} COMMAND test_catalog ${id})
        set_tests_properties(S1.${group} PROPERTIES LABELS S1 TIMEOUT 30)
    endforeach()
    foreach(part IN ITEMS cli live requests closed)
        add_test(NAME S1.process.${part}
            COMMAND "${Python3_EXECUTABLE}" -I -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/catalog/process.py"
                    "$<TARGET_FILE:nexus-titan>" "${part}")
        set_tests_properties(S1.process.${part} PROPERTIES LABELS S1 TIMEOUT 90)
    endforeach()
    add_executable(test_weights tests/weights/unit.cpp)
    target_link_libraries(test_weights PRIVATE titan_weights Threads::Threads)
    next_target(test_weights)
    foreach(id RANGE 1 13)
        if(id LESS 10)
            set(group "W0${id}")
        else()
            set(group "W${id}")
        endif()
        add_test(NAME S2.${group} COMMAND test_weights ${id})
        set_tests_properties(S2.${group} PROPERTIES LABELS S2 TIMEOUT 30)
    endforeach()
    foreach(part IN ITEMS content arguments errors pipe)
        add_test(NAME S2.process.${part}
            COMMAND "${Python3_EXECUTABLE}" -I -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/weights/process.py"
                    "$<TARGET_FILE:nexus-titan>" "${part}")
        set_tests_properties(S2.process.${part} PROPERTIES LABELS S2 TIMEOUT 90)
    endforeach()
endif()
