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

add_library(titan_numeric STATIC src/numeric.cpp src/q8.cpp src/q4.cpp src/q4_1.cpp src/q5.cpp src/q5_1.cpp src/q4_k.cpp)
target_link_libraries(titan_numeric PUBLIC titan_weights)
next_target(titan_numeric)

add_library(titan_decoder STATIC src/decoder_schema.cpp src/decoder.cpp src/prefix.cpp src/checkpoints.cpp src/delta.cpp)
target_link_libraries(titan_decoder PUBLIC titan_numeric)
next_target(titan_decoder)

add_library(titan_tokenizer STATIC src/tokenizer_index.cpp src/tokenizer.cpp)
target_link_libraries(titan_tokenizer PUBLIC titan_catalog next_text)
next_target(titan_tokenizer)

add_library(titan_completion STATIC src/completion.cpp src/prepared.cpp src/answers.cpp src/chat.cpp)
target_link_libraries(titan_completion PUBLIC titan_decoder titan_tokenizer)
next_target(titan_completion)

add_library(titan_watch STATIC src/watch.cpp)
target_link_libraries(titan_watch PUBLIC next_guard Threads::Threads)
next_target(titan_watch)

add_library(titan_resident STATIC src/session_frame.cpp app/resident_service.cpp)
target_link_libraries(titan_resident PUBLIC next_wire next_session next_admission titan_completion titan_watch)
next_target(titan_resident)

add_library(titan_control STATIC app/frame.cpp app/control.cpp app/catalog_service.cpp
            app/weights_service.cpp app/decoder_service.cpp app/completion_service.cpp)
target_include_directories(titan_control PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(titan_control PUBLIC next_wire next_session titan_completion)
next_target(titan_control)
add_executable(nexus-titan app/main.cpp)
target_link_libraries(nexus-titan PRIVATE titan_control titan_resident)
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
    add_executable(test_numeric tests/numeric/unit.cpp)
    target_link_libraries(test_numeric PRIVATE titan_numeric)
    next_target(test_numeric)
    foreach(id RANGE 1 11)
        if(id LESS 10)
            set(group "N0${id}")
        else()
            set(group "N${id}")
        endif()
        add_test(NAME S3.${group} COMMAND test_numeric ${id})
        set_tests_properties(S3.${group} PROPERTIES LABELS S3 TIMEOUT 30)
    endforeach()
    add_executable(test_decoder tests/decoder/unit.cpp)
    target_link_libraries(test_decoder PRIVATE titan_decoder Threads::Threads)
    next_target(test_decoder)
    foreach(id RANGE 1 9)
        add_test(NAME S3.D0${id} COMMAND test_decoder ${id})
        set_tests_properties(S3.D0${id} PROPERTIES LABELS S3 TIMEOUT 30)
    endforeach()
    foreach(part IN ITEMS content arguments errors pipe)
        add_test(NAME S3.process.${part}
            COMMAND "${Python3_EXECUTABLE}" -I -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/decoder/process.py"
                    "$<TARGET_FILE:nexus-titan>" "${part}")
        set_tests_properties(S3.process.${part} PROPERTIES LABELS S3 TIMEOUT 90)
    endforeach()
    add_executable(test_tokenizer tests/tokenizer/unit.cpp)
    target_link_libraries(test_tokenizer PRIVATE titan_tokenizer Threads::Threads)
    next_target(test_tokenizer)
    foreach(id RANGE 1 9)
        add_test(NAME S4.T0${id} COMMAND test_tokenizer ${id})
        set_tests_properties(S4.T0${id} PROPERTIES LABELS S4 TIMEOUT 30)
    endforeach()
    add_test(NAME S4.D10 COMMAND test_decoder 10)
    set_tests_properties(S4.D10 PROPERTIES LABELS S4 TIMEOUT 30)
    add_executable(test_completion tests/completion/unit.cpp)
    target_link_libraries(test_completion PRIVATE titan_completion)
    next_target(test_completion)
    add_test(NAME S4.C01
        COMMAND "${Python3_EXECUTABLE}" -I -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/completion/process.py"
                "$<TARGET_FILE:test_completion>" library)
    set_tests_properties(S4.C01 PROPERTIES LABELS S4 TIMEOUT 60)
    foreach(part IN ITEMS content arguments errors pipe)
        add_test(NAME S4.process.${part}
            COMMAND "${Python3_EXECUTABLE}" -I -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/completion/process.py"
                    "$<TARGET_FILE:nexus-titan>" "${part}")
        set_tests_properties(S4.process.${part} PROPERTIES LABELS S4 TIMEOUT 90)
    endforeach()

    add_executable(test_prepared tests/resident/prepared.cpp)
    target_link_libraries(test_prepared PRIVATE titan_completion Threads::Threads)
    next_target(test_prepared)
    add_executable(test_session_frame tests/resident/frame.cpp)
    target_link_libraries(test_session_frame PRIVATE titan_resident)
    next_target(test_session_frame)
    foreach(id RANGE 1 4)
        add_test(NAME S5a.A0${id}
            COMMAND "${Python3_EXECUTABLE}" -I -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/resident/process.py"
                    "$<TARGET_FILE:test_prepared>" library ${id})
        add_test(NAME S5a.B0${id} COMMAND test_session_frame ${id})
        set_tests_properties(S5a.A0${id} S5a.B0${id} PROPERTIES LABELS S5a TIMEOUT 45)
    endforeach()
    foreach(part IN ITEMS lifecycle opening grammar channel)
        add_test(NAME S5a.process.${part}
            COMMAND "${Python3_EXECUTABLE}" -I -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/resident/process.py"
                    "$<TARGET_FILE:nexus-titan>" "${part}")
        set_tests_properties(S5a.process.${part} PROPERTIES LABELS S5a TIMEOUT 90)
    endforeach()

    add_executable(test_stream tests/stream/decoder.cpp)
    target_link_libraries(test_stream PRIVATE titan_completion Threads::Threads)
    next_target(test_stream)
    add_executable(test_watch tests/stream/watch.cpp)
    target_link_libraries(test_watch PRIVATE titan_resident)
    next_target(test_watch)
    foreach(id RANGE 1 4)
        add_test(NAME S5b.A0${id}
            COMMAND "${Python3_EXECUTABLE}" -I -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/resident/process.py"
                    "$<TARGET_FILE:test_stream>" library ${id})
        add_test(NAME S5b.B0${id} COMMAND test_watch ${id})
        set_tests_properties(S5b.A0${id} S5b.B0${id} PROPERTIES LABELS S5b TIMEOUT 45)
    endforeach()
    foreach(part IN ITEMS stream pieces rejection active)
        add_test(NAME S5b.process.${part}
            COMMAND "${Python3_EXECUTABLE}" -I -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/stream/process.py"
                    "$<TARGET_FILE:nexus-titan>" "${part}")
        set_tests_properties(S5b.process.${part} PROPERTIES LABELS S5b TIMEOUT 90)
    endforeach()

    add_executable(test_prefix_rows tests/prefix/rows.cpp)
    target_link_libraries(test_prefix_rows PRIVATE titan_decoder)
    next_target(test_prefix_rows)
    add_executable(test_prefix_owner tests/prefix/owner.cpp)
    target_link_libraries(test_prefix_owner PRIVATE titan_completion Threads::Threads)
    next_target(test_prefix_owner)
    foreach(id RANGE 1 4)
        add_test(NAME S7.A0${id} COMMAND test_prefix_rows ${id})
        add_test(NAME S7.B0${id}
            COMMAND "${Python3_EXECUTABLE}" -I -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/prefix/models.py"
                    "$<TARGET_FILE:test_prefix_owner>" ${id})
        set_tests_properties(S7.A0${id} S7.B0${id} PROPERTIES LABELS S7 TIMEOUT 90)
    endforeach()
    foreach(part IN ITEMS reuse quotas rejection active)
        add_test(NAME S7.process.${part}
            COMMAND "${Python3_EXECUTABLE}" -I -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/prefix/process.py"
                    "$<TARGET_FILE:nexus-titan>" "${part}")
        set_tests_properties(S7.process.${part} PROPERTIES LABELS S7 TIMEOUT 90)
    endforeach()

    add_executable(test_checkpoint_journal tests/checkpoint/journal.cpp)
    target_link_libraries(test_checkpoint_journal PRIVATE titan_decoder)
    next_target(test_checkpoint_journal)
    add_executable(test_checkpoint_owner tests/checkpoint/owner.cpp)
    target_link_libraries(test_checkpoint_owner PRIVATE titan_completion Threads::Threads)
    next_target(test_checkpoint_owner)
    foreach(id RANGE 1 4)
        add_test(NAME S8.A0${id} COMMAND test_checkpoint_journal ${id})
        add_test(NAME S8.B0${id}
            COMMAND "${Python3_EXECUTABLE}" -I -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/prefix/models.py"
                    "$<TARGET_FILE:test_checkpoint_owner>" ${id})
        set_tests_properties(S8.A0${id} S8.B0${id} PROPERTIES LABELS S8 TIMEOUT 90)
    endforeach()
    foreach(part IN ITEMS restore quotas rejection active)
        add_test(NAME S8.process.${part}
            COMMAND "${Python3_EXECUTABLE}" -I -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/checkpoint/process.py"
                    "$<TARGET_FILE:nexus-titan>" "${part}")
        set_tests_properties(S8.process.${part} PROPERTIES LABELS S8 TIMEOUT 90)
    endforeach()
    add_executable(test_delta_archive tests/delta/archive.cpp)
    target_link_libraries(test_delta_archive PRIVATE titan_decoder)
    next_target(test_delta_archive)
    add_executable(test_delta_owner tests/delta/owner.cpp)
    target_link_libraries(test_delta_owner PRIVATE titan_completion Threads::Threads)
    next_target(test_delta_owner)
    foreach(id RANGE 1 4)
        add_test(NAME S9.A0${id} COMMAND test_delta_archive ${id})
        set_tests_properties(S9.A0${id} PROPERTIES LABELS S9 TIMEOUT 90)
    endforeach()
    foreach(id RANGE 1 3)
        add_test(NAME S9.B0${id}
            COMMAND "${Python3_EXECUTABLE}" -I -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/prefix/models.py"
                    "$<TARGET_FILE:test_delta_owner>" ${id})
        set_tests_properties(S9.B0${id} PROPERTIES LABELS S9 TIMEOUT 90)
    endforeach()
    foreach(part IN ITEMS restore quotas rejection active)
        add_test(NAME S9.process.${part}
            COMMAND "${Python3_EXECUTABLE}" -I -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/delta/process.py"
                    "$<TARGET_FILE:nexus-titan>" "${part}")
        set_tests_properties(S9.process.${part} PROPERTIES LABELS S9 TIMEOUT 90)
    endforeach()
    add_executable(test_answers_table tests/answers/table.cpp)
    target_link_libraries(test_answers_table PRIVATE titan_completion)
    next_target(test_answers_table)
    add_executable(test_answers_owner tests/answers/owner.cpp)
    target_link_libraries(test_answers_owner PRIVATE titan_completion Threads::Threads)
    next_target(test_answers_owner)
    foreach(id RANGE 1 5)
        add_test(NAME S10.A0${id} COMMAND test_answers_table ${id})
        set_tests_properties(S10.A0${id} PROPERTIES LABELS S10 TIMEOUT 90)
    endforeach()
    foreach(id RANGE 1 3)
        add_test(NAME S10.B0${id}
            COMMAND "${Python3_EXECUTABLE}" -I -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/prefix/models.py"
                    "$<TARGET_FILE:test_answers_owner>" ${id})
        set_tests_properties(S10.B0${id} PROPERTIES LABELS S10 TIMEOUT 90)
    endforeach()
    foreach(part IN ITEMS behavior quotas rejection active)
        add_test(NAME S10.process.${part}
            COMMAND "${Python3_EXECUTABLE}" -I -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/answers/process.py"
                    "$<TARGET_FILE:nexus-titan>" "${part}")
        set_tests_properties(S10.process.${part} PROPERTIES LABELS S10 TIMEOUT 90)
    endforeach()

    add_executable(test_chat_format tests/chat/format.cpp)
    target_link_libraries(test_chat_format PRIVATE titan_completion)
    next_target(test_chat_format)
    add_executable(test_chat_owner tests/chat/owner.cpp)
    target_link_libraries(test_chat_owner PRIVATE titan_completion Threads::Threads)
    next_target(test_chat_owner)
    foreach(id RANGE 1 3)
        add_test(NAME S11.A0${id} COMMAND test_chat_format ${id})
        set_tests_properties(S11.A0${id} PROPERTIES LABELS S11 TIMEOUT 90)
    endforeach()
    foreach(id RANGE 1 3)
        add_test(NAME S11.B0${id}
            COMMAND "${Python3_EXECUTABLE}" -I -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/chat/models.py"
                    "$<TARGET_FILE:test_chat_owner>" ${id})
        set_tests_properties(S11.B0${id} PROPERTIES LABELS S11 TIMEOUT 90)
    endforeach()
    foreach(part IN ITEMS behavior state rejection active)
        add_test(NAME S11.process.${part}
            COMMAND "${Python3_EXECUTABLE}" -I -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/chat/process.py"
                    "$<TARGET_FILE:nexus-titan>" "${part}")
        set_tests_properties(S11.process.${part} PROPERTIES LABELS S11 TIMEOUT 90)
    endforeach()
    # One decoder harness checks all admitted formats. Register distinct gates and processes.
    add_executable(test_quant_decoder tests/quant/decoder.cpp)
    target_link_libraries(test_quant_decoder PRIVATE titan_decoder)
    next_target(test_quant_decoder)
    add_test(NAME S17.P01
        COMMAND "${Python3_EXECUTABLE}" -I -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/decoder/process.py"
                "$<TARGET_FILE:nexus-titan>" mha)
    set_tests_properties(S17.P01 PROPERTIES LABELS S17 TIMEOUT 90)
    foreach(storage IN ITEMS quant q4 q41 q5 q51 q4k)
        if(storage STREQUAL "quant")
            set(stage S12)
            set(fixture_args "")
        elseif(storage STREQUAL "q4")
            set(stage S13)
            set(fixture_args q4)
        elseif(storage STREQUAL "q41")
            set(stage S14)
            set(fixture_args q41)
        elseif(storage STREQUAL "q5")
            set(stage S15)
            set(fixture_args q5)
        elseif(storage STREQUAL "q51")
            set(stage S16)
            set(fixture_args q51)
        else()
            set(stage S17)
            set(fixture_args q4k)
        endif()
        foreach(part IN ITEMS block matrix)
            add_executable(test_${storage}_${part} tests/${storage}/${part}.cpp)
            target_link_libraries(test_${storage}_${part} PRIVATE titan_numeric)
            next_target(test_${storage}_${part})
        endforeach()
        foreach(id RANGE 1 6)
            add_test(NAME ${stage}.A0${id} COMMAND test_${storage}_block ${id})
            add_test(NAME ${stage}.B0${id} COMMAND test_${storage}_matrix ${id})
            set_tests_properties(${stage}.A0${id} ${stage}.B0${id} PROPERTIES LABELS ${stage} TIMEOUT 90)
        endforeach()
        foreach(id RANGE 1 4)
            add_test(NAME ${stage}.C0${id}
                COMMAND "${Python3_EXECUTABLE}" -I -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/quant/models.py"
                        "$<TARGET_FILE:test_quant_decoder>" ${fixture_args} ${id})
            set_tests_properties(${stage}.C0${id} PROPERTIES LABELS ${stage} TIMEOUT 90)
        endforeach()
        foreach(part IN ITEMS behavior rejection active)
            add_test(NAME ${stage}.process.${part}
                COMMAND "${Python3_EXECUTABLE}" -I -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/${storage}/process.py"
                        "$<TARGET_FILE:nexus-titan>" "${part}")
            set_tests_properties(${stage}.process.${part} PROPERTIES LABELS ${stage} TIMEOUT 90)
        endforeach()
    endforeach()
endif()
