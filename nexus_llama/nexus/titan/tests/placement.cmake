# Loaded by the full opt-in CPU target only. The standalone C API is Python-free.
find_package(Python3 3.10 REQUIRED COMPONENTS Interpreter)
add_library(titan-c-load-caller OBJECT "${CMAKE_CURRENT_LIST_DIR}/placement.cpp")
target_compile_features(titan-c-load-caller PRIVATE cxx_std_23)
target_include_directories(titan-c-load-caller PRIVATE "${titan_root}/nexus/include" "${titan_root}/src")
target_link_libraries(titan-c-load-caller PRIVATE llama ggml)

foreach(pair IN ITEMS stock mixed integrated)
    set(probe "test-titan-c-${pair}")
    add_executable(${probe} $<TARGET_OBJECTS:titan-c-load-caller>)
    if(pair STREQUAL "stock")
        target_link_libraries(${probe} PRIVATE nexus)
    else()
        target_link_libraries(${probe} PRIVATE nexus-titan)
    endif()
    if(pair STREQUAL "integrated")
        target_sources(${probe} PRIVATE "$<TARGET_OBJECTS:titan-model>")
        target_link_libraries(${probe} PRIVATE next_layers)
    endif()
    target_link_libraries(${probe} PRIVATE llama ggml)
    target_link_options(${probe} PRIVATE "-Wl,-Map=${CMAKE_CURRENT_BINARY_DIR}/${probe}.map")
endforeach()
add_test(NAME titan-c-load-paths
    COMMAND "${Python3_EXECUTABLE}" -I -B "${CMAKE_CURRENT_LIST_DIR}/placement.py"
        "${CMAKE_CURRENT_BINARY_DIR}" "$<TARGET_FILE:test-titan-c-stock>"
        "$<TARGET_FILE:test-titan-c-mixed>" "$<TARGET_FILE:test-titan-c-integrated>")
set_tests_properties(titan-c-load-paths PROPERTIES TIMEOUT 150)
