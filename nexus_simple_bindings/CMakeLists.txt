cmake_minimum_required(VERSION 3.14)
project(nexus_simple_bindings C)

# nexus_simple library (no external dependencies - pure C)
add_library(nexus_simple_core STATIC
    nexus_simple.c
)

target_include_directories(nexus_simple_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
)

# Platform-specific networking (optional - for HTTP client)
if(WIN32)
    # Windows: use WinHTTP (built-in)
    target_link_libraries(nexus_simple_core PUBLIC
        winhttp
        ws2_32
    )
else()
    # Unix: use socket API (built-in)
endif()

# Benchmark executable (integrates nexus-simple + nexus-fork)
add_executable(benchmark_nexus_integration
    benchmark.c
)

target_include_directories(benchmark_nexus_integration PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
)

# Link nexus_simple library
target_link_libraries(benchmark_nexus_integration PRIVATE
    nexus_simple_core
)

# Link nexus fork modules
target_link_libraries(benchmark_nexus_integration PRIVATE
    nexus
)

# C standard
set_target_properties(benchmark_nexus_integration PROPERTIES
    C_STANDARD 11
    C_STANDARD_REQUIRED ON
)

# Compile options
if(NOT MSVC)
    target_compile_options(benchmark_nexus_integration PRIVATE
        -Wall -Wextra -O2
    )
else()
    target_compile_definitions(benchmark_nexus_integration PRIVATE
        _CRT_SECURE_NO_WARNINGS
    )
endif()

# Install
install(TARGETS nexus_simple_core LIBRARY DESTINATION lib ARCHIVE DESTINATION lib)
install(FILES nexus_simple.h DESTINATION include)

